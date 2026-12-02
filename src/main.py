"""SoccerSim strategy entry point and primary match logic.

Structure, from high level to low level:
- main.py (this file): match strategy. ``play()`` dispatches through the Phase
  state machine to ``_act_*`` functions. Each function selects an attacker,
  usually the player nearest the ball, and invokes Player actions directly.
- player.py: Player control handle and high-level actions such as ``attack``,
  ``take_kickoff``, ``move_to_position``, and ``walk_to``. Add new skills there.
- utils/: movement, geometry, and obstacle-avoidance helpers such as
  ``opponent_goal``, ``dist``, and ``angle_to``.
- framework/: platform plumbing that users normally do not modify.

To change the playing style, primarily edit the Phase state machine, ``_act_*``
behaviors, and positioning formulas in this file.
"""

from __future__ import annotations

import logging
import math
from enum import Enum

from booster_agent_framework import AgentBase

from .framework.agent import SoccerAgentMixin
from .framework.types import KICKING_TEAM_NONE, Context, GameState, SetPlay
from .param import *
from .player import Player
from .utils import (
    angle_to,
    clamp_inside_field,
    dist,
    opponent_goal,
    own_goal,
)


_log = logging.getLogger(__name__)


# ======================================================================
# Phase state machine: match phase classification
# ======================================================================


class Phase(Enum):
    """Top-level match phase controlling normal play, restarts, and stops."""
    NORMAL = "normal"              # Normal contest while PLAYING
    OUR_KICKOFF = "our_kickoff"    # Our kickoff during early SET/PLAYING
    OPP_KICKOFF = "opp_kickoff"    # Opponent kickoff; keep clear
    OUR_SET_PLAY = "our_set_play"  # Our free kick, corner, or goal kick
    OPP_SET_PLAY = "opp_set_play"  # Opponent set play; keep clear
    READY = "ready"                # Move into READY positions
    STOPPED = "stopped"            # Non-kickoff SET, INITIAL, FINISHED, or stopped


def get_phase(context: Context) -> Phase:
    """Determine the current phase from the GameController state."""
    g = context.game
    if g is None:
        return Phase.STOPPED

    state = g.state

    # READY: move to ready positions.
    if state == GameState.READY:
        return Phase.READY

    # PLAYING: normal play or an active kickoff/set play.
    if state == GameState.PLAYING and not g.stopped:
        # For a set play, kicking_team identifies the team taking it.
        if g.set_play != SetPlay.NONE and g.kicking_team != KICKING_TEAM_NONE:
            our_team = context.team_id
            if g.kicking_team == our_team:
                return Phase.OUR_SET_PLAY
            else:
                return Phase.OPP_SET_PLAY

        # During the kickoff countdown, kicking_team identifies the taker.
        if g.secondary_time > 0 and g.kicking_team != KICKING_TEAM_NONE:
            our_team = context.team_id
            if g.kicking_team == our_team:
                return Phase.OUR_KICKOFF
            else:
                return Phase.OPP_KICKOFF

        # Normal play.
        return Phase.NORMAL

    # Remain stationary during SET, INITIAL, FINISHED, or a stoppage.
    return Phase.STOPPED

def get_set_play_type(context: Context) -> SetPlay:
    """Return the active set-play type, or ``SetPlay.NONE`` when unavailable.

    This reads the GameController's ``set_play`` field without identifying the
    taking team. :func:`get_phase` distinguishes OUR_SET_PLAY from OPP_SET_PLAY;
    this function only identifies the type.

    The seven possible values from framework.types.SetPlay are:
    - ``NONE``: no set play, such as normal play or a kickoff
    - ``DIRECT_FREE_KICK``: a direct free kick that may score immediately
    - ``INDIRECT_FREE_KICK``: another player must touch the ball before a goal
    - ``PENALTY_KICK``: a penalty kick
    - ``THROW_IN``: a kick-in from touch
    - ``GOAL_KICK``: a goal kick
    - ``CORNER_KICK``: a corner kick
    """
    g = context.game
    if g is None:
        return SetPlay.NONE
    return g.set_play


# ======================================================================
# Agent entry point
# ======================================================================


class SoccerSimAgent(SoccerAgentMixin, AgentBase):
    """3v3 SoccerSim agent."""

    player_class = Player

    def init_store(self, store) -> None:
        _log.info("init_store called")
        store.prev_phase = None       # Previous phase, used to detect transitions
        store.cur_phase = None
        store.kickoff_taker = None    # Locked taker ID, reselected for each kickoff
        store.set_play_taker = None   # Locked taker ID, reselected per set play
        store.set_play_kind = None    # Restart type that owns ``set_play_taker``
        store.normal_attacker = None
        store.set_play_state = None   # Two-touch restart context, kept after setPlay clears

    @staticmethod
    def play(context: Context, players: list[Player], store) -> None:
        phase = get_phase(context)
        store.prev_phase = store.cur_phase
        store.cur_phase = phase

        # Draw per-frame visualizations.
        _analyze_and_draw(context, players, store)

        # Draw the current phase as a label just outside the field.
        from .framework import debugdraw
        g = context.game
        game_state = g.state.value if g is not None else "none"
        set_play = g.set_play.value if g is not None else "none"
        secondary_time = g.secondary_time if g is not None else 0.0
        debugdraw.text(
            0.0, context.field.width / 2.0 + 0.2,
            f"phase={phase.value} state={game_state} set={set_play} secondary={secondary_time:.1f}",
            rgb=(1.0, 1.0, 0.0), ns="phase",
        )

        # Handle readiness and retain only players that can act this frame.
        # ensure_ready asynchronously gets up or switches to walk mode without
        # moving. Penalized players also prepare so they can rejoin immediately.
        # Penalized or unready players are excluded from role assignment to avoid
        # selecting an attacker who cannot move.
        active: list[Player] = []
        for p in players:
            ready = p.ensure_ready()
            if p.is_penalized:
                p.action = "penalized"     # May prepare, but cannot move
                p.stop()
            elif not ready:
                p.action = "fallen" if p.is_fallen else "switching_mode"
            elif p.pose is None:
                p.action = "no_pose"       # Exclude players with unknown positions
                p.stop()
            else:
                active.append(p)

        # Dispatch the team once per phase; _act_* owns team-wide role assignment.
        if phase == Phase.NORMAL:
            _act_normal(context, active, store)
        elif phase == Phase.OUR_KICKOFF:
            _clear_normal_sticky(store)
            _clear_set_play_state(store)
            _act_our_kickoff(context, active, store)
        elif phase == Phase.OPP_KICKOFF:
            _clear_normal_sticky(store)
            _clear_set_play_state(store)
            _act_opp_kickoff(context, active)
        elif phase == Phase.OUR_SET_PLAY:
            _clear_normal_sticky(store)
            _act_our_set_play(context, active, store)
        elif phase == Phase.OPP_SET_PLAY:
            _clear_normal_sticky(store)
            _clear_set_play_state(store)
            _act_opp_set_play(context, active, store)
        elif phase == Phase.READY:
            _clear_normal_sticky(store)
            _clear_set_play_state(store)
            _act_ready(context, active)
        elif phase == Phase.STOPPED:
            _clear_normal_sticky(store)
            _clear_set_play_state(store)
            for p in active:
                p.action = "stopped"
                p.stop()

        # Draw every teammate last, including penalized, unready, and stopped
        # players, so markers remain visible during states such as SET.
        for p in players:
            _draw_teammate_marker(p)


def _clear_normal_sticky(store) -> None:
    store.normal_attacker = None


def _player_dist_to_position(p: Player, target: tuple[float, float]) -> float:
    """Return infinity when the player's position is unknown."""
    pose = p.pose
    if pose is None:
        return math.inf
    return dist(pose.x, pose.y, *target)


def _player_dist_to_ball(context: Context, p: Player) -> float:
    """Return a player's distance to the ball's current position."""
    ball = context.ball
    return (
        _player_dist_to_position(p, (ball.x, ball.y)) + _fallen_time_cost(p)
        if ball is not None else math.inf
    )


def _fallen_time_cost(p: Player) -> float:
    return FALLEN_COST if p.is_fallen else 0.0


def _blocked_approach_cost(context: Context, p: Player) -> float:
    """Penalize an attacker whose path to the ball is screened by an opponent.

    A nearby opponent between the player and the ball makes the direct chase
    slower and more likely to stall, so prefer a teammate with a cleaner lane
    when their distances are comparable.
    """
    ball = context.ball
    pose = p.pose
    if ball is None or pose is None:
        return 0.0
    dx, dy = ball.x - pose.x, ball.y - pose.y
    length2 = dx * dx + dy * dy
    if length2 < 1e-6:
        return 0.0
    cost = 0.0
    for r in context.opponents.values():
        rp = r.pose
        if rp is None:
            continue
        t = ((rp.x - pose.x) * dx + (rp.y - pose.y) * dy) / length2
        t = max(0.0, min(1.0, t))
        px, py = pose.x + dx * t, pose.y + dy * t
        if math.hypot(rp.x - px, rp.y - py) <= BLOCKED_ATTACKER_RADIUS_M:
            cost += BLOCKED_ATTACKER_COST
    return cost


def _select_closest_attacker(
    context: Context,
    players: list[Player],
    preferred_id: int | None = None,
) -> Player:
    """Select the player with the lowest effective distance to the ball.

    Effective distance includes a penalty for opponents screening the approach.
    ``players`` must be nonempty, ready, and have known poses. Normal play and
    kickoffs share this selection logic.
    """
    ranked = [
        (p, _player_dist_to_ball(context, p) + _blocked_approach_cost(context, p))
        for p in players
    ]
    best, best_dist = min(ranked, key=lambda item: item[1])
    preferred = next((item for item in ranked if item[0].id == preferred_id), None)
    if (
        preferred is not None
        and preferred[1] <= best_dist + ATTACKER_KEEP_DIST_MARGIN_M
    ):
        return preferred[0]
    return best


# ======================================================================
# Our two-touch restarts
# ======================================================================


def _clear_set_play_state(store) -> None:
    """Forget the pending two-touch context when a restart is no longer ours."""
    store.set_play_state = None


def _two_touch_set_play(set_play: SetPlay) -> bool:
    """Restarts whose goals require two robot touches and a >0.5 m touch."""
    return set_play in (
        SetPlay.THROW_IN,
        SetPlay.CORNER_KICK,
        SetPlay.GOAL_KICK,
        SetPlay.INDIRECT_FREE_KICK,
    )


def _set_play_key(context: Context, set_play: SetPlay) -> tuple | None:
    """Identify a restart by team, type, and quantized ball spot."""
    ball = context.ball
    if ball is None:
        return None
    return (
        set_play,
        context.team_id,
        round(ball.x / SET_PLAY_SPOT_KEY_M),
        round(ball.y / SET_PLAY_SPOT_KEY_M),
    )


def _infield_sign(y: float) -> float:
    """Return the sign that moves a point toward midfield from ``y``."""
    return -1.0 if y > 0.0 else 1.0


def _set_play_tap_target(context: Context, set_play: SetPlay) -> tuple[float, float]:
    """Pick a safe first-touch target for a two-touch restart.

    Throw-ins and goal kicks go upfield and inward. A corner goes mostly inward
    along the touchline with only a small retreat from the goal line, so the
    first touch is not directed at our own goal.
    """
    ball = context.ball
    if ball is None:
        return opponent_goal(context)
    bx, by = ball.x, ball.y
    inward = _infield_sign(by)
    if set_play == SetPlay.THROW_IN:
        tx = bx + SET_PLAY_TAP_FORWARD_M
        ty = by + inward * SET_PLAY_TAP_INFIELD_M
    elif set_play == SetPlay.CORNER_KICK:
        tx = bx - SET_PLAY_TAP_CORNER_BACK_M
        ty = by + inward * SET_PLAY_TAP_INFIELD_M
    elif set_play == SetPlay.GOAL_KICK:
        tx = bx + SET_PLAY_TAP_FORWARD_M
        ty = by * 0.5
    else:
        tx = bx + SET_PLAY_TAP_FORWARD_M
        ty = by

    margin = (
        SET_PLAY_CORNER_TAP_MARGIN_M
        if set_play == SetPlay.CORNER_KICK
        else SET_PLAY_FIELD_MARGIN_M
    )
    target = clamp_inside_field(context, tx, ty, margin=margin)
    if dist(bx, by, *target) < SET_PLAY_TAP_MIN_DIST_M:
        target = clamp_inside_field(
            context,
            bx,
            by + inward * SET_PLAY_TAP_INFIELD_M,
            margin=margin,
        )
    return target


def _finisher_target(
    context: Context, tap_target: tuple[float, float], ball,
) -> tuple[float, float]:
    """Staging point for the robot that will make the second touch.

    The point is kept outside the 3 m no-activity radius while the taker lines
    up the first touch; a closer waiting spot risks a local-game-stuck penalty.
    """
    sign = _infield_sign(tap_target[1])
    target = clamp_inside_field(
        context,
        tap_target[0] + SET_PLAY_FINISHER_LEAD_M,
        tap_target[1] - sign * SET_PLAY_FINISHER_LATERAL_M,
        margin=SET_PLAY_FIELD_MARGIN_M,
    )
    if ball is None:
        return target
    dx, dy = target[0] - ball.x, target[1] - ball.y
    d = math.hypot(dx, dy)
    if d >= SET_PLAY_FINISHER_MIN_BALL_DIST_M:
        return target
    if d < 1e-6:
        dx, dy, d = SET_PLAY_TAP_FORWARD_M, 0.0, SET_PLAY_TAP_FORWARD_M
    scale = SET_PLAY_FINISHER_MIN_BALL_DIST_M / d
    return clamp_inside_field(
        context,
        ball.x + dx * scale,
        ball.y + dy * scale,
        margin=SET_PLAY_FIELD_MARGIN_M,
    )


def _hold_target(context: Context, ball) -> tuple[float, float]:
    """Waiting point for a restart helper that must not touch the ball."""
    gx, gy = own_goal(context)
    if ball is None:
        return (gx + SET_PLAY_HOLD_DIST_M, gy)
    dx, dy = ball.x - gx, ball.y - gy
    d = math.hypot(dx, dy)
    if d < 1e-6:
        return (gx + SET_PLAY_HOLD_DIST_M, gy)
    return clamp_inside_field(
        context,
        gx + dx / d * SET_PLAY_HOLD_DIST_M,
        gy + dy / d * SET_PLAY_HOLD_DIST_M,
        margin=SET_PLAY_FIELD_MARGIN_M,
    )


def _init_set_play_state(
    context: Context,
    players: list[Player],
    set_play: SetPlay,
    key: tuple,
    ball,
) -> dict:
    """Lock taker/finisher and record the official restart spot."""
    taker = _select_closest_attacker(context, players)
    tap_target = _set_play_tap_target(context, set_play)
    finisher_spot = _finisher_target(context, tap_target, ball)
    candidates = [p for p in players if p.id != taker.id]
    finisher = (
        min(candidates, key=lambda p: _player_dist_to_position(p, finisher_spot))
        if candidates else None
    )
    return {
        "key": key,
        "set_play": set_play,
        "spot": (ball.x, ball.y),
        "taker_id": taker.id,
        "finisher_id": finisher.id if finisher is not None else None,
        "tap_target": tap_target,
        "finisher_target": finisher_spot,
        "stage": "tap",
        "touches": {},
        "kick_seqs": {p.id: getattr(p, "kick_seq", 0) for p in players},
    }


def _record_set_play_kicks(
    context: Context, players: list[Player], store, state: dict,
) -> None:
    """Count our restart touches from kick commands we issued this frame."""
    ball = context.ball
    if ball is None:
        return
    seen = state["kick_seqs"]
    spot = state["spot"]
    for p in players:
        seq = getattr(p, "kick_seq", 0)
        previous = seen.get(p.id, seq)
        if seq <= previous:
            continue
        seen[p.id] = seq
        distance = dist(ball.x, ball.y, *spot)
        previous_distance = state["touches"].get(p.id)
        if previous_distance is None or distance > previous_distance:
            state["touches"][p.id] = distance

    if (
        len(state["touches"]) >= 2
        and any(d > SET_PLAY_GOAL_TOUCH_MIN_M for d in state["touches"].values())
    ):
        state["stage"] = "qualified"


def _act_pending_restart(
    context: Context, players: list[Player], store, state: dict,
) -> None:
    """Run the tap-then-finish sequence, even after setPlay clears to NORMAL."""
    ball = context.ball
    if ball is None:
        for p in players:
            p.stop()
        return

    taker = next((p for p in players if p.id == state["taker_id"]), None)
    finisher = next((p for p in players if p.id == state["finisher_id"]), None)
    if taker is None or finisher is None:
        _clear_set_play_state(store)
        return

    moved = dist(ball.x, ball.y, *state["spot"])
    if state["stage"] == "tap" and moved <= SET_PLAY_HANDOFF_DIST_M:
        taker.action = "set_play:tap"
        taker.take_kickoff(state["tap_target"], power=SET_PLAY_TAP_POWER)
        finisher.action = "set_play:ready"
        finisher.move_to_position(state["finisher_target"])
    else:
        # The ball has cleared the restart spot. Only the finisher may attack
        # now, so the two touches necessarily come from different robots.
        state["stage"] = "finish"
        finisher.action = "set_play:finish"
        finisher.attack()
        taker.action = "set_play:hold"
        taker.walk_to(
            _hold_target(context, ball), avoid_ball=True, avoid_robots=True,
        )

    hold_target = _hold_target(context, ball)
    for p in players:
        if p is taker or p is finisher:
            continue
        p.action = "set_play:hold"
        p.walk_to(hold_target, avoid_ball=True, avoid_robots=True)

    _record_set_play_kicks(context, players, store, state)


def _act_direct_restart(
    context: Context, players: list[Player], store, set_play: SetPlay,
) -> None:
    """Direct restarts: nearest robot shoots immediately, others stay clear."""
    active_ids = {p.id for p in players}
    if (
        getattr(store, "set_play_kind", None) != set_play
        or store.prev_phase != Phase.OUR_SET_PLAY
        or store.set_play_taker not in active_ids
    ):
        store.set_play_kind = set_play
        store.set_play_taker = _select_closest_attacker(context, players).id
    taker = next(
        (p for p in players if p.id == store.set_play_taker), players[0],
    )
    taker.action = f"set_play:{set_play.value}"
    taker.take_kickoff()

    rest = [p for p in players if p is not taker]
    if rest:
        gx, gy = own_goal(context)
        guard = min(rest, key=lambda p: _player_dist_to_position(p, (gx, gy)))
        guard.guard()
        rest = [p for p in rest if p is not guard]
    for p in rest:
        p.action = "support"
        p.support()


def _act_normal(context: Context, players: list[Player], store) -> None:
    """Assign the nearest player to attack, the next to guard, and others to support.

    ``players`` contains ready players with known poses. Assign and execute
    their roles directly here.
    """
    if not players:
        return

    # The first touch of our restart usually clears setPlay immediately. Keep
    # running the tap/finish sequence until the second touch is recorded.
    state = getattr(store, "set_play_state", None)
    if state is not None and state.get("stage") != "qualified":
        active_ids = {p.id for p in players}
        if (
            state["taker_id"] in active_ids
            and state.get("finisher_id") in active_ids
        ):
            _act_pending_restart(context, players, store, state)
            return
        _clear_set_play_state(store)

    attacker = _select_closest_attacker(
        context, players, getattr(store, "normal_attacker", None),
    )
    store.normal_attacker = attacker.id
    attacker.action = "attack"
    attacker.attack()

    # The remaining player nearest our goal becomes the guard.
    rest = [p for p in players if p is not attacker]
    if rest:
        gx, gy = own_goal(context)
        guard = min(rest, key=lambda p: _player_dist_to_position(p, (gx, gy)))
        guard.guard()  
        rest = [p for p in rest if p is not guard]

    # All other players support.
    for p in rest:
        p.action = "support"
        p.support()


def _act_our_kickoff(context: Context, players: list[Player], store) -> None:
    """Lock the nearest kickoff taker, assign a guard, and leave others in support."""
    if not players:
        return

    active_ids = {p.id for p in players}
    if store.prev_phase != Phase.OUR_KICKOFF or store.kickoff_taker not in active_ids:
        # Select a new taker when entering the kickoff phase.
        store.kickoff_taker = _select_closest_attacker(context, players).id

    attacker_id = store.kickoff_taker
    attacker = next((p for p in players if p.id == attacker_id), None)
    if attacker is None:
        return

    attacker.action = "kickoff"
    attacker.take_kickoff()

    rest = [p for p in players if p is not attacker]
    if rest:
        gx, gy = own_goal(context)
        guard = min(rest, key=lambda p: _player_dist_to_position(p, (gx, gy)))
        guard.guard()
        rest = [p for p in rest if p is not guard]

    for p in rest:
        p.action = "support"
        p.support()


def _act_opp_kickoff(context: Context, players: list[Player]) -> None:
    """Guard with one player while the others wait outside the center circle."""
    if not players:
        return
    gx, gy = own_goal(context)
    guard = min(players, key=lambda p: _player_dist_to_position(p, (gx, gy)))
    guard.guard()

    rest = [p for p in players if p is not guard]
    r = context.field.circle_radius
    slots = [(-r - 0.5, 0.0), (-r - 2.0, 0.5)]
    for p, target in zip(rest, slots):
        p.action = "opp_kickoff:ready"
        p.walk_to(target, avoid_ball=True, avoid_robots=True)


def _act_our_set_play(context: Context, players: list[Player], store) -> None:
    """Take direct restarts at goal; use a two-touch routine for indirect ones.

    Throw-ins, corners, goal kicks, and indirect free kicks need a second robot
    touch and a touch more than 0.5 m from the restart spot before a goal counts.
    The taker taps into space, a pre-selected finisher attacks the loose ball,
    and all other players stay clear. Direct free kicks and penalties shoot at
    goal immediately.
    """
    if not players:
        return
    set_play = get_set_play_type(context)
    ball = context.ball
    if ball is None:
        for p in players:
            p.stop()
        return

    if not _two_touch_set_play(set_play):
        _clear_set_play_state(store)
        _act_direct_restart(context, players, store, set_play)
        return

    key = _set_play_key(context, set_play)
    if key is None:
        _clear_set_play_state(store)
        _act_direct_restart(context, players, store, set_play)
        return

    state = getattr(store, "set_play_state", None)
    if (
        state is None
        or state.get("key") != key
        or store.prev_phase != Phase.OUR_SET_PLAY
    ):
        state = _init_set_play_state(context, players, set_play, key, ball)
        store.set_play_state = state
        store.normal_attacker = None

    active_ids = {p.id for p in players}
    if (
        state["taker_id"] not in active_ids
        or state.get("finisher_id") not in active_ids
    ):
        state = _init_set_play_state(context, players, set_play, key, ball)
        store.set_play_state = state
        store.normal_attacker = None

    if state.get("finisher_id") is None:
        # With one available robot a legal two-touch goal is impossible.
        _clear_set_play_state(store)
        _act_direct_restart(context, players, store, set_play)
        return

    _act_pending_restart(context, players, store, state)


def _act_opp_set_play(context: Context, players: list[Player], store) -> None:
    """Retreat directly from the ball; wait until the official phase changes."""
    ball = context.ball
    # Account for walk_to's arrival tolerance when targeting the 1.5 m boundary.
    radius = OPP_SET_PLAY_CLEARANCE_M + ARRIVE_DIST
    half_l = context.field.length / 2.0 - OPP_SET_PLAY_FIELD_MARGIN_M
    half_w = context.field.width / 2.0 - OPP_SET_PLAY_FIELD_MARGIN_M
    for p in players:
        pose = p.pose
        p.action = "opp_set:wait"
        if ball is None or pose is None:
            p.stop()
            continue
        if dist(pose.x, pose.y, ball.x, ball.y) >= OPP_SET_PLAY_CLEARANCE_M:
            p.stop()
            continue

        # The radial exit is shortest. At the field edge, also consider the
        # retreat circle's intersections with the in-field boundary.
        outward = angle_to(ball.x, ball.y, pose.x, pose.y)
        candidates = [(
            ball.x + math.cos(outward) * radius,
            ball.y + math.sin(outward) * radius,
        )]
        for x in (-half_l, half_l):
            remaining = radius ** 2 - (x - ball.x) ** 2
            if remaining >= 0.0:
                offset = math.sqrt(remaining)
                candidates.extend((x, ball.y + sign * offset) for sign in (-1.0, 1.0))
        for y in (-half_w, half_w):
            remaining = radius ** 2 - (y - ball.y) ** 2
            if remaining >= 0.0:
                offset = math.sqrt(remaining)
                candidates.extend((ball.x + sign * offset, y) for sign in (-1.0, 1.0))
        candidates = [
            t for t in candidates
            if t == clamp_inside_field(context, *t, margin=OPP_SET_PLAY_FIELD_MARGIN_M)
        ]
        if not candidates:
            p.stop()
            continue

        px, py = pose.x, pose.y
        target = min(candidates, key=lambda t: dist(px, py, *t))
        # Short omnidirectional steps follow the retreat line directly.
        # Do not invoke path avoidance: the movement is away from the ball.
        length = dist(pose.x, pose.y, *target)
        ratio = min(1.0, OMNI_DIST / (2.0 * length))
        step = (
            pose.x + (target[0] - pose.x) * ratio,
            pose.y + (target[1] - pose.y) * ratio,
        )
        p.action = "opp_set:retreat"
        p.walk_to(step, face=angle_to(pose.x, pose.y, ball.x, ball.y))


def _act_ready(context: Context, players: list[Player]) -> None:
    """Move each player to a ready position."""
    game = context.game
    our_kickoff = game is not None and game.kicking_team == context.team_id
    field = context.field
    # Our kickoff priority: center-circle edge, goal-area center, then left side.
    if our_kickoff:
        if len(players) >= 1:
            p1 = players[0]
            p1.action = "ready"
            p1.walk_to(
                (-field.circle_radius, 0.0),
                face=0.0,
                avoid_ball=True,
                avoid_robots=True,
            )
        if len(players) >= 2:
            p2 = players[1]
            p2.action = "ready"
            p2.walk_to(
                (-field.length / 2.0 + field.goal_area_length, 0.0),
                face=0.0,
                avoid_ball=True,
                avoid_robots=True,
            )
        if len(players) >= 3:
            p3 = players[2]
            p3.action = "ready"
            p3.walk_to(
                (-0.5, field.circle_radius + 2),
                face=0.0,
                avoid_ball=True,
                avoid_robots=True,
            )
    # Opponent kickoff priority: outside center circle, goal area, then penalty area.
    else:
        if len(players) >= 1:
            p1 = players[0]
            p1.action = "ready"
            p1.walk_to(
                (-field.circle_radius - 0.5, 0.0),
                face=0.0,
                avoid_ball=True,
                avoid_robots=True,
            )
        if len(players) >= 2:
            p2 = players[1]
            p2.action = "ready"
            p2.walk_to(
                (-field.length / 2.0 + field.goal_area_length, 0.0),
                face=0.0,
                avoid_ball=True,
                avoid_robots=True,
            )
        if len(players) >= 3:
            p3 = players[2]
            p3.action = "ready"
            p3.walk_to(
                (-field.length / 2.0 + field.penalty_area_length, 0.0),
                face=0.0,
                avoid_ball=True,
                avoid_robots=True,
            )



# ======================================================================
# Match visualization: ball position and each player's distance to the ball
# ======================================================================

def _draw_teammate_marker(p: Player) -> None:
    """Draw teammates in red, using cubes while kicking and spheres otherwise.

    This runs for every player each frame regardless of phase, penalty, or
    readiness. The label contains the player ID and current high-level action
    (``p.action``), with ``[KICK]`` appended while kicking. Shape also indicates
    whether the player is in the kicking state.
    """
    from .framework import debugdraw

    pose = p.pose
    if pose is None:
        return
    red = (1.0, 0.2, 0.2)
    if p.is_kicking:
        debugdraw.cube(pose.x, pose.y, rgb=red, scale=0.38, ns="teammate")
    else:
        debugdraw.point(pose.x, pose.y, rgb=red, scale=0.3, ns="teammate")
    kick_tag = " [KICK]" if p.is_kicking else ""
    label = f"{p.id}:{p.action}{kick_tag}"
    debugdraw.text(pose.x, pose.y, label, rgb=(1.0, 0.9, 0.6), ns="teammate_id")


def _analyze_and_draw(context: Context, players: list[Player], store) -> None:
    """Calculate player-to-ball distances and draw them each frame.

    This no longer depends on the analysis module; distances use the ball's
    current position.
    """
    from .framework import debugdraw

    ball = context.ball

    # Nothing can be drawn when the ball is not visible.
    if ball is None:
        return

    # 1. Draw the ball's current position as a green point.
    debugdraw.point(ball.x, ball.y, rgb=(0.0, 1.0, 0.0), scale=0.2, ns="ball_current")

    # 2. Draw distance labels: red for teammates and blue for opponents.
    for p in players:
        pose = p.pose
        if pose is None:
            continue
        d = dist(pose.x, pose.y, ball.x, ball.y)
        debugdraw.text(
            pose.x + 0.3, pose.y - 0.3, f"{d:.1f}m",
            rgb=(1.0, 0.6, 0.6), ns="dist_ours",
        )
    for r in context.opponents.values():
        pose = r.pose
        if pose is None:
            continue
        d = dist(pose.x, pose.y, ball.x, ball.y)
        debugdraw.text(
            pose.x + 0.3, pose.y - 0.3, f"{d:.1f}m",
            rgb=(0.6, 0.6, 1.0), ns="dist_opp",
        )
