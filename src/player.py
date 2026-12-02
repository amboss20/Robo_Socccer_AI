"""Player control handle for one robot, designed for direct user editing.

Platform primitives such as ``set_velocity``, ``kick``, ``release_kick``,
``request_mode``, and ``get_up`` delegate to the injected framework
``_backend``. State properties such as ``pose``, ``mode``, ``is_fallen``, and
``penalty`` read from ``self.context`` or the backend.

Movement behaviors such as ``walk_to``, ``face_to``, and ``ensure_ready`` are
also Player methods because they command this player and may need cross-frame
state for hysteresis or avoidance. Pure coordinate calculations such as
``dist``, ``angle_to``, and goal coordinates belong in utils/geom.

Instances live for the entire match, while the framework replaces
``self.context`` every frame. Add custom skills directly to this class.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING

from .framework.types import Context, Penalty, Pose2D
from .framework import debugdraw

from .param import *
from .utils.geom import (
    angle_to,
    clamp,
    dist,
    normalize_angle,
    opponent_goal,
    own_goal,
    own_goal_area_center,
)
from .utils.obstacles import Obstacle, collect_obstacles
from .utils.path_planner import plan_global_path

if TYPE_CHECKING:
    from .framework.config import SoccerConfig
    from .framework.robot_backend import RobotBackend


__all__ = ["Player"]


_log = logging.getLogger(__name__)

def _heading_clearance(
    px: float, py: float, heading: float, obstacles: list,
) -> float:
    """Return clearance along a lookahead ray for local obstacle avoidance.

    Only obstacles ahead of (px, py), with projection t > 0, block this heading.
    Ignoring obstacles behind or to the rear prevents a nearby rear obstacle
    from reducing clearance in every direction. Return infinity when clear;
    larger values mean more space and negative values indicate a collision.
    """
    ux, uy = math.cos(heading), math.sin(heading)
    min_clear = math.inf
    for obs in obstacles:
        t = (obs.x - px) * ux + (obs.y - py) * uy
        if t <= 0.0:
            continue                      # Rear obstacles do not block this heading.
        if t > PLAN_LOOKAHEAD:
            t = PLAN_LOOKAHEAD
        nx, ny = px + ux * t, py + uy * t
        clear = math.hypot(obs.x - nx, obs.y - ny) - obs.radius
        if clear < min_clear:
            min_clear = clear
    return min_clear


def _behind_ball(
    ball_x: float, ball_y: float, aim: tuple[float, float], offset: float,
) -> tuple[float, float]:
    """Return a position ``offset`` behind the ball relative to ``aim``.

    This is used as the chase target so the ball lies between the robot and
    ``aim``, naturally aligning the robot on arrival. If ``aim`` coincides with
    the ball and the direction is undefined, return the ball position.
    """
    dx, dy = aim[0] - ball_x, aim[1] - ball_y
    d = math.hypot(dx, dy)
    if d < 1e-6:
        return (ball_x, ball_y)
    ux, uy = dx / d, dy / d              # Unit vector from the ball to aim.
    return (ball_x - ux * offset, ball_y - uy * offset)   # Move away from aim.


def _segment_clearance(
    x0: float, y0: float, x1: float, y1: float, obstacles: list,
) -> float:
    """Minimum lateral clearance from a segment to any circular obstacle.

    Obstacles behind the segment start or beyond its end are clamped to the
    nearest endpoint, so a robot standing directly behind the ball does not
    wrongly block a shot. Return infinity for a degenerate segment or no
    obstacles.
    """
    dx, dy = x1 - x0, y1 - y0
    length2 = dx * dx + dy * dy
    if length2 < 1e-6:
        return math.inf
    min_clear = math.inf
    for obs in obstacles:
        t = ((obs.x - x0) * dx + (obs.y - y0) * dy) / length2
        t = max(0.0, min(1.0, t))
        px, py = x0 + dx * t, y0 + dy * t
        clear = math.hypot(obs.x - px, obs.y - py) - obs.radius
        if clear < min_clear:
            min_clear = clear
    return min_clear


class Player:
    """Handle for one player. Add new skills here.
    """

    def __init__(
        self,
        player_id: int,
        config: "SoccerConfig",
        _backend: "RobotBackend | None",
    ) -> None:
        self.id: int = player_id
        self.config: "SoccerConfig" = config
        self._backend = _backend           # Robot control wrapper; rarely changed
        self.context: Context | None = None

        # Current high-level action for visualization and debugging. Strategy
        # dispatch updates it each frame; actions such as guard refine substates
        # internally. The visualization pass in main.py uses it as a label.
        self.action: str = "init"

        # SDK cache fields updated automatically by the framework backend.
        self._mode: str | None = None
        self._fall_down_state: str | None = None

        # Cross-frame kick hysteresis state. ``kick_seq`` increments on every
        # kick command so the strategy can count restart touches without relying
        # on a private GameControl touch event.
        self._kicking: bool = False
        self.kick_seq: int = 0

        # Cross-frame block/guard hysteresis state.
        self._block_pressing: bool = False
        self._guard_threatened: bool = False
        self._gk_clear_until: float = 0.0
        # Cross-frame state for driving the ball over the goal line.
        self._goal_line_push: bool = False
        # Cross-frame state for temporarily attacking when support gets stuck.
        self._support_last_pos: tuple[float, float] | None = None
        self._support_stationary_since: float | None = None
        self._support_attack_until: float = 0.0

        # Cross-frame stuck detection and short recovery maneuver.
        self._move_last_pos: tuple[float, float] | None = None
        self._move_stationary_since: float | None = None
        self._unstuck_until: float = 0.0
        self._unstuck_side: float = 1.0

    # ------------------------------------------------------------------
    # State access
    # ------------------------------------------------------------------

    @property
    def is_kicking(self) -> bool:
        """Return whether the player is currently kicking."""
        return self._kicking

    @property
    def pose(self) -> Pose2D | None:
        ctx = self.context
        if ctx is None:
            return None
        robot = ctx.teammates.get(self.id)
        return None if robot is None else robot.pose

    @property
    def mode(self) -> str | None:
        if self._backend is not None:
            return self._backend.mode
        return self._mode

    @property
    def is_fallen(self) -> bool:
        return self.fall_down_state not in (None, "normal")

    @property
    def fall_down_state(self) -> str | None:
        if self._backend is not None:
            return getattr(self._backend, "fall_down_state", None)
        return self._fall_down_state

    @property
    def penalty(self) -> Penalty:
        ctx = self.context
        game = ctx.game if ctx is not None else None
        if game is None:
            return Penalty.NONE
        state = game.get_player_state(self.config.team_id, self.id)
        return Penalty.NONE if state is None else state.penalty

    @property
    def is_penalized(self) -> bool:
        return self.penalty != Penalty.NONE

    # ------------------------------------------------------------------
    # Chassis control
    # ------------------------------------------------------------------

    def set_velocity(self, vx: float, vy: float, vyaw: float) -> None:
        if self._backend is None:
            _log.debug(
                "player %d set_velocity vx=%.3f vy=%.3f vyaw=%.3f (no backend)",
                self.id, vx, vy, vyaw,
            )
            return
        self._backend.set_velocity(vx, vy, vyaw)

    def stop(self) -> None:
        self.release_kick()
        self.set_velocity(0.0, 0.0, 0.0)

    # ------------------------------------------------------------------
    # Kicking
    # ------------------------------------------------------------------

    def kick(
        self,
        kick_direction: float | None = None,
        power: float = KICK_POWER_DEFAULT,
    ) -> None:
        pose = self.pose
        if pose is None:
            _log.warning("player %d kick skipped: pose unknown", self.id)
            return

        ctx = self.context
        ball = ctx.ball if ctx is not None else None
        if ball is None:
            _log.warning("player %d kick skipped: ball unknown", self.id)
            return

        if kick_direction is None:
            kick_plan = self.plan_kick()
            if kick_plan is None:
                _log.warning("player %d kick skipped: kick plan unavailable", self.id)
                return
            kick_direction, power = kick_plan

        # Count the command even without a backend so synthetic checks see the
        # same restart-touch sequence as a real match.
        self.kick_seq += 1
        if self._backend is None:
            _log.debug(
                "player %d kick ball=(%.3f, %.3f) dir=%.3f (no backend)",
                self.id, ball.x, ball.y, kick_direction,
            )
            return
        # Transform field coordinates to body coordinates using the current pose.
        dx = ball.x - pose.x
        dy = ball.y - pose.y
        cos_t = math.cos(pose.theta)
        sin_t = math.sin(pose.theta)
        ball_x_body = dx * cos_t + dy * sin_t
        ball_y_body = -dx * sin_t + dy * cos_t
        kick_direction = normalize_angle(kick_direction)
        direction_body = normalize_angle(kick_direction - pose.theta)
        power_clamped = max(KICK_POWER_MIN, min(KICK_POWER_MAX, power))
        self._kicking = True
        self._backend.kick(direction_body, power_clamped, ball_x_body, ball_y_body)

    def plan_kick(
        self, kick_target: tuple[float, float] | None = None,
    ) -> tuple[float, float] | None:
        """Calculate kick direction and power.

        Aim from the current ball position toward ``kick_target`` when given,
        otherwise toward the most open point in the opponent goal mouth.
        Return ``(kick_direction, kick_power)``, or None when the ball or
        context is unavailable.
        """
        ctx = self.context
        ball = ctx.ball if ctx is not None else None
        if ctx is None or ball is None:
            return None

        if kick_target is None:
            shot = self.select_kick_target()
            kick_target = (
                shot[0] if shot is not None else opponent_goal(ctx)
            )
        kick_direction = angle_to(ball.x, ball.y, *kick_target)
        draw_target = self._goal_target_for_direction(kick_direction)
        kick_power = (
            KICK_POWER_BACKFIELD if self._in_backfield()
            else KICK_POWER_DEFAULT
        )

        self._draw_kick_target(draw_target)
        return kick_direction, kick_power

    def select_kick_target(self) -> tuple[tuple[float, float], float] | None:
        """Pick the most open shooting target in the opponent goal mouth.

        Candidates span the goal mouth with ``SHOT_AIM_SPREAD_M`` spacing. Each
        is rejected if a straight kick would miss the goal. The remaining
        candidates are scored by how far the ball-to-target line is from
        robots, with a small center preference so an unobstructed center shot
        is still taken. Returns ``(target, min_clearance)``; callers use the
        clearance to decide whether shooting is worthwhile at all.
        """
        ctx = self.context
        ball = ctx.ball if ctx is not None else None
        if ctx is None or ball is None:
            return None

        goal_x = ctx.field.length / 2.0 + GOAL_TARGET_DEPTH_M
        half_goal = max(0.1, ctx.field.goal_width / 2.0 - GOAL_TARGET_DEPTH_M)
        # Only opponents should change our aim. A teammate in the lane is a
        # positioning problem, not a reason to shoot at a worse target.
        blockers = [
            Obstacle(r.pose.x, r.pose.y, OPPONENT_RADIUS)
            for r in ctx.opponents.values() if r.pose is not None
        ]

        ys = [0.0]
        n = max(1, int(round(half_goal / SHOT_AIM_SPREAD_M)))
        for i in range(1, n + 1):
            y = min(half_goal, i * SHOT_AIM_SPREAD_M)
            ys.extend((y, -y))

        best_target: tuple[float, float] | None = None
        best_clearance = -math.inf
        best_score = -math.inf
        for y in ys:
            target = (goal_x, y)
            direction = angle_to(ball.x, ball.y, *target)
            if not self.kick_can_score(direction):
                continue
            clear = _segment_clearance(
                ball.x, ball.y, target[0], target[1], blockers,
            )
            score = (
                min(clear, SHOT_FULL_CLEARANCE_M)
                - SHOT_CENTER_BIAS * abs(y)
            )
            if score > best_score:
                best_score, best_target, best_clearance = score, target, clear

        if best_target is None:
            return None
        return best_target, best_clearance

    def _goal_target_for_direction(
        self, kick_direction: float,
    ) -> tuple[float, float]:
        """Project the shot direction onto the opponent's goal line for display."""
        ctx = self.context
        ball = ctx.ball if ctx is not None else None
        if ctx is None or ball is None:
            return (0.0, 0.0)

        dx = math.cos(kick_direction)
        if dx <= 1e-6:
            return opponent_goal(ctx)
        goal_x = ctx.field.length / 2.0
        t = max(0.0, (goal_x - ball.x) / dx)
        return (goal_x, ball.y + math.sin(kick_direction) * t)

    def _in_backfield(self) -> bool:
        """Return whether the ball is in our half, where kicks use more power."""
        ctx = self.context
        ball = ctx.ball if ctx is not None else None
        if ctx is None or ball is None:
            return False
        # own_penalty_edge_x = -ctx.field.length / 2.0 + ctx.field.penalty_area_length
        # return ball.x < own_penalty_edge_x
        return ball.x < 0

    def _draw_kick_target(self, target: tuple[float, float]) -> None:
        """Mark the kick target selected by plan_kick with an X."""
        from .framework import debugdraw

        x, y = target
        s = KICK_TARGET_MARK_SIZE_M
        debugdraw.line(
            [(x - s, y - s), (x + s, y + s)],
            rgb=(1.0, 0.0, 1.0), ns="kick_target",
        )
        debugdraw.line(
            [(x - s, y + s), (x + s, y - s)],
            rgb=(1.0, 0.0, 1.0), ns="kick_target",
        )

    def release_kick(self) -> None:
        self._kicking = False  # Clear kick hysteresis and cube visualization.
        if self._backend is None:
            _log.debug("player %d release_kick (no backend)", self.id)
            return
        self._backend.release_kick()

    def kick_can_score(self, kick_direction: float) -> bool:
        """Return whether a straight kick in ``kick_direction`` can score.
        """
        ctx = self.context
        ball = ctx.ball if ctx is not None else None
        if ctx is None or ball is None:
            return False

        goal_x = ctx.field.length / 2.0
        dx = math.cos(kick_direction)
        dy = math.sin(kick_direction)
        if dx <= 1e-6:
            return False

        half_goal = ctx.field.goal_width / 2.0
        if half_goal <= 0.0:
            return False
        if ball.x >= goal_x:
            y_at_goal = ball.y
        else:
            t = (goal_x - ball.x) / dx
            if t < 0.0:
                return False
            y_at_goal = ball.y + dy * t
        return -half_goal <= y_at_goal <= half_goal

    # ------------------------------------------------------------------
    # Slow operations, invoked asynchronously to avoid blocking
    # ------------------------------------------------------------------

    @property
    def is_getting_up(self) -> bool:
        """Return whether recovery is queued or still executing in the SDK."""
        return self._backend is not None and self._backend.is_getting_up

    def request_mode(self, mode: str) -> None:
        if self._backend is None:
            _log.debug("player %d request_mode -> %s (no backend)", self.id, mode)
            return
        self._backend.request_mode(mode)

    def get_up(self) -> None:
        if self._backend is None:
            _log.debug("player %d get_up (no backend)", self.id)
            return
        self._backend.get_up()

    # ------------------------------------------------------------------
    # Movement
    # ------------------------------------------------------------------

    def ensure_ready(self) -> bool:
        """Recover from falls and switch to walk mode asynchronously.

        Return whether the player is ready to act during this frame. Mode
        changes must wait for the get-up task, not just a normal fall snapshot.
        """
        if self.is_getting_up:
            return False
        if self.is_fallen:
            self.get_up()
            return False
        if self.mode != "walk":
            self.request_mode("walk")
            return False
        return True

    def face_to(self, target_theta: float) -> None:
        """Turn in place to the target heading."""
        pose = self.pose
        if pose is None:
            self.stop()
            return
        err = normalize_angle(target_theta - pose.theta)
        self.set_velocity(0.0, 0.0, self._angular(err))

    def walk_to(
        self,
        target: tuple[float, float],
        *,
        face: float | None = None,
        avoid_ball: bool = False,
        avoid_robots: bool = False,
        arrive_dist: float = ARRIVE_DIST,
        speed_scale: float = 1.0,
        turn_threshold: float = TURN_THRESHOLD,
    ) -> bool:
        """Walk toward a target point and return whether it has been reached.

        With ``avoid_ball`` or ``avoid_robots`` enabled, the simplified VFH
        local planner models the ball, robots, and goals as circular obstacles.
        It scans candidate headings and selects the one closest to the target
        that remains collision-free over ``PLAN_LOOKAHEAD``. This handles
        multiple obstacles, concave structures, and symmetric conflicts more
        reliably than single-obstacle detours or potential-field repulsion.

        Nearby targets use omnidirectional walking; distant targets use a
        turn-walk-turn sequence. ``face`` sets the heading near or at the target.
        ``speed_scale`` is used by attacking chases to press harder on long runs;
        ``turn_threshold`` lets them walk while still aligning their heading.
        """
        self.release_kick() # Walking is overridden while kicking, so release first.
        pose = self.pose
        if pose is None:
            self.stop()
            return False

        tx, ty = target
        dx = tx - pose.x
        dy = ty - pose.y
        distance = math.hypot(dx, dy)
        scale = clamp(speed_scale, 0.5, 2.0)
        max_linear = MAX_LINEAR * scale
        linear_gain = LINEAR_GAIN * scale

        if distance < arrive_dist:
            # At the target, turn to the requested heading if needed.
            if face is not None:
                err = normalize_angle(face - pose.theta)
                if abs(err) > 0.1:
                    self.set_velocity(0.0, 0.0, self._angular(err))
                else:
                    self.stop()
            else:
                self.stop()
            return True

        # Prefer global A* planning and fall back to the legacy local planner.
        goal_dir = math.atan2(dy, dx)
        planned_path: list[tuple[float, float]] | None = None
        waypoint: tuple[float, float] | None = None
        ctx = self.context
        if (avoid_ball or avoid_robots) and ctx is not None:
            obstacles = collect_obstacles(
                ctx, self.id,
                ball=avoid_ball, robots=avoid_robots,
                goals=(avoid_ball or avoid_robots),
            )
            if USE_GLOBAL_PATH_PLANNER:
                planned_path = plan_global_path(
                    ctx,
                    (pose.x, pose.y),
                    (tx, ty),
                    obstacles,
                )
                if planned_path is not None:
                    waypoint = self._path_waypoint(pose, planned_path)
                    heading = angle_to(pose.x, pose.y, waypoint[0], waypoint[1])
                else:
                    heading = self._plan_heading(pose, goal_dir, obstacles)
            else:
                heading = self._plan_heading(pose, goal_dir, obstacles)
        else:
            heading = goal_dir

        # Visualize the target (green), direct line (gray), planned heading
        # (yellow), and forward lookahead probe (cyan).
        from .framework import debugdraw
        debugdraw.point(tx, ty, rgb=(0.0, 1.0, 0.0), scale=0.15, ns="target")
        debugdraw.line([(pose.x, pose.y), (tx, ty)], rgb=(0.4, 0.4, 0.4), ns="to_target")
        if planned_path is not None and len(planned_path) >= 2:
            debugdraw.line(planned_path, rgb=(0.2, 0.8, 1.0), ns="global_path")
        if waypoint is not None:
            debugdraw.point(
                waypoint[0], waypoint[1],
                rgb=(0.2, 0.8, 1.0), scale=0.12, ns="global_waypoint",
            )
        debugdraw.arrow(
            pose.x, pose.y,
            pose.x + math.cos(heading) * 0.6, pose.y + math.sin(heading) * 0.6,
            rgb=(1.0, 1.0, 0.0), ns="heading",
        )
        debugdraw.line(
            [(pose.x, pose.y),
             (pose.x + math.cos(heading) * PLAN_LOOKAHEAD,
              pose.y + math.sin(heading) * PLAN_LOOKAHEAD)],
            rgb=(0.0, 0.8, 0.8), ns="lookahead",
        )

        if distance <= OMNI_DIST:
            # Nearby: translate along heading while turning toward face.
            wdx, wdy = math.cos(heading) * distance, math.sin(heading) * distance
            cos_t, sin_t = math.cos(pose.theta), math.sin(pose.theta)
            vx = linear_gain * (wdx * cos_t + wdy * sin_t)
            vy = linear_gain * (-wdx * sin_t + wdy * cos_t)
            speed = math.hypot(vx, vy)
            if speed > max_linear:
                vx *= max_linear / speed
                vy *= max_linear / speed
            vyaw = (
                self._angular(normalize_angle(face - pose.theta))
                if face is not None else 0.0
            )
            self.set_velocity(vx, vy, vyaw)
        else:
            # Distant: turn, walk, and turn along heading.
            angle_err = normalize_angle(heading - pose.theta)
            if abs(angle_err) > turn_threshold:
                self.set_velocity(0.0, 0.0, self._angular(angle_err))
            else:
                vx = clamp(
                    linear_gain * distance * math.cos(angle_err),
                    0.0,
                    max_linear,
                )
                self.set_velocity(vx, 0.0, self._angular(angle_err))
        return False

    def _path_waypoint(
        self, pose: Pose2D, path: list[tuple[float, float]],
    ) -> tuple[float, float]:
        """Pick a short lookahead waypoint from a planned global path."""
        if not path:
            return (pose.x, pose.y)
        prev = (pose.x, pose.y)
        points = path[1:] if len(path) > 1 else path
        for point in points:
            seg_len = dist(prev[0], prev[1], point[0], point[1])
            if seg_len >= GLOBAL_PATH_LOOKAHEAD_M:
                ratio = GLOBAL_PATH_LOOKAHEAD_M / max(seg_len, 1e-6)
                return (
                    prev[0] + (point[0] - prev[0]) * ratio,
                    prev[1] + (point[1] - prev[1]) * ratio,
                )
            prev = point
        return path[-1]

    def _plan_heading(
        self, pose: Pose2D, goal_dir: float, obstacles: list,
    ) -> float:
        """Choose the clearest candidate heading nearest the target direction.

        Candidates are tested by increasing absolute offset from the target.
        Player ID parity chooses which side is tried first, breaking symmetry
        when two players avoid each other.
        """
        sign_first = 1.0 if self.id % 2 == 0 else -1.0
        best_h = goal_dir
        best_clear = -math.inf

        offsets = [0.0]
        k = 1
        while k * PLAN_STEP <= PLAN_MAX_OFFSET + 1e-9:
            offsets.append(sign_first * k * PLAN_STEP)
            offsets.append(-sign_first * k * PLAN_STEP)
            k += 1

        for off in offsets:
            h = goal_dir + off
            clear = _heading_clearance(pose.x, pose.y, h, obstacles)
            if clear >= PLAN_CLEARANCE:
                return h
            if clear > best_clear:
                best_clear, best_h = clear, h
        return best_h

    # ------------------------------------------------------------------
    # Stuck recovery: detect lack of progress and take a short sidestep
    # ------------------------------------------------------------------

    def _track_motion(self, active: bool) -> bool:
        """Update cross-frame progress tracking; return True when stuck.

        ``active`` should be False whenever the robot is intentionally
        stationary (for example, it reached its target), so waiting does not
        count as being stuck. Timing uses the framework's ``context.now``.
        """
        ctx = self.context
        pose = self.pose
        if ctx is None or pose is None:
            return False
        now = float(ctx.now)
        if not active:
            self._move_last_pos = (pose.x, pose.y)
            self._move_stationary_since = now
            return False
        if self._move_last_pos is None:
            self._move_last_pos = (pose.x, pose.y)
            self._move_stationary_since = now
            return False
        if dist(pose.x, pose.y, *self._move_last_pos) > STUCK_DIST_M:
            self._move_last_pos = (pose.x, pose.y)
            self._move_stationary_since = now
            return False
        if self._move_stationary_since is None:
            self._move_stationary_since = now
            return False
        return now - self._move_stationary_since >= STUCK_TIME_S

    def _begin_unstuck(self) -> None:
        """Arm a short sidestep away from the obstacle that stopped us."""
        ctx = self.context
        pose = self.pose
        if ctx is None or pose is None:
            return
        self._unstuck_until = float(ctx.now) + UNSTUCK_DURATION_S
        # Step toward the field center to avoid driving into a touchline.
        self._unstuck_side = -1.0 if pose.y > 0.0 else 1.0
        self.release_kick()
        self._move_last_pos = (pose.x, pose.y)
        self._move_stationary_since = float(ctx.now)

    def _try_unstuck(self) -> bool:
        """Execute an active recovery step; return True when one is active."""
        ctx = self.context
        pose = self.pose
        if ctx is None or pose is None:
            return False
        if float(ctx.now) >= self._unstuck_until:
            return False
        theta = pose.theta + self._unstuck_side * math.pi / 2.0
        target = (
            pose.x + math.cos(theta) * UNSTUCK_STEP_M,
            pose.y + math.sin(theta) * UNSTUCK_STEP_M,
        )
        self.release_kick()
        self.walk_to(target, arrive_dist=0.05)
        return True

    def _move_with_recovery(self, target: tuple[float, float], **kwargs) -> bool:
        """Walk to ``target``, taking a short sidestep if progress stalls."""
        if self._try_unstuck():
            return False
        reached = self.walk_to(target, **kwargs)
        if self._track_motion(active=not reached) and not reached:
            self._begin_unstuck()
        return reached

    # ------------------------------------------------------------------
    # High-level actions called directly by the strategy in main.py
    # ------------------------------------------------------------------


    def block_path_projection(
        self, opponent_id: int,
    ) -> tuple[float, float, float, float] | None:
        """Project this player onto an opponent-to-ball segment.

        Return ``(x, y, perpendicular_distance, segment_parameter_t)``.
        """
        ctx = self.context
        pose = self.pose
        ball = ctx.ball if ctx is not None else None
        opponent = ctx.opponents.get(opponent_id) if ctx is not None else None
        if ctx is None or pose is None or ball is None or opponent is None:
            return None
        opponent_pose = opponent.pose
        if opponent_pose is None:
            return None

        ax, ay = opponent_pose.x, opponent_pose.y
        bx, by = ball.x, ball.y
        vx, vy = bx - ax, by - ay
        length2 = vx * vx + vy * vy
        if length2 < 1e-6:
            return None

        raw_t = ((pose.x - ax) * vx + (pose.y - ay) * vy) / length2
        t = clamp(raw_t, 0.0, 1.0)
        tx = ax + vx * t
        ty = ay + vy * t
        return tx, ty, dist(pose.x, pose.y, tx, ty), raw_t

    def attack(self, kick_target: tuple[float, float] | None = None) -> None:
        """Chase the ball and shoot at the most open goal target.

        Kick hysteresis enters below ENTER and exits above EXIT, where EXIT is
        greater than ENTER, to prevent threshold oscillation. Shot selection
        picks the most open goal target but never blocks the kick itself. The
        chase target lies ``CHASE_BEHIND_M`` behind the ball on the ball-to-target
        line, aligning the shot on arrival.
        """
        ctx = self.context
        pose = self.pose
        ball = ctx.ball if ctx is not None else None
        if ctx is None or ball is None or pose is None:
            self.stop()
            return
        # Never let a recovery sidestep interrupt a kick already in progress:
        # the SDK kick manager may hold position while it plays the kick motion.
        if not self._kicking and self._try_unstuck():
            return

        # Shot selection only chooses WHERE to aim. It must never prevent a
        # kick: a partially blocked shot is still better than no shot at all.
        shot = self.select_kick_target()
        if shot is not None and kick_target is None:
            kick_target = shot[0]
        if kick_target is None:
            kick_target = opponent_goal(ctx)

        d = dist(pose.x, pose.y, ball.x, ball.y)
        kick_range = KICK_EXIT_M if self._kicking else KICK_ENTER_M

        if d <= kick_range:
            self._kicking = True
            kick_plan = self.plan_kick(kick_target)
            if kick_plan is None:
                self.stop()
                return
            kick_direction, kick_power = kick_plan
            self.kick(kick_direction, kick_power)
            return

        self._kicking = False
        self.release_kick()
        target = _behind_ball(ball.x, ball.y, kick_target, CHASE_BEHIND_M)
        self._move_with_recovery(
            target,
            speed_scale=ATTACK_SPEED_SCALE,
            turn_threshold=ATTACK_TURN_THRESHOLD,
        )

    def guard(self) -> None:
        """Guard the goal, clear loose balls, and intercept threats.

        A ball within ``GK_CLEAR_CHASE_RANGE_M`` is cleared upfield to an open
        teammate instead of merely being blocked. Otherwise the guard moves to
        a point on the ball-to-goal line near our goal when the ball crosses
        ``GUARD_THREAT_ENTER_X``, with hysteresis via ``GUARD_THREAT_EXIT_X``.
        """
        ctx = self.context
        pose = self.pose
        home = own_goal_area_center(ctx) if ctx is not None else None
        if ctx is None or home is None or pose is None:
            self.action = "guard:stop"
            self.stop()
            return

        # Do not send movement while clearing: walk_to/stop would release the
        # kick and cancel the clear.
        if self._kicking and float(ctx.now) < self._gk_clear_until:
            self.action = "guard:clear"
            return

        ball = ctx.ball if ctx is not None else None
        threatened = self._guard_threatened
        if ball is not None:
            if ball.x <= GUARD_THREAT_ENTER_X:
                threatened = True
            elif ball.x >= GUARD_THREAT_EXIT_X:
                threatened = False
        self._guard_threatened = threatened

        # Face the ball for faster reactions, or the opponent's goal if unseen.
        face = 0.0
        if GUARD_FACE_BALL and ball is not None:
            face = angle_to(pose.x, pose.y, ball.x, ball.y)

        if (
            ball is not None
            and dist(pose.x, pose.y, ball.x, ball.y) <= GK_CLEAR_CHASE_RANGE_M
        ):
            if self.clear_ball():
                self.action = "guard:clear"
            else:
                self.action = "guard:clear_approach"
            return

        if threatened and ball is not None:
            gx, gy = own_goal(ctx)
            dx, dy = ball.x - gx, ball.y - gy
            d = math.hypot(dx, dy)
            if d > 1e-6:
                along = min(GUARD_INTERCEPT_DIST_M, d)
                target = (gx + dx / d * along, gy + dy / d * along)
            else:
                target = home
            debugdraw.point(
                target[0], target[1], rgb=(1.0, 0.6, 0.0), scale=0.2,
                ns="guard_intercept",
            )
            self.action = "guard:intercept"
            self._move_with_recovery(
                target, face=face, avoid_ball=True, avoid_robots=True,
            )
            return

        self.action = "guard:home"
        debugdraw.point(
            home[0], home[1], rgb=(0.0, 0.6, 1.0), scale=0.2, ns="guard_home",
        )
        self._move_with_recovery(
            home, face=face, avoid_ball=True, avoid_robots=True,
        )

    def support(self) -> None:
        """Support behind the ball, offset to the side when we are attacking.

        Defensively this places the player on the ball-to-own-goal blocking
        line. Once the ball crosses ``SUPPORT_ADVANCE_X`` the support moves
        closer and off the shot line to offer a passing/rebound option. If it
        cannot make progress for ``SUPPORT_STUCK_TIME_S`` it briefly joins the
        attack instead of standing still.
        """
        ctx = self.context
        ball = ctx.ball if ctx is not None else None
        if ctx is None or ball is None:
            self.stop()
            return
        now = float(ctx.now)
        kick_target = opponent_goal(ctx)

        if now < self._support_attack_until:
            self.action = "support:attack"
            self.attack(kick_target)
            return

        gx, gy = own_goal(ctx)
        bx, by = ball.x, ball.y
        dx, dy = gx - bx, gy - by
        d = math.hypot(dx, dy)
        if d < 1e-6:
            ux, uy = -1.0, 0.0
        else:
            ux, uy = dx / d, dy / d

        if ball.x >= SUPPORT_ADVANCE_X:
            along = min(SUPPORT_ATTACK_DIST_M, d)
            lateral = SUPPORT_LATERAL_M if by >= 0.0 else -SUPPORT_LATERAL_M
        else:
            along = min(SUPPORT_DIST_M, d)
            lateral = 0.0
        tx = bx + ux * along - uy * lateral
        ty = by + uy * along + ux * lateral

        # Stay 0.3 m inside our goal line and clamp laterally inside the field.
        half_l = ctx.field.length / 2.0
        half_w = ctx.field.width / 2.0 - 0.3
        tx = clamp(tx, -half_l + 0.3, half_l)
        ty = clamp(ty, -half_w, half_w)

        pose = self.pose
        if pose is not None:
            if (
                self._support_last_pos is None
                or dist(pose.x, pose.y, *self._support_last_pos)
                > STUCK_DIST_M
            ):
                self._support_last_pos = (pose.x, pose.y)
                self._support_stationary_since = now
            elif (
                self._support_stationary_since is not None
                and now - self._support_stationary_since >= SUPPORT_STUCK_TIME_S
            ):
                self._support_attack_until = now + SUPPORT_ATTACK_WINDOW_S
                self._support_last_pos = (pose.x, pose.y)
                self._support_stationary_since = now
                self.action = "support:attack"
                self.attack(kick_target)
                return

        self.action = "support"
        self.move_to_position((tx, ty))

    def take_kickoff(
        self,
        kick_target: tuple[float, float] | None = None,
        power: float | None = None,
    ) -> None:
        """Stage behind the ball if needed, otherwise kick the restart now.

        The kick command is issued as soon as the taker is in range; it is not
        deferred to a countdown timer, because a delayed restart simply hands
        the ball to the opponent. With no explicit target, aim at the most open
        goal target. ``power`` lets two-touch restarts use a short controlled tap
        instead of a full shot.
        """
        ctx = self.context
        pose = self.pose
        ball = ctx.ball if ctx is not None else None
        if ctx is None or ball is None or pose is None:
            self.stop()
            return
        if kick_target is None:
            shot = self.select_kick_target()
            kick_target = shot[0] if shot is not None else opponent_goal(ctx)
        if power is None:
            power = KICK_POWER_OUR_KICKOFF
        kick_dir = angle_to(ball.x, ball.y, *kick_target)
        if dist(pose.x, pose.y, ball.x, ball.y) <= KICK_ENTER_M:
            # In range: kick now. Waiting for perfect alignment just gives the
            # opponent time to challenge and turns our restart into a loose ball.
            self.kick(kick_dir, power)
            return
        # Out of range: approach a staging point behind the ball, then kick.
        # For throw-ins/corners the raw point lies outside the touchline, so
        # clamp it inside the field or the robot walks out of bounds forever.
        cos_k, sin_k = math.cos(kick_dir), math.sin(kick_dir)
        stage = (
            ball.x - cos_k * KICKOFF_STAGE_M,
            ball.y - sin_k * KICKOFF_STAGE_M,
        )
        half_l = ctx.field.length / 2.0 - 0.3
        half_w = ctx.field.width / 2.0 - 0.3
        stage = (
            clamp(stage[0], -half_l, half_l),
            clamp(stage[1], -half_w, half_w),
        )
        self.release_kick()
        self._move_with_recovery(stage, face=kick_dir, avoid_ball=True)

    def select_clear_target(self) -> tuple[float, float]:
        """Pick an open teammate upfield, or an upfield point as fallback."""
        ctx = self.context
        if ctx is None:
            return (0.0, 0.0)
        best: tuple[float, float] | None = None
        best_score = -math.inf
        half_w = ctx.field.width / 2.0
        for tid, r in ctx.teammates.items():
            if tid == self.id or r.pose is None:
                continue
            rp = r.pose
            openness = min(
                (
                    math.hypot(rp.x - o.pose.x, rp.y - o.pose.y)
                    for o in ctx.opponents.values() if o.pose is not None
                ),
                default=10.0,
            )
            score = rp.x + GK_CLEAR_OPEN_WEIGHT * openness
            if score > best_score:
                best_score = score
                best = (
                    rp.x + GK_CLEAR_LEAD_M,
                    clamp(rp.y, -half_w + 0.5, half_w - 0.5),
                )
        if best is not None:
            return best
        return (ctx.field.length * GK_CLEAR_FALLBACK_X_FRACTION, 0.0)

    def clear_ball(self) -> bool:
        """Approach and clear a ball near our goal; return True when kicking.

        Clearing uses high power toward an open teammate. A cooldown prevents
        re-kicking every frame, and the caller must not send movement commands
        (which would release the kick) while a clear is in progress.
        """
        ctx = self.context
        pose = self.pose
        ball = ctx.ball if ctx is not None else None
        if ctx is None or ball is None or pose is None:
            return False
        now = float(ctx.now)
        if now < self._gk_clear_until:
            return self._kicking

        target = self.select_clear_target()
        direction = angle_to(ball.x, ball.y, *target)
        d = dist(pose.x, pose.y, ball.x, ball.y)
        if d <= GK_CLEAR_RANGE_M:
            ux, uy = math.cos(direction), math.sin(direction)
            in_front = (ball.x - pose.x) * ux + (ball.y - pose.y) * uy
            if in_front >= -GK_CLEAR_BEHIND_TOL_M:
                self._kicking = True
                self.kick(direction, KICK_POWER_GOALKEEPER)
                self._gk_clear_until = now + GK_CLEAR_COOLDOWN_S
                return True

        if d <= GK_CLEAR_CHASE_RANGE_M:
            self._kicking = False
            self.release_kick()
            chase = _behind_ball(ball.x, ball.y, target, CHASE_BEHIND_M)
            # Never approach behind our own goal line while lining up a clear.
            half_l = ctx.field.length / 2.0 - 0.2
            half_w = ctx.field.width / 2.0 - 0.2
            chase = (
                clamp(chase[0], -half_l, half_l),
                clamp(chase[1], -half_w, half_w),
            )
            self._move_with_recovery(chase, avoid_ball=False, avoid_robots=True)
        return False

    def move_to_position(self, target: tuple[float, float] | None) -> None:
        """Move to a support/defense position while facing and avoiding the ball."""
        if target is None:
            self.stop()
            return
        face = None
        ctx = self.context
        pose = self.pose
        ball = ctx.ball if ctx is not None else None
        if ball is not None and pose is not None:
            face = angle_to(pose.x, pose.y, ball.x, ball.y)
        self.release_kick()
        self._move_with_recovery(
            target, face=face, avoid_ball=True, avoid_robots=True,
        )

    @staticmethod
    def _angular(err: float) -> float:
        return clamp(ANGULAR_GAIN * err, -MAX_ANGULAR, MAX_ANGULAR)
