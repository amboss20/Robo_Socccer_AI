"""Central configuration point for strategy tuning.

This module contains tunable strategy, movement, kicking, and obstacle
avoidance parameters. Existing values were moved here from their original
modules; make future parameter adjustments here first.
"""

from __future__ import annotations

import math


# ======================================================================
# Kick power
# ======================================================================

# Player.kick() clamps power to this range. Unsupported values may cause a fall.
KICK_POWER_MIN = 1.0
KICK_POWER_MAX = 10.0

# Kick power during normal play.
KICK_POWER_DEFAULT = 5.0
KICK_POWER_BACKFIELD = 5.0
KICK_POWER_OUR_KICKOFF = 5.0
KICK_POWER_GOALKEEPER = 8.0


# ======================================================================
# Player movement control
# ======================================================================

ARRIVE_DIST = 0.15             # Target arrival threshold (m)
OMNI_DIST = 1.0                # Use omnidirectional control below this distance
TURN_THRESHOLD = 0.5           # Turn in place above this heading error (rad)
MAX_LINEAR = 2.0               # Maximum commanded forward speed (m/s)
MAX_ANGULAR = 2.0              # Maximum commanded angular speed (rad/s)
LINEAR_GAIN = 1.5              # Translation proportional gain
ANGULAR_GAIN = 2.0             # Rotation proportional gain

# Attacking movement: press harder on long chases and commit to the run sooner.
ATTACK_SPEED_SCALE = 1.2       # Speed multiplier used only while chasing the ball
ATTACK_TURN_THRESHOLD = 0.35   # Walk while turning at a smaller heading error (rad)


# ======================================================================
# Player kicking and shot planning
# ======================================================================

KICK_ENTER_M = 2.0             # Enter kicking state below this ball distance
KICK_EXIT_M = 2.5              # Leave kicking state above this ball distance
CHASE_BEHIND_M = 0.35          # Distance behind the ball while chasing

# Shot selection: sample the goal mouth and prefer the most open target.
SHOT_AIM_SPREAD_M = 0.5        # Spacing between candidate goal targets (m)
SHOT_FULL_CLEARANCE_M = 0.45   # Clearance beyond which all targets score equally (m)
SHOT_CENTER_BIAS = 0.01        # Tiny preference for central targets (per meter)


# ======================================================================
# Player skill parameters: guarding and support
# ======================================================================

GUARD_FACE_BALL = True
GUARD_THREAT_ENTER_X = -1.0
GUARD_THREAT_EXIT_X = -0.7
GUARD_INTERCEPT_DIST_M = 1.2   # Distance from our goal along the ball-goal line (m)

# Goalkeeper clearing: send a loose ball upfield instead of just blocking it.
GK_CLEAR_CHASE_RANGE_M = 2.5   # Ball distance that triggers a clear attempt (m)
GK_CLEAR_RANGE_M = 1.5         # Ball distance at which the clear kick fires (m)
GK_CLEAR_COOLDOWN_S = 1.5      # Delay before the keeper may clear again (s)
GK_CLEAR_BEHIND_TOL_M = 0.1    # Allowed ball offset behind the clear direction (m)
GK_CLEAR_LEAD_M = 0.5          # Lead added to the receiver's x position (m)
GK_CLEAR_OPEN_WEIGHT = 0.5     # Weight on receiver openness vs. field position
GK_CLEAR_FALLBACK_X_FRACTION = 0.25  # Upfield target x when no teammate is open

SUPPORT_DIST_M = 3.0
SUPPORT_ADVANCE_X = -1.0       # Ball x where support switches to attacking mode (m)
SUPPORT_ATTACK_DIST_M = 1.5    # Support distance behind an advanced ball (m)
SUPPORT_LATERAL_M = 1.0        # Lateral offset from the shot line when advanced (m)
SUPPORT_STUCK_TIME_S = 0.7     # No progress before support joins the attack (s)
SUPPORT_ATTACK_WINDOW_S = 3.0  # How long stuck support attacks before returning (s)

# ======================================================================
# Normal-phase strategy
# ======================================================================

ATTACKER_KEEP_DIST_MARGIN_M = 0.3  # Prevent attacker-selection oscillation

BLOCKED_ATTACKER_COST = 1.5        # Effective-distance cost per opponent in the lane
BLOCKED_ATTACKER_RADIUS_M = 0.6    # Opponent proximity to the approach line (m)

FALLEN_COST = 10.0  # Distance penalty assigned to a fallen player (m)

# ======================================================================
# Stuck detection and recovery
# ======================================================================

STUCK_DIST_M = 0.12            # Position change counted as progress (m)
STUCK_TIME_S = 1.2             # No progress for this long triggers recovery (s)
UNSTUCK_STEP_M = 0.45          # Length of the sidestep used to get unstuck (m)
UNSTUCK_DURATION_S = 0.5       # Time spent executing the recovery step (s)


# ======================================================================
# Kickoff and set-play strategy
# ======================================================================

# Kickoff
KICKOFF_STAGE_M = 2.0

CENTER_LEAVE_DIST_M = 0.15 # Distance from center at which the ball counts as moved

OPP_SET_WALL_DIST_M = 2.0 # Blocking distance during an opponent kickoff

# Our two-touch restarts (throw-in, corner, goal kick, indirect free kick).
# The first kick is a short tap into space; another robot then attacks it. A
# goal from these restarts needs two robot touches and one touch >0.5 m from
# the restart spot, so the tap must clear that distance with margin.
SET_PLAY_TAP_POWER = 5.0              # Power for the first restart touch
SET_PLAY_TAP_FORWARD_M = 2.0          # Upfield component of the tap target
SET_PLAY_TAP_INFIELD_M = 1.8          # Inward component from a touchline
SET_PLAY_TAP_CORNER_BACK_M = 0.2      # Small x retreat when placing a corner tap
SET_PLAY_CORNER_TAP_MARGIN_M = 0.15   # Corner taps stay near the touchline side
SET_PLAY_TAP_MIN_DIST_M = 0.8         # Minimum ball-to-tap-target distance
SET_PLAY_HANDOFF_DIST_M = 0.75        # Ball movement before the finisher attacks
SET_PLAY_GOAL_TOUCH_MIN_M = 0.60      # Qualifying touch distance (> 0.5 m rule)
SET_PLAY_FINISHER_LEAD_M = 0.8        # Finisher staging point beyond the tap target
SET_PLAY_FINISHER_LATERAL_M = 0.5     # Finisher offset off the tap line
SET_PLAY_FINISHER_MIN_BALL_DIST_M = 3.1  # Keep waiting finisher outside no-activity radius
SET_PLAY_HOLD_DIST_M = 3.2            # Non-touching restart holder distance
SET_PLAY_SPOT_KEY_M = 0.4             # Restart-spot quantization for state reset
SET_PLAY_FIELD_MARGIN_M = 0.4         # Keep restart targets comfortably in field

# Opponent set plays: retreat threshold and field boundary margin (m).
OPP_SET_PLAY_CLEARANCE_M = 1.5
OPP_SET_PLAY_FIELD_MARGIN_M = 0.3


# ======================================================================
# Positioning and avoidance
# ======================================================================

OPPONENT_RESTART_AVOID_M = 1.65
CIRCLE_MARGIN_M = 0.3


# ======================================================================
# Kick-target geometry
# ======================================================================

GOAL_TARGET_DEPTH_M = 0.25              # Kick target depth inside the goal (m)

# ======================================================================
# Obstacle geometry
# ======================================================================

BALL_OBSTACLE_RADIUS = 0.5              # Ball obstacle radius (m)
OPPONENT_RADIUS = 0.55                  # Opponent robot radius (m)
TEAMMATE_RADIUS = 0.48                  # Teammate robot radius (m)
SAFETY_MARGIN = 0.22                    # General safety margin (m)

GOAL_DEPTH = 0.6                        # Goal depth used for obstacle modeling (m)
POST_RADIUS = 0.18                      # Goal-post radius (m)
NET_RADIUS = 0.20                       # Goal-net sample radius (m)
NET_STEP = 0.35                         # Goal-net sampling interval (m)

START_IGNORE = 0.0                      # Ignore obstacles near the start (m)
TARGET_IGNORE = 0.0                     # Ignore obstacles near the target (m)

# ======================================================================
# Global path planner (A* grid planner)
# ======================================================================

USE_GLOBAL_PATH_PLANNER = True          # Fall back to local VFH when disabled
GLOBAL_GRID_RESOLUTION_M = 0.35         # Grid cell size; smaller is finer (m)
GLOBAL_FIELD_MARGIN_M = 0.25            # Extra field margin for boundary paths (m)
GLOBAL_OBSTACLE_MARGIN_M = 0.10         # Additional obstacle inflation radius (m)
GLOBAL_PATH_LOOKAHEAD_M = 0.9           # Lookahead distance along the path (m)

# ======================================================================
# Local path planner (VFH direction scan)
# ======================================================================

PLAN_LOOKAHEAD = 1.2                    # Forward probe length (m)
PLAN_CLEARANCE = 0.35                   # Minimum clearance for a candidate (m)
PLAN_STEP = math.radians(15)            # Candidate direction scan step (rad)
PLAN_MAX_OFFSET = math.radians(100)     # Maximum offset from target heading (rad)

# ======================================================================
# Visualization
# ======================================================================

KICK_TARGET_MARK_SIZE_M = 0.18
