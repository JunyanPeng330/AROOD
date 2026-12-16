"""AROOD: processed lane-opportunity EDM with RL lane and acceleration control.

Three deterministic evaluators, ordered by fixed absolute Lane 1 / Lane 2 /
Lane 3 IDs, estimate each lane's acceleration opportunity and subsequent
following condition. The neural network receives only six ego-state features
and twenty-four processed EDM features (eight per lane); raw surrounding-
vehicle slots remain simulator-side inputs to the EDM and are not policy inputs.
The RL Actor independently selects an absolute lane ID and direct acceleration.
EDM never masks actions or overrides decisions. The reward evaluates the
resulting physical safety state using instantaneous TTC/gap measurements; it
does not reward an EDM score or use predicted-risk rollouts.
"""

import torch.nn as nn
from torch.optim import Adam
import torch.nn.functional as F
import time
import math
import matplotlib.pyplot as plt
import random
import numpy as np
import torch
import json
import os
import uuid
import csv
import gymnasium as gym
import highway_env
from highway_env.vehicle.kinematics import Vehicle

# ============================================================
# CONFIGURATION — edit this section only
# ============================================================

# --- Experiment identity and outputs ---
OUTPUT_DIR = "AROOD_EDM_safety_first"
MODEL_PATH = os.path.join("policy", "AROOD_EDM_safety_first.pt")
reward_path = os.path.join(OUTPUT_DIR, "training_return_safety_first.png")
plot_path = os.path.join(OUTPUT_DIR, "reward_history_safety_first.txt")
METRICS_CSV_PATH = os.path.join(OUTPUT_DIR, "training_metrics_safety_first.csv")
METRICS_JSONL_PATH = os.path.join(OUTPUT_DIR, "training_metrics_safety_first.jsonl")
CONFIG_PATH = os.path.join(OUTPUT_DIR, "experiment_config_safety_first.json")
EPISODE_TRAJECTORY_PATH = os.path.join(OUTPUT_DIR, "episode_trajectories_safety_first.jsonl")
DIAGNOSTIC_LOG_PATH = os.path.join(OUTPUT_DIR, "diagnostics_safety_first.jsonl")
NEGATIVE_SPEED_FIRST_TRANSITION_PATH = os.path.join(OUTPUT_DIR, "negative_speed_transition_safety_first.txt")
TRAJECTORY_RECORDING_ENABLED = os.environ.get("AROOD_RECORD_TRAJECTORIES", "2").strip().lower() not in {"0", "false", "no", "off"}
TRAJECTORY_RUN_ID = f"{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}-{uuid.uuid4().hex[:8]}"

# --- Reproducibility ---
SEED = 42

# --- Training ---
NUM_ONLINE_EPISODES = 160
MAX_EPISODE_STEPS = 1500                 # RL decisions per episode
GAMMA = 1.0                              # Undiscounted complete-episode context return
POLICY_LR = 3e-4
HIDDEN_DIM = 128
VALUE_LOSS_WEIGHT = 0.5
MAX_GRAD_NORM = 1.0
INITIAL_ACCELERATION_LOG_STD = -0.5
CHECKPOINT_INTERVAL_EPISODES = 10

# --- Simulator and policy timing ---
SIMULATION_FREQUENCY_HZ = 2            # Physical simulator updates per second
POLICY_FREQUENCY_HZ = 2                 # Agent decisions per second
NUM_LANES = 3
SPEED_LIMIT_MPS = 40.0
MAX_PHYSICAL_ACCELERATION_MPS2 = 5.0
SIMULATOR_STEERING_LIMIT_RAD = math.radians(10.0)
OBSERVATION_X_RANGE_M = 1000.0
OBSERVATION_Y_RANGE_M = 12.0
OBSERVATION_VX_RANGE_MPS = 40.0
OBSERVATION_VY_RANGE_MPS = 10.0
SIMULATOR_OBSERVATION_ABSOLUTE = False
SIMULATOR_OBSERVATION_NORMALIZE = True
SIMULATOR_OBSERVATION_ORDER = "sorted"
SIMULATOR_OFFROAD_TERMINAL = False
INSTANT_LANE_CHANGE_MODE = True
LANE_CHANGE_PROCESSING_STEPS = 0

# --- Reward: improvement-driven safety and efficiency ---
COLLISION_PENALTY_MULTIPLIER = 10.0
SAFETY_MIN_TTC_S = 5.0                  # TTC to the configured 5 m clearance reserve
EFFICIENCY_REWARD_WEIGHT = 2.0           # Strong reward for useful speed gains when safety is preserved
SAFETY_RECOVERY_REWARD_WEIGHT = 0.5      # Relatively small reward for safety improvement
SAFETY_DETERIORATION_PENALTY_WEIGHT = 1.0
JOINT_IMPROVEMENT_BONUS = 0.5            # Additional reward when safety and efficiency both improve
SAFETY_PROGRESS_TOLERANCE = 1e-3         # Ignore negligible score noise when classifying safety change
SAFETY_PROGRESS_MARGIN_SCALE_M = 20.0
SAFETY_PROGRESS_REAR_GAP_SCALE_M = 20.0

# --- Vehicle geometry and EDM semantics ---
VEHICLE_LENGTH_M = 5.0
VEHICLE_WIDTH_M = 2.0
TTC_CLEARANCE_MARGIN_M = 5.0
EDM_TTC_INPUT_MAX_S = 30.0
EDM_GAP_INPUT_MAX_M = 1000.0
EDM_MISSING_VALUE = 1.0                 # Empty/unbounded slots use the maximum normalized value
EDM_LANE_COUNT = NUM_LANES
EDM_FEATURES_PER_LANE = 4                # legacy diagnostic encoder only (not active policy input)
EDM_FEATURE_DIM = EDM_LANE_COUNT * EDM_FEATURES_PER_LANE
EGO_STATE_DIM = 6                        # speed, acceleration, 3-lane one-hot, episode progress
STATE_DIM = EGO_STATE_DIM
ACTION_DIM = 2                            # simulator adapter: [normalized acceleration, KEEP/CHANGE]



# --- Existing efficiency-testing ADT traffic environment (preserved) ---
TRAFFIC_REFERENCE_FRONT_M = 1000.0
TRAFFIC_REFERENCE_REAR_M = 400.0
TRAFFIC_ENTRY_BUFFER_M = 200.0
TRAFFIC_RECYCLING_BUFFER_M = 400.0
TRAFFIC_CROSS_LANE_STAGGER_MIN_M = 35.0
TRAFFIC_FRONT_RECYCLE_BOUNDARY_M = TRAFFIC_REFERENCE_FRONT_M + TRAFFIC_ENTRY_BUFFER_M + TRAFFIC_RECYCLING_BUFFER_M
TRAFFIC_REAR_RECYCLE_BOUNDARY_M = TRAFFIC_REFERENCE_REAR_M + TRAFFIC_ENTRY_BUFFER_M
TRAFFIC_FRONT_SPAWN_MIN_M = TRAFFIC_REFERENCE_FRONT_M + 0.5 * TRAFFIC_ENTRY_BUFFER_M
TRAFFIC_FRONT_SPAWN_MAX_M = TRAFFIC_FRONT_RECYCLE_BOUNDARY_M - 100.0

TRAFFIC_INITIAL_FRONT_VEHICLES_PER_LANE = 1
TRAFFIC_MIN_FRONT_VEHICLES_PER_LANE = 1
TRAFFIC_INITIAL_REAR_VEHICLES_PER_LANE = 0
MIN_INITIAL_GAP_M = 100.0
MIN_INSERTION_GAP_M = 200.0
TRAFFIC_MIN_SPEED_MPS = 25.0
TRAFFIC_MAX_SPEED_MPS = 36.0
TRAFFIC_REAR_MAX_SPEED_MPS = 50.0

TRAFFIC_MAX_ACCEL_KMH_PER_S = 10.0
IDM_MAX_ACCEL_MPS2 = TRAFFIC_MAX_ACCEL_KMH_PER_S / 3.6
IDM_COMFORTABLE_BRAKING_MPS2 = 3.0
ADT_EMERGENCY_BRAKING_MPS2 = 6.0
IDM_MIN_GAP_M = 20.0
IDM_TIME_HEADWAY_S = 1.5
IDM_ACCEL_EXPONENT = 4.0

ADT_PROFILE_MIX = (
    ("normal", 0.25),
    ("aggressive", 0.35),
    ("unstable", 0.25),
    ("slow", 0.15),
)
ADT_OVERTAKER_LANE_CHANGE_RATE_PER_S = 0.20
ADT_UNSTABLE_LANE_CHANGE_RATE_PER_S = 0.12
ADT_LANE_CHANGE_COOLDOWN_S = 1.2
ADT_LANE_CHANGE_FRONT_GAP_M = 7.0
ADT_LANE_CHANGE_REAR_GAP_M = 7.0
ADT_LANE_CHANGE_FRONT_TTC_S = 1.0
ADT_LANE_CHANGE_REAR_TTC_S = 0.9
ADT_LANE_CHANGE_IMPROVEMENT_MPS = 0.8
ADT_LANE_CHANGE_TRIGGER_GAP_M = 55.0
ADT_SUDDEN_BRAKE_EVENT_RATE_PER_S = 0.02
ADT_SUDDEN_BRAKE_ACCEL_MPS2 = -5.5
ADT_SUDDEN_BRAKE_DURATION_S = 0.5
ADT_UNSTABLE_ACCEL_EVENT_RATE_PER_S = 0.04
ADT_UNSTABLE_ACCEL_PULSE_MPS2 = IDM_MAX_ACCEL_MPS2
ADT_SPEED_VARIATION_MPS = 3.0

PROFILE_DESIRED_SPEED_RANGES_MPS = {
    "normal": (29.0, 35.0),
    "aggressive": (33.0, 36.0),
    "unstable": (27.0, 35.0),
    "slow": (25.0, 30.0),
}
PROFILE_REAR_DESIRED_SPEED_RANGES_MPS = {
    "normal": (28.0, 42.0),
    "aggressive": (36.0, 50.0),
    "unstable": (25.0, 45.0),
    "slow": (25.0, 32.0),
}
PROFILE_IDM_HEADWAY_S = {"normal": 1.5, "aggressive": 1.0, "unstable": 1.2, "slow": 1.8}
PROFILE_IDM_MIN_GAP_M = {"normal": 5.0, "aggressive": 3.0, "unstable": 3.5, "slow": 6.0}
PROFILE_LANE_CHANGE_RATE_PER_S = {
    "normal": 0.06,
    "aggressive": ADT_OVERTAKER_LANE_CHANGE_RATE_PER_S,
    "unstable": ADT_UNSTABLE_LANE_CHANGE_RATE_PER_S,
    "slow": 0.03,
}
INITIAL_SPAWN_MAX_ATTEMPTS = 50000
BOUNDARY_SPAWN_MAX_ATTEMPTS = 200

# --- Simulator observation internals (not policy traffic observations) ---
NUM_SURROUNDING_VEHICLES = 6
VEHICLE_FEATURES = 7
NUM_VEHICLE_ROWS = NUM_SURROUNDING_VEHICLES + 1

# --- Processed lane-opportunity EDM and direct RL action policy ---
# Fixed absolute order: Lane 1 (policy ID 0), Lane 2 (ID 1), Lane 3 (ID 2).
# Per lane: four opportunity features plus front/rear TTC and bumper gaps.
FOLLOWING_TIME_HEADWAY_S = 2.0
EDM_LANE_FEATURES = 8
INSTANT_EDM_FEATURE_DIM = NUM_LANES * EDM_LANE_FEATURES
EDM_ACCELERATION_TIME_MAX_S = SPEED_LIMIT_MPS / MAX_PHYSICAL_ACCELERATION_MPS2
EDM_FEATURE_ORDER = (
    "acceleration_time",
    "potential_speed",
    "following_speed",
    "following_margin_M",
    "front_ttc_to_5m_clearance",
    "front_bumper_gap",
    "rear_ttc_to_5m_clearance",
    "rear_bumper_gap",
)
# Complete-episode Monte-Carlo returns; no fixed n-step reward horizon.
POLICY_INPUT_DIM = EGO_STATE_DIM + INSTANT_EDM_FEATURE_DIM
ACCELERATION_LOG_STD_INIT = -0.5


# ============================================================
# Derived configuration. Do not tune these independently.
# ============================================================
if SIMULATION_FREQUENCY_HZ <= 0 or POLICY_FREQUENCY_HZ <= 0:
    raise ValueError("Simulation and policy frequencies must be positive.")
if SIMULATION_FREQUENCY_HZ % POLICY_FREQUENCY_HZ != 0:
    raise ValueError("SIMULATION_FREQUENCY_HZ must be an integer multiple of POLICY_FREQUENCY_HZ.")
if MAX_EPISODE_STEPS <= 0 or NUM_ONLINE_EPISODES <= 0:
    raise ValueError("Episode counts and episode steps must be positive.")
if not 0.0 < GAMMA <= 1.0:
    raise ValueError("GAMMA must be in (0, 1].")
if not 0.0 < SPEED_LIMIT_MPS:
    raise ValueError("SPEED_LIMIT_MPS must be positive.")

SIMULATION_DT_S = 1.0 / SIMULATION_FREQUENCY_HZ
POLICY_DT_S = 1.0 / POLICY_FREQUENCY_HZ
MAX_ACCELERATION_PER_POLICY_STEP_MPS = MAX_PHYSICAL_ACCELERATION_MPS2 * POLICY_DT_S
VEHICLE_HALF_LENGTH_M = VEHICLE_LENGTH_M / 2.0
SIMULATION_STEPS_PER_POLICY_STEP = SIMULATION_FREQUENCY_HZ // POLICY_FREQUENCY_HZ
MAX_EPISODE_DURATION_S = MAX_EPISODE_STEPS * POLICY_DT_S

# Compatibility aliases required by the retained HighwayEnv/ADT implementation.
SPEED_LIMIT = SPEED_LIMIT_MPS
MAX_PHYSICAL_ACCELERATION = MAX_PHYSICAL_ACCELERATION_MPS2
MAX_STEPS = MAX_EPISODE_STEPS
simulation_frequency = SIMULATION_FREQUENCY_HZ
policy_frequency = POLICY_FREQUENCY_HZ
SIMULATION_STEP_DURATION_S = SIMULATION_DT_S
POLICY_STEP_DURATION_S = POLICY_DT_S
SIMULATION_SUBSTEPS_PER_POLICY = SIMULATION_STEPS_PER_POLICY_STEP
TRAFFIC_UPDATE_FREQUENCY_HZ = SIMULATION_FREQUENCY_HZ
TRAFFIC_UPDATE_DT_S = SIMULATION_DT_S
SPEED_LIMIT_MPS = SPEED_LIMIT
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# Simulator-level speed invariant:
# highway-env's Vehicle.step() integrates acceleration and then calls
# on_state_update(). Clamp invalid/negative speed here, before state history is
# recorded and before the next simulator update can use a negative speed.
# This does not change policy actions, lane decisions, or controller logic.
if not getattr(Vehicle, "_arood_simulator_nonnegative_speed_guard", False):
    _AROOD_ORIGINAL_VEHICLE_ON_STATE_UPDATE = Vehicle.on_state_update

    def _arood_guard_vehicle_speed_before_state_update(self):
        try:
            _raw_speed = float(self.speed)
        except (AttributeError, TypeError, ValueError):
            _raw_speed = float("nan")

        if not np.isfinite(_raw_speed) or _raw_speed < 0.0:
            _corrected_speed = 0.0
            try:
                self.speed = _corrected_speed
            except (AttributeError, TypeError, ValueError) as exc:
                raise RuntimeError(
                    "Simulator-level speed guard could not correct vehicle speed: "
                    f"vehicle_id={id(self)}, raw_speed={_raw_speed}"
                ) from exc

            _event = {
                "event": "simulator_vehicle_speed_corrected",
                "time": time.time(),
                "vehicle_id": id(self),
                "vehicle_class": type(self).__name__,
                "lane_index": str(getattr(self, "lane_index", None)),
                "traffic_side": getattr(self, "_arood_traffic_side", None),
                "raw_speed_mps": _raw_speed,
                "corrected_speed_mps": _corrected_speed,
            }
            print(
                "[SIMULATOR SPEED GUARD]",
                f"vehicle_id={id(self)}",
                f"class={type(self).__name__}",
                f"lane={getattr(self, 'lane_index', None)}",
                f"side={getattr(self, '_arood_traffic_side', None)}",
                f"raw_speed_mps={_raw_speed}",
                f"corrected_speed_mps={_corrected_speed}",
            )
            try:
                os.makedirs("figure", exist_ok=True)
                with open(
                    os.path.join("figure", "simulator_speed_guard.jsonl"),
                    "a",
                    encoding="utf-8",
                ) as _log_file:
                    _log_file.write(
                        json.dumps(_event, ensure_ascii=False, default=str, allow_nan=True)
                        + "\n"
                    )
            except (OSError, TypeError, ValueError) as _log_exc:
                print("[SIMULATOR SPEED GUARD LOG FAILED]", repr(_log_exc))

        # Keep managed background traffic below the ego target speed.
        if (
            getattr(self, "_arood_traffic_manager", None) is not None
            and not bool(getattr(self, "crashed", False))
        ):
            try:
                _managed_speed = float(self.speed)
                _traffic_role = getattr(self, "_arood_traffic_role", "front")
                _role_speed_max = (
                    TRAFFIC_REAR_MAX_SPEED_MPS
                    if _traffic_role == "rear" else TRAFFIC_MAX_SPEED_MPS
                )
                if np.isfinite(_managed_speed) and _managed_speed > _role_speed_max:
                    self.speed = float(_role_speed_max)
            except (AttributeError, TypeError, ValueError):
                pass

        return _AROOD_ORIGINAL_VEHICLE_ON_STATE_UPDATE(self)

    Vehicle.on_state_update = _arood_guard_vehicle_speed_before_state_update

    # Enforce the nonnegative-speed constraint at the dynamics integration point.
    # The state-update guard alone is insufficient: if a vehicle keeps a negative
    # acceleration while its speed is clamped to zero, the next step makes it
    # negative again. Limit the acceleration for this integration step so that
    # speed + acceleration * dt cannot cross below zero.
    _AROOD_ORIGINAL_VEHICLE_STEP = Vehicle.step

    def _arood_nonnegative_vehicle_step(self, dt):
        try:
            _dt = float(dt)
            _speed_before = float(self.speed)
            _requested_acceleration = float(self.action.get("acceleration", 0.0))
        except (AttributeError, TypeError, ValueError):
            _dt = float("nan")
            _speed_before = float("nan")
            _requested_acceleration = float("nan")

        # Do not let a previously invalid speed move the vehicle backwards
        # during this step's position integration.
        if np.isfinite(_speed_before) and _speed_before < 0.0:
            print(
                "[SIMULATOR PRE-STEP SPEED CORRECTION]",
                f"vehicle_id={id(self)}",
                f"lane={getattr(self, 'lane_index', None)}",
                f"side={getattr(self, '_arood_traffic_side', None)}",
                f"raw_speed_mps={_speed_before}",
                "corrected_speed_mps=0.0",
            )
            self.speed = 0.0
            _speed_before = 0.0

        if (
            np.isfinite(_dt) and _dt > 0.0
            and np.isfinite(_speed_before)
            and np.isfinite(_requested_acceleration)
        ):
            # Managed ADT traffic has a hard physical speed floor of 25 m/s.
            # Ego and unmanaged vehicles retain the original nonnegative floor.
            is_managed_traffic = (
                getattr(self, "_arood_traffic_manager", None) is not None
                and not bool(getattr(self, "crashed", False))
            )
            minimum_speed = (
                TRAFFIC_MIN_SPEED_MPS if is_managed_traffic else 0.0
            )
            # Repair an externally restored sub-floor state before integration.
            # This exceptional correction does not alter the normal +3 m/s^2
            # controller acceleration cap.
            if is_managed_traffic and _speed_before < minimum_speed:
                self.speed = minimum_speed
                _speed_before = minimum_speed
            _minimum_acceleration = (
                minimum_speed - max(minimum_speed, _speed_before)
            ) / _dt

            if _requested_acceleration < _minimum_acceleration:
                _effective_acceleration = _minimum_acceleration
                _event = {
                    "event": (
                        "traffic_min_speed_floor_enforced"
                        if is_managed_traffic
                        else "simulator_acceleration_limited_to_prevent_reverse_speed"
                    ),
                    "time": time.time(),
                    "vehicle_id": id(self),
                    "vehicle_class": type(self).__name__,
                    "lane_index": str(getattr(self, "lane_index", None)),
                    "traffic_uid": getattr(self, "_arood_traffic_uid", None),
                    "dt_s": _dt,
                    "speed_before_mps": _speed_before,
                    "minimum_speed_mps": minimum_speed,
                    "requested_acceleration_mps2": _requested_acceleration,
                    "effective_acceleration_mps2": _effective_acceleration,
                }
                print(
                    "[SIMULATOR ACCELERATION LIMIT]",
                    f"vehicle_id={id(self)}",
                    f"lane={getattr(self, 'lane_index', None)}",
                    f"side={getattr(self, '_arood_traffic_side', None)}",
                    f"speed_before_mps={_speed_before}",
                    f"dt_s={_dt}",
                    f"requested_acceleration_mps2={_requested_acceleration}",
                    f"effective_acceleration_mps2={_effective_acceleration}",
                )
                try:
                    os.makedirs("figure", exist_ok=True)
                    with open(
                        os.path.join("figure", "simulator_speed_guard.jsonl"),
                        "a",
                        encoding="utf-8",
                    ) as _log_file:
                        _log_file.write(
                            json.dumps(_event, ensure_ascii=False, default=str, allow_nan=True)
                            + "\n"
                        )
                except (OSError, TypeError, ValueError) as _log_exc:
                    print("[SIMULATOR SPEED GUARD LOG FAILED]", repr(_log_exc))

                # Temporarily constrain only the acceleration consumed by the
                # simulator integrator; restore the controller's requested action
                # afterwards so this guard does not rewrite controller logic.
                try:
                    self.action["acceleration"] = _effective_acceleration
                    return _AROOD_ORIGINAL_VEHICLE_STEP(self, _dt)
                finally:
                    self.action["acceleration"] = _requested_acceleration

        return _AROOD_ORIGINAL_VEHICLE_STEP(self, dt)

    Vehicle.step = _arood_nonnegative_vehicle_step
    Vehicle._arood_simulator_nonnegative_step_guard = True
    Vehicle._arood_simulator_nonnegative_speed_guard = True

# Shared physical geometry and collision-distance helpers.
Vehicle.LENGTH = VEHICLE_LENGTH_M


def _longitudinal_bumper_gap(center_delta_m):
    """Signed bumper-to-bumper clearance for equal-length 5 m vehicles."""
    return abs(float(center_delta_m)) - 2.0 * VEHICLE_HALF_LENGTH_M


def _vehicle_length_width(vehicle):
    """Return finite positive body dimensions in metres."""
    try:
        length = float(getattr(vehicle, "LENGTH", VEHICLE_LENGTH_M))
    except (TypeError, ValueError):
        length = VEHICLE_LENGTH_M
    try:
        width = float(getattr(vehicle, "WIDTH", getattr(vehicle, "width", VEHICLE_WIDTH_M)))
    except (TypeError, ValueError):
        width = VEHICLE_WIDTH_M
    if not np.isfinite(length) or length <= 0.0:
        length = VEHICLE_LENGTH_M
    if not np.isfinite(width) or width <= 0.0:
        width = 2.0
    return length, width


def _oriented_vehicle_bodies_overlap(vehicle_a, vehicle_b, tolerance=1e-9):
    """Exact oriented-rectangle intersection test using the separating-axis theorem."""
    try:
        pa = np.asarray(vehicle_a.position, dtype=float).reshape(2)
        pb = np.asarray(vehicle_b.position, dtype=float).reshape(2)
        ha = float(getattr(vehicle_a, "heading", 0.0))
        hb = float(getattr(vehicle_b, "heading", 0.0))
    except (AttributeError, TypeError, ValueError):
        return False
    if not (np.all(np.isfinite(pa)) and np.all(np.isfinite(pb))
            and np.isfinite(ha) and np.isfinite(hb)):
        return False

    la, wa = _vehicle_length_width(vehicle_a)
    lb, wb = _vehicle_length_width(vehicle_b)

    def axes(heading):
        forward = np.asarray([math.cos(heading), math.sin(heading)], dtype=float)
        lateral = np.asarray([-math.sin(heading), math.cos(heading)], dtype=float)
        return forward, lateral

    a_axes = axes(ha)
    b_axes = axes(hb)
    displacement = pb - pa
    for axis in (*a_axes, *b_axes):
        radius_a = (0.5 * la * abs(float(np.dot(a_axes[0], axis)))
                    + 0.5 * wa * abs(float(np.dot(a_axes[1], axis))))
        radius_b = (0.5 * lb * abs(float(np.dot(b_axes[0], axis)))
                    + 0.5 * wb * abs(float(np.dot(b_axes[1], axis))))
        if abs(float(np.dot(displacement, axis))) > radius_a + radius_b + tolerance:
            return False
    return True


def _vehicle_longitudinal_half_extent(vehicle, reference_heading):
    """Project an oriented vehicle rectangle onto the road longitudinal axis."""
    length, width = _vehicle_length_width(vehicle)
    heading = float(getattr(vehicle, "heading", reference_heading))
    relative_heading = heading - float(reference_heading)
    return (
        0.5 * length * abs(math.cos(relative_heading))
        + 0.5 * width * abs(math.sin(relative_heading))
    )


def _vehicle_overlaps_lane_corridor(road, vehicle, lane_index):
    """Whether the vehicle body intersects a lane's lateral corridor.

    The test uses the oriented vehicle rectangle's lateral projection, not
    `vehicle.lane_index`, so vehicles straddling lane boundaries are relevant
    to every lane corridor their bodies actually enter.
    """
    try:
        lane = road.network.get_lane(lane_index)
        position = np.asarray(vehicle.position, dtype=float)
        longitudinal, lateral = lane.local_coordinates(position)
        lane_heading = float(lane.heading_at(longitudinal))
        lane_width = float(lane.width_at(longitudinal))
        length, width = _vehicle_length_width(vehicle)
        heading = float(getattr(vehicle, "heading", lane_heading))
        relative_heading = heading - lane_heading
        lateral_half_extent = (
            0.5 * width * abs(math.cos(relative_heading))
            + 0.5 * length * abs(math.sin(relative_heading))
        )
        return bool(
            np.isfinite(lateral) and np.isfinite(lane_width)
            and abs(float(lateral)) <= 0.5 * lane_width + lateral_half_extent
        )
    except (AttributeError, TypeError, ValueError, IndexError, KeyError):
        return False

def _trajectory_jsonable(value):
    """Convert numpy/torch values and non-finite floats to strict JSON values."""
    if isinstance(value, dict):
        return {str(k): _trajectory_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_trajectory_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _trajectory_jsonable(value.tolist())
    if isinstance(value, torch.Tensor):
        return _trajectory_jsonable(value.detach().cpu().tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else str(number)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if value is None or isinstance(value, (str, int)):
        return value
    return str(value)


def snapshot_simulator_vehicles(simulator):
    """Capture actual world coordinates/kinematics for every vehicle at this instant."""
    base_env = simulator.env.unwrapped
    ego = getattr(base_env, "vehicle", None)
    vehicles = list(getattr(getattr(base_env, "road", None), "vehicles", []) or [])
    if ego is not None and all(vehicle is not ego for vehicle in vehicles):
        vehicles.insert(0, ego)
    records = []
    for index, vehicle in enumerate(vehicles):
        position = np.asarray(getattr(vehicle, "position", [np.nan, np.nan]), dtype=float).reshape(-1)
        lane_index = getattr(vehicle, "lane_index", None)
        try:
            lane_id = int(lane_index[2])
        except (TypeError, IndexError, ValueError):
            lane_id = None
        records.append({
            "vehicle_index": int(index),
            "is_ego": bool(vehicle is ego),
            "vehicle_class": type(vehicle).__name__,
            "vehicle_id": getattr(vehicle, "id", None),
            "position_xy_m": position[:2].tolist(),
            "lane_id": lane_id,
            "lane_index": lane_index,
            "speed_mps": float(getattr(vehicle, "speed", 0.0)),
            "heading_rad": float(getattr(vehicle, "heading", 0.0)),
            "crashed": bool(getattr(vehicle, "crashed", False)),
            "length_m": VEHICLE_LENGTH_M,
            "width_m": float(getattr(vehicle, "WIDTH", getattr(vehicle, "width", 2.0))),
        })
    return records


def record_episode_start(simulator, phase, episode_number, initial_state):
    """Append episode metadata and the exact initial scene; does not affect simulation."""
    if not TRAJECTORY_RECORDING_ENABLED:
        return
    record = {
        "record_type": "episode_start",
        "schema_version": 1,
        "run_id": TRAJECTORY_RUN_ID,
        "phase": str(phase),
        "episode_number": int(episode_number),
        "episode_key": f"{TRAJECTORY_RUN_ID}:{phase}:{int(episode_number)}",
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "seed_base": int(SEED),
        "max_steps": int(getattr(simulator, "max_steps", MAX_STEPS)),
        "episode_duration_s": float(MAX_EPISODE_DURATION_S),
        "policy_frequency_hz": int(policy_frequency),
        "policy_step_duration_s": float(POLICY_STEP_DURATION_S),
        "simulation_frequency_hz": int(simulation_frequency),
        "simulation_step_duration_s": float(SIMULATION_STEP_DURATION_S),
        "traffic_update_frequency_hz": int(TRAFFIC_UPDATE_FREQUENCY_HZ),
        "traffic_update_step_duration_s": float(TRAFFIC_UPDATE_DT_S),
        "simulation_substeps_per_policy_action": int(SIMULATION_SUBSTEPS_PER_POLICY),
        "episode_duration_s": float(MAX_EPISODE_DURATION_S),
        "discount_gamma_per_policy_step": float(GAMMA),
        "traffic_reference_front_m": float(TRAFFIC_REFERENCE_FRONT_M),
        "traffic_reference_rear_m": float(TRAFFIC_REFERENCE_REAR_M),
        "traffic_front_recycle_boundary_m": float(TRAFFIC_FRONT_RECYCLE_BOUNDARY_M),
        "traffic_rear_recycle_boundary_m": float(TRAFFIC_REAR_RECYCLE_BOUNDARY_M),
        "traffic_max_surrounding_vehicles": None,
        "traffic_population_cap_enabled": False,
        "traffic_episode_population_target": None,
        "traffic_design": "front_queue_replenishment_natural_rear_traffic",
        "traffic_initial_front_vehicles_per_lane": int(TRAFFIC_INITIAL_FRONT_VEHICLES_PER_LANE),
        "traffic_initial_rear_vehicles_per_lane": int(TRAFFIC_INITIAL_REAR_VEHICLES_PER_LANE),
        "traffic_front_max_speed_mps": float(TRAFFIC_MAX_SPEED_MPS),
        "traffic_rear_max_speed_mps": float(TRAFFIC_REAR_MAX_SPEED_MPS),
        "traffic_actual_initial_population": int(
            len(simulator.env.unwrapped.road.vehicles) - 1
        ),
        "num_lanes": int(NUM_LANES),
        "managed_surrounding_vehicle_slots": int(NUM_SURROUNDING_VEHICLES),
        "speed_limit_mps": float(SPEED_LIMIT),
        "ttc_clearance_margin_m": float(TTC_CLEARANCE_MARGIN_M),
        "initial_state": np.asarray(initial_state, dtype=np.float32).tolist(),
        "vehicles": snapshot_simulator_vehicles(simulator),
    }
    append_trajectory_record(record)


def append_trajectory_record(record):
    """Append and flush one strict-JSON trajectory record."""
    if not TRAJECTORY_RECORDING_ENABLED:
        return
    try:
        os.makedirs(os.path.dirname(EPISODE_TRAJECTORY_PATH) or ".", exist_ok=True)
        with open(EPISODE_TRAJECTORY_PATH, "a", encoding="utf-8") as archive:
            archive.write(json.dumps(
                _trajectory_jsonable(record),
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            ) + "\n")
            archive.flush()
    except (OSError, TypeError, ValueError) as exc:
        print(
            "[TRAJECTORY RECORD WARNING]",
            f"error={exc}",
            f"path={EPISODE_TRAJECTORY_PATH}",
        )


def write_diagnostic_event(event, simulator=None, **fields):
    """Write a diagnostic event without interrupting RL if logging fails."""
    record = {
        "record_type": "diagnostic_event",
        "schema_version": 1,
        "run_id": TRAJECTORY_RUN_ID,
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "event": str(event),
        "phase": getattr(simulator, "_trace_phase", None) if simulator is not None else None,
        "episode": getattr(simulator, "_trace_episode", None) if simulator is not None else None,
        "simulator_step": getattr(simulator, "step_count", None) if simulator is not None else None,
    }
    record.update(fields)
    try:
        os.makedirs(os.path.dirname(DIAGNOSTIC_LOG_PATH) or ".", exist_ok=True)
        with open(DIAGNOSTIC_LOG_PATH, "a", encoding="utf-8") as log_file:
            log_file.write(json.dumps(
                _trajectory_jsonable(record),
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            ) + "\n")
            log_file.flush()
    except (OSError, TypeError, ValueError) as exc:
        print(
            "[DIAGNOSTIC LOG WARNING]",
            f"event={event}",
            f"path={DIAGNOSTIC_LOG_PATH}",
            f"error={exc}",
        )


def _safe_float_for_diagnostic(value):
    try:
        value = float(value)
        return value if np.isfinite(value) else repr(value)
    except (TypeError, ValueError):
        return repr(value)

class HighwaySimulator:
    """HighwayEnv adapter with continuous ADT traffic and six nearest slots.

    The active policy obtains fixed Lane 1/2/3 slot features and instantaneous
    lane-benefit EDM measurements. This class also preserves
    native vehicle physics, collision termination, and instantaneous lane changes.
    """

    def __init__(self, state_dim=STATE_DIM, action_dim=ACTION_DIM,
                 max_steps=MAX_STEPS, render_mode=None):
        if gym is None or highway_env is None:
            raise ImportError(
                "Highway-env dependencies are missing. Install with: "
                "pip install highway-env gymnasium"
            )
        if state_dim != STATE_DIM or action_dim != ACTION_DIM:
            raise ValueError(f"HighwaySimulator expects STATE_DIM={STATE_DIM} and execution ACTION_DIM={ACTION_DIM}")
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.max_steps = int(max_steps)
        if self.max_steps != MAX_EPISODE_STEPS:
            raise ValueError(
                f"max_steps={self.max_steps} does not match "
                f"MAX_EPISODE_STEPS={MAX_EPISODE_STEPS}"
            )
        self.step_count = 0
        self.render_mode = render_mode
        self.env = gym.make(
            "highway-v0",
            render_mode=render_mode,
            config={
                "observation": {
                    "type": "Kinematics",
                    "vehicles_count": NUM_VEHICLE_ROWS,
                    "features": ["presence", "x", "y", "vx", "vy", "cos_h", "sin_h"],
                    "features_range": {
                        "x": [-OBSERVATION_X_RANGE_M, OBSERVATION_X_RANGE_M],
                        "y": [-OBSERVATION_Y_RANGE_M, OBSERVATION_Y_RANGE_M],
                        "vx": [-OBSERVATION_VX_RANGE_MPS, OBSERVATION_VX_RANGE_MPS],
                        "vy": [-OBSERVATION_VY_RANGE_MPS, OBSERVATION_VY_RANGE_MPS],
                    },
                    "absolute": SIMULATOR_OBSERVATION_ABSOLUTE,
                    "normalize": SIMULATOR_OBSERVATION_NORMALIZE,
                    "order": SIMULATOR_OBSERVATION_ORDER,
                },
                "action": {"type": "ContinuousAction",
                "acceleration_range": [-MAX_PHYSICAL_ACCELERATION_MPS2, MAX_PHYSICAL_ACCELERATION_MPS2],
                "steering_range": [-SIMULATOR_STEERING_LIMIT_RAD, SIMULATOR_STEERING_LIMIT_RAD],
                },

                "lanes_count": NUM_LANES,
                # Background traffic is created exclusively by the continuous
                # population manager after reset; disable HighwayEnv random cars.
                "vehicles_count": 0,
                "duration": MAX_EPISODE_DURATION_S,
                "offroad_terminal": SIMULATOR_OFFROAD_TERMINAL,

                # HighwayEnv advances an integer number of physical updates per policy action;
                # the exact ratio is derived from the two frequency settings above.
                "simulation_frequency": simulation_frequency,
                "policy_frequency": policy_frequency,

            },
        )



        self.state = None



    def _encode_state(self, obs):
        obs = np.asarray(obs, dtype=np.float32)


        rows = np.zeros((NUM_VEHICLE_ROWS, VEHICLE_FEATURES), dtype=np.float32)
        if obs.ndim != 2 or obs.shape[1] < VEHICLE_FEATURES:
            raise ValueError(f"Unexpected Highway observation shape: {obs.shape}")
        n = min(NUM_VEHICLE_ROWS, obs.shape[0])
        rows[:n] = obs[:n, :VEHICLE_FEATURES]
        if n < NUM_VEHICLE_ROWS:
            print("[OBSERVATION WARNING]", f"expected {NUM_VEHICLE_ROWS} rows, got {n}")

        #print("copy the raw_obs to rows:", rows)

        vehicle = self.env.unwrapped.vehicle
        lane_id = 0.0
        try:
            lane_id = float(vehicle.lane_index[2])
        except (TypeError, IndexError, AttributeError):
            pass
        # Do not expose the absolute lane ID as a policy feature. Encode only
        # whether a left/right adjacent lane physically exists.
        left_candidate_exists = float(lane_id > 0)
        right_candidate_exists = float(lane_id < NUM_LANES - 1)
        context = np.asarray([
            np.clip(float(vehicle.speed) / max(SPEED_LIMIT, 1e-6), 0.0, 1.5),
            left_candidate_exists,
            right_candidate_exists,
            float(bool(getattr(vehicle, "crashed", False))),
            min(self.step_count / max(1, self.max_steps), 1.0),
        ], dtype=np.float32)
        state = np.concatenate([rows.reshape(-1), context])

        #print("at the end of _encode_state(), the state becomes: ", state)

        # Legacy encoder path; the final encoder binding below supplies EDM
        # separately and identically to both Actor and Critic.
        return np.nan_to_num(state, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)


    def _install_simulator_rate_traffic_maintenance(self):
        """Run population-boundary maintenance after every physical road update."""
        road = self.env.unwrapped.road
        if bool(getattr(road, "_arood_traffic_maintenance_wrapper_installed", False)):
            return
        original_road_step = road.step

        def _road_step_then_maintain(dt):
            result = original_road_step(dt)
            self._maintain_continuous_traffic()
            return result

        road.step = _road_step_then_maintain
        road._arood_traffic_maintenance_wrapper_installed = True

    def reset(self, seed=None):

        if seed is None:
            obs, info = self.env.reset()
        else:
            obs, info = self.env.reset(seed=seed)

        # Overtaking scenario uses uncapped, staggered traffic with guaranteed
        # front-vehicle coverage; six observation slots remain independent of
        # the total number of vehicles in the world.
        print(
            "[ADT TRAFFIC SCENARIO]",
            "population_cap=NONE",
            f"initial_front_vehicles_per_lane={TRAFFIC_INITIAL_FRONT_VEHICLES_PER_LANE}",
            f"front_replenishment_target_per_lane={TRAFFIC_MIN_FRONT_VEHICLES_PER_LANE}",
            f"reference_front=+{TRAFFIC_REFERENCE_FRONT_M:.0f}m",
            f"reference_rear=-{TRAFFIC_REFERENCE_REAR_M:.0f}m",
            f"entry_buffer={TRAFFIC_ENTRY_BUFFER_M:.0f}m",
            f"recycle_front=+{TRAFFIC_FRONT_RECYCLE_BOUNDARY_M:.0f}m",
            f"recycle_rear=-{TRAFFIC_REAR_RECYCLE_BOUNDARY_M:.0f}m",
            f"front_desired_speed_range={TRAFFIC_MIN_SPEED_MPS:.0f}-{TRAFFIC_MAX_SPEED_MPS:.0f}m/s",
        f"rear_desired_speed_range={TRAFFIC_MIN_SPEED_MPS:.0f}-{TRAFFIC_REAR_MAX_SPEED_MPS:.0f}m/s",
            f"ordinary_acceleration_cap={IDM_MAX_ACCEL_MPS2:.1f}m/s2",
            f"ordinary_braking_cap={IDM_COMFORTABLE_BRAKING_MPS2:.1f}m/s2",
            f"emergency_braking_cap={ADT_EMERGENCY_BRAKING_MPS2:.1f}m/s2",
            f"profile_mix={dict(ADT_PROFILE_MIX)}",
            f"simulation_frequency={simulation_frequency}Hz",
            "ego_observation_slots=6",
            "traffic_speed_floor_applies_to_all_non_crashed_managed_vehicles",
        )

        self.step_count = 0
        # One collision event is recorded per uninterrupted contact episode.
        # The simulator crash latch is still cleared after each update so the
        # RL episode can continue, but sustained overlap is not re-counted as
        # a fresh impact on every subsequent policy step.
        self._collision_contact_active = False
        base_env = self.env.unwrapped
        self._install_simulator_rate_traffic_maintenance()
        # Start the ego at its 40 m/s desired cruising speed so the slower
        # traffic creates an immediate, repeatable overtaking task.
        base_env.vehicle.LENGTH = VEHICLE_LENGTH_M
        base_env.vehicle.speed = float(SPEED_LIMIT_MPS)
        self._initialize_continuous_traffic()
        obs = base_env.observation_type.observe()

        # Store the target lane once at the beginning of this episode.
        # Do NOT recalculate it at every time step.
        base_env = self.env.unwrapped
        ego_vehicle = base_env.vehicle

        self.target_lane_index = ego_vehicle.lane_index
        self._lane_change_source_index = None
        self._lane_change_active = False
        self._lane_change_cooldown = 0
        self._lane_change_stats = {
            "requested": 0, "accepted": 0, "rejected": 0,
            "started": 0, "completed": 0, "timed_out": 0,
            "completed_LEFT": 0, "completed_RIGHT": 0,
        }
        self._lane_change_started_step = None
        self._lane_maneuver_sequence = 0
        self._active_lane_maneuver_id = None
        self._active_lane_request_trace_id = None
        self._current_lane_request_trace_id = None
        self._lane_change_timeout_logged = False
        self._lane_change_stable_steps = 0
        self._lane_change_stats["aborted"] = 0

        print(
            "[TARGET LANE]",
            self.target_lane_index,
            "initial_position=",
            np.asarray(ego_vehicle.position).round(3),
        )

        self.state = self._encode_state(obs)
        self._assert_continuous_traffic_invariant("reset")
        return self.state.copy()




    # All vehicles are projected onto the same reference lane coordinate.
    # In highway-v0, the three lanes share the same road segment and longitudinal
    # axis; using one reference lane avoids comparing independently projected s
    # values from different lane geometries.
    def _lane_longitudinal_position(self, vehicle, lane_index):
        lane = self.env.unwrapped.road.network.get_lane(lane_index)
        longitudinal, _ = lane.local_coordinates(np.asarray(vehicle.position, dtype=float))
        return float(longitudinal)

    def _road_longitudinal_position(self, vehicle):
        """Return longitudinal s in one shared road-coordinate frame."""
        ego_lane_index = self.env.unwrapped.vehicle.lane_index
        reference_lane_index = (ego_lane_index[0], ego_lane_index[1], 0)
        return self._lane_longitudinal_position(vehicle, reference_lane_index)

    def _lane_index_for_id(self, lane_id):
        ego_lane_index = self.env.unwrapped.vehicle.lane_index
        return (ego_lane_index[0], ego_lane_index[1], int(lane_id))

    def _relevant_lane_ids(self, include_active_lane_change=True):
        """Return the single canonical lane set relevant to ego safety/reward.

        Always include the physically occupied lane. While a lane change is
        active, also include its source and target lanes. Adjacent lanes are
        evaluated separately only when considering a candidate lane change.
        """
        ego = self.env.unwrapped.vehicle
        lane_ids = {int(ego.lane_index[2])}
        if include_active_lane_change and getattr(self, "_lane_change_active", False):
            for lane_index in (
                getattr(self, "_lane_change_source_index", None),
                getattr(self, "target_lane_index", None),
            ):
                if lane_index is not None:
                    try:
                        lane_ids.add(int(lane_index[2]))
                    except (TypeError, ValueError, IndexError):
                        pass
        return lane_ids

    def _min_ttc_by_lane(self):
        """Return geometrically relevant front/rear neighbours and physical/buffer TTC.

        Candidate vehicles are included in a lane only when their oriented
        bodies intersect that lane's lateral corridor. The nearest candidate
        is selected by longitudinal bumper clearance, not centre distance.

        `front_ttc`/`rear_ttc` remain physical longitudinal TTC estimates.
        `*_ttc_buffer` is the time until the additional configured clearance
        reserve is reached. Neither metric replaces HighwayEnv's actual
        oriented-body collision detection.
        """
        base_env = self.env.unwrapped
        road = base_env.road
        ego = base_env.vehicle
        lanes_count = int(base_env.config["lanes_count"])
        ego_lane = int(ego.lane_index[2])
        ego_speed = max(0.0, float(ego.speed))
        ego_s = float(self._road_longitudinal_position(ego))
        ego.LENGTH = VEHICLE_LENGTH_M

        lane_ttc = {
            lane_id: {
                "front_ttc": float("inf"), "rear_ttc": float("inf"),
                "front_ttc_buffer": float("inf"), "rear_ttc_buffer": float("inf"),
                "min_ttc": float("inf"),
                "front_gap": float("inf"), "rear_gap": float("inf"),
                "front_ttc_effective_gap": float("inf"),
                "rear_ttc_effective_gap": float("inf"),
                "front_speed": None, "rear_speed": None,
                "nearest_front_ttc": float("inf"),
                "front_center_gap": float("inf"),
                "rear_center_gap": float("inf"),
                "front_vehicle_id": None, "rear_vehicle_id": None,
                "front_vehicle_uid": None, "rear_vehicle_uid": None,
                "front_body_overlap": False, "rear_body_overlap": False,
                "front_lane_corridor_overlap": False,
                "rear_lane_corridor_overlap": False,
                "front_lateral_overlap": False,
                "rear_lateral_overlap": False,
            }
            for lane_id in range(lanes_count)
        }

        nearest = {
            (lane_id, side): None
            for lane_id in range(lanes_count)
            for side in ("front", "rear")
        }
        reference_lane_index = (ego.lane_index[0], ego.lane_index[1], 0)
        reference_lane = road.network.get_lane(reference_lane_index)

        for other in list(road.vehicles):
            if other is ego or bool(getattr(other, "crashed", False)):
                continue
            try:
                other_s = float(self._road_longitudinal_position(other))
                other_speed = max(0.0, float(other.speed))
                other.LENGTH = VEHICLE_LENGTH_M
                other_half_extent = _vehicle_longitudinal_half_extent(
                    other, float(reference_lane.heading_at(other_s))
                )
            except (AttributeError, TypeError, ValueError, IndexError, KeyError):
                continue
            if not (np.isfinite(other_s) and np.isfinite(other_speed)):
                continue

            center_gap = other_s - ego_s
            if (
                center_gap > TRAFFIC_REFERENCE_FRONT_M
                or center_gap < -TRAFFIC_REFERENCE_REAR_M
            ):
                continue

            # Longitudinally aligned centres are retained in both diagnostics,
            # avoiding an arbitrary front/rear classification for alongside cars.
            candidate_sides = (
                ("front", "rear") if abs(center_gap) <= 1e-9
                else (("front",) if center_gap > 0.0 else ("rear",))
            )
            ego_heading = float(reference_lane.heading_at(ego_s))
            ego_half_extent = _vehicle_longitudinal_half_extent(ego, ego_heading)
            physical_gap = abs(center_gap) - ego_half_extent - other_half_extent

            for lane_id in range(lanes_count):
                lane_index = self._lane_index_for_id(lane_id)
                if not _vehicle_overlaps_lane_corridor(road, other, lane_index):
                    continue

                lane = road.network.get_lane(lane_index)
                other_longitudinal, other_lateral = lane.local_coordinates(
                    np.asarray(other.position, dtype=float)
                )
                lane_heading = float(lane.heading_at(other_longitudinal))
                ego_heading_in_lane = float(lane.heading_at(ego_s))
                ego_length, ego_width = _vehicle_length_width(ego)
                other_length, other_width = _vehicle_length_width(other)
                ego_relative_heading = float(ego.heading) - ego_heading_in_lane
                other_relative_heading = float(other.heading) - lane_heading
                ego_lateral_half_extent = (
                    0.5 * ego_width * abs(math.cos(ego_relative_heading))
                    + 0.5 * ego_length * abs(math.sin(ego_relative_heading))
                )
                other_lateral_half_extent = (
                    0.5 * other_width * abs(math.cos(other_relative_heading))
                    + 0.5 * other_length * abs(math.sin(other_relative_heading))
                )
                # For a candidate lane, assume the ego completes its
                # instantaneous lane transition and is centred in that lane.
                lateral_body_overlap = bool(
                    abs(float(other_lateral))
                    <= ego_lateral_half_extent + other_lateral_half_extent
                )

                # Only vehicles whose bodies laterally overlap this lane's
                # projected ego path qualify. Reclassify front/rear from the
                # current signed longitudinal displacement on every refresh.
                if not lateral_body_overlap:
                    continue
                for key_side in candidate_sides:
                    key = (lane_id, key_side)
                    current = nearest[key]
                    is_closer = (
                        current is None
                        or physical_gap < current["physical_gap"]
                    )
                    if is_closer:
                        traffic_uid = getattr(
                            other, "_arood_traffic_uid", f"vehicle-{id(other)}"
                        )
                        nearest[key] = {
                            "physical_gap": float(physical_gap),
                            "center_gap": float(center_gap),
                            "speed": float(other_speed),
                            "vehicle_id": id(other),
                            "vehicle_uid": str(traffic_uid),
                            "body_overlap": bool(_oriented_vehicle_bodies_overlap(ego, other)),
                            "lane_corridor_overlap": True,
                            "lateral_overlap": True,
                        }

        def _ttc_from_gap(gap, closing_speed):
            # A nonpositive clearance means contact/boundary breach is already
            # present; report zero even when relative speed is not closing.
            if gap <= 0.0:
                return 0.0
            if closing_speed <= 1e-6:
                return float("inf")
            return float(gap / closing_speed)

        for (lane_id, side), neighbor in nearest.items():
            if neighbor is None:
                continue
            values = lane_ttc[lane_id]
            physical_gap = float(neighbor["physical_gap"])
            effective_gap = physical_gap - float(TTC_CLEARANCE_MARGIN_M)
            other_speed = float(neighbor["speed"])
            if side == "front":
                closing_speed = ego_speed - other_speed
            else:
                closing_speed = other_speed - ego_speed

            physical_ttc = _ttc_from_gap(physical_gap, closing_speed)
            buffer_ttc = _ttc_from_gap(effective_gap, closing_speed)

            if side == "front":
                values.update({
                    "front_gap": physical_gap,
                    "front_ttc_effective_gap": effective_gap,
                    "front_speed": other_speed,
                    "front_ttc": physical_ttc,
                    "front_ttc_buffer": buffer_ttc,
                    "nearest_front_ttc": physical_ttc,
                    "front_center_gap": abs(float(neighbor["center_gap"])),
                    "front_vehicle_id": neighbor["vehicle_id"],
                    "front_vehicle_uid": neighbor["vehicle_uid"],
                    "front_body_overlap": neighbor["body_overlap"],
                    "front_lane_corridor_overlap": neighbor["lane_corridor_overlap"],
                    "front_lateral_overlap": neighbor["lateral_overlap"],
                })
            else:
                values.update({
                    "rear_gap": physical_gap,
                    "rear_ttc_effective_gap": effective_gap,
                    "rear_speed": other_speed,
                    "rear_ttc": physical_ttc,
                    "rear_ttc_buffer": buffer_ttc,
                    "rear_center_gap": abs(float(neighbor["center_gap"])),
                    "rear_vehicle_id": neighbor["vehicle_id"],
                    "rear_vehicle_uid": neighbor["vehicle_uid"],
                    "rear_body_overlap": neighbor["body_overlap"],
                    "rear_lane_corridor_overlap": neighbor["lane_corridor_overlap"],
                    "rear_lateral_overlap": neighbor["lateral_overlap"],
                })

        for values in lane_ttc.values():
            values["min_ttc"] = min(values["front_ttc"], values["rear_ttc"])
        return lane_ttc

    def get_critic_edm_features(self):
        """Normalized instantaneous TTC/GAP for current, left and right lanes.

        Order per role: front TTC-to-5m-clearance, front physical bumper GAP,
        rear TTC-to-5m-clearance, rear physical bumper GAP. Infinite TTC/GAP
        maps to the configured maximum; no risk score or future rollout exists.
        """
        metrics = self._min_ttc_by_lane()
        ego_lane = int(self.env.unwrapped.vehicle.lane_index[2])
        features = []
        for lane_id in (ego_lane, ego_lane + 1, ego_lane - 1):
            values = metrics.get(lane_id, {})
            for ttc_key, gap_key in (
                ("front_ttc_buffer", "front_gap"),
                ("rear_ttc_buffer", "rear_gap"),
            ):
                try:
                    ttc = float(values.get(ttc_key, float("inf")))
                except (TypeError, ValueError):
                    ttc = float("inf")
                try:
                    gap = float(values.get(gap_key, float("inf")))
                except (TypeError, ValueError):
                    gap = float("inf")
                if not np.isfinite(ttc):
                    ttc = EDM_TTC_INPUT_MAX_S
                if not np.isfinite(gap):
                    gap = EDM_GAP_INPUT_MAX_M
                features.extend((
                    float(np.clip(ttc / EDM_TTC_INPUT_MAX_S, 0.0, 1.0)),
                    float(np.clip(gap / EDM_GAP_INPUT_MAX_M, -1.0, 1.0)),
                ))
        result = np.asarray(features, dtype=np.float32)
        if result.shape != (EDM_FEATURE_DIM,) or not np.all(np.isfinite(result)):
            raise RuntimeError(f"Invalid instantaneous EDM feature vector: {result}")
        return result

    def _edm_interpretation_by_lane(self, lane_metrics=None):
        """Finite, maximum-capped TTC/GAP snapshot; identity remains separate."""
        lane_metrics = self._min_ttc_by_lane() if lane_metrics is None else lane_metrics

        def _max_capped(value, maximum):
            try:
                number = float(value)
            except (TypeError, ValueError):
                return float(maximum)
            if not np.isfinite(number):
                return float(maximum)
            return float(np.clip(number, 0.0, float(maximum)))

        return {
            int(lane_id): {
                "front_ttc_s": _max_capped(values.get("front_ttc"), EDM_TTC_INPUT_MAX_S),
                "rear_ttc_s": _max_capped(values.get("rear_ttc"), EDM_TTC_INPUT_MAX_S),
                "front_ttc_to_margin_s": _max_capped(values.get("front_ttc_buffer"), EDM_TTC_INPUT_MAX_S),
                "rear_ttc_to_margin_s": _max_capped(values.get("rear_ttc_buffer"), EDM_TTC_INPUT_MAX_S),
                "front_bumper_gap_m": _max_capped(values.get("front_gap"), EDM_GAP_INPUT_MAX_M),
                "rear_bumper_gap_m": _max_capped(values.get("rear_gap"), EDM_GAP_INPUT_MAX_M),
                "front_gap_after_margin_m": _max_capped(
                    values.get("front_ttc_effective_gap"), EDM_GAP_INPUT_MAX_M
                ),
                "rear_gap_after_margin_m": _max_capped(
                    values.get("rear_ttc_effective_gap"), EDM_GAP_INPUT_MAX_M
                ),
                "front_body_overlap": bool(values.get("front_body_overlap", False)),
                "rear_body_overlap": bool(values.get("rear_body_overlap", False)),
                # None here means the slot has no selected vehicle; it is not
                # used as a substitute for an infinite TTC or GAP measurement.
                "front_vehicle_id": values.get("front_vehicle_id"),
                "rear_vehicle_id": values.get("rear_vehicle_id"),
            }
            for lane_id, values in sorted(lane_metrics.items())
        }

    # EDM provides instantaneous measurements only; it never predicts trajectories or intervenes.


    def _snapshot_managed_traffic_slots(self):
        """Capture every ADT background vehicle around one native env.step()."""
        base_env = self.env.unwrapped
        ego = getattr(base_env, "vehicle", None)
        snapshot = {}
        for vehicle in list(getattr(getattr(base_env, "road", None), "vehicles", [])):
            if vehicle is ego:
                continue
            side = getattr(vehicle, "_arood_traffic_side", getattr(vehicle, "_arood_adt_profile", "dynamic"))
            try:
                speed = float(vehicle.speed)
            except (AttributeError, TypeError, ValueError):
                speed = float("nan")
            try:
                position = np.asarray(vehicle.position, dtype=float).tolist()
            except (AttributeError, TypeError, ValueError):
                position = None
            try:
                velocity = np.asarray(vehicle.velocity, dtype=float).tolist()
            except (AttributeError, TypeError, ValueError):
                velocity = None
            action = getattr(vehicle, "action", None)
            if isinstance(action, dict):
                action = {str(k): (float(v) if isinstance(v, (int, float, np.number)) else repr(v))
                          for k, v in action.items()}
            else:
                action = repr(action)
            key = id(vehicle)
            snapshot[key] = {
                "vehicle_id": key,
                "lane_index": repr(getattr(vehicle, "lane_index", None)),
                "slot_side": side,
                "speed_mps": speed,
                "position": position,
                "velocity": velocity,
                "heading_rad": _safe_float_for_diagnostic(getattr(vehicle, "heading", None)),
                "action": action,
                "crashed": bool(getattr(vehicle, "crashed", False)),
            }
        return snapshot

    def _record_first_negative_speed_transition(self, before_snapshot, after_snapshot,
                                                physical_action, env_info=None):
        """Persist the first observed negative-speed transition without hiding it via clamping."""
        incidents = []
        for vehicle_id, after in after_snapshot.items():
            after_speed = after.get("speed_mps", float("nan"))
            before = before_snapshot.get(vehicle_id)
            before_speed = before.get("speed_mps", float("nan")) if before else None
            became_negative = (
                np.isfinite(after_speed) and after_speed < 0.0
                and before is not None and np.isfinite(before_speed) and before_speed >= 0.0
            )
            already_negative = (
                np.isfinite(after_speed) and after_speed < 0.0
                and (before is None or not np.isfinite(before_speed) or before_speed < 0.0)
            )
            if became_negative or already_negative:
                incidents.append({
                    "transition_type": "nonnegative_to_negative" if became_negative else "negative_first_observed",
                    "before": before,
                    "after": after,
                })

        if not incidents:
            return

        report = {
            "event": "FIRST_NEGATIVE_MANAGED_TRAFFIC_SPEED",
            "phase": getattr(self, "_trace_phase", None),
            "episode": getattr(self, "_trace_episode", None),
            "policy_step": int(getattr(self, "step_count", 0)),
            "physics_simulation_step": int(
                getattr(self, "step_count", 0) * SIMULATION_SUBSTEPS_PER_POLICY
            ),
            "simulated_time_s": float(
                getattr(self, "step_count", 0) * POLICY_STEP_DURATION_S
            ),
            "native_call": "self.env.step(physical_action)",
            "physical_action_applied_to_ego": np.asarray(physical_action, dtype=float).tolist(),
            "env_info": repr(env_info),
            "incident_count_in_first_observed_step": len(incidents),
            "incidents": incidents,
            "note": "Captured immediately after env.step and before post-step sanitization or slot maintenance.",
        }

        path = NEGATIVE_SPEED_FIRST_TRANSITION_PATH
        try:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            # Exclusive creation ensures later incidents cannot overwrite the first report.
            with open(path, "x", encoding="utf-8") as log_file:
                log_file.write(json.dumps(report, ensure_ascii=False, indent=2, default=str, allow_nan=True))
                log_file.write("\n")
            print("[FIRST NEGATIVE TRAFFIC SPEED CAPTURED]", f"path={path}",
                  f"incident_count={len(incidents)}")
        except FileExistsError:
            pass
        except (OSError, TypeError, ValueError) as exc:
            print("[NEGATIVE SPEED DIAGNOSTIC WRITE FAILED]", f"path={path}", f"error={exc}")


        # Also write to the existing JSONL diagnostic stream, regardless of whether
        # the first-incident text file already exists.
        report_fields = dict(report)
        report_fields.pop("event", None)
        write_diagnostic_event("negative_managed_traffic_speed_observed", self, **report_fields)


    def step(self, action, sampled_action=None, safety_info=None):
        """Execute one policy action over the configured simulator substeps.

        The policy chooses KEEP or CHANGE and selects a physically adjacent target.
        No TTC/EDM safety shield, speed controller, or action override is applied.
        """
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action.size != 2:
            raise ValueError(f"Expected hybrid action [acceleration, lane_action], got {action.shape}")
        incoming_action = action.copy()

        # Pre-action traffic context: descriptive only, never an action veto.
        edm_pre_action_metrics = self._min_ttc_by_lane()
        edm_pre_action = self._edm_interpretation_by_lane(edm_pre_action_metrics)
        lane_before_action = int(self.env.unwrapped.vehicle.lane_index[2])

        # Pass the sampled policy action through unchanged.
        action = incoming_action.copy()
        safety_info = dict(safety_info or {})
        safety_info["simulator_input_action"] = incoming_action.copy()
        safety_info["executed_high_level_action"] = action.copy()

        base_env = self.env.unwrapped
        ego = base_env.vehicle
        source_lane_id = int(ego.lane_index[2])
        acceleration = float(np.clip(action[0], -1.0, 1.0))
        lane_action_id = int(np.clip(np.rint(action[1]), 0, 1))
        lane_name = ("KEEP", "CHANGE")[lane_action_id]
        requested_target_lane_id = int(safety_info.get("executed_target_lane_id", safety_info.get("requested_target_lane_id", source_lane_id)))

        lane_changed = False
        lane_rejection_reason = safety_info.get("lane_change_rejection_reason", "none")
        if lane_action_id == 1 and requested_target_lane_id != source_lane_id:
            if not safety_info.get("lane_change_blocked", False):
                try:
                    source_lane_index = tuple(ego.lane_index)
                    source_lane = base_env.road.network.get_lane(source_lane_index)
                    longitudinal, _ = source_lane.local_coordinates(
                        np.asarray(ego.position, dtype=float)
                    )
                    speed_before_lateral_snap = float(ego.speed)
                    target_lane_index = (
                        source_lane_index[0], source_lane_index[1], int(requested_target_lane_id)
                    )
                    target_lane = base_env.road.network.get_lane(target_lane_index)

                    # Split the maneuver into independent dimensions:
                    #   * longitudinal: preserve s and speed exactly at the instant
                    #     of the lane decision; normal vehicle physics integrates
                    #     acceleration and forward motion in env.step() below.
                    #   * lateral: snap directly to the target lane centre now;
                    #     there is no lateral interpolation or maneuver duration.
                    # This changes the ego's lane occupancy before native physics,
                    # so the normal collision geometry sees the destination lane.
                    target_position = np.asarray(
                        target_lane.position(longitudinal, 0.0), dtype=float
                    )
                    target_heading = float(target_lane.heading_at(longitudinal))
                    ego.position = target_position
                    ego.heading = target_heading
                    ego.lane_index = tuple(target_lane_index)

                    # Verify that the lateral snap did not introduce a longitudinal
                    # jump or alter speed. The subsequent env.step() is responsible
                    # for all normal longitudinal integration.
                    target_longitudinal_after_snap, target_lateral_after_snap = (
                        target_lane.local_coordinates(np.asarray(ego.position, dtype=float))
                    )
                    longitudinal_snap_error_m = float(
                        target_longitudinal_after_snap - longitudinal
                    )
                    speed_snap_error_mps = float(ego.speed) - speed_before_lateral_snap
                    if abs(longitudinal_snap_error_m) > 1e-6 or abs(speed_snap_error_mps) > 1e-9:
                        raise RuntimeError(
                            "Instantaneous lateral lane-change altered longitudinal "
                            f"state: ds={longitudinal_snap_error_m:.9g}m, "
                            f"dV={speed_snap_error_mps:.9g}m/s"
                        )

                    # ControlledVehicle implementations may also maintain an
                    # internal target_lane_index. Synchronize it when present so
                    # the next native vehicle update cannot follow a stale target.
                    if hasattr(ego, "target_lane_index"):
                        ego.target_lane_index = tuple(target_lane_index)

                    self.target_lane_index = tuple(target_lane_index)
                    self.target_lane = target_lane
                    self._lane_change_active = False
                    self._lane_change_source_index = None
                    self._lane_change_started_step = None
                    self._lane_change_stable_steps = 0
                    self._lane_change_cooldown = 0
                    self._active_lane_maneuver_id = None
                    self._active_lane_request_trace_id = None
                    lane_changed = True
                    stats = getattr(self, "_lane_change_stats", None)
                    if stats is not None:
                        stats["completed"] = int(stats.get("completed", 0)) + 1
                        direction = "LEFT" if requested_target_lane_id > source_lane_id else "RIGHT"
                        stats["completed_" + direction] = int(stats.get("completed_" + direction, 0)) + 1
                    write_diagnostic_event(
                        "instant_lane_change", self,
                        source_lane=source_lane_id,
                        target_lane=int(requested_target_lane_id),
                        direction="LEFT" if requested_target_lane_id > source_lane_id else "RIGHT",
                        outcome="COMPLETED_INSTANTLY",
                        longitudinal_position=float(longitudinal),
                        longitudinal_snap_error_m=float(longitudinal_snap_error_m),
                        lateral_position_after_snap_m=float(target_lateral_after_snap),
                        speed_before_lateral_snap_mps=float(speed_before_lateral_snap),
                        speed_snap_error_mps=float(speed_snap_error_mps),
                        lateral_transition="instantaneous",
                        longitudinal_dynamics="normal_simulator_integration",
                        request_id=safety_info.get("lane_request_trace_id"),
                    )
                except (KeyError, IndexError, TypeError, ValueError) as exc:
                    lane_action_id = 0
                    lane_name = "KEEP"
                    action[1] = 0.0
                    lane_rejection_reason = "instant_target_lane_error:" + str(exc)
                    safety_info["lane_change_rejection_reason"] = lane_rejection_reason
                    safety_info["lane_change_blocked"] = True
                    print("[INSTANT LANE CHANGE ERROR]", lane_rejection_reason)
            else:
                lane_action_id = 0
                lane_name = "KEEP"
                action[1] = 0.0
        elif lane_action_id in (1, 2):
            # A lane-change action without a selected safe target fails closed.
            lane_action_id = 0
            lane_name = "KEEP"
            action[1] = 0.0
            lane_rejection_reason = "change_action_missing_safe_target"
            safety_info["lane_change_rejection_reason"] = lane_rejection_reason
            safety_info["lane_change_blocked"] = True

        # Do not replace the policy's acceleration with a hand-designed
        # speed-match/emergency-braking action. The simulator's vehicle dynamics
        # and action bounds determine the resulting motion.
        acceleration = float(np.clip(acceleration, -1.0, 1.0))
        speed_before = float(ego.speed)
        lane_before_env_update = int(ego.lane_index[2])
        position_before_env_update = np.asarray(ego.position, dtype=np.float64).copy()
        policy_dt = 1.0 / float(base_env.config["policy_frequency"])
        # Steering is deliberately zero: lateral lane occupancy was already
        # changed instantaneously above. Keep the learned acceleration untouched
        # so longitudinal motion follows the ordinary HighwayEnv dynamics.
        physical_action = np.asarray([acceleration, 0.0], dtype=np.float32)

        # Sanitize the complete background population before the native update,
        # then again immediately after it. The post-update pass is essential
        # because highway-env may integrate a traffic vehicle into a negative speed during
        # this very update; slot maintenance and safety evaluation must never see
        # that invalid value.
        self._sanitize_all_traffic_speeds("pre_env_step")
        traffic_speeds_before = self._snapshot_managed_traffic_slots()
        # Preserve the exact collision-proximate scene before native physics can
        # alter/remove a vehicle and make its TTC appear to reset to infinity.
        edm_pre_env_step_metrics = self._min_ttc_by_lane()
        edm_pre_env_step = self._edm_interpretation_by_lane(edm_pre_env_step_metrics)
        vehicles_pre_env_step = snapshot_simulator_vehicles(self)
        crashed_before_step = bool(getattr(ego, "crashed", False))
        obs, env_reward, native_terminated, truncated, env_info = self.env.step(physical_action)
        # Preserve the post-physics collision scene before sanitization and
        # traffic maintenance can remove the crashed background vehicle.
        post_native_collision_snapshot = (
            snapshot_simulator_vehicles(self)
            if bool(getattr(base_env.vehicle, "crashed", False))
            else None
        )
        # This check must run BEFORE post-step sanitization: it records the first
        # negative value and the vehicle's action/kinematics before any clamp or
        # slot replacement can obscure the cause.
        traffic_speeds_after = self._snapshot_managed_traffic_slots()
        self._record_first_negative_speed_transition(
            traffic_speeds_before, traffic_speeds_after, physical_action, env_info
        )
        self._sanitize_all_traffic_speeds("post_env_step")
        ego_after = base_env.vehicle
        speed_after = float(ego_after.speed)
        lane_after_env_update = int(ego_after.lane_index[2])
        position_after_env_update = np.asarray(ego_after.position, dtype=np.float64).copy()

        # Collision is an episode-terminal event in this experiment. Count the
        # onset once, preserve the native crashed state, and stop immediately;
        # there are no post-collision overlap transitions in the RL trajectory.
        raw_collision_contact = bool(getattr(ego_after, "crashed", False))
        collision_contact_was_active = bool(
            getattr(self, "_collision_contact_active", False)
        )
        collision = bool(raw_collision_contact and not collision_contact_was_active)
        collision_contact_continuing = bool(
            raw_collision_contact and collision_contact_was_active
        )
        self._collision_contact_active = raw_collision_contact
        ego_crashed_after_step = raw_collision_contact
        # Also terminate on the observed crash flag in case a particular
        # highway-env version does not propagate it through native_terminated.
        effective_terminated = bool(native_terminated or raw_collision_contact)

        if lane_changed and lane_after_env_update != int(requested_target_lane_id):
            print(
                "[INSTANT LANE STATE WARNING]",
                f"expected_target_lane={int(requested_target_lane_id)}",
                f"lane_after_env_update={lane_after_env_update}",
                f"position_before_env_update={position_before_env_update.tolist()}",
                f"position_after_env_update={position_after_env_update.tolist()}",
                "reason=underlying_env_did_not_preserve_instantaneous_lane_transition",
            )
            write_diagnostic_event(
                "instant_lane_state_mismatch", self,
                source_lane=int(source_lane_id),
                requested_target_lane=int(requested_target_lane_id),
                lane_before_env_update=int(lane_before_env_update),
                lane_after_env_update=int(lane_after_env_update),
                position_before_env_update=position_before_env_update.tolist(),
                position_after_env_update=position_after_env_update.tolist(),
                speed_before_env_update=float(speed_before),
                speed_after_env_update=float(speed_after),
            )

        if collision:
            print("[COLLISION EGO][INSTANT MODE]",
                  f"position={np.asarray(ego_after.position, dtype=float).tolist()}",
                  f"lane={int(ego_after.lane_index[2])}",
                  f"speed={speed_after:.3f}")

        self.step_count += 1
        # Population maintenance runs after each 10 Hz Road.step(), rather
        # than once per 5 Hz policy decision.
        obs = base_env.observation_type.observe()
        next_state = self._encode_state(obs)
        self._assert_continuous_traffic_invariant("instant_step")

        # Instantaneous post-step TTC/GAP diagnostics only.
        edm_post_step = self._edm_interpretation_by_lane(self._min_ttc_by_lane())

        info = dict(env_info or {})
        info.update({
            "safety_violation": collision,
            "collision": collision,
            # "terminated" is the effective RL terminal flag. Native collision
            # termination is retained separately for auditability.
            "terminated": bool(effective_terminated),
            "native_terminated": bool(native_terminated),
            "collision_event": bool(collision),
            "collision_event_onset": bool(collision),
            "collision_contact_active": bool(raw_collision_contact),
            "collision_contact_continuing": bool(collision_contact_continuing),
            "collision_contact_was_active": bool(collision_contact_was_active),
            "ego_crashed_after_step": bool(ego_crashed_after_step),
            "crashed_before_step": bool(crashed_before_step),
            "collision_continuation_enabled": False,
            "collision_terminates_episode": bool(raw_collision_contact),
            # Present only on collision transitions. Captured immediately after
            # native physics and before collided traffic is removed/recycled.
            "collision_vehicle_snapshot_after_native_step": post_native_collision_snapshot,
            "truncated": bool(truncated),
            "env_reward": float(env_reward),
            "lane_action_id": lane_action_id,
            "lane_action_index": lane_action_id,
            "lane_action_delta": (int(requested_target_lane_id - source_lane_id) if lane_changed else 0),
            "lane_action_name": lane_name,
            "current_lane_id": source_lane_id,
            "requested_target_lane_id": requested_target_lane_id,
            "accepted_target_lane_id": int(ego_after.lane_index[2]),
            "lane_before_env_update": int(lane_before_env_update),
            "lane_after_env_update": int(lane_after_env_update),
            "position_before_env_update": position_before_env_update.copy(),
            "position_after_env_update": position_after_env_update.copy(),
            "lane_change_completed_instantly": bool(lane_changed),
            "one_env_update_per_policy_action": bool(SIMULATION_SUBSTEPS_PER_POLICY == 1),
            "simulator_updates_per_policy_action": int(SIMULATION_SUBSTEPS_PER_POLICY),
            "traffic_update_frequency_hz": int(TRAFFIC_UPDATE_FREQUENCY_HZ),
            "traffic_update_step_duration_s": float(TRAFFIC_UPDATE_DT_S),
            "simulation_step_duration_s": float(SIMULATION_STEP_DURATION_S),
            "policy_step_duration_s": float(POLICY_STEP_DURATION_S),
            "lane_change_rejection_reason": lane_rejection_reason,
            "sampled_policy_action": (np.asarray(sampled_action, dtype=np.float32).copy()
                                      if sampled_action is not None else incoming_action.copy()),
            "policy_action": np.asarray([acceleration, lane_action_id], dtype=np.float32),
            "executed_policy_action": np.asarray([acceleration, lane_action_id], dtype=np.float32),
            "executed_action": physical_action.copy(),
            "executed_acceleration": float(acceleration),
            "executed_steering": 0.0,
            "policy_action_context": safety_info,
            "instant_lane_change_mode": bool(INSTANT_LANE_CHANGE_MODE),
            "lateral_transition_mode": "instantaneous",
            "longitudinal_motion_mode": "normal_acceleration_dynamics",
            "observed_acceleration": (speed_after - speed_before) / policy_dt,
            "edm_pre_action_by_lane": edm_pre_action,
            "edm_pre_env_step_by_lane": edm_pre_env_step,
            "edm_post_step_by_lane": edm_post_step,
            "edm_role": "instantaneous_ttc_and_bumper_gap_features_shared_by_actor_and_critic",
            "edm_action_intervention": False,
            "lane_before_action": int(lane_before_action),
            "vehicles_pre_env_step": vehicles_pre_env_step,
            "collision_snapshot_source": "pre_env_step_before_collision_processing",
        })
        self.state = next_state
        return next_state.copy(), float(env_reward), bool(effective_terminated or truncated), info

    def get_lane_information(self):
        base_env = self.env.unwrapped
        ego = base_env.vehicle
        road_network = base_env.road.network
        lane_index = road_network.get_closest_lane_index(
            ego.position,
            ego.heading,
        )
        lane = road_network.get_lane(lane_index)
        _, lateral_position = lane.local_coordinates(ego.position)
        return {
            "on_road": bool(ego.on_road),
            "lane_deviation": abs(float(lateral_position)),
            "lane_index": lane_index,
        }



    def close(self):
        self.env.close()






# ---------------------------------------------------------------------------
# ADT background traffic ported from U_Challenge.py.
# Instantaneous EDM features are now supplied separately to the Critic; the
# Actor state contains only vehicle kinematics and non-EDM context.
# ---------------------------------------------------------------------------


class ContinuousTrafficVehicle(Vehicle):
    """Background vehicle with an ADT profile and bounded longitudinal control."""

    def act(self):
        manager = getattr(self, "_arood_traffic_manager", None)
        if manager is None:
            acceleration = 0.0
        else:
            acceleration = manager.adt_vehicle_acceleration(self)

        # Individual ordinary acceleration varies slightly by vehicle, but no
        # background vehicle can exceed the agreed +3.0 m/s^2 cap. The lower
        # emergency bound is used only when the controller identifies an
        # imminent closing conflict or a rare unstable-driver event.
        max_acceleration = IDM_MAX_ACCEL_MPS2
        self.action = {
            "steering": 0.0,
            "acceleration": float(np.clip(
                acceleration, -ADT_EMERGENCY_BRAKING_MPS2, max_acceleration
            )),
        }


# ---------------------------------------------------------------------------
# 3. Continuous traffic population and boundary management
# ---------------------------------------------------------------------------

_ORIGINAL_ROAD_LONGITUDINAL_POSITION = HighwaySimulator._road_longitudinal_position
_ORIGINAL_STATE_ENCODER = HighwaySimulator._encode_state


def _road_s(self, vehicle):
    return float(_ORIGINAL_ROAD_LONGITUDINAL_POSITION(self, vehicle))


def _traffic_in_lane(self, lane_id, exclude=None):
    road = self.env.unwrapped.road
    result = []
    for vehicle in list(road.vehicles):
        if vehicle is exclude:
            continue
        try:
            if int(vehicle.lane_index[2]) == int(lane_id):
                result.append(vehicle)
        except (AttributeError, TypeError, IndexError, ValueError):
            continue
    return result


def _idm_acceleration(self, vehicle):
    """IDM acceleration using the nearest preceding vehicle in the same lane."""
    ego_s = _road_s(self, vehicle)
    lane_id = int(vehicle.lane_index[2])
    speed = max(0.0, float(vehicle.speed))
    desired_speed = float(getattr(vehicle, "_arood_desired_speed", SPEED_LIMIT_MPS))
    role_speed_max = (
        TRAFFIC_REAR_MAX_SPEED_MPS
        if getattr(vehicle, "_arood_traffic_role", "front") == "rear"
        else TRAFFIC_MAX_SPEED_MPS
    )
    desired_speed = max(TRAFFIC_MIN_SPEED_MPS, min(desired_speed, role_speed_max))

    front = None
    front_gap = float("inf")
    for other in _traffic_in_lane(self, lane_id, exclude=vehicle):
        gap_center = _road_s(self, other) - ego_s
        if gap_center <= 0.0:
            continue
        bumper_gap = _longitudinal_bumper_gap(gap_center)
        if bumper_gap < front_gap:
            front_gap = bumper_gap
            front = other

    free_road_term = (speed / max(desired_speed, 1e-3)) ** IDM_ACCEL_EXPONENT
    if front is None or not np.isfinite(front_gap):
        return IDM_MAX_ACCEL_MPS2 * (1.0 - free_road_term)

    gap = max(front_gap, 0.5)
    front_speed = max(0.0, float(front.speed))
    closing_speed = speed - front_speed
    max_accel = IDM_MAX_ACCEL_MPS2
    comfortable_braking = IDM_COMFORTABLE_BRAKING_MPS2
    root = math.sqrt(max_accel * comfortable_braking)
    dynamic_gap = (
        speed * IDM_TIME_HEADWAY_S
        + speed * closing_speed / max(2.0 * root, 1e-3)
    )
    desired_gap = IDM_MIN_GAP_M + max(0.0, dynamic_gap)
    interaction_term = (desired_gap / gap) ** 2
    acceleration = max_accel * (
        1.0 - free_road_term - interaction_term
    )
    return float(np.clip(
        acceleration, -comfortable_braking, max_accel
    ))


def _spawn_traffic_vehicle(self, lane_id, longitudinal, speed, traffic_role="front"):
    road = self.env.unwrapped.road
    lane_index = self._lane_index_for_id(int(lane_id))
    if traffic_role not in ("front", "rear"):
        raise ValueError(f"Unknown traffic role: {traffic_role}")
    role_speed_max = (
        TRAFFIC_REAR_MAX_SPEED_MPS if traffic_role == "rear"
        else TRAFFIC_MAX_SPEED_MPS
    )
    speed = float(np.clip(speed, TRAFFIC_MIN_SPEED_MPS, role_speed_max))
    vehicle = ContinuousTrafficVehicle.make_on_lane(
        road, lane_index, longitudinal=float(longitudinal), speed=speed
    )
    vehicle.LENGTH = VEHICLE_LENGTH_M
    vehicle._arood_traffic_manager = self
    profile_names = [item[0] for item in ADT_PROFILE_MIX]
    profile_weights = [item[1] for item in ADT_PROFILE_MIX]
    vehicle._arood_adt_profile = random.choices(
        profile_names, weights=profile_weights, k=1
    )[0]
    profile = vehicle._arood_adt_profile
    headway = PROFILE_IDM_HEADWAY_S[profile]
    min_gap = PROFILE_IDM_MIN_GAP_M[profile]
    desired_ranges = (
        PROFILE_REAR_DESIRED_SPEED_RANGES_MPS
        if traffic_role == "rear" else PROFILE_DESIRED_SPEED_RANGES_MPS
    )
    desired_low, desired_high = desired_ranges[profile]
    vehicle._arood_idm_headway_s = headway
    vehicle._arood_idm_min_gap_m = min_gap
    sampled_desired_speed = random.uniform(desired_low, desired_high)
    sampled_desired_speed += random.uniform(
        -ADT_SPEED_VARIATION_MPS, ADT_SPEED_VARIATION_MPS
    )
    vehicle._arood_traffic_role = traffic_role
    vehicle._arood_desired_speed = float(np.clip(
        sampled_desired_speed, TRAFFIC_MIN_SPEED_MPS, role_speed_max
    ))
    # Avoid spawning a vehicle with a large artificial speed mismatch relative
    # to its own desired speed. The simulator integration guard also enforces
    # TRAFFIC_MIN_SPEED_MPS as a hard floor while the vehicle is not crashed.
    initial_speed_low = max(
        TRAFFIC_MIN_SPEED_MPS, vehicle._arood_desired_speed - 4.0
    )
    initial_speed_high = min(
        role_speed_max, vehicle._arood_desired_speed + 4.0
    )
    vehicle.speed = float(np.clip(speed, initial_speed_low, initial_speed_high))
    vehicle._arood_lane_change_cooldown = 0
    vehicle._arood_brake_steps_remaining = 0
    vehicle._arood_traffic_uid = f"traffic-{time.time_ns()}-{random.randrange(1_000_000)}"
    vehicle.MAX_SPEED = role_speed_max
    road.vehicles.append(vehicle)
    return vehicle


def _safe_spawn_position(self, lane_id, longitudinal, minimum_gap, enforce_cross_lane_stagger=True):
    ego = self.env.unwrapped.vehicle
    ego_s = _road_s(self, ego)
    # Keep an insertion buffer around ego in every lane, not only the
    # currently occupied lane, so an adjacent-lane vehicle cannot begin
    # immediately alongside ego and create an artificial lane-change hazard.
    ego_bumper_gap = _longitudinal_bumper_gap(longitudinal - ego_s)
    if ego_bumper_gap < minimum_gap:
        return False
    for other in list(self.env.unwrapped.road.vehicles):
        if other is ego:
            continue
        try:
            other_s = _road_s(self, other)
            other_lane_id = int(other.lane_index[2])
        except (AttributeError, TypeError, ValueError, IndexError):
            continue
        if other_lane_id == int(lane_id):
            gap = _longitudinal_bumper_gap(other_s - longitudinal)
            if gap < minimum_gap:
                return False
        elif (
            enforce_cross_lane_stagger
            and abs(other_s - float(longitudinal)) < TRAFFIC_CROSS_LANE_STAGGER_MIN_M
        ):
            # Initial traffic is explicitly staggered. Boundary replacement
            # prioritizes restoring lane coverage and uses a broad random
            # spawn interval instead of imposing a rigid cross-lane barrier.
            return False
    return True


def _initialize_continuous_traffic(self):
    """Create staggered front queues with two slower front vehicles per lane.

    Subsequent physical-step maintenance restores a two-vehicle front queue
    only in lanes that fall below the target. No rear vehicles are spawned;
    overtaken front vehicles naturally populate rear observation slots.
    """
    env = self.env.unwrapped
    ego = env.vehicle
    env.road.vehicles = [ego]
    ego_s = _road_s(self, ego)

    lane_base_offsets = {0: 300.0, 1: 500.0, 2: 700.0}
    spawned = 0
    for lane_id in range(NUM_LANES):
        for queue_index in range(TRAFFIC_INITIAL_FRONT_VEHICLES_PER_LANE):
            offset = lane_base_offsets[lane_id] + 280.0 * queue_index
            longitudinal = ego_s + offset + random.uniform(-12.0, 12.0)
            if not _safe_spawn_position(
                self, lane_id, longitudinal, MIN_INITIAL_GAP_M
            ):
                longitudinal = ego_s + offset
            if not _safe_spawn_position(
                self, lane_id, longitudinal, MIN_INITIAL_GAP_M
            ):
                raise RuntimeError(
                    "Could not initialize staggered overtaking traffic: "
                    f"lane={lane_id}, offset={offset:.1f}m"
                )
            speed = random.uniform(TRAFFIC_MIN_SPEED_MPS, TRAFFIC_MAX_SPEED_MPS)
            _spawn_traffic_vehicle(self, lane_id, longitudinal, speed, traffic_role="front")
            spawned += 1

    # Current experiment intentionally starts without rear traffic.
    # Rear slots become populated naturally as the ego overtakes front cars.

    self._traffic_spawn_count = spawned
    self._traffic_removal_count = 0
    self._traffic_pending_replacements_by_side = {"front": 0, "rear": 0}
    self._adt_background_lane_change_count = 0
    self._adt_slot_replacement_count = 0
    self._adt_slot_observation_count = 0
    self._adt_last_slot_uids = None
    self._adt_profile_counts = {
        name: sum(getattr(v, "_arood_adt_profile", "normal") == name
                  for v in env.road.vehicles if v is not ego)
        for name, _ in ADT_PROFILE_MIX
    }
    front_coverage = {
        lane_id: sum(
            _road_s(self, v) > ego_s and int(v.lane_index[2]) == lane_id
            for v in env.road.vehicles if v is not ego
        )
        for lane_id in range(NUM_LANES)
    }
    if any(
        count < TRAFFIC_MIN_FRONT_VEHICLES_PER_LANE
        for count in front_coverage.values()
    ):
        raise RuntimeError(f"Initial front-vehicle coverage failed: {front_coverage}")
    print(
        "[OVERTAKING TRAFFIC INITIALIZED]",
        f"vehicles={spawned}",
        f"front_vehicles_per_lane={front_coverage}",
        f"front_speed_range={TRAFFIC_MIN_SPEED_MPS:.0f}-{TRAFFIC_MAX_SPEED_MPS:.0f}m/s",
        "initial_rear_vehicles_per_lane=0; rear_replenishment=disabled",
        f"ego_target_speed={SPEED_LIMIT_MPS:.0f}m/s",
        f"profiles={self._adt_profile_counts}",
        f"reference=+{TRAFFIC_REFERENCE_FRONT_M:.0f}/-{TRAFFIC_REFERENCE_REAR_M:.0f}m",
        "population_cap=none; layout=staggered front queues",
    )


def _adt_vehicle_acceleration(self, vehicle):
    """Profile-conditioned IDM with a restart rule and rare emergency braking."""
    profile = getattr(vehicle, "_arood_adt_profile", "normal")
    speed = max(0.0, float(vehicle.speed))
    desired_speed = float(getattr(vehicle, "_arood_desired_speed", SPEED_LIMIT_MPS))
    role_speed_max = (
        TRAFFIC_REAR_MAX_SPEED_MPS
        if getattr(vehicle, "_arood_traffic_role", "front") == "rear"
        else TRAFFIC_MAX_SPEED_MPS
    )
    desired_speed = float(np.clip(
        desired_speed, TRAFFIC_MIN_SPEED_MPS, role_speed_max
    ))
    lane_id = int(vehicle.lane_index[2])
    vehicle_s = _road_s(self, vehicle)
    front = None
    front_gap = float("inf")
    for other in _traffic_in_lane(self, lane_id, exclude=vehicle):
        delta = _road_s(self, other) - vehicle_s
        if delta <= 0.0:
            continue
        gap = _longitudinal_bumper_gap(delta)
        if gap < front_gap:
            front, front_gap = other, gap

    max_accel = IDM_MAX_ACCEL_MPS2
    comfortable_braking = IDM_COMFORTABLE_BRAKING_MPS2
    headway = float(getattr(vehicle, "_arood_idm_headway_s", IDM_TIME_HEADWAY_S))
    min_gap = float(getattr(vehicle, "_arood_idm_min_gap_m", IDM_MIN_GAP_M))
    free_term = (speed / max(desired_speed, 1e-3)) ** IDM_ACCEL_EXPONENT
    closing_speed = 0.0
    emergency_braking = False

    if front is None or not np.isfinite(front_gap):
        acceleration = max_accel * (1.0 - free_term)
    else:
        gap = max(front_gap, 0.5)
        front_speed = max(0.0, float(front.speed))
        closing_speed = speed - front_speed
        root = math.sqrt(max_accel * comfortable_braking)
        dynamic_gap = (
            speed * headway
            + speed * closing_speed / max(2.0 * root, 1e-3)
        )
        desired_gap = min_gap + max(0.0, dynamic_gap)
        acceleration = max_accel * (
            1.0 - free_term - (desired_gap / gap) ** 2
        )

        closing_ttc = (
            gap / closing_speed if closing_speed > 1e-6 else float("inf")
        )
        emergency_braking = bool(
            closing_speed > 0.5
            and (
                closing_ttc < 1.5
                or gap < max(3.5, 0.75 * min_gap)
            )
        )

        # Restart a stopped vehicle once its leader has cleared enough space.
        if speed < 0.5 and gap > max(12.0, min_gap + 8.0):
            acceleration = max(acceleration, min(1.5, max_accel))

    dt = 1.0 / max(1.0, float(simulation_frequency))
    if profile == "unstable":
        remaining = int(getattr(vehicle, "_arood_brake_steps_remaining", 0))
        if remaining > 0:
            vehicle._arood_brake_steps_remaining = remaining - 1
            acceleration = min(acceleration, ADT_SUDDEN_BRAKE_ACCEL_MPS2)
            emergency_braking = True
        elif random.random() < ADT_SUDDEN_BRAKE_EVENT_RATE_PER_S * dt:
            vehicle._arood_brake_steps_remaining = max(
                1, int(round(ADT_SUDDEN_BRAKE_DURATION_S / dt))
            )
            acceleration = min(acceleration, ADT_SUDDEN_BRAKE_ACCEL_MPS2)
            emergency_braking = True
        elif random.random() < ADT_UNSTABLE_ACCEL_EVENT_RATE_PER_S * dt:
            acceleration = max(acceleration, ADT_UNSTABLE_ACCEL_PULSE_MPS2)

    self.adt_try_lane_change(vehicle)
    vehicle._arood_emergency_brake_active = bool(emergency_braking)
    lower_bound = (
        -ADT_EMERGENCY_BRAKING_MPS2
        if emergency_braking else -comfortable_braking
    )
    return float(np.clip(acceleration, lower_bound, max_accel))


def _adt_try_lane_change(self, vehicle):
    """Occasional independent lane changes with explicit collision-avoidance gaps."""
    profile = getattr(vehicle, "_arood_adt_profile", "normal")
    cooldown = int(getattr(vehicle, "_arood_lane_change_cooldown", 0))
    if cooldown > 0:
        vehicle._arood_lane_change_cooldown = cooldown - 1
        return False

    current_lane = int(vehicle.lane_index[2])
    current_s = _road_s(self, vehicle)
    current_front = None
    current_front_gap = float("inf")
    for other in _traffic_in_lane(self, current_lane, exclude=vehicle):
        delta = _road_s(self, other) - current_s
        if delta <= 0.0:
            continue
        gap = _longitudinal_bumper_gap(delta)
        if gap < current_front_gap:
            current_front, current_front_gap = other, gap

    dt = 1.0 / max(1.0, float(simulation_frequency))
    rate = PROFILE_LANE_CHANGE_RATE_PER_S.get(profile, 0.0)
    should_consider = (
        current_front is not None
        and current_front_gap < ADT_LANE_CHANGE_TRIGGER_GAP_M
        and float(current_front.speed) + ADT_LANE_CHANGE_IMPROVEMENT_MPS
            < float(vehicle.speed)
    )
    if not should_consider or random.random() >= rate * dt:
        return False

    start_node, end_node, _ = vehicle.lane_index
    candidates = []
    for target_lane in (current_lane - 1, current_lane + 1):
        if target_lane not in range(NUM_LANES):
            continue
        front, rear = None, None
        front_gap, rear_gap = float("inf"), float("inf")
        parallel_blocked = False
        for other in _traffic_in_lane(self, target_lane, exclude=vehicle):
            delta = _road_s(self, other) - current_s
            # Keep background traffic longitudinally staggered when changing
            # lanes; do not create an artificial side-by-side blocking pair.
            if abs(delta) < TRAFFIC_CROSS_LANE_STAGGER_MIN_M:
                parallel_blocked = True
                continue
            bumper_gap = _longitudinal_bumper_gap(delta)
            if delta > 0.0 and bumper_gap < front_gap:
                front, front_gap = other, bumper_gap
            elif delta < 0.0 and bumper_gap < rear_gap:
                rear, rear_gap = other, bumper_gap

        front_ttc = float("inf")
        rear_ttc = float("inf")
        if front is not None and float(vehicle.speed) > float(front.speed):
            front_ttc = max(front_gap, 0.0) / max(
                float(vehicle.speed) - float(front.speed), 1e-6
            )
        if rear is not None and float(rear.speed) > float(vehicle.speed):
            rear_ttc = max(rear_gap, 0.0) / max(
                float(rear.speed) - float(vehicle.speed), 1e-6
            )
        if parallel_blocked:
            continue
        if front_gap < ADT_LANE_CHANGE_FRONT_GAP_M:
            continue
        if rear_gap < ADT_LANE_CHANGE_REAR_GAP_M:
            continue
        if front_ttc < ADT_LANE_CHANGE_FRONT_TTC_S:
            continue
        if rear_ttc < ADT_LANE_CHANGE_REAR_TTC_S:
            continue
        front_speed = float(front.speed) if front is not None else SPEED_LIMIT_MPS
        candidates.append((front_speed, target_lane))
    if not candidates:
        return False

    candidates.sort(reverse=True)
    best_front_speed, target_lane = candidates[0]
    if best_front_speed < float(current_front.speed) + ADT_LANE_CHANGE_IMPROVEMENT_MPS:
        return False

    # Apply a discrete background-traffic lane transition. The target lane's
    # own geometry is used, preserving the road coordinate and heading.
    target_lane_index = (start_node, end_node, int(target_lane))
    lane = self.env.unwrapped.road.network.get_lane(target_lane_index)
    vehicle.lane_index = target_lane_index
    vehicle.position = np.asarray(lane.position(current_s, 0.0), dtype=float)
    vehicle.heading = float(lane.heading_at(current_s))
    vehicle._arood_lane_change_cooldown = int(round(
        ADT_LANE_CHANGE_COOLDOWN_S * simulation_frequency
    ))
    self._adt_background_lane_change_count = int(
        getattr(self, "_adt_background_lane_change_count", 0)
    ) + 1
    return True


def _adt_slot_diagnostics(self, slots):
    """Count identity changes in the six slots, considering only the reference window."""
    current = {}
    ego = self.env.unwrapped.vehicle
    ego_s = _road_s(self, ego)
    for lane_id in range(NUM_LANES):
        for side in ("front", "rear"):
            candidates = []
            for vehicle in list(self.env.unwrapped.road.vehicles):
                if vehicle is ego or int(vehicle.lane_index[2]) != lane_id:
                    continue
                delta = _road_s(self, vehicle) - ego_s
                if delta > TRAFFIC_REFERENCE_FRONT_M or delta < -TRAFFIC_REFERENCE_REAR_M:
                    continue
                if (side == "front" and delta > 0.0) or (side == "rear" and delta < 0.0):
                    candidates.append((abs(delta), getattr(
                        vehicle, "_arood_traffic_uid", str(id(vehicle))
                    )))
            candidates.sort(key=lambda item: item[0])
            current[f"lane{lane_id}_{side}"] = candidates[0][1] if candidates else None

    previous = getattr(self, "_adt_last_slot_uids", None)
    if previous is not None:
        self._adt_slot_replacement_count += sum(
            previous.get(key) != current.get(key) for key in current
        )
    self._adt_slot_observation_count += 1
    self._adt_last_slot_uids = current


def _spawn_boundary_replacement(self, side, lane_id=None):
    """Spawn a slower front vehicle at the distant front reference boundary.

    Rear-side spawning is intentionally disabled in the current experiment.
    Rear observation slots are populated naturally by front vehicles after
    the ego overtakes them.
    """
    if side != "front":
        return False

    ego = self.env.unwrapped.vehicle
    road = self.env.unwrapped.road
    ego_s = _road_s(self, ego)

    # A caller repairing a specific lane must never place its replacement
    # into another lane. If no lane is supplied, choose the least-populated
    # front lane as a defensive fallback.
    front_counts = {lane: 0 for lane in range(NUM_LANES)}
    for vehicle in road.vehicles:
        if vehicle is ego:
            continue
        try:
            lane = int(vehicle.lane_index[2])
            delta = _road_s(self, vehicle) - ego_s
            is_slower_front = (
                delta > 0.0
                and float(vehicle.speed) < SPEED_LIMIT_MPS
                and float(getattr(
                    vehicle, "_arood_desired_speed", TRAFFIC_MAX_SPEED_MPS
                )) < SPEED_LIMIT_MPS
                and getattr(vehicle, "_arood_traffic_role", "front") == "front"
                and not bool(getattr(vehicle, "crashed", False))
            )
            if lane in front_counts and is_slower_front:
                front_counts[lane] += 1
        except (AttributeError, TypeError, ValueError, IndexError):
            continue

    if lane_id is None:
        lane_id = min(front_counts, key=lambda lane: (front_counts[lane], lane))
    lane_id = int(lane_id)
    if lane_id not in range(NUM_LANES):
        raise ValueError(f"Invalid front-replacement lane: {lane_id}")

    speed = random.uniform(TRAFFIC_MIN_SPEED_MPS, TRAFFIC_MAX_SPEED_MPS)
    for _attempt in range(BOUNDARY_SPAWN_MAX_ATTEMPTS):
        longitudinal = ego_s + random.uniform(
            TRAFFIC_FRONT_SPAWN_MIN_M, TRAFFIC_FRONT_SPAWN_MAX_M
        )
        if not _safe_spawn_position(
            self, lane_id, longitudinal, MIN_INSERTION_GAP_M,
            enforce_cross_lane_stagger=False,
        ):
            continue
        _spawn_traffic_vehicle(
            self, lane_id, longitudinal, speed, traffic_role="front"
        )
        self._traffic_spawn_count += 1
        return True
    return False


def _maintain_continuous_traffic(self):
    """Maintain the reference window and replenish front queues only.

    Each lane starts with two slower front vehicles. During driving, if a
    lane falls below two eligible front vehicles, replacements are attempted
    specifically in that lane from the distant front boundary. Rear traffic
    is never spawned or replenished; overtaken front vehicles naturally
    populate the rear observation slots.
    """
    road = self.env.unwrapped.road
    ego = self.env.unwrapped.vehicle
    ego_s = _road_s(self, ego)
    kept = [ego]
    removed = 0

    for vehicle in list(road.vehicles):
        if vehicle is ego:
            continue
        if bool(getattr(vehicle, "crashed", False)):
            removed += 1
            print(
                "[ADT COLLISION REMOVAL]",
                f"traffic_uid={getattr(vehicle, '_arood_traffic_uid', str(id(vehicle)))}",
                f"lane={getattr(vehicle, 'lane_index', None)}",
                f"speed_mps={float(getattr(vehicle, 'speed', 0.0)):.3f}",
                "replacement=front-queue-only",
            )
            continue

        try:
            s = _road_s(self, vehicle)
            speed = float(vehicle.speed)
            lane_id = int(vehicle.lane_index[2])
        except (AttributeError, TypeError, ValueError, IndexError):
            removed += 1
            continue

        if not np.isfinite(speed) or speed < TRAFFIC_MIN_SPEED_MPS:
            vehicle.speed = TRAFFIC_MIN_SPEED_MPS
        if lane_id not in range(NUM_LANES):
            removed += 1
            continue

        relative_s = s - ego_s
        if relative_s > TRAFFIC_FRONT_RECYCLE_BOUNDARY_M:
            # The vehicle has left the far-front reference window. Queue
            # replenishment below is based on the actual lane count.
            removed += 1
            continue
        if relative_s < -TRAFFIC_REAR_RECYCLE_BOUNDARY_M:
            # This is normally an overtaken front vehicle. Remove it at the
            # rear boundary without creating a replacement behind the ego.
            removed += 1
            continue
        kept.append(vehicle)

    road.vehicles = kept
    self._traffic_removal_count += removed

    def _front_counts_by_lane():
        counts = {lane: 0 for lane in range(NUM_LANES)}
        current_ego_s = _road_s(self, ego)
        for candidate in road.vehicles:
            if candidate is ego or bool(getattr(candidate, "crashed", False)):
                continue
            try:
                lane = int(candidate.lane_index[2])
                is_slower_front = (
                    _road_s(self, candidate) > current_ego_s
                    and float(candidate.speed) < SPEED_LIMIT_MPS
                    and float(getattr(
                        candidate, "_arood_desired_speed", TRAFFIC_MAX_SPEED_MPS
                    )) < SPEED_LIMIT_MPS
                    and getattr(candidate, "_arood_traffic_role", "front") == "front"
                )
                if lane in counts and is_slower_front:
                    counts[lane] += 1
            except (AttributeError, TypeError, ValueError, IndexError):
                continue
        return counts

    # Restore only the front queue in the lane that actually needs it.
    # Two is the target queue size, not a global population requirement.
    front_counts = _front_counts_by_lane()
    for lane_id in range(NUM_LANES):
        while front_counts[lane_id] < TRAFFIC_MIN_FRONT_VEHICLES_PER_LANE:
            if not _spawn_boundary_replacement(self, "front", lane_id=lane_id):
                break
            front_counts = _front_counts_by_lane()

    # No rear-side pending replacements: rear vehicles arise only by
    # overtaking and are never artificially introduced in this stage.
    self._traffic_pending_replacements_by_side["rear"] = 0
    self._traffic_pending_replacements_by_side["front"] = 0

    return {
        "population": len(road.vehicles) - 1,
        "spawned_total": int(self._traffic_spawn_count),
        "removed_total": int(self._traffic_removal_count),
        "pending_replacements": 0,
        "pending_front_replacements": 0,
        "pending_rear_replacements": 0,
    }


def _assert_continuous_traffic_invariant(self, where):
    road = self.env.unwrapped.road
    ego = self.env.unwrapped.vehicle
    vehicles = [v for v in road.vehicles if v is not ego]
    if any(not np.isfinite(float(v.speed)) or float(v.speed) < 0.0 for v in vehicles):
        raise RuntimeError(f"Invalid background vehicle speed at {where}.")

    offenders = [
        {
            "uid": getattr(v, "_arood_traffic_uid", str(id(v))),
            "speed_mps": float(v.speed),
            "lane": int(v.lane_index[2]),
        }
        for v in vehicles
        if not bool(getattr(v, "crashed", False))
        and (
            float(v.speed) < TRAFFIC_MIN_SPEED_MPS - 1e-6
            or float(v.speed) > TRAFFIC_MAX_SPEED_MPS + 1e-6
        )
    ]
    if offenders:
        raise RuntimeError(
            f"Background traffic violated current-stage speed range at {where}: {offenders}"
        )
    if any(int(v.lane_index[2]) not in range(NUM_LANES) for v in vehicles):
        raise RuntimeError(f"Background vehicle has an invalid lane at {where}.")

    ego_s = _road_s(self, ego)
    for vehicle in vehicles:
        relative_s = _road_s(self, vehicle) - ego_s
        if relative_s > TRAFFIC_FRONT_RECYCLE_BOUNDARY_M + 1e-6:
            raise RuntimeError(f"Vehicle beyond front recycling boundary at {where}.")
        if relative_s < -TRAFFIC_REAR_RECYCLE_BOUNDARY_M - 1e-6:
            raise RuntimeError(f"Vehicle beyond rear recycling boundary at {where}.")
    # Front queue counts are intentionally not a hard invariant. A safe
    # boundary insertion can fail temporarily; maintenance retries on the
    # next physical step rather than crashing the training episode.
    return True


def _sanitize_all_traffic_speeds(self, where):
    for vehicle in list(self.env.unwrapped.road.vehicles):
        if vehicle is self.env.unwrapped.vehicle:
            continue
        speed = float(getattr(vehicle, "speed", 0.0))
        if not bool(getattr(vehicle, "crashed", False)) and (
            not np.isfinite(speed) or speed < TRAFFIC_MIN_SPEED_MPS
        ):
            # Defensive repair for externally altered/restored states. Normal
            # operation is constrained earlier at the Vehicle.step integrator.
            vehicle.speed = TRAFFIC_MIN_SPEED_MPS
        elif not np.isfinite(speed) or speed < 0.0:
            vehicle.speed = 0.0


def _snapshot_all_traffic(self):
    records = []
    ego = self.env.unwrapped.vehicle
    for vehicle in list(self.env.unwrapped.road.vehicles):
        if vehicle is ego:
            continue
        records.append({
            "uid": getattr(vehicle, "_arood_traffic_uid", str(id(vehicle))),
            "lane": int(vehicle.lane_index[2]),
            "s": _road_s(self, vehicle),
            "speed": float(vehicle.speed),
        })
    return records


def _no_negative_transition_record(self, *args, **kwargs):
    return None




# Bind the preserved continuous ADT traffic implementation to HighwaySimulator.
HighwaySimulator._lane_index_for_id = lambda self, lane_id: (
    self.env.unwrapped.vehicle.lane_index[0],
    self.env.unwrapped.vehicle.lane_index[1],
    int(lane_id),
)
HighwaySimulator._road_longitudinal_position = _road_s
HighwaySimulator.idm_acceleration = _idm_acceleration
HighwaySimulator.adt_vehicle_acceleration = _adt_vehicle_acceleration
HighwaySimulator.adt_try_lane_change = _adt_try_lane_change
HighwaySimulator._spawn_traffic_vehicle = _spawn_traffic_vehicle
HighwaySimulator._initialize_continuous_traffic = _initialize_continuous_traffic
HighwaySimulator._maintain_continuous_traffic = _maintain_continuous_traffic
HighwaySimulator._assert_continuous_traffic_invariant = _assert_continuous_traffic_invariant
HighwaySimulator._sanitize_all_traffic_speeds = _sanitize_all_traffic_speeds



# ============================================================
# 3. Ego state and fixed-lane-order EDM feature encoders
# ============================================================

def _encode_ego_state(self, obs=None):
    ego = self.env.unwrapped.vehicle
    lane_id = int(ego.lane_index[2])
    try:
        raw_acceleration = float(getattr(ego, "action", {}).get("acceleration", 0.0))
    except (AttributeError, TypeError, ValueError):
        raw_acceleration = 0.0
    if not np.isfinite(raw_acceleration):
        raw_acceleration = 0.0
    state = np.asarray([
        np.clip(float(ego.speed) / SPEED_LIMIT_MPS, 0.0, 1.5),
        np.clip(raw_acceleration / MAX_PHYSICAL_ACCELERATION_MPS2, -1.0, 1.0),
        float(lane_id == 0),
        float(lane_id == 1),
        float(lane_id == 2),
        min(float(self.step_count) / max(1, self.max_steps), 1.0),
    ], dtype=np.float32)
    if state.shape != (EGO_STATE_DIM,) or not np.all(np.isfinite(state)):
        raise RuntimeError(f"Invalid ego state representation: {state}")
    return state


def _get_edm_features_fixed_lane_order(self):
    """Legacy diagnostic TTC/GAP features in fixed absolute Lane 1/2/3 order."""
    lane_metrics = self._min_ttc_by_lane()
    features = []
    for lane_id in range(NUM_LANES):
        lane = lane_metrics.get(lane_id, {})
        for side in ("front", "rear"):
            if lane.get(f"{side}_vehicle_id") is None:
                features.extend([EDM_MISSING_VALUE, EDM_MISSING_VALUE])
                continue
            raw_ttc = float(lane.get(f"{side}_ttc_buffer", float("inf")))
            raw_gap = float(lane.get(f"{side}_gap", float("inf")))
            features.extend([
                _arood_safe_norm(raw_ttc, EDM_TTC_INPUT_MAX_S),
                _arood_safe_norm(raw_gap, EDM_GAP_INPUT_MAX_M, signed=True),
            ])
    result = np.asarray(features, dtype=np.float32)
    if result.shape != (EDM_FEATURE_DIM,) or not np.all(np.isfinite(result)):
        raise RuntimeError(f"Invalid fixed-lane diagnostic feature vector: {result}")
    return result


def _get_edm_slot_assignments(self):
    """Diagnostic front/rear identities in fixed absolute Lane 1/2/3 order."""
    metrics = self._min_ttc_by_lane()
    assignments = {}
    for lane_id in range(NUM_LANES):
        lane_key = f"Lane {lane_id + 1}"
        lane = metrics.get(lane_id, {})
        assignments[lane_key] = {}
        for side in ("front", "rear"):
            center_gap = float(lane.get(f"{side}_center_gap", float("inf")))
            maximum_relative_distance = (
                TRAFFIC_REFERENCE_FRONT_M if side == "front"
                else TRAFFIC_REFERENCE_REAR_M
            )
            assignments[lane_key][side] = {
                "lane_id": lane_id,
                "vehicle_uid": lane.get(f"{side}_vehicle_uid"),
                "relative_longitudinal_m": (
                    min(abs(center_gap), maximum_relative_distance)
                    if np.isfinite(center_gap) else maximum_relative_distance
                ),
            }
    return assignments


# Legacy diagnostic encoder; the active Actor/Critic path is defined below with 24 EDM features.
HighwaySimulator._encode_state = _encode_ego_state
HighwaySimulator.get_critic_edm_features = _get_edm_features_fixed_lane_order
HighwaySimulator.get_edm_features = _get_edm_features_fixed_lane_order
HighwaySimulator.get_edm_slot_assignments = _get_edm_slot_assignments

# Preserve the original ADT traffic manager and its boundary-only replenishment.
HighwaySimulator._lane_index_for_id = lambda self, lane_id: (
    self.env.unwrapped.vehicle.lane_index[0],
    self.env.unwrapped.vehicle.lane_index[1],
    int(lane_id),
)
HighwaySimulator._road_longitudinal_position = _road_s
HighwaySimulator.idm_acceleration = _idm_acceleration
HighwaySimulator.adt_vehicle_acceleration = _adt_vehicle_acceleration
HighwaySimulator.adt_try_lane_change = _adt_try_lane_change
HighwaySimulator._spawn_traffic_vehicle = _spawn_traffic_vehicle
HighwaySimulator._initialize_continuous_traffic = _initialize_continuous_traffic
HighwaySimulator._maintain_continuous_traffic = _maintain_continuous_traffic
HighwaySimulator._assert_continuous_traffic_invariant = _assert_continuous_traffic_invariant
HighwaySimulator._sanitize_all_traffic_speeds = _sanitize_all_traffic_speeds

def create_highway_simulator(render_mode=None):
    return HighwaySimulator(
        state_dim=STATE_DIM,
        action_dim=ACTION_DIM,
        max_steps=MAX_EPISODE_STEPS,
        render_mode=render_mode,
    )

def _append_metrics_csv(row):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    exists = os.path.exists(METRICS_CSV_PATH)
    with open(METRICS_CSV_PATH, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)

def _arood_safe_norm(value, maximum, signed=False):
    try:
        x = float(value)
    except (TypeError, ValueError):
        x = float("inf")
    if not np.isfinite(x):
        if not signed:
            return 1.0
        return 1.0 if x > 0.0 else (-1.0 if x < 0.0 else 0.0)
    if signed:
        return float(np.clip(x / max(float(maximum), 1e-6), -1.0, 1.0))
    return float(np.clip(max(0.0, x) / max(float(maximum), 1e-6), 0.0, 1.0))


def _arood_evaluate_instantaneous_edm(self, lane_metrics=None):
    """Estimate efficiency and instantaneous safety context for fixed Lane 1/2/3.

    Per lane, the eight policy features are: acceleration duration, potential
    speed, following speed, following margin M, front TTC-to-5m-clearance,
    front bumper gap, rear TTC-to-5m-clearance, and rear bumper gap.
    Raw traffic measurements remain simulator-side inputs to this evaluator.
    """
    ego = self.env.unwrapped.vehicle
    ego_lane = int(ego.lane_index[2])
    ego_speed = float(np.clip(max(0.0, float(ego.speed)), 0.0, SPEED_LIMIT_MPS))
    acceleration = max(float(MAX_PHYSICAL_ACCELERATION_MPS2), 1e-6)
    time_to_speed_limit = max(0.0, (SPEED_LIMIT_MPS - ego_speed) / acceleration)
    metrics = self._min_ttc_by_lane() if lane_metrics is None else lane_metrics
    lane_results, flattened = [], []

    for lane_id in range(NUM_LANES):
        values = metrics.get(lane_id, {})
        front_gap = float(values.get("front_gap", float("inf")))
        front_speed_value = values.get("front_speed")
        has_front = (
            front_speed_value is not None
            and np.isfinite(float(front_speed_value))
            and np.isfinite(front_gap)
        )

        if has_front:
            front_speed = float(np.clip(float(front_speed_value), 0.0, SPEED_LIMIT_MPS))
            reference_gap = FOLLOWING_TIME_HEADWAY_S * front_speed
            following_margin = front_gap - reference_gap
            if following_margin <= 0.0 or time_to_speed_limit <= 0.0:
                time_to_following = 0.0
            else:
                relative_speed = ego_speed - front_speed
                discriminant = max(
                    0.0,
                    relative_speed * relative_speed + 2.0 * acceleration * following_margin,
                )
                time_to_following = max(
                    0.0,
                    (-relative_speed + math.sqrt(discriminant)) / acceleration,
                )
            acceleration_time = min(time_to_following, time_to_speed_limit)
            potential_speed = min(
                SPEED_LIMIT_MPS, ego_speed + acceleration * acceleration_time
            )
            following_speed = front_speed
            following_phase_reached = time_to_following <= time_to_speed_limit + 1e-9
        else:
            front_speed = None
            reference_gap = None
            following_margin = float("inf")
            time_to_following = None
            acceleration_time = time_to_speed_limit
            potential_speed = SPEED_LIMIT_MPS
            following_speed = SPEED_LIMIT_MPS
            following_phase_reached = False

        def _raw_or_inf(key):
            try:
                value = float(values.get(key, float("inf")))
            except (TypeError, ValueError):
                return float("inf")
            return value if np.isfinite(value) else float("inf")

        front_ttc_buffer = _raw_or_inf("front_ttc_buffer")
        rear_ttc_buffer = _raw_or_inf("rear_ttc_buffer")
        rear_gap = _raw_or_inf("rear_gap")

        lane_features = [
            _arood_safe_norm(acceleration_time, EDM_ACCELERATION_TIME_MAX_S),
            _arood_safe_norm(potential_speed, SPEED_LIMIT_MPS),
            _arood_safe_norm(following_speed, SPEED_LIMIT_MPS),
            _arood_safe_norm(following_margin, EDM_GAP_INPUT_MAX_M, signed=True),
            _arood_safe_norm(front_ttc_buffer, EDM_TTC_INPUT_MAX_S),
            _arood_safe_norm(front_gap, EDM_GAP_INPUT_MAX_M, signed=True),
            _arood_safe_norm(rear_ttc_buffer, EDM_TTC_INPUT_MAX_S),
            _arood_safe_norm(rear_gap, EDM_GAP_INPUT_MAX_M, signed=True),
        ]
        flattened.extend(lane_features)
        lane_results.append({
            "lane_key": f"lane_{lane_id + 1}",
            "lane_label": f"Lane {lane_id + 1}",
            "absolute_lane_id": lane_id,
            "is_ego_current_lane": bool(lane_id == ego_lane),
            "front_vehicle_present": bool(has_front),
            "front_gap_m": front_gap if has_front else None,
            "front_speed_mps": front_speed,
            "two_second_reference_gap_m": reference_gap,
            "following_distance_margin_M_m": following_margin,
            "acceleration_time_s": float(acceleration_time),
            "time_to_following_condition_s": (
                float(time_to_following) if time_to_following is not None else None
            ),
            "time_to_speed_limit_s": float(time_to_speed_limit),
            "following_phase_reached_before_speed_limit": bool(following_phase_reached),
            "potential_speed_mps": float(potential_speed),
            "estimated_following_speed_mps": float(following_speed),
            "front_ttc_to_5m_clearance_s": front_ttc_buffer,
            "rear_ttc_to_5m_clearance_s": rear_ttc_buffer,
            "front_bumper_gap_m": front_gap,
            "rear_bumper_gap_m": rear_gap,
            "features": lane_features,
        })

    feature_array = np.asarray(flattened, dtype=np.float32)
    if feature_array.shape != (INSTANT_EDM_FEATURE_DIM,) or not np.all(np.isfinite(feature_array)):
        raise RuntimeError("Processed lane-opportunity EDM produced an invalid feature vector.")
    return {
        "ego_lane_id": ego_lane,
        "ego_speed_mps": ego_speed,
        "lane_order": [f"Lane {i + 1}" for i in range(NUM_LANES)],
        "feature_order_per_lane": list(EDM_FEATURE_ORDER),
        "lanes": lane_results,
        "features": feature_array,
        "lane_metrics_snapshot": metrics,
    }


def _arood_get_policy_inputs(self):
    """Return ego state and processed EDM only; raw traffic remains simulator-side."""
    ego_state = self._encode_state()
    metrics = self._min_ttc_by_lane()
    evaluation = _arood_evaluate_instantaneous_edm(self, metrics)
    return ego_state, evaluation


HighwaySimulator.evaluate_instantaneous_edm = _arood_evaluate_instantaneous_edm
HighwaySimulator.get_policy_inputs = _arood_get_policy_inputs
HighwaySimulator.get_edm_features = lambda self: _arood_evaluate_instantaneous_edm(self)["features"]


def _instantaneous_policy_input(ego_state, edm_features):
    arrays = [
        np.asarray(ego_state, dtype=np.float32).reshape(-1),
        np.asarray(edm_features, dtype=np.float32).reshape(-1),
    ]
    expected = (EGO_STATE_DIM, INSTANT_EDM_FEATURE_DIM)
    actual = tuple(len(item) for item in arrays)
    if actual != expected:
        raise ValueError(f"Processed policy input dimensions mismatch: {actual} != {expected}")
    joined = np.concatenate(arrays).astype(np.float32)
    if not np.all(np.isfinite(joined)):
        raise ValueError("Non-finite value in processed policy input.")
    return joined


class EDMActorCritic(nn.Module):
    """RL directly selects an absolute lane and normalized acceleration."""
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(POLICY_INPUT_DIM, HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
            nn.ReLU(),
        )
        self.lane_head = nn.Linear(HIDDEN_DIM, NUM_LANES)
        self.acceleration_head = nn.Linear(HIDDEN_DIM, 1)
        self.acceleration_log_std = nn.Parameter(
            torch.tensor([ACCELERATION_LOG_STD_INIT], dtype=torch.float32)
        )
        self.critic_head = nn.Sequential(
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM // 2),
            nn.ReLU(),
            nn.Linear(HIDDEN_DIM // 2, 1),
        )
        self.optimizer = Adam(self.parameters(), lr=POLICY_LR)

    def latent(self, ego_state, edm_features):
        vector = _instantaneous_policy_input(ego_state, edm_features)
        return self.encoder(
            torch.as_tensor(vector, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        )

    def value(self, ego_state, edm_features):
        return self.critic_head(
            self.latent(ego_state, edm_features)
        ).squeeze(-1)

    def _distributions(self, latent, target_lane_index=None):
        lane_dist = torch.distributions.Categorical(logits=self.lane_head(latent))
        if target_lane_index is None:
            lane_index = torch.argmax(lane_dist.logits, dim=-1)
        else:
            lane_index = torch.as_tensor(
                target_lane_index, dtype=torch.long, device=latent.device
            ).reshape(-1)
        mean = self.acceleration_head(latent).squeeze(-1)
        log_std = self.acceleration_log_std.clamp(-3.0, 0.5).expand_as(mean)
        acceleration_dist = torch.distributions.Normal(mean, log_std.exp())
        return lane_dist, acceleration_dist, lane_index

    @staticmethod
    def _squashed_acceleration_log_probability(distribution, pre_tanh):
        log_prob = distribution.log_prob(pre_tanh)
        tanh_value = torch.tanh(pre_tanh)
        correction = torch.log(1.0 - tanh_value.pow(2) + 1e-6)
        return log_prob - correction

    def act(self, ego_state, edm_evaluation, deterministic=False):
        latent = self.latent(ego_state, edm_evaluation["features"])
        lane_dist, acceleration_dist, _ = self._distributions(latent)
        lane_index = (
            torch.argmax(lane_dist.logits, dim=-1)
            if deterministic else lane_dist.sample()
        )
        pre_tanh = (
            acceleration_dist.mean if deterministic else acceleration_dist.sample()
        )
        acceleration = torch.tanh(pre_tanh)
        log_prob = (
            lane_dist.log_prob(lane_index)
            + self._squashed_acceleration_log_probability(acceleration_dist, pre_tanh)
        )
        return {
            "target_lane_index": int(lane_index[0].detach().cpu().item()),
            "acceleration": float(acceleration[0].detach().cpu().item()),
            "pre_tanh_acceleration": float(pre_tanh[0].detach().cpu().item()),
            "log_probability": float(log_prob[0].detach().cpu().item()),
        }

    def evaluate_sample(self, ego_state, edm_features,
                        target_lane_index, pre_tanh_acceleration):
        latent = self.latent(ego_state, edm_features)
        lane_dist, acceleration_dist, lane_index = self._distributions(
            latent, [int(target_lane_index)]
        )
        pre_tanh = torch.as_tensor(
            [float(pre_tanh_acceleration)], dtype=torch.float32, device=DEVICE
        )
        log_prob = (
            lane_dist.log_prob(lane_index)
            + self._squashed_acceleration_log_probability(acceleration_dist, pre_tanh)
        )
        value = self.critic_head(latent).squeeze(-1)
        return log_prob, value


def _arood_assess_current_lane_safety(edm_evaluation):
    """Assess the resulting ego-lane state; this is reward/evaluation only.

    Front safety requires both the two-second following margin M >= 0 and
    TTC-to-5m-clearance >= the configured threshold. Rear safety requires
    more than the 5m clearance reserve and the same TTC threshold. Missing
    neighbours are treated as unbounded clearance (not as absent risk data).
    """
    lane_id = int(edm_evaluation["ego_lane_id"])
    metrics = edm_evaluation.get("lane_metrics_snapshot", {})
    lane = metrics.get(lane_id, {})

    def _number(key):
        try:
            value = float(lane.get(key, float("inf")))
        except (TypeError, ValueError):
            return float("inf")
        return value if np.isfinite(value) else float("inf")

    front_gap = _number("front_gap")
    rear_gap = _number("rear_gap")
    front_speed = lane.get("front_speed")
    has_front = front_speed is not None and np.isfinite(float(front_speed)) and np.isfinite(front_gap)
    has_rear = lane.get("rear_speed") is not None and np.isfinite(rear_gap)
    front_ttc = _number("front_ttc_buffer")
    rear_ttc = _number("rear_ttc_buffer")
    front_margin = (
        front_gap - FOLLOWING_TIME_HEADWAY_S * max(0.0, float(front_speed))
        if has_front else float("inf")
    )

    front_safe = (
        not has_front
        or (front_margin >= 0.0 and front_ttc >= SAFETY_MIN_TTC_S)
    )
    rear_safe = (
        not has_rear
        or (rear_gap > TTC_CLEARANCE_MARGIN_M and rear_ttc >= SAFETY_MIN_TTC_S)
    )
    safe = bool(front_safe and rear_safe)
    finite_ttc_values = [v for v in (front_ttc, rear_ttc) if np.isfinite(v)]
    min_ttc = min(finite_ttc_values) if finite_ttc_values else EDM_TTC_INPUT_MAX_S
    return {
        "safe_state": safe,
        "front_safe": bool(front_safe),
        "rear_safe": bool(rear_safe),
        "front_gap_m": front_gap,
        "rear_gap_m": rear_gap,
        "front_following_margin_M_m": front_margin,
        "front_ttc_to_5m_clearance_s": front_ttc,
        "rear_ttc_to_5m_clearance_s": rear_ttc,
        "min_ttc_to_5m_clearance_s": float(min_ttc),
        "safety_min_ttc_threshold_s": float(SAFETY_MIN_TTC_S),
    }


def _arood_safety_progress_score(safety_assessment):
    """Return a bounded [0, 1] safety-quality score for before/after comparison.

    The score combines minimum front/rear TTC, front following margin M,
    and rear clearance gap. Each component is normalized and clipped so that
    missing neighbours (+inf) count as fully clear. The arithmetic mean lets
    improvement in one dimension be recognized while accounting for
    deterioration in another.
    """
    def _finite_or_max(value):
        try:
            value = float(value)
        except (TypeError, ValueError):
            return float("inf")
        return value if np.isfinite(value) else float("inf")

    min_ttc = _finite_or_max(
        safety_assessment.get("min_ttc_to_5m_clearance_s", EDM_TTC_INPUT_MAX_S)
    )
    front_margin = _finite_or_max(
        safety_assessment.get("front_following_margin_M_m", float("inf"))
    )
    rear_gap = _finite_or_max(
        safety_assessment.get("rear_gap_m", float("inf"))
    )

    ttc_score = float(np.clip(min_ttc / max(SAFETY_MIN_TTC_S, 1e-8), 0.0, 1.0))

    margin_scale = max(SAFETY_PROGRESS_MARGIN_SCALE_M, 1e-8)
    if np.isposinf(front_margin):
        front_margin_score = 1.0
    else:
        front_margin_score = float(np.clip(
            (front_margin + 0.5 * margin_scale) / margin_scale, 0.0, 1.0
        ))

    rear_scale = max(SAFETY_PROGRESS_REAR_GAP_SCALE_M, 1e-8)
    if np.isposinf(rear_gap):
        rear_gap_score = 1.0
    else:
        rear_gap_score = float(np.clip(
            (rear_gap - TTC_CLEARANCE_MARGIN_M) / rear_scale, 0.0, 1.0
        ))

    return float(np.mean([ttc_score, front_margin_score, rear_gap_score]))


def _arood_actual_reward(collision, speed_after_mps, speed_change_mps,
                         safety_assessment, previous_safety_assessment):
    """Reward improvements in driving quality, with safety as a prerequisite.

    - Efficiency gains receive a substantial reward whenever the action does
      not meaningfully deteriorate the safety-quality score, regardless of
      whether the initial or resulting state is classified as sufficiently safe.
    - Safety improvement receives a relatively small, proportional reward.
    - Safety deterioration receives a negative reward, even if the resulting
      state remains inside the sufficient-safety region.
    - A simultaneous safety and efficiency improvement receives an additional
      joint-improvement bonus.
    - Merely remaining in a safe state receives no standing/state reward.
    - A physical collision overrides all other terms and receives exactly -10.
    """
    collision = bool(collision)
    previous_safe = bool(previous_safety_assessment["safe_state"])
    resulting_safe = bool(safety_assessment["safe_state"])
    safe_state = resulting_safe and not collision

    max_delta_v = max(MAX_ACCELERATION_PER_POLICY_STEP_MPS, 1e-8)
    clipped_delta_v = float(np.clip(speed_change_mps, -max_delta_v, max_delta_v))

    # Efficiency means progress toward the speed limit, not simply having a
    # high speed. Do not reward maintaining speed or accelerating beyond the
    # configured limit.
    speed_before_mps = float(speed_after_mps) - float(speed_change_mps)
    remaining_speed_headroom = max(0.0, SPEED_LIMIT_MPS - speed_before_mps)
    useful_speed_gain = min(max(clipped_delta_v, 0.0), remaining_speed_headroom)
    raw_efficiency_reward = float(useful_speed_gain / max_delta_v)

    previous_safety_score = _arood_safety_progress_score(previous_safety_assessment)
    resulting_safety_score = _arood_safety_progress_score(safety_assessment)
    raw_safety_progress = resulting_safety_score - previous_safety_score
    safety_improved = raw_safety_progress > SAFETY_PROGRESS_TOLERANCE
    safety_deteriorated = raw_safety_progress < -SAFETY_PROGRESS_TOLERANCE
    # Negligible score fluctuations are tolerated; a larger decline is safety harm.
    safety_preserved = not safety_deteriorated

    if collision:
        safety_improvement_reward = 0.0
        safety_deterioration_penalty = 0.0
        efficiency_reward = 0.0
        joint_improvement_bonus = 0.0
        collision_penalty = float(COLLISION_PENALTY_MULTIPLIER)
        reward = -float(COLLISION_PENALTY_MULTIPLIER)
        reward_outcome = "collision_terminal"
    else:
        # Reward recovery/improvement modestly, including while the vehicle is
        # still in danger. Penalize deterioration symmetrically by its score
        # change, regardless of whether the resulting state is still safe.
        safety_improvement_reward = (
            SAFETY_RECOVERY_REWARD_WEIGHT * max(raw_safety_progress, 0.0)
            if safety_improved else 0.0
        )
        safety_deterioration_penalty = (
            SAFETY_DETERIORATION_PENALTY_WEIGHT * min(raw_safety_progress, 0.0)
            if safety_deteriorated else 0.0
        )

        # Efficiency eligibility depends only on safety preservation.
        # The action need not start or end in a classified-safe state; it must
        # simply avoid meaningful safety deterioration. Tiny score fluctuations
        # within SAFETY_PROGRESS_TOLERANCE are treated as no deterioration.
        efficiency_eligible = safety_preserved
        efficiency_reward = (
            EFFICIENCY_REWARD_WEIGHT * raw_efficiency_reward
            if efficiency_eligible else 0.0
        )
        joint_improvement_bonus = (
            JOINT_IMPROVEMENT_BONUS * min(raw_efficiency_reward, 1.0)
            if efficiency_reward > 0.0 and safety_improved else 0.0
        )
        collision_penalty = 0.0
        reward = float(
            safety_improvement_reward
            + safety_deterioration_penalty
            + efficiency_reward
            + joint_improvement_bonus
        )

        if safety_improved and efficiency_reward > 0.0:
            reward_outcome = "joint_safety_efficiency_improvement"
        elif safety_improved:
            reward_outcome = "safety_improvement_only"
        elif safety_deteriorated:
            reward_outcome = "safety_deterioration"
        elif efficiency_reward > 0.0:
            reward_outcome = "efficiency_improvement_safety_preserved"
        elif not previous_safe:
            reward_outcome = "unsafe_no_improvement"
        else:
            reward_outcome = "no_improvement"

    return reward, {
        "reward_outcome": reward_outcome,
        "previous_safe_state": bool(previous_safe),
        "resulting_safe_state": bool(resulting_safe),
        "previous_safety_score": float(previous_safety_score),
        "resulting_safety_score": float(resulting_safety_score),
        "raw_safety_progress": float(raw_safety_progress),
        "safety_improved": bool(safety_improved),
        "safety_deteriorated": bool(safety_deteriorated),
        "safety_preserved": bool(safety_preserved),
        "safety_harm_detected": bool(safety_deteriorated),
        "safety_improvement_reward": float(safety_improvement_reward),
        "safety_recovery_reward_weight": float(SAFETY_RECOVERY_REWARD_WEIGHT),
        "safety_deterioration_penalty": float(safety_deterioration_penalty),
        "safety_deterioration_penalty_weight": float(SAFETY_DETERIORATION_PENALTY_WEIGHT),
        "safety_progress_tolerance": float(SAFETY_PROGRESS_TOLERANCE),
        "safety_reward": float(safety_improvement_reward + safety_deterioration_penalty),
        "safe_state": bool(safe_state),
        "front_safe": bool(safety_assessment["front_safe"]),
        "rear_safe": bool(safety_assessment["rear_safe"]),
        "safety_min_ttc_threshold_s": float(SAFETY_MIN_TTC_S),
        "front_ttc_to_5m_clearance_s": float(safety_assessment["front_ttc_to_5m_clearance_s"]),
        "rear_ttc_to_5m_clearance_s": float(safety_assessment["rear_ttc_to_5m_clearance_s"]),
        "front_following_margin_M_m": float(safety_assessment["front_following_margin_M_m"]),
        "raw_efficiency_reward": float(raw_efficiency_reward),
        "efficiency_reward": float(efficiency_reward),
        "efficiency_reward_eligible": bool(safety_preserved and not collision),
        "efficiency_reward_block_reason": (
            "collision" if collision else
            "meaningful_safety_deterioration" if not safety_preserved else
            "none"
        ),
        "efficiency_reward_weight": float(EFFICIENCY_REWARD_WEIGHT),
        "joint_improvement_bonus": float(joint_improvement_bonus),
        "joint_improvement_bonus_weight": float(JOINT_IMPROVEMENT_BONUS),
        "acceleration_reward": float(efficiency_reward),
        "collision_penalty": float(collision_penalty),
        "speed_change_mps": float(speed_change_mps),
        "clipped_speed_change_mps": clipped_delta_v,
        "useful_speed_gain_mps": float(useful_speed_gain),
        "total_reward": float(reward),
    }


def _arood_update_episode_returns(policy, transitions):
    """Update actor and critic from complete-episode Monte-Carlo returns.

    Each transition receives its full undiscounted return-to-go:
        G_t = r_t + r_(t+1) + ... + r_T

    There is no fixed n-step window and no value bootstrap at the episode
    boundary. The actor is updated once after the complete episode has been
    collected; the critic regresses each visited state onto its full
    episode-to-go return. The configured gamma is 1.0 for the agreed
    undiscounted sum of driving-context scores.
    """
    if not transitions:
        return 0.0, 0.0

    count = len(transitions)
    returns = [0.0] * count
    running_return = 0.0

    for index in range(count - 1, -1, -1):
        item = transitions[index]
        # A terminal transition closes the return sequence. In normal
        # operation collision ends collection immediately; this also keeps
        # the calculation correct if a terminal flag appears in the buffer.
        if bool(item["done"]):
            running_return = 0.0
        running_return = float(item["reward"]) + GAMMA * running_return
        returns[index] = running_return

    log_probs, values = [], []
    for item in transitions:
        log_prob, value = policy.evaluate_sample(
            item["ego"], item["edm"],
            item["target_lane_index"],
            item["pre_tanh_acceleration"],
        )
        log_probs.append(log_prob.reshape(()))
        values.append(value.reshape(()))

    log_prob_tensor = torch.stack(log_probs)
    value_tensor = torch.stack(values)
    return_tensor = torch.as_tensor(returns, dtype=torch.float32, device=DEVICE)

    # The critic baseline reduces policy-gradient variance. The same complete
    # episode-to-go targets train the critic; no TD/n-step bootstrap is used.
    advantage = return_tensor - value_tensor
    actor_loss = -(log_prob_tensor * advantage.detach()).mean()
    critic_loss = F.mse_loss(value_tensor, return_tensor)
    loss = actor_loss + VALUE_LOSS_WEIGHT * critic_loss

    policy.optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), MAX_GRAD_NORM)
    policy.optimizer.step()
    return (
        float(actor_loss.detach().cpu().item()),
        float(critic_loss.detach().cpu().item())
    )


def train(simulator, policy):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(MODEL_PATH) or ".", exist_ok=True)
    config = {
        "architecture": "processed_lane_opportunity_EDM_with_RL_absolute_lane_and_direct_acceleration",
        "observation": "six_ego_state_features_plus_twenty_four_processed_EDM_features_in_fixed_Lane_1_Lane_2_Lane_3_order",
        "edm": "per lane: acceleration duration, potential speed, following speed, M, front TTC-to-5m-clearance, front bumper gap, rear TTC-to-5m-clearance, rear bumper gap",
        "lane_id_order": {"Lane 1": 0, "Lane 2": 1, "Lane 3": 2},
        "edm_feature_order_per_lane": list(EDM_FEATURE_ORDER),
        "following_time_headway_s": FOLLOWING_TIME_HEADWAY_S,
        "following_distance_margin": "M = current_front_bumper_gap - 2_seconds * front_vehicle_speed",
        "acceleration_opportunity_model": "constant maximum ego acceleration until the two-second following margin is consumed or the speed limit is reached",
        "following_speed_estimate": "front-vehicle speed when present; otherwise speed limit as free-flow speed",
        "raw_surrounding_vehicle_data_to_network": False,
        "rl_action": "absolute_target_lane_id_0_1_2_and_direct_normalized_acceleration",
        "physical_controller": "none; RL acceleration is passed directly to native vehicle dynamics",
        "edm_action_mask": False,
        "edm_action_override": False,
        "edm_predictive_rollouts": False,
        "fast_rear_vehicles_introduced": False,
        "edm_reward_penalty": False,
        "return_estimator": "complete_episode_monte_carlo_return_to_go",
        "return_horizon": "entire_episode",
        "discount_factor": GAMMA,
        "discounting": "undiscounted_sum_of_timestep_context_rewards",
        "policy_update_timing": "one_actor_critic_update_after_each_complete_episode",
        "value_bootstrap_at_episode_boundary": False,
        "ego_state_dimension": EGO_STATE_DIM,
        "raw_vehicle_slot_dimension_to_network": 0,
        "processed_edm_dimension": INSTANT_EDM_FEATURE_DIM,
        "policy_input_dimension": POLICY_INPUT_DIM,
        "simulator_frequency_hz": SIMULATION_FREQUENCY_HZ,
        "policy_frequency_hz": POLICY_FREQUENCY_HZ,
        "instant_lane_change_mode": INSTANT_LANE_CHANGE_MODE,
        "lane_change_processing_steps": LANE_CHANGE_PROCESSING_STEPS,
        "lane_evaluation_snapshot": "one synchronized snapshot evaluated in fixed absolute Lane 1 / Lane 2 / Lane 3 order",
        "reward_function": "improvement_driven_safety_recovery_plus_safety_preserving_efficiency_plus_joint_bonus_minus_safety_deterioration_and_collision",
        "reward_outcomes": {
            "joint_safety_efficiency_improvement": "small_proportional_safety_improvement_reward + efficiency_improvement_reward + joint_bonus",
            "safety_improvement_only": "small_proportional_safety_recovery_reward",
            "efficiency_improvement_safety_preserved": "large_efficiency_improvement_reward",
            "safety_deterioration": "negative_safety_progress_penalty; efficiency_reward_blocked_when_deterioration_exceeds_tolerance",
            "no_improvement": 0.0,
            "collision": -10.0,
        },
        "efficiency_reward_safety_gated": True,
        "efficiency_reward_rule": "positive_progress_toward_speed_limit_when_safety_score_does_not_meaningfully_deteriorate_within_tolerance_regardless_of_safe_state_classification",
        "safety_improvement_reward": "small_weight * positive_normalized_post_action_safety_score_change",
        "safety_deterioration_penalty": "penalty_weight * negative_normalized_post_action_safety_score_change",
        "efficiency_reward_weight": EFFICIENCY_REWARD_WEIGHT,
        "safety_recovery_reward_weight": SAFETY_RECOVERY_REWARD_WEIGHT,
        "safety_deterioration_penalty_weight": SAFETY_DETERIORATION_PENALTY_WEIGHT,
        "joint_improvement_bonus": JOINT_IMPROVEMENT_BONUS,
        "safety_progress_tolerance": SAFETY_PROGRESS_TOLERANCE,
        "safety_progress_score": "mean of clipped normalized min_TTC, front_following_margin_M, and rear_gap",
        "safety_rule": "current ego lane: front M >= 0 and front TTC-to-5m-clearance >= threshold; rear gap > 5m and rear TTC-to-5m-clearance >= threshold; absent neighbours are unbounded",
        "safety_min_ttc_s": SAFETY_MIN_TTC_S,
        "safety_reward_safe_state_bonus": 0.0,
        "efficiency_reward": "positive clipped speed gain toward speed limit whenever safety quality does not meaningfully deteriorate beyond tolerance, regardless of pre-action or post-action safe-state classification",
        "max_acceleration_per_policy_step_mps": MAX_ACCELERATION_PER_POLICY_STEP_MPS,
        "speed_at_or_above_limit": "no reward for merely maintaining or exceeding the speed limit",
        "collision_penalty": COLLISION_PENALTY_MULTIPLIER,
        "safety_progress_margin_scale_m": SAFETY_PROGRESS_MARGIN_SCALE_M,
        "safety_progress_rear_gap_scale_m": SAFETY_PROGRESS_REAR_GAP_SCALE_M,
    }
    with open(CONFIG_PATH, "w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2, ensure_ascii=False)

    episode_rows, reward_history = [], []
    for episode in range(NUM_ONLINE_EPISODES):
        simulator._trace_phase = "processed_lane_opportunity_edm_rl_lane_acceleration"
        simulator._trace_episode = episode + 1
        simulator.reset(seed=SEED + episode)
        ego_state, edm_eval = simulator.get_policy_inputs()
        record_episode_start(simulator, "processed_lane_opportunity_edm_rl_lane_acceleration", episode + 1, ego_state)

        transitions = []
        episode_return = speed_sum = safe_distance = 0.0
        lane_changes = collisions = steps = 0
        safe_state_steps = safety_violations = 0
        safety_ttc_sum = 0.0
        safety_ttc_min = float("inf")
        safety_compliant_distance = 0.0
        started = time.time()

        for step_index in range(MAX_EPISODE_STEPS):
            ego = simulator.env.unwrapped.vehicle
            current_lane = int(ego.lane_index[2])
            speed_before = float(ego.speed)
            road_s_before = float(simulator._road_longitudinal_position(ego))
            vehicles_before = snapshot_simulator_vehicles(simulator)

            # Capture pre-action safety from the current observation. The
            # post-action assessment below uses the resulting observation,
            # allowing the reward to measure actual safety progress.
            previous_safety_assessment = _arood_assess_current_lane_safety(edm_eval)

            # RL directly chooses the absolute lane and acceleration.
            # EDM is observation-only and does not mask or override either action.
            decision = policy.act(ego_state, edm_eval, deterministic=False)
            target_lane_index = int(decision["target_lane_index"])
            target_lane = target_lane_index
            normalized_acceleration = float(decision["acceleration"])
            physical_acceleration = normalized_acceleration * MAX_PHYSICAL_ACCELERATION_MPS2
            simulator_action = np.asarray([
                normalized_acceleration,
                1.0 if target_lane != current_lane else 0.0
            ], dtype=np.float32)

            next_state, _, done, info = simulator.step(
                simulator_action,
                sampled_action=np.asarray([normalized_acceleration, target_lane], dtype=np.float32),
                safety_info={
                    "requested_target_lane_id": target_lane,
                    "executed_target_lane_id": target_lane,
                    "lane_change_blocked": False,
                    "lane_request_trace_id": None,
                    "rl_acceleration_command": normalized_acceleration,
                    "physical_acceleration_command_mps2": physical_acceleration,
                },
            )
            next_ego = simulator.env.unwrapped.vehicle
            speed_after = float(next_ego.speed)
            collision = bool(info.get("collision", False))
            road_s_after = float(simulator._road_longitudinal_position(next_ego))
            distance = max(0.0, road_s_after - road_s_before)
            speed_change_mps = speed_after - speed_before

            next_ego_state, next_edm_eval = simulator.get_policy_inputs()
            next_edm = next_edm_eval["features"]
            safety_assessment = _arood_assess_current_lane_safety(next_edm_eval)
            reward, reward_components = _arood_actual_reward(
                collision, speed_after, speed_change_mps,
                safety_assessment, previous_safety_assessment
            )
            resulting_state_safe = bool(safety_assessment["safe_state"]) and not collision
            if resulting_state_safe:
                safe_state_steps += 1
                safety_compliant_distance += distance
            else:
                safety_violations += 1
            observed_ttc = float(safety_assessment["min_ttc_to_5m_clearance_s"])
            safety_ttc_sum += min(observed_ttc, EDM_TTC_INPUT_MAX_S)
            safety_ttc_min = min(safety_ttc_min, observed_ttc)
            if not collision:
                safe_distance += distance
            if bool(info.get("lane_change_completed_instantly", False)):
                lane_changes += 1
            if collision:
                collisions += 1
            steps = step_index + 1
            episode_return += reward
            speed_sum += speed_after

            transitions.append({
                "ego": ego_state.copy(),
                "edm": edm_eval["features"].copy(),
                "target_lane_index": target_lane_index,
                "pre_tanh_acceleration": decision["pre_tanh_acceleration"],
                "reward": reward,
                "done": bool(done),
                "next_ego": next_ego_state.copy(),
                "next_edm": next_edm.copy(),
            })

            if TRAJECTORY_RECORDING_ENABLED:
                append_trajectory_record({
                    "record_type": "transition",
                    "schema_version": 4,
                    "run_id": TRAJECTORY_RUN_ID,
                    "phase": "processed_lane_opportunity_edm_rl_lane_acceleration",
                    "episode_number": episode + 1,
                    "step": steps,
                    "ego_position_before_xy_m": next((v["position_xy_m"] for v in vehicles_before if v.get("is_ego")), None),
                    "ego_state_before": ego_state.tolist(),
                    "ego_state_after": next_ego_state.tolist(),
                    "edm_lane_evaluations": edm_eval["lanes"],
                    "edm_features_before": edm_eval["features"].tolist(),
                    "edm_features_after": next_edm.tolist(),
                    "sampled_target_lane_index": target_lane_index,
                    "target_lane_id": target_lane,
                    "target_lane_label": f"Lane {target_lane + 1}",
                    "rl_acceleration_command": normalized_acceleration,
                    "physical_acceleration_command_mps2": physical_acceleration,
                    "reward": reward,
                    "reward_components": reward_components,
                    "safety_assessment": safety_assessment,
                    "collision": collision,
                    "safe_distance_increment_m": distance if not collision else 0.0,
                    "vehicles_before": vehicles_before,
                    "vehicles_after": snapshot_simulator_vehicles(simulator),
                    "done": bool(done),
                })

            ego_state, edm_eval = next_ego_state, next_edm_eval
            if done:
                break

        actor_loss, critic_loss = _arood_update_episode_returns(policy, transitions)
        elapsed = time.time() - started
        row = {
            "episode": episode + 1,
            "episode_return": float(episode_return),
            "mean_reward_per_step": float(episode_return / max(steps, 1)),
            "steps": int(steps),
            "collisions": int(collisions),
            "collision_incidence": int(collisions > 0),
            "safe_travel_distance_m": float(safe_distance),
            "safety_compliant_distance_m": float(safety_compliant_distance),
            "safe_state_steps": int(safe_state_steps),
            "safety_violations": int(safety_violations),
            "safety_violation_rate": float(safety_violations / max(steps, 1)),
            "mean_current_lane_min_ttc_s": float(safety_ttc_sum / max(steps, 1)),
            "minimum_current_lane_ttc_s": float(safety_ttc_min if np.isfinite(safety_ttc_min) else EDM_TTC_INPUT_MAX_S),
            "mean_speed_mps": float(speed_sum / max(steps, 1)),
            "lane_changes": int(lane_changes),
            "mean_actor_loss": actor_loss,
            "mean_critic_loss": critic_loss,
            "elapsed_seconds": float(elapsed),
        }
        episode_rows.append(row)
        reward_history.append(episode_return)
        _append_metrics_csv(row)
        with open(METRICS_JSONL_PATH, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        print(
            f"[EP {episode + 1:03d}/{NUM_ONLINE_EPISODES}] "
            f"return={episode_return:.2f} mean_reward={episode_return / max(steps, 1):.4f} "
            f"collisions={collisions} "
            f"safe_distance={safe_distance:.1f}m safety_violations={safety_violations} "
            f"mean_speed={row['mean_speed_mps']:.2f}m/s "
            f"lane_changes={lane_changes} steps={steps} {elapsed:.1f}s"
        )
        if (episode + 1) % CHECKPOINT_INTERVAL_EPISODES == 0:
            torch.save(policy.state_dict(), MODEL_PATH)

    torch.save(policy.state_dict(), MODEL_PATH)
    if reward_history:
        plt.figure()
        plt.plot(np.arange(1, len(reward_history) + 1), reward_history, alpha=0.45)
        if len(reward_history) >= 5:
            window = min(10, len(reward_history))
            moving = np.convolve(reward_history, np.ones(window) / window, mode="valid")
            plt.plot(np.arange(window, len(reward_history) + 1), moving,linewidth=2.0, label=f"{window}-episode moving average",)
            plt.legend()
        plt.xlabel("Episode")
        plt.ylabel("Episode return")
        plt.title("AROOD EDM-conditioned Actor-Critic")
        plt.tight_layout()
        plt.savefig(reward_path)
        plt.close()
    with open(plot_path, "w", encoding="utf-8") as f:
        f.write(str(reward_history))


    summary = {
        "episodes": len(episode_rows),
        "mean_episode_return": float(np.mean([r["episode_return"] for r in episode_rows])) if episode_rows else 0.0,
        "mean_reward_per_step": float(np.mean([r["mean_reward_per_step"] for r in episode_rows])) if episode_rows else 0.0,
        "mean_collision_incidence": float(np.mean([r["collision_incidence"] for r in episode_rows])) if episode_rows else 0.0,
        "mean_safe_travel_distance_m": float(np.mean([r["safe_travel_distance_m"] for r in episode_rows])) if episode_rows else 0.0,
        "mean_safety_compliant_distance_m": float(np.mean([r["safety_compliant_distance_m"] for r in episode_rows])) if episode_rows else 0.0,
        "mean_safety_violation_rate": float(np.mean([r["safety_violation_rate"] for r in episode_rows])) if episode_rows else 0.0,
        "mean_current_lane_min_ttc_s": float(np.mean([r["mean_current_lane_min_ttc_s"] for r in episode_rows])) if episode_rows else 0.0,
        "mean_speed_mps": float(np.mean([r["mean_speed_mps"] for r in episode_rows])) if episode_rows else 0.0,
        "mean_lane_changes": float(np.mean([r["lane_changes"] for r in episode_rows])) if episode_rows else 0.0,
    }
    with open(os.path.join(OUTPUT_DIR, "training_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print("[TRAINING SUMMARY]", summary)
    return {"policy": policy, "episodes": episode_rows, "summary": summary}


def main():
    print("PyTorch:", torch.__version__)
    print("Device:", DEVICE)
    print(
        "AROOD architecture: processed three-lane opportunity/safety EDM; "
        "ego state plus processed lane features only; RL absolute-lane selection "
        "and direct acceleration; EDM remains informational with no action veto."
    )
    print(
        f"Timing: simulator={SIMULATION_FREQUENCY_HZ}Hz, policy={POLICY_FREQUENCY_HZ}Hz, "
        f"two-second following reference={FOLLOWING_TIME_HEADWAY_S:.1f}s, "
        f"complete-episode Monte-Carlo return, gamma={GAMMA}."
    )
    simulator = create_highway_simulator()
    policy = EDMActorCritic().to(DEVICE)
    print(
        f"Input dimensions: ego={EGO_STATE_DIM}, raw_vehicle_slots=0, "
        f"processed_EDM={INSTANT_EDM_FEATURE_DIM}, total={POLICY_INPUT_DIM}. "
        f"Safety sufficiency threshold: TTC>={SAFETY_MIN_TTC_S:.1f}s; efficiency reward requires sufficient safety before and after the action, with no meaningful safety deterioration."
    )
    train(simulator, policy)



if __name__ == "__main__":
    main()
