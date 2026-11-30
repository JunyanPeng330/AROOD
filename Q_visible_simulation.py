"""Replay recorded U_ADT_env.py pure-RL training episodes.

U_ADT_env.py writes complete pre/post traffic snapshots and decision context to
figure/U_ADT_trajectories.jsonl. This script only reads that archive and animates
the recorded positions; it never creates or steps a simulator or loads a policy.
"""
import argparse
import json
import math
import os
from collections import OrderedDict
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Polygon
# Keep this replay utility independent of Q_simplified.py: importing the training
# module would initialize PyTorch/simulator code and is unnecessary for playback.
DEFAULT_ARCHIVE = "Q_EDM_AC/episode_trajectories.jsonl"
DEFAULT_REPLAY_PATH = os.path.join("Q_EDM", "videos", "Q_8.gif")
DEFAULT_PHASE = "edm_actor_critic"
DEFAULT_EPISODE = 67


def load_archive(path, strict=False):
    """
    Read Q_simplified.py's append-only JSONL trajectory archive.

    By default, keep every valid record and report malformed lines explicitly.
    Use strict=True to stop at the first malformed line. Invalid records are
    never silently repaired because changing a vehicle snapshot would corrupt
    the recorded trajectory.
    """
    with open(path, "rb") as stream:
        raw = stream.read()

    if not raw:
        raise ValueError(f"Trajectory archive is empty: {path}")

    # Q_simplified.py writes UTF-8 JSONL. Retain compatibility with BOM-marked
    # UTF-16/GBK archives without treating a JSON syntax error as an encoding error.
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        encodings = ["utf-16"]
    elif raw.startswith(b"\xef\xbb\xbf"):
        encodings = ["utf-8-sig", "utf-8"]
    else:
        sample = raw[:4096]
        even_nuls = sample[0::2].count(0)
        odd_nuls = sample[1::2].count(0)
        if odd_nuls > len(sample) * 0.15 and odd_nuls > even_nuls * 3:
            encodings = ["utf-16-le", "utf-8-sig", "gbk"]
        elif even_nuls > len(sample) * 0.15 and even_nuls > odd_nuls * 3:
            encodings = ["utf-16-be", "utf-8-sig", "gbk"]
        else:
            encodings = ["utf-8-sig", "gbk"]

    decoded = None
    decode_errors = []
    for encoding in encodings:
        try:
            decoded = raw.decode(encoding)
            print(f"[ARCHIVE] Decoded using encoding={encoding}")
            break
        except UnicodeDecodeError as exc:
            decode_errors.append(f"{encoding}: byte {exc.start}: {exc.reason}")

    if decoded is None:
        raise RuntimeError(
            f"Could not decode trajectory archive {path}: "
            + "; ".join(decode_errors)
        )

    records = []
    invalid_lines = []
    for line_number, line in enumerate(decoded.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(
                    f"expected a JSON object, got {type(record).__name__}"
                )
        except (json.JSONDecodeError, ValueError) as exc:
            message = f"line {line_number}: {exc}"
            invalid_lines.append(message)
            if strict:
                raise RuntimeError(
                    f"Invalid trajectory record in {path}, {message}"
                ) from exc
            if len(invalid_lines) <= 20:
                print(f"[ARCHIVE WARNING] Skipping malformed record: {message}")
            continue
        records.append(record)

    if invalid_lines:
        print(
            f"[ARCHIVE WARNING] Recovered {len(records)} valid records; "
            f"skipped {len(invalid_lines)} malformed line(s)."
        )
        if len(invalid_lines) > 20:
            print(
                f"[ARCHIVE WARNING] {len(invalid_lines) - 20} additional "
                "malformed-line messages were suppressed."
            )
        print(
            "[ARCHIVE WARNING] No malformed record was reconstructed or "
            "silently modified. Check the original JSONL before using the "
            "replay for quantitative analysis."
        )
    else:
        print(f"[ARCHIVE] Loaded {len(records)} valid records; no malformed lines.")

    if not records:
        raise RuntimeError(f"No valid trajectory records found in {path}")
    return records

def grouped_episodes(records):
    """Group both legacy and current Q_EDM trajectory schemas.

    Current Q_EDM transition records carry run_id/phase/episode_number but
    omit episode_key. Reconstruct the same deterministic key used by the
    corresponding episode_start record.
    """
    episodes = OrderedDict()
    for record in records:
        key = record.get("episode_key")
        if not key:
            run_id = record.get("run_id")
            phase = record.get("phase")
            episode_number = record.get("episode_number")
            if run_id is None or phase is None or episode_number is None:
                continue
            key = f"{run_id}:{phase}:{int(episode_number)}"
        group = episodes.setdefault(key, {"start": None, "transitions": []})
        if record.get("record_type") == "episode_start":
            group["start"] = record
        elif record.get("record_type") == "transition":
            group["transitions"].append(record)
    return episodes


def list_episodes(episodes):
    print("Recorded episodes:")
    for key, episode in episodes.items():
        start = episode["start"] or {}
        transitions = sorted(episode["transitions"], key=lambda x: int(x.get("step", 0)))
        collision = any(
            bool((frame.get("step_info") or {}).get("collision", False))
            for frame in transitions
        )
        print(
            f"  phase={start.get('phase', '?'):<20} "
            f"episode={start.get('episode_number', '?')!s:<5} "
            f"steps={len(transitions):<4} collision={collision!s:<5} "
            f"run_id={start.get('run_id', '?')}  key={key}"
        )


def find_episode(episodes, phase, episode_number, run_id=None):
    matches = []
    for key, data in episodes.items():
        start = data["start"]
        if not start:
            continue
        if str(start.get("phase")) != str(phase):
            continue
        if int(start.get("episode_number", -1)) != int(episode_number):
            continue
        if run_id and start.get("run_id") != run_id:
            continue
        matches.append((key, data))
    if not matches:
        available = [
            f"{(v['start'] or {}).get('phase')}:{(v['start'] or {}).get('episode_number')} "
            f"(run={(v['start'] or {}).get('run_id')})"
            for v in episodes.values() if v["start"]
        ]
        raise LookupError(
            f"No recorded episode matched phase={phase!r}, episode={episode_number}, "
            f"run_id={run_id!r}. Available starts: {available[-20:]}"
        )
    # JSONL is append-only; when run_id is omitted, select the most recently
    # recorded matching episode rather than accidentally replaying an older run.
    return matches[-1]


def build_frames(episode):
    start = episode["start"]
    if not start:
        raise ValueError("Episode start record is missing; this episode cannot be replayed.")
    frames = [{
        "step": 0,
        "vehicles": start.get("vehicles", []),
        "action": "INITIAL STATE",
        "target_lane": None,
        "reward": None,
        "reward_components": {},
        "safety_info": {},
        "step_info": {},
        "state": start.get("initial_state"),
    }]
    for record in sorted(episode["transitions"], key=lambda x: int(x.get("step", 0))):
        # Legacy records store an executed high-level action; current Q_EDM
        # records store the Actor's relative lane choice as lane_action_delta.
        if "lane_action_delta" in record:
            lane_delta = int(record.get("lane_action_delta", 0))
            lane_action = "CHANGE" if lane_delta != 0 else "KEEP"
        else:
            action = record.get("executed_high_level_action", [])
            lane_action = (
                "CHANGE"
                if len(action) > 1 and int(round(float(action[1]))) == 1
                else "KEEP"
            )

        collision = bool(record.get("collision", False))
        step_info = dict(record.get("step_info") or {})
        step_info.setdefault("collision", collision)
        step_info.setdefault(
            "lane_change_completed_instantly",
            bool(record.get("lane_action_delta", 0)),
        )
        frames.append({
            "step": int(record.get("step", len(frames))),
            "vehicles": record.get("vehicles_after", []),
            "action": lane_action,
            "target_lane": record.get(
                "selected_target_lane", record.get("target_lane")
            ),
            "reward": record.get("reward"),
            "reward_components": record.get("reward_components") or {},
            "safety_info": record.get("safety_info") or {},
            "step_info": step_info,
            "state": record.get("state_after", record.get("ego_state_after")),
        })
    if len(frames) == 1:
        raise ValueError(
            "This episode has no recorded transitions. Check whether the "
            "trajectory archive contains transition records for its run_id."
        )
    return frames


def rotated_rectangle(position, heading, length, width):
    """Return four corners for a vehicle rectangle in world coordinates."""
    x, y = float(position[0]), float(position[1])
    c, s = math.cos(float(heading)), math.sin(float(heading))
    local = [
        (-length / 2, -width / 2),
        (length / 2, -width / 2),
        (length / 2, width / 2),
        (-length / 2, width / 2),
    ]
    return [
        (x + px * c - py * s, y + px * s + py * c)
        for px, py in local
    ]


def replay_episode(start, frames, playback_speed=1.0, save_path=DEFAULT_REPLAY_PATH):
    fig, ax = plt.subplots(figsize=(13, 6))
    fig.canvas.manager.set_window_title(
        f"AROOD recorded episode — {start.get('phase')} #{start.get('episode_number')}"
    )
    lane_count = int(start.get("num_lanes", 3))
    lane_width = 4.0
    lane_centres = [i * lane_width for i in range(lane_count)]
    lane_edges = [-lane_width / 2 + i * lane_width for i in range(lane_count + 1)]

    for edge in lane_edges:
        ax.axhline(edge, linewidth=1.0, linestyle="-" if edge in (lane_edges[0], lane_edges[-1]) else "--")
    ax.set_xlabel("Road longitudinal position x (m)")
    ax.set_ylabel("Lateral position y (m)")
    ax.set_ylim(lane_edges[0] - 1.5, lane_edges[-1] + 1.5)
    ax.set_yticks(lane_centres, [f"Lane {i}" for i in range(lane_count)])
    ax.grid(axis="x", alpha=0.2)
    # Determine the complete longitudinal span represented by the recorded
    # scene. The archive stores every vehicle in road.vehicles, not only the
    # six vehicles selected for the policy observation.
    relative_x = []
    for recorded_frame in frames:
        recorded_vehicles = recorded_frame.get("vehicles", [])
        recorded_ego = next(
            (v for v in recorded_vehicles if v.get("is_ego")), None
        )
        if recorded_ego is None and recorded_vehicles:
            recorded_ego = recorded_vehicles[0]
        if recorded_ego is None:
            continue
        ego_position = recorded_ego.get("position_xy_m")
        if not ego_position or len(ego_position) < 1:
            continue
        ego_x = float(ego_position[0])
        for recorded_vehicle in recorded_vehicles:
            position = recorded_vehicle.get("position_xy_m")
            if not position or len(position) < 1:
                continue
            relative_x.append(float(position[0]) - ego_x)

    # Keep the camera window stable throughout the animation while including
    # the furthest recorded vehicle both behind and ahead of the ego.
    view_margin_m = 15.0
    if relative_x:
        full_view_min_x = min(relative_x) - view_margin_m
        full_view_max_x = max(relative_x) + view_margin_m
    else:
        full_view_min_x, full_view_max_x = -90.0, 130.0

    ax.set_title("Recorded replay — full recorded traffic/observation scene")

    vehicle_patches = []
    trail_x, trail_y = [], []
    trail, = ax.plot([], [], linewidth=1.5, linestyle=":")
    info_text = ax.text(
        0.015, 0.985, "", transform=ax.transAxes, va="top", ha="left",
        fontsize=9, bbox={"boxstyle": "round", "alpha": 0.85}
    )
    status_text = ax.text(
        0.985, 0.985, "", transform=ax.transAxes, va="top", ha="right",
        fontsize=10, weight="bold"
    )
    ego_label = ax.text(
        0.0, 0.0, "EGO", ha="center", va="bottom",
        fontsize=9, weight="bold", color="#0755a3", zorder=10
    )

    def draw(frame_index):
        frame = frames[frame_index]
        vehicles = frame.get("vehicles", [])
        ego = next((v for v in vehicles if v.get("is_ego")), None)
        if ego is None and vehicles:
            ego = vehicles[0]
        if ego is not None:
            ego_pos = ego.get("position_xy_m", [0.0, 0.0])
            centre_x = float(ego_pos[0])
            trail_x.append(centre_x)
            trail_y.append(float(ego_pos[1]))
            ax.set_xlim(
                centre_x + full_view_min_x,
                centre_x + full_view_max_x
            )
            trail.set_data(trail_x, trail_y)

        while vehicle_patches:
            patch = vehicle_patches.pop()
            patch.remove()

        for vehicle in vehicles:
            pos = vehicle.get("position_xy_m")
            if not pos or len(pos) < 2:
                continue
            is_ego = bool(vehicle.get("is_ego", False))
            try:
                heading = float(vehicle.get("heading_rad", 0.0))
                length = float(vehicle.get("length_m", 5.0))
                width = float(vehicle.get("width_m", 2.0))
                corners = rotated_rectangle(pos, heading, length, width)
            except (TypeError, ValueError):
                continue
            patch = Polygon(
                corners, closed=True,
                facecolor="#1687ff" if is_ego else "#8c969f",
                edgecolor="#063d78" if is_ego else "#353a40",
                linewidth=1.4 if is_ego else 0.8,
                alpha=0.95 if is_ego else 0.78,
                zorder=5 if is_ego else 3,
            )
            ax.add_patch(patch)
            vehicle_patches.append(patch)
            if is_ego:
                ego_label.set_position((float(pos[0]), float(pos[1]) + width / 2 + 0.3))
                ego_label.set_visible(True)

        if ego is None:
            ego_label.set_visible(False)

        safety = frame.get("safety_info") or {}
        step_info = frame.get("step_info") or {}
        reward = frame.get("reward")
        reward_text = "n/a" if reward is None else f"{float(reward):+.3f}"
        reward_components = frame.get("reward_components") or {}
        edm = reward_components.get("edm_warning") or {}
        edm_score = edm.get("warning_score", edm.get("edm_warning_score", "n/a"))
        ego_speed = next(
            (v.get("speed_mps") for v in vehicles if v.get("is_ego")), None
        )
        speed_text = "n/a" if ego_speed is None else f"{float(ego_speed):.1f} m/s"
        edm_text = "n/a" if not isinstance(edm_score, (int, float)) else f"{float(edm_score):.3f}"
        info_text.set_text(
            f"phase: {start.get('phase')}   episode: {start.get('episode_number')}\n"
            f"step: {frame.get('step')} / {len(frames) - 1}   "
            f"action: {frame.get('action')}   target lane: {frame.get('target_lane')}\n"
            f"speed: {speed_text}   reward: {reward_text}   EDM warning: {edm_text}\n"
            f"lane change: {step_info.get('lane_change_completed_instantly', False)}   "
            f"collision: {step_info.get('collision', False)}\n"
            f"blocked: {safety.get('lane_change_blocked', False)}   "
            f"reason: {safety.get('lane_change_rejection_reason', 'n/a')}"
        )
        if bool(step_info.get("collision", False)) or any(
            bool(v.get("crashed", False)) for v in vehicles if v.get("is_ego")
        ):
            status_text.set_text("COLLISION")
            status_text.set_color("red")
        else:
            status_text.set_text("RECORDED REPLAY")
            status_text.set_color("#087443")
        return [trail, info_text, status_text, ego_label, *vehicle_patches]

    interval = max(1, int(1000 / max(0.1, float(start.get("policy_frequency_hz", 5)) * playback_speed)))
    animation = FuncAnimation(
        fig, draw, frames=len(frames), interval=interval,
        blit=False, repeat=False, cache_frame_data=False
    )
    fig.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        writer = "pillow"
        animation.save(save_path, writer=writer, dpi=120)
        print(f"[REPLAY] animation saved: {os.path.abspath(save_path)}")
    # Keep a reference alive until show() completes.
    plt.show()
    return animation


def main():
    parser = argparse.ArgumentParser(
        description="Replay a recorded Q_EDM training episode; no new environment or policy is created."
    )
    parser.add_argument("--archive", default=DEFAULT_ARCHIVE, help=f"JSONL archive (default: {DEFAULT_ARCHIVE}).")
    parser.add_argument("--phase", default=DEFAULT_PHASE,
                        help=f"Recorded phase to replay (default: {DEFAULT_PHASE}; Q_EDM.py records online training as edm_actor_critic).")
    parser.add_argument("--episode", type=int, default=DEFAULT_EPISODE, help="1-based episode number within the selected phase.")
    parser.add_argument("--run-id", default=None, help="Optional exact run_id; without it, the newest matching episode is used.")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier (default: 1.0).")
    parser.add_argument("--list", action="store_true", help="List recorded episodes and exit.")
    parser.add_argument("--strict-archive", action="store_true", help="Stop at the first malformed JSONL record instead of skipping malformed lines.")
    parser.add_argument("--save", default=DEFAULT_REPLAY_PATH,
                        help=f"Output .gif path (default: {DEFAULT_REPLAY_PATH}).")
    args = parser.parse_args()

    records = load_archive(args.archive, strict=args.strict_archive)
    episodes = grouped_episodes(records)
    if args.list:
        list_episodes(episodes)
        return
    key, episode = find_episode(episodes, args.phase, args.episode, args.run_id)
    start = episode["start"]
    frames = build_frames(episode)
    print(f"[REPLAY] archive: {os.path.abspath(args.archive)}")
    print(f"[REPLAY] episode key: {key}")
    print(f"[REPLAY] recorded frames: {len(frames)} (including initial state)")
    print("[REPLAY] source: Q_EDM.py JSONL snapshots")
    print("[REPLAY] policy inference: disabled; simulator stepping: disabled")
    replay_episode(start, frames, playback_speed=args.speed, save_path=args.save)


if __name__ == "__main__":
    main()
