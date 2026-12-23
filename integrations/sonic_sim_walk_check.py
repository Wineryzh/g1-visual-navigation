#!/usr/bin/env python3
"""Run a loopback-only SONIC/MuJoCo walking smoke test.

This script always selects the local ``lo`` DDS interface and binds ZMQ only
to 127.0.0.1. It does not address the physical robot.
"""

import math
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

import zmq

from g1_motion import Action, MotionConfig, parse_navida_actions
from navida_worker import NaVIDAWorker

ROOT = Path(__file__).resolve().parent.parent / "GR00T-WholeBodyControl-main"
DEPLOY = ROOT / "gear_sonic_deploy"
VENV = ROOT / ".venv_sim_host"
sys.path.insert(0, str(ROOT / "external_dependencies/unitree_sdk2_python"))
sys.path.insert(0, str(ROOT / "gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/tests"))

from test_zmq_manager import ZMQPublisher  # noqa: E402
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber  # noqa: E402
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import OdoState_  # noqa: E402


def stop_process(proc):
    if proc is None or proc.poll() is not None:
        return
    os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=4)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def wait_for_log(proc, path, marker, seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if marker in path.read_text(errors="replace"):
            return
        if proc.poll() is not None:
            raise RuntimeError(f"SONIC exited early ({proc.returncode}). See {path}")
        time.sleep(0.2)
    raise TimeoutError(f"C++ did not reach: {marker}")


def yaw_from_odom(quaternion):
    w, x, y, z = quaternion
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def fresh_pose(latest):
    sample = latest()
    if sample is None or time.monotonic() - sample[0] > 0.5:
        raise RuntimeError("Simulator odometry is missing or stale")
    return sample


def turn_in_place(action, latest, pub):
    _, start, start_yaw = fresh_pose(latest)
    target_yaw = start_yaw + math.radians(action.amount) * (1 if action.kind == "left" else -1)
    heading_offset = 0.0
    offset_limit = math.radians(15)
    correction_at = time.monotonic() + 2.0
    deadline = time.monotonic() + 10.0
    within_tolerance_since = None
    print(f"First NaVIDA action: turn {action.kind} {action.amount:g} degrees", flush=True)
    while time.monotonic() < deadline:
        now = time.monotonic()
        _, position, yaw = fresh_pose(latest)
        change = math.remainder(yaw - start_yaw, math.tau)
        error = math.remainder(target_yaw - yaw, math.tau)
        drift = math.dist(start[:2], position[:2])
        if drift > 0.30 or position[2] < start[2] - 0.15:
            raise RuntimeError(f"Simulator left the standing envelope: yaw {math.degrees(change):.1f}°, drift {drift:.3f} m")
        if abs(error) <= math.radians(5):
            if within_tolerance_since is None:
                within_tolerance_since = now
            if now - within_tolerance_since >= 1.0:
                print(f"Turn passed: yaw change {math.degrees(change):.1f}°, "
                      f"error {math.degrees(error):+.1f}°, drift {drift:.3f} m", flush=True)
                return
        else:
            within_tolerance_since = None
            if now >= correction_at:
                # Give each revised reference time to take effect before correcting again.
                step = max(-math.radians(5), min(math.radians(5), error))
                heading_offset = max(-offset_limit, min(offset_limit, heading_offset + step))
                correction_at = now + 1.0
        commanded_yaw = target_yaw + heading_offset
        facing = [math.cos(commanded_yaw), math.sin(commanded_yaw), 0]
        pub.send_planner(mode=0, movement=[0, 0, 0], facing=facing, speed=0.0, height=-1.0)
        time.sleep(0.1)
    raise TimeoutError(f"Turn did not settle: yaw change {math.degrees(change):.1f}°, "
                       f"error {math.degrees(error):+.1f}°, drift {drift:.3f} m")


def walk_forward(action, latest, pub):
    _, start, yaw = fresh_pose(latest)
    facing = [math.cos(yaw), math.sin(yaw), 0]
    deadline = time.monotonic() + 6.0
    settled_at = None
    while time.monotonic() < deadline:
        _, position, _ = fresh_pose(latest)
        progress = sum((position[i] - start[i]) * facing[i] for i in range(2))
        if position[2] < start[2] - 0.15:
            raise RuntimeError("Simulator lost standing height")
        if progress >= action.amount / 100 - 0.04 and settled_at is None:
            settled_at = time.monotonic() + 1.5
        if settled_at is not None:
            pub.send_planner(mode=0, movement=[0, 0, 0], facing=facing, speed=0.0, height=-1.0)
            if time.monotonic() >= settled_at:
                print(f"Forward displacement: {progress:.3f} m", flush=True)
                return
        else:
            pub.send_planner(mode=1, movement=facing, facing=facing, speed=0.25, height=-1.0)
        time.sleep(0.1)
    raise TimeoutError(f"Forward action timed out at {progress:.3f} m")


def follow_doorway(directory, latest, pub, target):
    import cv2
    import numpy as np
    from sonic_sim_doorway_check import doorway_tracking_target

    started = time.monotonic()
    _, start, _ = fresh_pose(latest)
    trace = []
    heading = None
    reason = "tracking_time_limit"
    try:
        while time.monotonic() - started < 18.0:
            _, position, yaw = fresh_pose(latest)
            if position[2] < start[2] - 0.15:
                reason = "tracking_lost_standing_height"
                break
            if target is None:
                reason = "tracking_doorway_lost"
                break
            error, distance, clearance, steering = target
            trace.append({
                "time_s": round(time.monotonic() - started, 3),
                "position": position, "heading_error_deg": math.degrees(error),
                "steering_error_deg": math.degrees(steering),
                "jamb_depth_m": distance, "clearance_m": clearance,
            })
            if clearance < 0.75:
                reason = "tracking_forward_corridor_blocked"
                break
            if distance <= 0.69:
                reason = "tracking_near_threshold"
                break
            if abs(error) > math.radians(25):
                reason = "tracking_heading_error"
                break
            desired_heading = yaw + max(-math.radians(15), min(math.radians(15), steering))
            if heading is None:
                heading = desired_heading
            else:
                heading += 0.45 * math.remainder(desired_heading - heading, math.tau)
            facing = [math.cos(heading), math.sin(heading), 0]
            speed = min(0.32, max(0.18, (distance - 0.69) * 0.30))
            pub.send_planner(mode=1, movement=facing, facing=facing, speed=speed, height=-1.0)

            request = directory / "capture.request"
            request.touch()
            deadline = time.monotonic() + 0.65
            while request.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            if request.exists():
                reason = "tracking_camera_timeout"
                break
            target = doorway_tracking_target(
                cv2.imread(str(directory / "camera.png")), np.load(directory / "camera.npy"),
            )
    finally:
        last = latest()
        if last is not None:
            yaw = last[2]
            pub.send_planner(mode=0, movement=[0, 0, 0], facing=[math.cos(yaw), math.sin(yaw), 0],
                             speed=0.0, height=-1.0)
    print(f"Continuous approach: {reason}; {len(trace)} camera updates in "
          f"{time.monotonic() - started:.1f} s", flush=True)
    return reason, trace


def follow_named_target(directory, latest, pub, frame, depth, detection):
    import cv2
    import numpy as np
    from navida_target_check import TargetTracker, measure_forward_clearance, measure_target

    image = cv2.imread(str(frame))
    if image is None:
        raise RuntimeError(f"Cannot read target frame: {frame}")
    tracker = TargetTracker(image, depth, detection)
    _, start, _ = fresh_pose(latest)
    started = time.monotonic()
    trace = []
    bbox = detection["bbox"]
    walking = False
    heading = None
    reason = "target_tracking_time_limit"
    try:
        while time.monotonic() - started < 22.0:
            _, position, yaw = fresh_pose(latest)
            if position[2] < start[2] - .15:
                reason = "target_tracking_lost_standing_height"
                break
            bearing, distance = measure_target(bbox, depth)
            clearance = measure_forward_clearance(depth)
            if distance is None or clearance is None:
                reason = "target_tracking_depth_unavailable"
                break
            if distance <= .85:
                reason = "target_standoff"
                break
            if abs(bearing) <= 12:
                walking = True
            elif abs(bearing) > 24:
                walking = False
            if walking and clearance <= .75:
                reason = "target_forward_blocked"
                break
            desired = yaw - math.radians(bearing)
            heading = desired if heading is None else heading + .45 * math.remainder(desired - heading, math.tau)
            facing = [math.cos(heading), math.sin(heading), 0]
            speed = min(.34, max(.18, (min(distance, clearance) - .85) * .35)) if walking else 0.0
            pub.send_planner(mode=1 if walking else 0, movement=facing if walking else [0, 0, 0],
                             facing=facing, speed=speed, height=-1.0)
            trace.append({"time_s": time.monotonic() - started, "position": position,
                          "target_bearing_deg": bearing, "target_depth_m": distance,
                          "front_clearance_m": clearance, "speed_m_s": speed,
                          "bbox": list(map(float, bbox))})

            request = directory / "capture.request"
            request.touch()
            deadline = time.monotonic() + .65
            while request.exists() and time.monotonic() < deadline:
                time.sleep(.02)
            if request.exists():
                reason = "target_tracking_camera_timeout"
                break
            image = cv2.imread(str(directory / "camera.png"))
            depth = np.load(directory / "camera.npy")
            bbox = tracker.update(image, depth) if image is not None else None
            if bbox is None:
                reason = "target_tracking_lost"
                if trace:
                    trace[-1]["tracker_failure"] = tracker.failure or "image_unavailable"
                break
    finally:
        last = latest()
        if last is not None:
            yaw = last[2]
            pub.send_planner(mode=0, movement=[0, 0, 0], facing=[math.cos(yaw), math.sin(yaw), 0],
                             speed=0.0, height=-1.0)
    print(f"Continuous target approach: {reason}; {len(trace)} updates in "
          f"{time.monotonic() - started:.1f} s", flush=True)
    return reason, trace


def run_navida_demo(goal, max_steps, directory, sim, cpp, latest, pub, doorway_check, worker,
                    continuous_approach=False, hallway=False, approach_target=None,
                    continuous_target=False, stage=None):
    if hallway or doorway_check or approach_target:
        import cv2
        import numpy as np
    if hallway:
        from sonic_sim_hallway import check_hallway_depth
    if doorway_check:
        from sonic_sim_doorway_check import check_doorway_action, doorway_tracking_target
    if approach_target:
        from navida_target_check import check_target_action

    previous = None
    report = {"goal": goal, "rounds": [], "ended_by": "step_limit"}
    if approach_target:
        report["approach_target"] = approach_target
    for round_index in range(1, max_steps + 1):
        request = directory / "capture.request"
        request.touch()
        deadline = time.monotonic() + 5.0
        while request.exists():
            if sim.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError(f"No fresh simulator frame. See {directory}")
            time.sleep(0.05)
        prefix = f"{stage}-" if stage else ""
        frame = directory / f"{prefix}round-{round_index}.png"
        (directory / "camera.png").replace(frame)
        if hallway or doorway_check or approach_target:
            (directory / "camera.npy").replace(frame.with_suffix(".npy"))
        print(f"Round {round_index}: frame saved, running NaVIDA", flush=True)
        started = time.monotonic()
        response = worker.infer(frame, previous, goal)
        elapsed = time.monotonic() - started
        frame.with_suffix(".log").write_text(
            f"Inference wait: {elapsed:.2f} s\nNaVIDA output:\n{response}\n"
        )
        if cpp.poll() is not None or sim.poll() is not None:
            raise RuntimeError(f"Simulation stopped. See {directory}")
        print(f"Round {round_index} ({elapsed:.2f} s): {response}", flush=True)
        entry = {"image": frame.name, "response": response, "inference_wait_s": elapsed,
                 "before": fresh_pose(latest)[1:]}
        report["rounds"].append(entry)
        try:
            action = parse_navida_actions(response, MotionConfig(max_chunks=1))[0]
            stop_reason = "model_stop"
            if approach_target and action.kind != "stop":
                entry["proposed_action"] = {"kind": action.kind, "amount": action.amount}
                detection = worker.locate(frame, approach_target)
                action, reason, details = check_target_action(
                    action, detection, np.load(frame.with_suffix(".npy")),
                )
                entry["target_check"] = {"reason": reason, "detection": detection, **details}
                stop_reason = reason
                print(f"Target check: {reason}; selected {action.kind} {action.amount:g}", flush=True)
            if hallway and action.kind == "forward":
                clearance = check_hallway_depth(np.load(frame.with_suffix(".npy")))
                entry["front_clearance_m"] = clearance
                entry.setdefault("proposed_action", {"kind": action.kind, "amount": action.amount})
                if clearance is None:
                    action, stop_reason = Action("stop"), "hallway_depth_unavailable"
                elif clearance <= 0.75:
                    action, stop_reason = Action("stop"), "hallway_front_standoff"
                else:
                    action = Action("forward", min(action.amount, 100 * (clearance - 0.65)))
            if doorway_check:
                entry["proposed_action"] = {"kind": action.kind, "amount": action.amount}
                image, depth = cv2.imread(str(frame)), np.load(frame.with_suffix(".npy"))
                action, reason = check_doorway_action(action, image, depth)
                entry["doorway_check"] = reason
                stop_reason = reason
                print(f"Doorway check: {reason}; selected {action.kind} {action.amount:g}", flush=True)
            entry["action"] = {"kind": action.kind, "amount": action.amount}
            if action.kind == "stop":
                report["ended_by"] = stop_reason
                break
            if continuous_target:
                reason, trace = follow_named_target(
                    directory, latest, pub, frame, np.load(frame.with_suffix(".npy")), detection,
                )
                entry["continuous_target_tracking"] = trace
                report["ended_by"] = reason
                break
            if action.kind == "forward":
                if continuous_approach:
                    target = doorway_tracking_target(image, depth)
                    if target is not None and abs(target[0]) <= math.radians(12):
                        print("Doorway locked; approaching using live camera feedback.", flush=True)
                        reason, trace = follow_doorway(directory, latest, pub, target)
                        entry["continuous_tracking"] = trace
                        report["ended_by"] = reason
                        break
                walk_forward(action, latest, pub)
            else:
                turn_in_place(action, latest, pub)
        except (ValueError, RuntimeError, TimeoutError) as exc:
            report["ended_by"] = "action_failed"
            entry["error"] = str(exc)
            print(f"Action stopped: {exc}", flush=True)
            break
        finally:
            end_pose = latest()
            entry["after"] = end_pose[1:] if end_pose is not None else None
        previous = frame

    _, _, yaw = fresh_pose(latest)
    facing = [math.cos(yaw), math.sin(yaw), 0]
    for _ in range(15):
        pub.send_planner(mode=0, movement=[0, 0, 0], facing=facing, speed=0.0, height=-1.0)
        time.sleep(0.1)

    # Evaluate using the scene geometry only after control has finished.
    _, (x, y, height), yaw = fresh_pose(latest)
    scene = ET.parse(directory / "doorway.xml")
    if hallway:
        door = scene.find(".//geom[@name='hall_closed_door']")
        door_x, door_y, _ = map(float, door.get("pos").split())
        door_front = door_y - float(door.get("size").split()[1])
        standoff = door_front - y
        lateral = abs(x - door_x)
        facing_error = abs(math.degrees(math.remainder(yaw - math.pi / 2, math.tau)))
        contacts = (directory / "hallway_contacts.txt").read_text().splitlines()
        report.update(door_distance_m=standoff, door_lateral_offset_m=lateral,
                      door_facing_error_deg=facing_error, hallway_contacts=contacts)
        arrived = (0.4 <= standoff <= 0.8 and lateral <= 0.25 and facing_error <= 30
                   and height >= 0.5 and not contacts)
    else:
        jambs = [scene.find(f".//geom[@name='{side} door jamb']") for side in ("left", "right")]
        (door_x, first_y, _), (_, second_y, _) = [
            tuple(map(float, jamb.get("pos").split())) for jamb in jambs
        ]
        low_y, high_y = sorted((first_y, second_y))
        arrived = 0.20 <= door_x - x <= 0.75 and low_y + 0.18 <= y <= high_y - 0.18 and height >= 0.5
    report.update(final_position=[x, y, height], stopped_in_doorway_approach=arrived)
    if approach_target:
        report["target_standoff_reached"] = (
            report["ended_by"] == "target_standoff" and height >= .5
            and not report.get("hallway_contacts", [])
        )
    report_path = directory / (f"{stage}.json" if stage else "navigation.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    label = f"Target approach ({approach_target})" if approach_target else "Doorway approach"
    reached = report["target_standoff_reached"] if approach_target else arrived
    print(f"{label}: {'reached' if reached else 'not reached'}; "
          f"final position ({x:.2f}, {y:.2f}) m; ended by {report['ended_by']}.", flush=True)
    print(f"Run report: {report_path}", flush=True)
    return report


def run_target_route(goal, max_steps, directory, sim, cpp, latest, pub, worker,
                     first_target, left_turn, second_target):
    _, position, yaw = fresh_pose(latest)
    route = {"stages": [], "completed": False,
             "start_position": position, "start_yaw_deg": math.degrees(yaw)}
    path = directory / "navigation.json"
    try:
        first = run_navida_demo(
            goal, max_steps, directory, sim, cpp, latest, pub, False, worker, hallway=True,
            approach_target=first_target, continuous_target=True, stage="approach-1",
        )
        route["stages"].append({"target": first_target, "report": "approach-1.json",
                                "reached": first["target_standoff_reached"]})
        if not first["target_standoff_reached"]:
            return

        _, _, initial_yaw = fresh_pose(latest)
        turn = {"left_turn_deg": left_turn, "completed": False}
        route["stages"].append(turn)
        print(f"Route transition: turn left {left_turn:g} degrees.", flush=True)
        segments = math.ceil(left_turn / 45)
        for i in range(1, segments + 1):
            _, _, yaw = fresh_pose(latest)
            desired = initial_yaw + math.radians(left_turn * i / segments)
            correction = math.degrees(math.remainder(desired - yaw, math.tau))
            if abs(correction) > 3:
                turn_in_place(Action("left" if correction > 0 else "right", abs(correction)), latest, pub)
        _, _, yaw = fresh_pose(latest)
        turn["measured_deg"] = math.degrees(math.remainder(yaw - initial_yaw, math.tau))
        turn["completed"] = True

        second = run_navida_demo(
            f"Walk toward the {second_target} and stop in front of it.",
            max_steps, directory, sim, cpp, latest, pub, False, worker, hallway=True,
            approach_target=second_target, continuous_target=True, stage="approach-2",
        )
        route["stages"].append({"target": second_target, "report": "approach-2.json",
                                "reached": second["target_standoff_reached"]})
        route["completed"] = second["target_standoff_reached"]
    except (RuntimeError, TimeoutError, ValueError) as exc:
        route["error"] = str(exc)
        print(f"Route stopped: {exc}", flush=True)
    finally:
        path.write_text(json.dumps(route, ensure_ascii=False, indent=2) + "\n")
        print(f"Route report: {path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--viewer", action="store_true", help="Show the MuJoCo desktop window")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--idle-only", action="store_true")
    modes.add_argument("--navida-turn", help="Execute only the first action from saved NaVIDA text in MuJoCo")
    modes.add_argument("--navida-goal", help="Pass a navigation goal directly")
    modes.add_argument("--ask-goal", action="store_true", help="Type your navigation goal before launching MuJoCo")
    placement = parser.add_mutually_exclusive_group()
    placement.add_argument("--center-doorway", action="store_true", help="Move the doorway directly ahead at the start")
    placement.add_argument("--doorway-angle-deg", type=float, help="Doorway bearing at the start, positive to the left")
    placement.add_argument("--hallway", action="store_true", help="Use the L-shaped hallway and closed office door")
    parser.add_argument("--open-space", action="store_true", help="Remove the corridor walls while keeping the hallway landmarks")
    parser.add_argument("--realistic-doorway", action="store_true", help="Add walls, an open door and a handle around the green frame")
    parser.add_argument("--doorway-check", action="store_true", help="Use simulator RGB and depth to check actions near the green doorway")
    parser.add_argument("--continuous-approach", action="store_true", help="Track the doorway with live camera feedback after a forward decision")
    parser.add_argument("--approach-target", help="Use RGB-D to check a single named approach goal")
    parser.add_argument("--continuous-target", action="store_true", help="Track the approach target between camera frames")
    parser.add_argument("--then-approach-target", help="After the first target, turn left and approach this target")
    parser.add_argument("--then-left-deg", type=float, default=90.0)
    parser.add_argument("--start-yaw-deg", type=float, default=0.0,
                        help="Initial simulation heading offset, positive to the left")
    parser.add_argument("--max-steps", type=int, help="Limit navigation actions to 1–20")
    args = parser.parse_args()
    if args.max_steps is not None and not 1 <= args.max_steps <= 20:
        parser.error("--max-steps must be between 1 and 20")
    if not -45 <= args.start_yaw_deg <= 45:
        parser.error("--start-yaw-deg must be between -45 and 45")
    goal = args.navida_goal
    if args.ask_goal:
        try:
            goal = input("请在一行内输入完整导航目标（建议英文）\n导航目标> ")
        except (EOFError, KeyboardInterrupt):
            print()
            return
        args.viewer = True
    if goal is not None:
        goal = goal.strip()
        if not goal:
            parser.error("导航目标不能为空")
    if args.start_yaw_deg and not goal:
        parser.error("--start-yaw-deg requires a visual navigation goal")
    angle = args.doorway_angle_deg
    if angle is not None and not -40 <= angle <= 40:
        parser.error("--doorway-angle-deg must be between -40 and 40")
    custom_placement = args.center_doorway or angle is not None
    if args.open_space and not args.hallway:
        parser.error("--open-space requires --hallway")
    if args.hallway and goal is None:
        parser.error("--hallway requires --ask-goal or --navida-goal")
    if custom_placement and goal is None:
        parser.error("doorway placement requires --ask-goal or --navida-goal")
    if args.realistic_doorway and not custom_placement:
        parser.error("--realistic-doorway requires --center-doorway or --doorway-angle-deg")
    if args.doorway_check and not args.realistic_doorway:
        parser.error("--doorway-check requires --realistic-doorway")
    if args.continuous_approach and not args.doorway_check:
        parser.error("--continuous-approach requires --doorway-check")
    if args.approach_target is not None:
        args.approach_target = args.approach_target.strip()
        if not goal or not args.approach_target or args.doorway_check:
            parser.error("--approach-target needs a goal and cannot be combined with --doorway-check")
    if args.continuous_target and not args.approach_target:
        parser.error("--continuous-target requires --approach-target")
    if args.then_approach_target is not None:
        args.then_approach_target = args.then_approach_target.strip()
        if not args.hallway or not args.continuous_target or not args.then_approach_target:
            parser.error("--then-approach-target requires --hallway and --continuous-target")
        if not 5 <= args.then_left_deg <= 120:
            parser.error("--then-left-deg must be between 5 and 120")
    max_steps = args.max_steps or (16 if args.hallway else 8 if args.ask_goal else 2)
    turn = None
    if args.navida_turn is not None:
        try:
            turn = parse_navida_actions(args.navida_turn, MotionConfig(max_chunks=1))[0]
        except ValueError as exc:
            parser.error(str(exc))
        if turn.kind not in {"left", "right"}:
            parser.error("--navida-turn requires a left or right turn as the first action")
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{ROOT / 'external_dependencies/unitree_sdk2_python'}:{ROOT}"
    sim_lib = VENV / "lib/python3.10/site-packages/cmeel.prefix/lib"
    env["LD_LIBRARY_PATH"] = f"{sim_lib}:{env.get('LD_LIBRARY_PATH', '')}"
    cpp_env = env.copy()
    trt_lib = DEPLOY / "thirdparty/tensorrt-10.13.3/lib"
    cpp_env["LD_LIBRARY_PATH"] = f"{trt_lib}:/usr/local/cuda-12.9/lib64:{env['LD_LIBRARY_PATH']}"

    if custom_placement or args.hallway:
        if args.open_space:
            run_root = Path("/tmp/navida-open-space-runs")
        elif args.hallway:
            run_root = Path("/tmp/navida-hallway-runs")
        elif angle is not None:
            run_root = Path("/tmp/navida-angled-door-runs")
        else:
            run_root = Path("/tmp/navida-real-door-runs" if args.realistic_doorway else "/tmp/navida-centered-runs")
        run_root.mkdir(mode=0o700, exist_ok=True)
        log_dir = Path(tempfile.mkdtemp(prefix="run-", dir=run_root))
    else:
        log_dir = Path(tempfile.mkdtemp(prefix="sonic-sim-")) if turn or goal else Path(__file__).resolve().parent
    if turn or goal:
        print(f"Simulation logs: {log_dir}", flush=True)
    sim_log = log_dir / "sonic_sim_walk_sim.log"
    cpp_log = log_dir / "sonic_sim_walk_cpp.log"
    sim = cpp = pub = None
    with sim_log.open("w") as sim_out, cpp_log.open("w") as cpp_out:
        try:
            try:
                pub = ZMQPublisher(host="127.0.0.1", verbose=False)
            except zmq.ZMQError as exc:
                if exc.errno != zmq.EADDRINUSE:
                    raise
                raise SystemExit("SONIC 仿真端口 5556 已占用。请关闭上一轮 MuJoCo 窗口后重试。") from exc
            if goal:
                sim_command = [str(Path(__file__).with_name("sonic_sim_camera.py")), str(log_dir)]
                if args.viewer:
                    sim_command.append("--viewer")
                if args.center_doorway:
                    sim_command.append("--center-doorway")
                if angle is not None:
                    sim_command.extend(["--doorway-angle-deg", str(angle)])
                if args.realistic_doorway:
                    sim_command.append("--realistic-doorway")
                if args.hallway:
                    sim_command.append("--hallway")
                if args.open_space:
                    sim_command.append("--open-space")
                if args.doorway_check or args.hallway or args.approach_target:
                    sim_command.append("--capture-depth")
            else:
                sim_command = [str(ROOT / "gear_sonic/scripts/run_sim_loop.py"),
                 "--enable-onscreen" if args.viewer else "--no-enable-onscreen", "--no-enable-offscreen",
                 "--drop-band-on-low-cmd", "--drop-band-delay-s", "5.0"]
            sim = subprocess.Popen(
                [str(VENV / "bin/python"), "-u", *sim_command],
                cwd=ROOT, env=env, stdout=sim_out, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
            time.sleep(2)
            if sim.poll() is not None:
                raise RuntimeError(f"MuJoCo exited during startup. See {sim_log}")
            cpp = subprocess.Popen(
                [str(DEPLOY / "target/release/g1_deploy_onnx_ref"), "lo",
                 "policy/release/model_decoder.onnx", "reference/example/",
                 "--obs-config", "policy/release/observation_config.yaml",
                 "--encoder-file", "policy/release/model_encoder.onnx",
                 "--planner-file", "planner/target_vel/V2/planner_sonic.onnx",
                 "--planner-precision", "16", "--input-type", "zmq_manager",
                 "--output-type", "zmq", "--disable-crc-check"],
                cwd=DEPLOY, env=cpp_env, stdout=cpp_out, stderr=subprocess.STDOUT,
                # Navigation text belongs to this script; SONIC uses ZMQ.
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )

            ChannelFactoryInitialize(0, "lo")
            positions = []
            latest_pose = None

            def on_odom(msg):
                nonlocal latest_pose
                timestamp = time.monotonic()
                position = tuple(msg.position[:3])
                positions.append((timestamp, position))
                latest_pose = (timestamp, position, yaw_from_odom(msg.orientation))

            sub = ChannelSubscriber("rt/odostate", OdoState_)
            sub.Init(on_odom, 10)
            wait_for_log(cpp, cpp_log, "G1Deploy object created successfully!", 90)
            print("C++ ready; odometry samples:", len(positions), flush=True)

            for _ in range(10):
                pub.send_command(start=True, stop=False, planner=True)
                pub.send_planner(mode=0, movement=[0, 0, 0], facing=[1, 0, 0],
                                 speed=0.0, height=-1.0)
                time.sleep(0.2)
            for _ in range(35):
                pub.send_planner(mode=0, movement=[0, 0, 0], facing=[1, 0, 0],
                                 speed=0.0, height=-1.0)
                time.sleep(0.2)

            start = positions[-1][1] if positions else None
            if turn or goal:
                wait_for_log(cpp, cpp_log, "transitioning to CONTROL", 2)
                if args.start_yaw_deg:
                    _, _, yaw = fresh_pose(lambda: latest_pose)
                    initial_error = math.remainder(args.start_yaw_deg - math.degrees(yaw), 360)
                    print(f"Setting test start yaw to {args.start_yaw_deg:+g} degrees.", flush=True)
                    if abs(initial_error) > 3:
                        turn_in_place(Action("left" if initial_error > 0 else "right", abs(initial_error)),
                                      lambda: latest_pose, pub)
                if turn:
                    turn_in_place(turn, lambda: latest_pose, pub)
                else:
                    python = ROOT.parent / ".venv_navida_infer/bin/python"
                    with NaVIDAWorker(python, log_dir / "navida_worker.log") as worker:
                        if args.then_approach_target:
                            run_target_route(goal, max_steps, log_dir, sim, cpp, lambda: latest_pose,
                                             pub, worker, args.approach_target, args.then_left_deg,
                                             args.then_approach_target)
                        else:
                            run_navida_demo(goal, max_steps, log_dir, sim, cpp,
                                            lambda: latest_pose, pub, args.doorway_check, worker,
                                            args.continuous_approach, args.hallway, args.approach_target,
                                            args.continuous_target)
                if args.viewer:
                    print("Simulation complete. Close the MuJoCo window to exit.", flush=True)
                    sim.wait()
                return
            if args.idle_only:
                for _ in range(50):
                    pub.send_planner(mode=0, movement=[0, 0, 0], facing=[1, 0, 0],
                                     speed=0.0, height=-1.0)
                    time.sleep(0.2)
                end = positions[-1][1] if positions else None
                print("Idle start:", start, "Idle end:", end, flush=True)
                if start and end:
                    print("10 s idle displacement (m):", math.dist(start[:2], end[:2]), flush=True)
                    print("10 s idle height range (m):",
                          min(p[1][2] for p in positions),
                          max(p[1][2] for p in positions), flush=True)
                return
            walk_start_time = time.monotonic()
            stop_threshold_m = 0.95
            for _ in range(80):
                forward = positions[-1][1][0] - start[0] if positions and start else 0.0
                remaining = 1.0 - forward
                if forward >= stop_threshold_m:
                    break
                speed = 0.5 if remaining > 0.5 else (0.25 if remaining > 0.2 else 0.12)
                pub.send_planner(mode=2, movement=[1, 0, 0], facing=[1, 0, 0],
                                 speed=speed, height=-1.0)
                time.sleep(0.1)
            after_walk = positions[-1][1] if positions else None
            walk_command_duration = time.monotonic() - walk_start_time
            for _ in range(30):
                pub.send_planner(mode=0, movement=[0, 0, 0], facing=[1, 0, 0],
                                 speed=0.0, height=-1.0)
                time.sleep(0.1)
            end = positions[-1][1] if positions else None
            pub.send_command(start=False, stop=True, planner=True)
            time.sleep(0.5)
            print("Start:", start, "After walk:", after_walk,
                  "After idle:", end, "Samples:", len(positions), flush=True)
            if start and after_walk and end:
                print("Walk command duration (s):", walk_command_duration, flush=True)
                print("Forward distance at idle switch (m):", after_walk[0] - start[0], flush=True)
                print("Walk phase displacement (m):", math.dist(start[:2], after_walk[:2]), flush=True)
                print("Idle phase drift (m):", math.dist(after_walk[:2], end[:2]), flush=True)
                print("Total planar displacement (m):", math.dist(start[:2], end[:2]), flush=True)
                post_start_heights = [p[1][2] for p in positions if p[0] >= walk_start_time]
                print("Minimum height after walk command (m):", min(post_start_heights), flush=True)
        finally:
            try:
                if pub is not None:
                    try:
                        pub.send_command(start=False, stop=True, planner=True)
                    finally:
                        pub.close()
            finally:
                stop_process(cpp)
                stop_process(sim)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n仿真已停止。")
