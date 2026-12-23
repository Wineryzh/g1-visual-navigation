#!/usr/bin/env python3
"""Operator-run, odometry-closed-loop G1/SONIC straight-line walk.

This script never launches or stops the C++ controller. The operator must start
it separately with --input-type zmq_manager. --execute and two console prompts
are required before this script publishes any command.
"""

import argparse
import math
import os
from pathlib import Path
import socket
import sys
import threading
import time


ROOT = Path(__file__).resolve().parent.parent / "GR00T-WholeBodyControl-main"
sys.path.insert(0, str(ROOT / "external_dependencies/unitree_sdk2_python"))
sys.path.insert(0, str(ROOT / "gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/tests"))

TOPIC = "rt/odommodestate"
PERIOD = 0.1
MAX_ODOM_AGE = 0.3


def controller_pids(interface):
    """Only accept one local SONIC instance using the requested DDS interface."""
    matches = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            args = (entry / "cmdline").read_bytes().split(b"\0")
        except (OSError, PermissionError):
            continue
        if not args or Path(os.fsdecode(args[0])).name != "g1_deploy_onnx_ref":
            continue
        words = [os.fsdecode(arg) for arg in args if arg]
        if len(words) < 2 or words[1] != interface:
            raise RuntimeError(f"SONIC PID {entry.name} uses a different DDS interface")
        if "--input-type" not in words or words[words.index("--input-type") + 1:][:1] != ["zmq_manager"]:
            raise RuntimeError(f"SONIC PID {entry.name} uses keyboard input; restart with --input-type zmq_manager")
        if "--zmq-host" in words and words[words.index("--zmq-host") + 1:][:1] not in (["localhost"], ["127.0.0.1"]):
            raise RuntimeError(f"SONIC PID {entry.name} does not use localhost ZMQ")
        matches.append(int(entry.name))
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly one SONIC controller, found {len(matches)}")
    return matches[0]


class Odom:
    def __init__(self, interface):
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_

        self.lock = threading.Lock()
        self.data = None
        self.count = 0
        ChannelFactoryInitialize(0, interface)
        self.subscriber = ChannelSubscriber(TOPIC, SportModeState_)
        self.subscriber.Init(self._receive, 10)

    def _receive(self, state):
        position = tuple(float(x) for x in state.position[:2])
        velocity = tuple(float(x) for x in state.velocity[:2])
        now = time.monotonic()
        if not all(math.isfinite(x) for x in position + velocity):
            return
        with self.lock:
            self.count += 1
            self.data = (now, position, velocity, self.count)

    def latest(self):
        with self.lock:
            sample = self.data
        if sample is None or time.monotonic() - sample[0] > MAX_ODOM_AGE:
            raise RuntimeError(f"No fresh {TOPIC} sample (>{MAX_ODOM_AGE:.1f}s)")
        return sample

    def wait(self, seconds=3.0):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            try:
                return self.latest()
            except RuntimeError:
                time.sleep(0.05)
        raise RuntimeError(f"No fresh {TOPIC} samples")


def distance_xy(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def ensure_controller_alive(pid):
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        cmdline = b""
    if b"g1_deploy_onnx_ref" not in cmdline:
        raise RuntimeError("SONIC C++ controller exited; cancelling distance test")


def speed_for_remaining(remaining, cruise):
    """Cruise at requested speed; taper near the target to limit overshoot."""
    if remaining > 0.4:
        return cruise
    if remaining > 0.18:
        return min(cruise, 0.25)
    return min(cruise, 0.12)


def idle(publisher, seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        publisher.send_planner(mode=0, movement=[0, 0, 0], facing=[1, 0, 0], speed=0.0, height=-1.0)
        time.sleep(PERIOD)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interface", default="enx6c1ff7d0ef4b")
    parser.add_argument("--distance", type=float, default=1.0, help="metres, measured planar displacement")
    parser.add_argument("--speed", type=float, default=0.5, help="maximum cruise speed in m/s")
    parser.add_argument("--idle-only", action="store_true", help="activate SONIC policy in IDLE without walking")
    parser.add_argument("--execute", action="store_true", help="enable real motor control after prompts")
    args = parser.parse_args()
    if not 0.1 <= args.distance <= 1.0 or not 0.1 <= args.speed <= 0.5:
        parser.error("distance must be 0.1–1.0 m and speed 0.1–0.5 m/s")
    if args.idle_only and not args.execute:
        parser.error("--idle-only requires --execute")
    if args.interface not in {name for _, name in socket.if_nameindex()}:
        parser.error(f"network interface {args.interface!r} not present")

    pid = controller_pids(args.interface)
    odom = Odom(args.interface)
    first = odom.wait()
    time.sleep(0.5)
    second = odom.latest()
    if second[3] - first[3] < 10:
        raise RuntimeError("Odometry update rate too low")
    if distance_xy(first[1], second[1]) > 0.05:
        raise RuntimeError("Robot is already moving; refusing to start")
    print(f"SONIC PID {pid}; {TOPIC} live; position={second[1]}; target={args.distance:.2f} m; cruise={args.speed:.2f} m/s")
    if not args.execute:
        print("Read-only check complete. Add --execute to activate the controller and walk.")
        return

    input("Robot supported, path clear, remote stop operator ready? Press Enter to activate IDLE, or Ctrl+C to cancel: ")
    from test_zmq_manager import ZMQPublisher

    publisher = ZMQPublisher(host="127.0.0.1", verbose=False)
    armed = False
    try:
        for _ in range(25):
            ensure_controller_alive(pid)
            odom.latest()
            publisher.send_command(start=True, stop=False, planner=True)
            publisher.send_planner(mode=0, movement=[0, 0, 0], facing=[1, 0, 0], speed=0.0, height=-1.0)
            armed = True
            time.sleep(0.2)
        ensure_controller_alive(pid)
        if args.idle_only:
            print("IDLE check complete. No walking command sent; SONIC C++ remains active.", flush=True)
            return
        input("SONIC IDLE stable? Press Enter to walk, or Ctrl+C to cancel: ")
        ensure_controller_alive(pid)
        start = odom.latest()[1]
        print(f"Walking from {start}; Ctrl+C requests IDLE; use the physical remote stop if unstable.", flush=True)
        t0 = time.monotonic()
        last_report = t0
        last_progress = t0
        best = 0.0
        while True:
            ensure_controller_alive(pid)
            now = time.monotonic()
            _, position, velocity, _ = odom.latest()
            travelled = distance_xy(start, position)
            if travelled > best + 0.01:
                best = travelled
                last_progress = now
            remaining = args.distance - travelled
            if remaining <= 0.05:
                print(f"Stop threshold reached at {travelled:.3f} m", flush=True)
                break
            if now - t0 > max(2.0, min(4.0, 2.5 * args.distance / args.speed)):
                raise RuntimeError(f"Walking timeout at {travelled:.3f} m")
            if now - last_progress > 1.2:
                raise RuntimeError(f"Odometry shows no forward progress at {travelled:.3f} m")
            if math.hypot(*velocity) > args.speed + 0.45:
                raise RuntimeError(f"Unexpected odometry speed {math.hypot(*velocity):.2f} m/s")
            command_speed = speed_for_remaining(remaining, args.speed)
            publisher.send_planner(mode=1, movement=[1, 0, 0], facing=[1, 0, 0], speed=command_speed, height=-1.0)
            if now - last_report >= 0.5:
                print(f"distance={travelled:.3f} m, remaining={remaining:.3f} m, command={command_speed:.2f} m/s", flush=True)
                last_report = now
            time.sleep(PERIOD)
        idle(publisher, 4.0)
        final = odom.latest()[1]
        print(f"Final measured planar displacement: {distance_xy(start, final):.3f} m; lateral/visual measurement still required.", flush=True)
    finally:
        if armed:
            try:
                if Path(f"/proc/{pid}/cmdline").exists():
                    idle(publisher, 3.0)
            except Exception as exc:
                print(f"IDLE publish failed: {exc}; use physical remote stop", file=sys.stderr)
        publisher.close()
        print("SONIC C++ remains active in IDLE. Do not exit it until the robot is supported.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, KeyboardInterrupt) as exc:
        print(f"Stopped: {exc}", file=sys.stderr)
        raise SystemExit(1)
