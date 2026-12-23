#!/usr/bin/env python3
"""Measure a G1 walk while driving the proven SONIC keyboard planner.

The operator starts SONIC in keyboard mode, presses Enter then ], and confirms
stable IDLE standing. This script then sends only local keyboard-equivalent
planner keys through the launcher's FIFO. It never starts or stops SONIC.
"""

import argparse
import math
import os
from pathlib import Path
import socket
import sys
import time

from sonic_real_distance_walk import Odom, distance_xy


FIFO = Path(f"/tmp/sonic_g1_keys_{os.getuid()}.fifo")
PERIOD = 0.1


def controller_pid(interface):
    matches = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            args = [os.fsdecode(arg) for arg in (entry / "cmdline").read_bytes().split(b"\0") if arg]
        except OSError:
            continue
        if not args or Path(args[0]).name != "g1_deploy_onnx_ref":
            continue
        try:
            environ = (entry / "environ").read_bytes()
        except OSError:
            raise RuntimeError(f"Cannot inspect SONIC PID {entry.name} bridge configuration")
        if len(args) < 2 or args[1] != interface:
            raise RuntimeError(f"SONIC PID {entry.name} uses the wrong DDS interface")
        if "--input-type" not in args or args[args.index("--input-type") + 1:][:1] != ["keyboard"]:
            raise RuntimeError("SONIC is not running in the proven keyboard mode")
        if f"SONIC_KEY_FIFO={FIFO}".encode() not in environ.split(b"\0"):
            raise RuntimeError("SONIC was not started with the keyboard bridge launcher")
        matches.append(int(entry.name))
    if len(matches) != 1 or not FIFO.is_fifo():
        raise RuntimeError(f"Expected one bridged keyboard SONIC and FIFO {FIFO}; found {len(matches)} controllers")
    return matches[0]


def send_key(fd, key):
    os.write(fd, key.encode("ascii"))


def stop_walking(fd):
    for _ in range(5):
        try:
            send_key(fd, "r")  # planner momentum reset; policy remains in IDLE
        except OSError:
            break
        time.sleep(PERIOD)


def walk_timeout(distance):
    """Allow planner ramp-up and slow-down while keeping a hard time limit."""
    return max(4.0, min(5.0, 2.5 * distance / 0.5 + 1.5))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interface", default="enx6c1ff7d0ef4b")
    parser.add_argument("--distance", type=float, default=0.5)
    parser.add_argument("--execute", action="store_true", help="allow walk after operator prompt")
    args = parser.parse_args(argv)
    if not 0.1 <= args.distance <= 1.0:
        parser.error("distance must be 0.1–1.0 m")
    if args.interface not in {name for _, name in socket.if_nameindex()}:
        parser.error(f"DDS interface {args.interface!r} not present")

    pid = controller_pid(args.interface)
    odom = Odom(args.interface)
    before = odom.wait()
    time.sleep(0.5)
    after = odom.latest()
    if after[3] - before[3] < 10:
        raise RuntimeError("Odometry update rate too low")
    if distance_xy(before[1], after[1]) > 0.05:
        raise RuntimeError("Robot is moving before the test")
    print(f"Keyboard SONIC PID {pid}; odometry live; target={args.distance:.2f} m, initial speed=0.50 m/s")
    if not args.execute:
        print("Read-only check passed. Add --execute to walk.")
        return

    input("Confirm stable standing, support, clear path and physical remote stop; press Enter to walk, Ctrl+C to cancel: ")
    if not Path(f"/proc/{pid}/cmdline").exists():
        raise RuntimeError("SONIC controller exited before walk")
    fd = os.open(FIFO, os.O_WRONLY | os.O_NONBLOCK)
    try:
        start = odom.latest()[1]
        send_key(fd, "y")  # SLOW_WALK at 0.5 m/s
        time.sleep(0.2)
        send_key(fd, "w")  # keyboard planner sets persistent forward momentum
        t0 = time.monotonic()
        last_progress = t0
        last_report = t0
        best = 0.0
        taper_stage = 0
        while True:
            if not Path(f"/proc/{pid}/cmdline").exists():
                raise RuntimeError("SONIC controller exited during walk")
            now = time.monotonic()
            _, position, velocity, _ = odom.latest()
            travelled = distance_xy(start, position)
            if travelled > best + 0.01:
                best = travelled
                last_progress = now
            remaining = args.distance - travelled
            if remaining <= 0.05:
                print(f"Stop threshold: {travelled:.3f} m", flush=True)
                break
            if now - t0 > walk_timeout(args.distance):
                raise RuntimeError(f"Walking timeout at {travelled:.3f} m after {now - t0:.1f} s")
            if now - last_progress > 1.2:
                raise RuntimeError(f"Odometry shows no progress at {travelled:.3f} m")
            if math.hypot(*velocity) > 0.95:
                raise RuntimeError(f"Unexpected speed {math.hypot(*velocity):.2f} m/s")
            if remaining <= 0.4 and taper_stage == 0:
                send_key(fd, "99")  # 0.5 -> 0.3 m/s
                taper_stage = 1
            if remaining <= 0.18 and taper_stage == 1:
                send_key(fd, "9")   # 0.3 -> 0.2 m/s (slow-walk minimum)
                taper_stage = 2
            send_key(fd, "w")  # heartbeat; C++ resets momentum if this stops for 600 ms
            if now - last_report >= 0.5:
                print(f"distance={travelled:.3f} m, remaining={remaining:.3f} m", flush=True)
                last_report = now
            time.sleep(PERIOD)
    finally:
        stop_walking(fd)
        os.close(fd)

    time.sleep(3.0)
    final = odom.latest()[1]
    print(f"Final odometry displacement: {distance_xy(start, final):.3f} m. Verify with floor marks/tape.")
    print("SONIC keyboard policy remains active in IDLE. Support the G1 before pressing O to exit.")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, KeyboardInterrupt, OSError) as exc:
        print(f"Stopped: {exc}", file=sys.stderr)
        raise SystemExit(1)
