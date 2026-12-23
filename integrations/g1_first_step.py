"""One supervised, bounded G1 forward-step test from the host PC."""

from __future__ import annotations

import argparse
import math
import time

from integrations.g1_motion import G1MotionAdapter, G1SdkBackend, MotionConfig


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distance-cm", type=float, required=True)
    parser.add_argument("--speed-mps", type=float, required=True)
    parser.add_argument("--execute", action="store_true", help="actually send motion commands")
    args = parser.parse_args()
    if not 0 < args.distance_cm <= 100 or not 0 < args.speed_mps <= 0.5:
        parser.error("distance must be 0-100 cm and speed must be 0-0.5 m/s")
    if not args.execute:
        print("Dry run: pass --execute to send a command to the robot.")
        return 0

    backend = G1SdkBackend(network_interface="enx6c1ff7d0ef4b")
    deadline = time.monotonic() + 3.0
    start = backend.pose()
    while start is None and time.monotonic() < deadline:
        time.sleep(0.1)
        start = backend.pose()
    if start is None or time.monotonic() - start.observed_at > 0.5:
        print("No fresh odometry; test cancelled before sending motion.")
        return 1

    print(f"Start: x={start.x:.3f} m, y={start.y:.3f} m, yaw={math.degrees(start.yaw):.1f} deg", flush=True)
    config = MotionConfig(
        forward_speed=args.speed_mps,
        command_period=0.1,
        pose_timeout=0.5,
        distance_tolerance=0.03,
        timeout_factor=1.0,
        timeout_margin=0.2,
        max_distance_cm=args.distance_cm,
        max_chunks=1,
    )
    adapter = G1MotionAdapter(backend, config)
    try:
        deadline_seconds = args.distance_cm / 100 / args.speed_mps + config.timeout_margin
        stop_cm = max(0.0, args.distance_cm - 100 * config.distance_tolerance)
        print(
            f"Command: forward {args.distance_cm:g} cm at {args.speed_mps:g} m/s; "
            f"stop at {stop_cm:g} cm or after ~{deadline_seconds:.2f} s",
            flush=True,
        )
        adapter.execute_text(f"forward {args.distance_cm:g} cm")
        print("Command completed and zero velocity sent.", flush=True)
        return_code = 0
    except Exception as exc:
        print(f"Command ended with {type(exc).__name__}: {exc}", flush=True)
        return_code = 1
    finally:
        try:
            backend.stop()
            print("Final zero-velocity command sent.", flush=True)
        except Exception as exc:
            print(f"Final zero-velocity command failed: {type(exc).__name__}: {exc}", flush=True)
            return_code = 1

    end = backend.pose()
    if end is not None:
        dx, dy = end.x - start.x, end.y - start.y
        forward = dx * math.cos(start.yaw) + dy * math.sin(start.yaw)
        print(f"End: x={end.x:.3f} m, y={end.y:.3f} m; forward displacement={forward:.3f} m", flush=True)
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
