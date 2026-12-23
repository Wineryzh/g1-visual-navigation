"""Read G1 high-level motion state over DDS without sending commands."""

from __future__ import annotations

import argparse
import math
import threading
import time


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("interface", help="network interface connected to G1")
    parser.add_argument("--seconds", type=float, default=8.0)
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("--seconds must be positive")

    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

    ChannelFactoryInitialize(0, args.interface)
    topics = {
        "rt/odommodestate": SportModeState_,
        "rt/sportmodestate": SportModeState_,
        "rt/lf/sportmodestate": SportModeState_,
        "rt/lf/lowstate": LowState_,
    }
    lock = threading.Lock()
    latest: dict[str, tuple[int, float, object]] = {}
    subscribers = []

    for topic, message_type in topics.items():
        def on_state(state: object, topic: str = topic) -> None:
            with lock:
                previous = latest.get(topic)
                latest[topic] = (1 if previous is None else previous[0] + 1, time.monotonic(), state)

        subscriber = ChannelSubscriber(topic, message_type)
        subscriber.Init(on_state, 10)
        subscribers.append(subscriber)

    print(f"Read-only DDS probe on {args.interface}, domain 0, for {args.seconds:g} s")
    print("Subscribing to: " + ", ".join(topics))
    deadline = time.monotonic() + args.seconds
    while time.monotonic() < deadline:
        time.sleep(min(1.0, max(0.0, deadline - time.monotonic())))
        with lock:
            snapshot = dict(latest)
        for topic, (count, received_at, state) in snapshot.items():
            try:
                yaw = math.degrees(float(state.imu_state.rpy[2]))
                if hasattr(state, "position"):
                    x, y, z = (float(v) for v in state.position)
                    values = f"position=({x:.3f}, {y:.3f}, {z:.3f}) m, yaw={yaw:.1f} deg"
                else:
                    values = f"IMU yaw={yaw:.1f} deg (lowstate has no global position)"
                    values += f", mode_machine={state.mode_machine}, joint0={float(state.motor_state[0].q):.3f} rad"
                if hasattr(state, "mode"):
                    values += f", mode={state.mode}"
                values += f", age={time.monotonic() - received_at:.2f} s"
            except (AttributeError, IndexError, TypeError, ValueError) as exc:
                values = f"state received but fields could not be decoded: {exc}"
            print(f"{topic}: {count} messages; {values}", flush=True)

    if not latest:
        print("No G1 state received. Ping success alone does not verify DDS discovery.")
        return 1
    if not any(hasattr(state, "position") for _, _, state in latest.values()):
        print("Lowstate arrived, but no position-bearing state did.")
    print("DDS state reception verified. No motion command was sent.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
