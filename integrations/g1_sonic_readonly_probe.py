"""Read G1 state topics needed for SONIC without publishing commands."""

import argparse
from pathlib import Path
import socket
import sys
import threading
import time


REPO = Path(__file__).resolve().parent.parent / "GR00T-WholeBodyControl-main"
sys.path.insert(0, str(REPO / "external_dependencies/unitree_sdk2_python"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("interface", help="wired G1 network interface")
    parser.add_argument("--seconds", type=float, default=8.0)
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("--seconds must be positive")
    if args.interface not in {name for _, name in socket.if_nameindex()}:
        parser.error(f"network interface {args.interface!r} is not present")

    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_, OdoState_
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_
    from unitree_sdk2py.idl.nav_msgs.msg.dds_ import Odometry_

    ChannelFactoryInitialize(0, args.interface)
    types = {
        "rt/lowstate": LowState_,
        "rt/lf/lowstate": LowState_,
        "rt/odostate": OdoState_,
        "rt/odommodestate": SportModeState_,
        "rt/state_estimator/fusion_odom": Odometry_,
        "rt/state_estimator/odom_pelvis": Odometry_,
    }
    lock = threading.Lock()
    latest = {}
    subscribers = []
    for topic, message_type in types.items():
        def on_state(state, topic=topic):
            with lock:
                count = latest[topic][0] + 1 if topic in latest else 1
                latest[topic] = (count, time.monotonic(), state)

        subscriber = ChannelSubscriber(topic, message_type)
        subscriber.Init(on_state, 10)
        subscribers.append(subscriber)

    print(f"Read-only SONIC preflight on {args.interface}; no commands published", flush=True)
    deadline = time.monotonic() + args.seconds
    while time.monotonic() < deadline:
        time.sleep(min(1.0, max(0.0, deadline - time.monotonic())))
        with lock:
            snapshot = dict(latest)
        for topic, (count, received, state) in snapshot.items():
            parts = [f"{topic}: {count} samples", f"age={time.monotonic() - received:.2f}s"]
            if hasattr(state, "mode_machine"):
                parts.append(f"mode_machine={state.mode_machine}")
            if hasattr(state, "position"):
                parts.append("position=(" + ", ".join(f"{v:.3f}" for v in state.position[:3]) + ")m")
            elif hasattr(state, "pose"):
                p = state.pose.pose.position
                parts.append(f"position=({p.x:.3f}, {p.y:.3f}, {p.z:.3f})m")
            if hasattr(state, "linear_velocity"):
                parts.append("velocity=(" + ", ".join(f"{v:.3f}" for v in state.linear_velocity[:3]) + ")m/s")
            print("; ".join(parts), flush=True)
    if not latest:
        raise SystemExit("No G1 state received over DDS")


if __name__ == "__main__":
    main()
