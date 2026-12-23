"""List DDS publications visible on the G1 network without sending commands."""

from __future__ import annotations

import argparse
import time


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("interface", help="network interface connected to G1")
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--subscriptions", action="store_true", help="inspect remote readers instead of writers")
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("--seconds must be positive")

    from cyclonedds.builtin import BuiltinDataReader, BuiltinTopicDcpsPublication, BuiltinTopicDcpsSubscription
    from cyclonedds.domain import Domain, DomainParticipant
    from unitree_sdk2py.core.channel_config import ChannelConfigHasInterface

    config = ChannelConfigHasInterface.replace("$__IF_NAME__$", args.interface)
    domain = Domain(0, config)
    participant = DomainParticipant(0)
    builtin_topic = BuiltinTopicDcpsSubscription if args.subscriptions else BuiltinTopicDcpsPublication
    reader = BuiltinDataReader(participant, builtin_topic)
    publications: dict[tuple[str, str], int] = {}
    deadline = time.monotonic() + args.seconds
    while time.monotonic() < deadline:
        for sample in reader.take(100):
            if sample.topic_name.startswith("rt/"):
                key = (sample.topic_name, sample.type_name)
                publications[key] = publications.get(key, 0) + 1
        time.sleep(0.1)

    direction = "subscriptions" if args.subscriptions else "publications"
    print(f"DDS {direction} visible on {args.interface} (domain 0):")
    for (topic, type_name), count in sorted(publications.items()):
        print(f"  {topic:<36} {type_name} ({count} endpoint samples)")
    if not publications:
        print("  none discovered")
    print("Read-only discovery complete. No command was sent.")
    return 0 if publications else 1


if __name__ == "__main__":
    raise SystemExit(main())
