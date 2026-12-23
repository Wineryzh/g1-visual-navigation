#!/usr/bin/env python3
"""Type NaVIDA-style 0.5 m commands and send them to the SONIC keyboard bridge.

Without --execute this only parses and prints actions. Real execution also
requires the existing SONIC keyboard controller, fresh odometry and its final
operator prompt for each walk. This script never launches or stops SONIC.
The old filename is kept so previous shell commands now use the shorter target.
"""

import argparse
import sys

from g1_motion import MotionConfig, parse_navida_actions


def validate_half_metre_action(output: str) -> None:
    """Accept only a single forward 50 cm command."""
    actions = parse_navida_actions(output, MotionConfig(max_distance_cm=50.0))
    if len(actions) != 1:
        raise ValueError("This first bridge accepts exactly one action at a time")
    action = actions[0]
    if action.kind != "forward" or action.amount != 50.0:
        raise ValueError("This bridge only supports 'forward 50 cm'")


def run_action(output: str, interface: str, execute: bool) -> None:
    validate_half_metre_action(output)
    print("NaVIDA action: forward 50 cm -> SONIC odometry target: 0.50 m.", flush=True)
    if not execute:
        print("Parse-only check complete. No robot command sent.")
        return

    from sonic_keyboard_distance_walk import main as walk_main

    walk_main(["--interface", interface, "--distance", "0.5", "--execute"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", help="run one action and exit; omit for interactive input")
    parser.add_argument("--interface", default="enx6c1ff7d0ef4b", help="G1 wired DDS interface")
    parser.add_argument("--execute", action="store_true", help="enable real walking after the existing operator prompt")
    args = parser.parse_args(argv)
    if args.execute and not sys.stdin.isatty():
        parser.error("--execute requires an interactive terminal")

    if args.text is not None:
        try:
            run_action(args.text, args.interface, args.execute)
        except ValueError as exc:
            parser.error(str(exc))
        return

    mode = "LIVE (each walk needs confirmation)" if args.execute else "PARSE ONLY"
    print(f"NaVIDA -> SONIC 0.5 m console: {mode}")
    print("Type 'forward 50 cm' to request one walk, or 'quit' to exit.")
    while True:
        try:
            line = input("navida> ").strip()
        except EOFError:
            print()
            return
        if not line:
            continue
        if line.lower() in {"quit", "exit"}:
            return
        try:
            run_action(line, args.interface, args.execute)
        except (ValueError, RuntimeError, OSError) as exc:
            print(f"Action rejected or stopped: {exc}", file=sys.stderr)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, KeyboardInterrupt, OSError) as exc:
        print(f"Stopped: {exc}", file=sys.stderr)
        raise SystemExit(1)
