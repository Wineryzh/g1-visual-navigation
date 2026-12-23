#!/usr/bin/env python3
"""Loopback-only check of SONIC keyboard startup and local FIFO key bridge."""

import os
import math
from pathlib import Path
import pty
import signal
import subprocess
import sys
import tempfile
import time

from sonic_sim_walk_check import ROOT, DEPLOY, VENV, stop_process, wait_for_log

sys.path.insert(0, str(ROOT / "external_dependencies/unitree_sdk2_python"))
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import OdoState_


def main():
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{ROOT / 'external_dependencies/unitree_sdk2_python'}:{ROOT}"
    env["LD_LIBRARY_PATH"] = f"{VENV / 'lib/python3.10/site-packages/cmeel.prefix/lib'}:{env.get('LD_LIBRARY_PATH', '')}"
    cpp_env = env.copy()
    cpp_env["LD_LIBRARY_PATH"] = f"{DEPLOY / 'thirdparty/tensorrt-10.13.3/lib'}:/usr/local/cuda-12.9/lib64:{env['LD_LIBRARY_PATH']}"

    with tempfile.TemporaryDirectory(prefix="sonic_keyboard_sim_") as directory:
        fifo = Path(directory) / "keys.fifo"
        os.mkfifo(fifo, 0o600)
        cpp_env["SONIC_KEY_FIFO"] = str(fifo)
        log_dir = Path(directory)
        sim_log = log_dir / "sim.log"
        cpp_log = log_dir / "cpp.log"
        master, slave = pty.openpty()
        sim = cpp = None
        positions = []
        try:
            with sim_log.open("w") as sim_out, cpp_log.open("w") as cpp_out:
                sim = subprocess.Popen(
                    [str(VENV / "bin/python"), "-u", str(ROOT / "gear_sonic/scripts/run_sim_loop.py"),
                     "--no-enable-onscreen", "--no-enable-offscreen", "--drop-band-on-low-cmd", "--drop-band-delay-s", "5.0"],
                    cwd=ROOT, env=env, stdout=sim_out, stderr=subprocess.STDOUT, start_new_session=True)
                time.sleep(2)
                cpp = subprocess.Popen(
                    [str(DEPLOY / "target/release/g1_deploy_onnx_ref"), "lo", "policy/release/model_decoder.onnx",
                     "reference/example/", "--obs-config", "policy/release/observation_config.yaml",
                     "--encoder-file", "policy/release/model_encoder.onnx", "--planner-file",
                     "planner/target_vel/V2/planner_sonic.onnx", "--planner-precision", "16",
                     "--input-type", "keyboard", "--output-type", "zmq", "--zmq-out-port", "5567",
                     "--disable-crc-check"],
                    cwd=DEPLOY, env=cpp_env, stdin=slave, stdout=cpp_out,
                    stderr=subprocess.STDOUT, start_new_session=True)
                os.close(slave)
                slave = -1

                ChannelFactoryInitialize(0, "lo")
                sub = ChannelSubscriber("rt/odostate", OdoState_)
                sub.Init(lambda state: positions.append((time.monotonic(), tuple(state.position[:3]))), 10)
                wait_for_log(cpp, cpp_log, "Init Done", 90)
                wait_for_log(cpp, cpp_log, "Local key FIFO ready", 2)
                os.write(master, b"\n")
                wait_for_log(cpp, cpp_log, "Planner initialized successfully!", 20)
                os.write(master, b"]")
                wait_for_log(cpp, cpp_log, "transitioning to CONTROL", 10)
                time.sleep(6)
                if cpp.poll() is not None:
                    raise RuntimeError("C++ exited after policy start")

                fd = os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)
                start = positions[-1][1]
                os.write(fd, b"yw")
                t0 = time.monotonic()
                tapered = 0
                while time.monotonic() - t0 < 4.0:
                    travelled = math.dist(start[:2], positions[-1][1][:2])
                    remaining = 1.0 - travelled
                    if remaining <= 0.05:
                        break
                    if remaining <= 0.4 and tapered == 0:
                        os.write(fd, b"99")
                        tapered = 1
                    if remaining <= 0.18 and tapered == 1:
                        os.write(fd, b"9")
                        tapered = 2
                    os.write(fd, b"w")
                    time.sleep(0.1)
                os.write(fd, b"rrrrr")
                time.sleep(4)
                end = positions[-1][1]
                os.close(fd)
                if cpp.poll() is not None:
                    raise RuntimeError("C++ exited during keyboard bridge walk")
                print(f"Keyboard bridge sim start={start}, end={end}, samples={len(positions)}")
                print("Forward displacement:", end[0] - start[0])
                # A missing key stream must not leave persistent keyboard
                # momentum active. Verify the C++ 600 ms heartbeat reset.
                fd = os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)
                os.write(fd, b"w")
                time.sleep(1.0)
                os.write(fd, b"r")
                os.close(fd)
                if "walk heartbeat expired" not in cpp_log.read_text(errors="replace"):
                    raise RuntimeError("Keyboard bridge heartbeat watchdog did not fire")
                os.write(master, b"O")
                cpp.wait(timeout=5)
                if "Failed to gather" in cpp_log.read_text(errors="replace"):
                    raise RuntimeError("C++ reported missing observations")
                print("Keyboard bridge loopback check passed")
        except Exception:
            if cpp_log.exists():
                print("C++ log tail:\n" + "\n".join(cpp_log.read_text(errors="replace").splitlines()[-35:]), file=sys.stderr)
            if sim_log.exists():
                print("Simulator log tail:\n" + "\n".join(sim_log.read_text(errors="replace").splitlines()[-12:]), file=sys.stderr)
            raise
        finally:
            stop_process(cpp)
            stop_process(sim)
            os.close(master)
            if slave >= 0:
                os.close(slave)


if __name__ == "__main__":
    main()
