"""Client for a local NaVIDA inference process that keeps its model loaded."""

import json
import os
from pathlib import Path
import select
import subprocess


class NaVIDAWorker:
    def __init__(self, python, log):
        self.python = python
        self.log = log

    def __enter__(self):
        script = Path(__file__).with_name("navida_single_image_infer.py")
        with self.log.open("w") as diagnostics:
            self.process = subprocess.Popen(
                [str(self.python), "-u", str(script), "--worker",
                 "--gpu-memory-gib", "4", "--max-new-tokens", "96"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=diagnostics,
                text=True, encoding="utf-8",
                env={**os.environ, "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "8"},
            )
        return self

    def infer(self, image, previous, goal):
        request = {"image": str(image), "previous_image": str(previous) if previous else None, "goal": goal}
        return self.request(request)["response"]

    def locate(self, image, target):
        return self.request({"image": str(image), "target": target})["detection"]

    def request(self, request):
        try:
            self.process.stdin.write(json.dumps(request) + "\n")
            self.process.stdin.flush()
        except BrokenPipeError as exc:
            raise RuntimeError(f"NaVIDA worker exited. See {self.log}") from exc
        if not select.select([self.process.stdout], [], [], 90)[0]:
            raise TimeoutError(f"NaVIDA inference timed out. See {self.log}")
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"NaVIDA worker exited. See {self.log}")
        try:
            result = json.loads(line)
            if not isinstance(result, dict):
                raise ValueError("Expected a JSON object")
            return result
        except (ValueError, KeyError, TypeError) as exc:
            raise RuntimeError(f"Invalid NaVIDA response. See {self.log}") from exc

    def __exit__(self, exc_type, exc_value, traceback):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        finally:
            self.process.stdout.close()
