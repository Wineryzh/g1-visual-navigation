#!/usr/bin/env python3
"""Save one ZED Mini left RGB frame for offline NaVIDA inference."""

import argparse
from pathlib import Path

import cv2
import pyzed.sl as sl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("zed_left_test.png"))
    args = parser.parse_args()

    camera = sl.Camera()
    settings = sl.InitParameters()
    settings.camera_resolution = sl.RESOLUTION.HD720
    settings.camera_fps = 15
    settings.depth_mode = sl.DEPTH_MODE.NONE
    status = camera.open(settings)
    if status != sl.ERROR_CODE.SUCCESS:
        raise RuntimeError(f"ZED camera open failed: {status}; close ZED Explorer first")
    try:
        image = sl.Mat()
        successes = 0
        for _ in range(60):
            if camera.grab() != sl.ERROR_CODE.SUCCESS:
                continue
            successes += 1
            if successes < 10:
                continue
            camera.retrieve_image(image, sl.VIEW.LEFT)
            frame = image.get_data()
            if frame.ndim != 3 or frame.shape[2] not in (3, 4):
                raise RuntimeError(f"Unexpected ZED frame shape: {frame.shape}")
            if frame.shape[2] == 4:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(args.output), frame):
                raise RuntimeError(f"Cannot save {args.output}")
            print(f"Saved {frame.shape[1]}x{frame.shape[0]} left RGB frame: {args.output}")
            break
        else:
            raise RuntimeError("ZED returned no usable frame after 60 attempts")
    finally:
        camera.close()


if __name__ == "__main__":
    main()
