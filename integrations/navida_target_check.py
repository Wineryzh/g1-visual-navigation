"""Locate a named object and check a simulated approach action against RGB-D."""

import math
import os
from pathlib import Path

import numpy as np

from g1_motion import Action


DEFAULT_DETECTOR = Path(os.environ.get(
    "NAVIDA_DETECTOR_DIR", "/media/winery/新加卷/zed_office/models/owlv2-base-patch16-ensemble"
))


class TargetDetector:
    def __init__(self, model_dir=DEFAULT_DETECTOR):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        self.torch = torch
        self.processor = Owlv2Processor.from_pretrained(model_dir, local_files_only=True)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_dir, local_files_only=True).eval()

    def locate(self, image_path, target_name):
        from PIL import Image

        with Image.open(image_path) as source:
            image = source.convert("RGB")
        inputs = self.processor(images=image, text=[[f"a photo of a {target_name}"]], return_tensors="pt")
        with self.torch.inference_mode():
            outputs = self.model(**inputs)
        detections = self.processor.post_process_grounded_object_detection(
            outputs, target_sizes=[(image.height, image.width)], threshold=0.15,
        )[0]
        if not detections["scores"].numel():
            return None
        index = int(detections["scores"].argmax())
        score = float(detections["scores"][index])
        x0, y0, x1, y1 = detections["boxes"][index].tolist()
        bbox = [max(0.0, x0), max(0.0, y0), min(float(image.width), x1), min(float(image.height), y1)]
        if bbox[2] - bbox[0] < 8 or bbox[3] - bbox[1] < 8:
            return None
        return {"bbox": bbox, "score": score}


def valid_percentile(region, percentile):
    valid = region[np.isfinite(region) & (region > 0)]
    if valid.size == 0 or valid.size < 0.9 * region.size:
        return None
    return float(np.percentile(valid, percentile))


def measure_target(bbox, depth):
    height, width = depth.shape
    left, top, right, bottom = bbox
    focal = height / (2 * math.tan(math.radians(65) / 2))
    bearing = math.degrees(math.atan2((left + right) / 2 - width / 2, focal))
    target_depth = valid_percentile(
        depth[round(top + (bottom-top) * .25):round(top + (bottom-top) * .8),
              round(left + (right-left) * .25):round(right - (right-left) * .25)], 20,
    )
    return bearing, target_depth


def measure_forward_clearance(depth):
    height, width = depth.shape
    return valid_percentile(depth[int(height * .42):int(height * .67),
                                  int(width * .39):int(width * .61)], 10)


class TargetTracker:
    """Track the first detection by following foreground image features."""

    def __init__(self, image, depth, detection):
        import cv2

        self.cv = cv2
        self.box = np.array(detection["bbox"], dtype=np.float32).reshape(2, 2)
        self.previous = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        self.points = self.features(depth)
        self.failure = None

    def features(self, depth):
        mask = np.zeros_like(self.previous)
        (left, top), (right, bottom) = np.round(self.box).astype(int)
        _, distance = measure_target(self.box.ravel(), depth)
        if distance is None:
            return None
        part = depth[top:bottom, left:right]
        mask[top:bottom, left:right] = (np.abs(part - distance) < .38).astype(np.uint8) * 255
        return self.cv.goodFeaturesToTrack(
            self.previous, maxCorners=50, qualityLevel=.01, minDistance=3, mask=mask,
        )

    def update(self, image, depth):
        if self.points is None or len(self.points) < 4:
            self.failure = "too_few_features"
            return None
        current = self.cv.cvtColor(image, self.cv.COLOR_BGR2GRAY)
        points, status, _ = self.cv.calcOpticalFlowPyrLK(self.previous, current, self.points, None)
        if points is None or status is None:
            self.failure = "optical_flow_unavailable"
            return None
        valid = status.ravel() == 1
        if np.count_nonzero(valid) < 4:
            self.failure = "too_few_matches"
            return None
        transform, inliers = self.cv.estimateAffinePartial2D(
            self.points[valid], points[valid], method=self.cv.RANSAC, ransacReprojThreshold=2.5,
        )
        if transform is None or inliers is None or np.count_nonzero(inliers) < 4:
            self.failure = "motion_estimate_unreliable"
            return None
        scale = math.hypot(transform[0, 0], transform[1, 0])
        if not .75 <= scale <= 1.35:
            self.failure = "scale_changed_too_fast"
            return None
        center = transform[:, :2] @ self.box.mean(axis=0) + transform[:, 2]
        half_size = (self.box[1] - self.box[0]) * scale / 2
        raw_box = np.array([center - half_size, center + half_size])
        height, width = current.shape
        box = np.clip(raw_box, [0, 0], [width, height])
        horizontal_clip = np.max(np.abs(box[:, 0] - raw_box[:, 0]))
        # A low object moves through the bottom of the image as the robot
        # approaches. Continue while its upper part and depth remain usable.
        if (np.any(box[1] - box[0] < 10) or horizontal_clip > .4 * half_size[0]
                or box[1, 1] - box[0, 1] < .52 * (2 * half_size[1])):
            self.failure = "target_clipped"
            return None
        _, distance = measure_target(box.ravel(), depth)
        foreground = depth[round(box[0, 1]):round(box[1, 1]), round(box[0, 0]):round(box[1, 0])]
        if distance is None or np.mean(np.abs(foreground - distance) < .38) < .12:
            self.failure = "target_depth_not_consistent"
            return None
        self.box = box
        self.previous = current
        self.points = self.features(depth)
        return box.ravel()


def check_target_action(action, detection, depth):
    """Check a single approach maneuver. Positive bearing is image right."""
    if action.kind == "stop":
        return action, "model_stop", {}
    if detection is None:
        return Action("stop"), "target_not_localized", {}
    bearing, target_depth = measure_target(detection["bbox"], depth)
    details = {"target_bearing_deg": bearing}
    if target_depth is None:
        return Action("stop"), "target_depth_unavailable", details
    details["target_depth_m"] = target_depth
    if target_depth <= 0.85:
        return Action("stop"), "target_standoff", details
    if abs(bearing) > 7:
        direction = "right" if bearing > 0 else "left"
        if action.kind == direction and action.amount <= min(20, abs(bearing) * 1.5):
            return action, "target_turn_confirmed", details
        return Action(direction, min(15.0, abs(bearing))), "target_turn_corrected", details

    clearance = measure_forward_clearance(depth)
    if clearance is None:
        return Action("stop"), "target_forward_depth_unavailable", details
    details["front_clearance_m"] = clearance
    if clearance <= 0.75:
        return Action("stop"), "target_forward_blocked", details
    max_distance = min(25.0, (min(target_depth, clearance) - 0.65) * 100)
    if action.kind == "forward":
        return Action("forward", min(action.amount, max_distance)), "target_forward_confirmed", details
    return Action("forward", min(20.0, max_distance)), "target_centered_turn_replaced", details
