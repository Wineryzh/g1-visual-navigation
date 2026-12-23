"""Check the green doorway in the MuJoCo demo using its RGB and depth frame."""

import cv2
import numpy as np

from g1_motion import Action


def doorway_tracking_target(image, depth):
    """Return visual bearing, jamb depth, clearance, and steering bearing."""
    if image is None or depth.shape != image.shape[:2]:
        return None
    height, width = depth.shape
    top, bottom = int(height * 0.38), int(height * 0.80)
    hsv = cv2.cvtColor(image[top:bottom], cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (38, 85, 40), (88, 255, 255)) != 0
    active = green.mean(axis=0) >= 0.35
    edges = np.flatnonzero(np.diff(np.r_[False, active, False]))
    jambs = [(left, right) for left, right in edges.reshape(-1, 2) if right - left >= 3]
    if len(jambs) != 2:
        return None
    (left_start, left_end), (right_start, right_end) = jambs
    gap = right_start - left_end
    # The outside edge of a nearby jamb can leave the image. Its inside
    # edge is still usable as long as both green bands bracket the opening.
    if gap < 20:
        return None
    band_depth = depth[top:bottom]
    ranges = [
        band_depth[:, start:end][green[:, start:end]]
        for start, end in jambs
    ]
    middle = (left_end + right_start) / 2
    half = gap // 6
    opening = band_depth[:, round(middle) - half:round(middle) + half]
    if any(values.size == 0 or not np.isfinite(values).all() or (values <= 0).any()
           for values in [*ranges, opening]):
        return None
    left_depth, right_depth = (float(np.median(values)) for values in ranges)
    if abs(left_depth - right_depth) > 0.85:
        return None
    focal = height / (2 * np.tan(np.deg2rad(65) / 2))
    yaw_error = float(np.arctan2(width / 2 - middle, focal))
    left_point = np.array([left_depth, (width / 2 - left_end) / focal * left_depth])
    right_point = np.array([right_depth, (width / 2 - right_start) / focal * right_depth])
    tangent = left_point - right_point
    center = (left_point + right_point) / 2
    normal = np.array([-tangent[1], tangent[0]]) / np.linalg.norm(tangent)
    # Aim slightly in front of the opening to reduce the lateral offset.
    # Limit the correction so an inaccurate depth sample cannot pull the
    # camera far away from the visible opening.
    aim = center + normal * 0.42
    approach_bearing = np.arctan2(aim[1], max(float(aim[0]), 0.10))
    correction = float(np.clip(approach_bearing - yaw_error, -np.deg2rad(7), np.deg2rad(7)))
    return yaw_error, (left_depth + right_depth) / 2, float(np.percentile(opening, 10)), yaw_error + correction


def check_doorway_action(action, image, depth):
    if action.kind == "stop":
        return action, "model_stop"
    if image is None or depth.shape != image.shape[:2]:
        raise ValueError("Missing or inconsistent simulator camera data")
    height, width = depth.shape
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (38, 85, 40), (88, 255, 255))
    count, labels, components, _ = cv2.connectedComponentsWithStats(green)
    if count == 1:
        return action, "doorway_not_detected"
    label = 1 + int(np.argmax(components[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, _ = components[label]
    if x <= 2 or y <= 2 or x + w >= width - 2 or y + h >= height - 2 or w < 24 or h < 48:
        return action, "doorway_outline_incomplete"

    outline = labels[y:y + h, x:x + w] == label
    # Require color on the lintel and both jambs, with a clear gap between them.
    upper, lower = outline[:h // 5], outline[h // 3:3 * h // 4]
    quarter = w // 4
    if (upper.mean() < 0.12 or lower[:, :quarter].mean() < 0.22
            or lower[:, -quarter:].mean() < 0.22 or lower[:, quarter:-quarter].mean() > 0.15):
        return action, "doorway_outline_unconfirmed"
    if abs(x + w / 2 - width / 2) > min(width * 0.06, w * 0.15):
        return action, "doorway_off_center"
    frame_depth = depth[labels == label]
    corridor = depth[y + h // 3:y + 4 * h // 5, x + quarter:x + w - quarter]
    if not (np.isfinite(frame_depth).all() and np.isfinite(corridor).all()
            and (frame_depth > 0).all() and (corridor > 0).all()):
        return Action("stop"), "depth_unavailable"
    if np.median(frame_depth) <= 0.85:
        return Action("stop"), "near_threshold"
    if np.percentile(corridor, 5) < 0.80:
        return Action("stop"), "forward_corridor_blocked"
    if action.kind in {"left", "right"}:
        return Action("forward", 15.0), "centered_turn_replaced"
    return Action("forward", min(action.amount, 25.0)), "centered_forward"
