"""Convert NaVIDA action text into bounded G1 high-level locomotion commands.

The core controller has no SDK dependency. G1SdkBackend imports unitree_sdk2py
only when instantiated, so parsing and simulated tests work on a development PC.
"""

from __future__ import annotations

import math
import re
import threading
import time
from dataclasses import dataclass
from typing import Callable, Protocol


@dataclass(frozen=True)
class Action:
    kind: str
    amount: float = 0.0  # centimetres for forward, degrees for turns


@dataclass(frozen=True)
class Pose:
    x: float  # metres, world frame
    y: float  # metres, world frame
    yaw: float  # radians, world frame
    observed_at: float  # time.monotonic() when the state was received


class MotionBackend(Protocol):
    def pose(self) -> Pose | None: ...

    def set_velocity(self, vx: float, vy: float, vyaw: float) -> None: ...

    def stop(self) -> None: ...


@dataclass(frozen=True)
class MotionConfig:
    forward_speed: float = 0.12  # m/s
    turn_speed: float = 0.25  # rad/s
    command_period: float = 0.1  # seconds
    pose_timeout: float = 0.5  # seconds
    first_pose_timeout: float = 3.0  # seconds
    distance_tolerance: float = 0.03  # metres
    angle_tolerance: float = math.radians(3)  # radians
    timeout_factor: float = 2.5
    timeout_margin: float = 1.0  # seconds
    max_distance_cm: float = 75.0
    max_turn_deg: float = 45.0
    max_chunks: int = 2  # same online limit as src/eval/eval.py

    def __post_init__(self) -> None:
        positive = (
            self.forward_speed,
            self.turn_speed,
            self.command_period,
            self.pose_timeout,
            self.first_pose_timeout,
            self.timeout_factor,
            self.max_distance_cm,
            self.max_turn_deg,
        )
        if any(not math.isfinite(value) or value <= 0 for value in positive):
            raise ValueError("motion speeds, timeouts and limits must be positive")
        if self.max_chunks < 1:
            raise ValueError("max_chunks must be positive")


_ACTION = re.compile(
    r"(?:forward\s+(?P<distance>\d+(?:\.\d+)?)\s*cm)"
    r"|(?:turn\s+(?P<direction>left|right)\s+"
    r"(?P<angle>\d+(?:\.\d+)?)\s*(?:degree|degrees))"
    r"|(?P<stop>stop)",
    re.IGNORECASE,
)


def parse_navida_actions(output: str, config: MotionConfig = MotionConfig()) -> list[Action]:
    """Parse the model's action grammar; reject malformed or excessive commands.

    NaVIDA's Habitat evaluator falls back to a random action on malformed text.
    This parser fails closed because a random action is inappropriate on a robot.
    """
    match = re.search(r"<answer>(.*?)</answer>", output, re.I | re.S)
    if match:
        output = match.group(1)
    parts = [part.strip() for part in output.strip().split(",")]
    if not parts or any(not part for part in parts):
        raise ValueError("empty NaVIDA action")
    actions: list[Action] = []
    for part in parts[: config.max_chunks]:
        parsed = _ACTION.fullmatch(part)
        if parsed is None:
            raise ValueError(f"unsupported NaVIDA action: {part!r}")
        if parsed.group("stop"):
            actions.append(Action("stop"))
            break
        if parsed.group("distance"):
            amount = float(parsed.group("distance"))
            if not 0 < amount <= config.max_distance_cm:
                raise ValueError(f"forward distance outside limit: {amount} cm")
            actions.append(Action("forward", amount))
        else:
            amount = float(parsed.group("angle"))
            if not 0 < amount <= config.max_turn_deg:
                raise ValueError(f"turn angle outside limit: {amount} degrees")
            actions.append(Action(parsed.group("direction").lower(), amount))
    return actions


def _angle_delta(new: float, old: float) -> float:
    return math.atan2(math.sin(new - old), math.cos(new - old))


class G1MotionAdapter:
    """Execute at most two parsed action chunks using pose feedback.

    A fresh position and yaw sample is required before and during each command.
    Every exit path sends zero velocity. SDK velocity requests expire after one
    second and are refreshed by this controller at ``command_period``.
    """

    def __init__(
        self,
        backend: MotionBackend,
        config: MotionConfig = MotionConfig(),
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.backend = backend
        self.config = config
        self.clock = clock
        self.sleep = sleep

    def execute_text(self, output: str) -> list[Action]:
        completed: list[Action] = []
        try:
            actions = parse_navida_actions(output, self.config)
            for action in actions:
                if action.kind == "stop":
                    completed.append(action)
                    break
                self._execute_one(action)
                completed.append(action)
                self.backend.stop()
        finally:
            self.backend.stop()
        return completed

    def _fresh_pose(self) -> Pose:
        pose = self.backend.pose()
        if pose is None or not 0 <= self.clock() - pose.observed_at <= self.config.pose_timeout:
            raise TimeoutError("G1 pose feedback is missing or stale; motion stopped")
        if not all(math.isfinite(value) for value in (pose.x, pose.y, pose.yaw)):
            raise ValueError("G1 pose feedback contains non-finite values")
        return pose

    def _wait_for_pose(self) -> Pose:
        deadline = self.clock() + self.config.first_pose_timeout
        while self.clock() < deadline:
            try:
                return self._fresh_pose()
            except TimeoutError:
                self.sleep(self.config.command_period)
        return self._fresh_pose()

    def _execute_one(self, action: Action) -> None:
        start = self._wait_for_pose()
        is_forward = action.kind == "forward"
        target = action.amount / 100 if is_forward else math.radians(action.amount)
        speed = self.config.forward_speed if is_forward else self.config.turn_speed
        tolerance = self.config.distance_tolerance if is_forward else self.config.angle_tolerance
        deadline = self.clock() + target / speed * self.config.timeout_factor + self.config.timeout_margin
        last_yaw = start.yaw
        accumulated_yaw = 0.0

        while True:
            pose = self._fresh_pose()
            if is_forward:
                # Project displacement onto the heading at the start of this action.
                dx, dy = pose.x - start.x, pose.y - start.y
                progress = dx * math.cos(start.yaw) + dy * math.sin(start.yaw)
                vx, vyaw = speed, 0.0
            else:
                accumulated_yaw += _angle_delta(pose.yaw, last_yaw)
                last_yaw = pose.yaw
                sign = 1.0 if action.kind == "left" else -1.0
                progress = sign * accumulated_yaw
                vx, vyaw = 0.0, sign * speed

            if progress >= target - tolerance:
                return
            if self.clock() >= deadline:
                raise TimeoutError(f"G1 did not complete {action.kind} {action.amount}")
            self.backend.set_velocity(vx, 0.0, vyaw)
            self.sleep(self.config.command_period)


class G1SdkBackend:
    """unitree_sdk2py backend using G1 LocoClient and sport mode pose state.

    Pass the network interface connected to G1. The default state topic was
    discovered and read on the connected G1; other firmware may use another topic.
    Instantiation opens a DDS connection, but sends no motion command.
    """

    def __init__(self, network_interface: str, state_topic: str = "rt/odommodestate") -> None:
        if not network_interface:
            raise ValueError("network_interface is required")
        try:
            from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
            from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
            from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_
        except ImportError as exc:
            raise RuntimeError("install unitree_sdk2py in the navigation environment") from exc

        self._lock = threading.Lock()
        self._pose: Pose | None = None
        ChannelFactoryInitialize(0, network_interface)
        self._client = LocoClient()
        self._client.SetTimeout(2.0)
        self._client.Init()
        self._subscriber = ChannelSubscriber(state_topic, SportModeState_)
        self._subscriber.Init(self._on_state, 10)

    def _on_state(self, state: object) -> None:
        pose = Pose(
            x=float(state.position[0]),
            y=float(state.position[1]),
            yaw=float(state.imu_state.rpy[2]),
            observed_at=time.monotonic(),
        )
        with self._lock:
            self._pose = pose

    def pose(self) -> Pose | None:
        with self._lock:
            return self._pose

    def set_velocity(self, vx: float, vy: float, vyaw: float) -> None:
        # The Python SDK Move wrapper drops the RPC result; SetVelocity returns it.
        code = self._client.SetVelocity(vx, vy, vyaw, 1.0)
        if code != 0:
            raise RuntimeError(f"G1 SetVelocity failed with SDK code {code}")

    def stop(self) -> None:
        self.set_velocity(0.0, 0.0, 0.0)
