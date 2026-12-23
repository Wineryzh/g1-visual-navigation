import math
import unittest

from integrations.g1_motion import G1MotionAdapter, MotionConfig, Pose, parse_navida_actions


class SimulatedG1:
    def __init__(self):
        self.now = 0.0
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.command = (0.0, 0.0, 0.0)
        self.stop_count = 0
        self.frozen_feedback = False

    def pose(self):
        timestamp = 0.0 if self.frozen_feedback else self.now
        return Pose(self.x, self.y, self.yaw, timestamp)

    def set_velocity(self, vx, vy, vyaw):
        self.command = (vx, vy, vyaw)

    def stop(self):
        self.command = (0.0, 0.0, 0.0)
        self.stop_count += 1

    def sleep(self, duration):
        vx, _vy, vyaw = self.command
        self.x += vx * math.cos(self.yaw) * duration
        self.y += vx * math.sin(self.yaw) * duration
        self.yaw = math.atan2(math.sin(self.yaw + vyaw * duration), math.cos(self.yaw + vyaw * duration))
        self.now += duration


class G1MotionTests(unittest.TestCase):
    def test_forward_and_turn_reach_targets_and_stop(self):
        robot = SimulatedG1()
        adapter = G1MotionAdapter(robot, clock=lambda: robot.now, sleep=robot.sleep)
        actions = adapter.execute_text("<answer>forward 25 cm, turn left 15 degree</answer>")
        self.assertEqual([a.kind for a in actions], ["forward", "left"])
        self.assertAlmostEqual(robot.x, 0.25, delta=0.04)
        self.assertAlmostEqual(robot.yaw, math.radians(15), delta=math.radians(4))
        self.assertEqual(robot.command, (0.0, 0.0, 0.0))

    def test_bad_or_excessive_model_output_is_rejected(self):
        for output in ("jump", "forward -25 cm", "forward 100 cm", "turn left 90 degree"):
            with self.subTest(output=output), self.assertRaises(ValueError):
                parse_navida_actions(output)

        robot = SimulatedG1()
        adapter = G1MotionAdapter(robot, clock=lambda: robot.now, sleep=robot.sleep)
        with self.assertRaises(ValueError):
            adapter.execute_text("jump")
        self.assertEqual(robot.command, (0.0, 0.0, 0.0))
        self.assertGreater(robot.stop_count, 0)

    def test_stale_feedback_stops_motion(self):
        robot = SimulatedG1()
        robot.frozen_feedback = True
        adapter = G1MotionAdapter(robot, clock=lambda: robot.now, sleep=robot.sleep)
        with self.assertRaises(TimeoutError):
            adapter.execute_text("forward 25 cm")
        self.assertEqual(robot.command, (0.0, 0.0, 0.0))
        self.assertGreater(robot.stop_count, 0)

    def test_sdk_error_also_stops_motion(self):
        robot = SimulatedG1()
        calls = 0

        def fail_after_first_command(vx, vy, vyaw):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("SDK call failed")
            robot.command = (vx, vy, vyaw)

        robot.set_velocity = fail_after_first_command
        adapter = G1MotionAdapter(robot, clock=lambda: robot.now, sleep=robot.sleep)
        with self.assertRaises(RuntimeError):
            adapter.execute_text("forward 25 cm")
        self.assertEqual(robot.command, (0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
