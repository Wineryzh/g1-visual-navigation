"""Run the SONIC simulator with a front-facing camera and a simple doorway."""

import argparse
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import mujoco
import numpy as np

from gear_sonic.utils.mujoco_sim.base_sim import BaseSimulator, GEAR_SONIC_ROOT
from gear_sonic.utils.mujoco_sim.configs import SimLoopConfig


class CameraCapture:
    def __init__(self, directory, renderer=None):
        self.request = directory / "capture.request"
        self.frame = directory / "camera.png"
        self.renderer = renderer

    def update_shared_memory(self, frames):
        if not self.request.is_file():
            return
        temporary = self.frame.with_suffix(".tmp.png")
        if not cv2.imwrite(str(temporary), cv2.cvtColor(frames["front_image"], cv2.COLOR_RGB2BGR)):
            raise OSError("Could not save MuJoCo camera frame")
        temporary.replace(self.frame)
        if self.renderer is not None:
            self.renderer.enable_depth_rendering()
            try:
                np.save(self.frame.with_suffix(".npy"), self.renderer.render())
            finally:
                self.renderer.disable_depth_rendering()
        self.request.unlink()

    def stop(self):
        pass


def add_room_around_doorway(world, center_y):
    wall_color = "0.78 0.74 0.66 1"
    for name, x, y_offset, z, size, color in (
        ("wall_left", 3.10, -1.76, 1.25, "0.14 1.23 1.25", wall_color),
        ("wall_right", 3.10, 1.76, 1.25, "0.14 1.23 1.25", wall_color),
        ("wall_above", 3.10, 0, 2.24, "0.14 0.53 0.26", wall_color),
        ("interior_wall", 5.4, 0, 1.25, "0.10 2.99 1.25", "0.60 0.57 0.51 1"),
        ("open_wooden_door", 3.53, 0.43, 0.94, "0.42 0.023 0.91", "0.46 0.28 0.15 1"),
        ("door_handle", 3.85, 0.393, 0.98, "0.06 0.022 0.018", "0.73 0.73 0.70 1"),
    ):
        ET.SubElement(
            world, "geom", name=name, type="box",
            pos=f"{x:g} {center_y + y_offset:g} {z:g}", size=size, rgba=color,
        )
    ET.SubElement(world, "light", pos=f"4.5 {center_y:g} 2.35", dir="0 0 -1", diffuse="0.45 0.41 0.36")


def write_doorway_scene(scene, scene_output, *, centered, realistic, angle_deg=None, hallway=False, open_space=False):
    tree = ET.parse(scene)
    root = tree.getroot()
    include = root.find("include")
    robot = ET.parse(scene.parent / include.attrib["file"]).getroot()
    robot.find("compiler").set("meshdir", str(scene.parent / "meshes"))
    camera = robot.find(".//camera[@name='head_camera']")
    camera.attrib.pop("euler", None)
    camera.set("xyaxes", "0 -1 0 0 0 1")
    camera.set("fovy", "65")
    root.remove(include)
    root[:0] = list(robot)
    if hallway:
        from sonic_sim_hallway import add_hallway
        add_hallway(root, scene_output, open_space=open_space)
        tree.write(scene_output)
        return
    world = root.find("worldbody")
    if angle_deg is not None:
        door_center_y = 3.0 * math.tan(math.radians(angle_deg))
    else:
        door_center_y = 0.0 if centered else 1.1
    for name, y_offset, height, size in (
        ("left door jamb", -0.45, 0.95, "0.08 0.08 0.95"),
        ("right door jamb", 0.45, 0.95, "0.08 0.08 0.95"),
        ("door lintel", 0.0, 1.9, "0.08 0.53 0.08"),
    ):
        position = f"3 {door_center_y + y_offset:g} {height:g}"
        ET.SubElement(world, "geom", name=name, type="box", pos=position, size=size, rgba="0.15 0.65 0.32 1")
    if realistic:
        add_room_around_doorway(world, door_center_y)
    tree.write(scene_output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--viewer", action="store_true")
    placement = parser.add_mutually_exclusive_group()
    placement.add_argument("--center-doorway", action="store_true")
    placement.add_argument("--doorway-angle-deg", type=float)
    placement.add_argument("--hallway", action="store_true")
    parser.add_argument("--open-space", action="store_true")
    parser.add_argument("--realistic-doorway", action="store_true")
    parser.add_argument("--capture-depth", action="store_true")
    args = parser.parse_args()
    if args.open_space and not args.hallway:
        parser.error("--open-space requires --hallway")
    if args.doorway_angle_deg is not None and not -40 <= args.doorway_angle_deg <= 40:
        parser.error("doorway angle must be between -40 and 40 degrees")
    config = SimLoopConfig(interface="sim", drop_band_on_low_cmd=True, drop_band_delay_s=5.0)
    settings = config.load_wbc_yaml()
    scene = GEAR_SONIC_ROOT / settings["ROBOT_SCENE"]
    scene_output = args.directory / "doorway.xml"
    write_doorway_scene(
        scene, scene_output, centered=args.center_doorway,
        realistic=args.realistic_doorway, angle_deg=args.doorway_angle_deg, hallway=args.hallway,
        open_space=args.open_space,
    )
    settings.update(ROBOT_SCENE=str(scene_output), INTERFACE="lo", IMAGE_DT=0.2)
    sim = BaseSimulator(
        settings, onscreen=args.viewer, offscreen=True,
        camera_configs={"front": {"height": 252, "width": 308, "mjcf_name": "head_camera"}},
    )
    renderer = sim.sim_env.renderers["front"] if args.capture_depth else None
    sim.sim_env.image_publish_process = CameraCapture(args.directory, renderer)
    if args.hallway:
        from sonic_sim_hallway import scene_contacts
        scene_contacts(sim.sim_env, args.directory / "hallway_contacts.txt")
        if args.viewer:
            with sim.sim_env.viewer.lock():
                view = sim.sim_env.viewer.cam
                if args.open_space:
                    view.lookat[:] = [1.8, 1.4, .7]
                    view.distance = 10
                    view.azimuth = 130
                    view.elevation = -53
                else:
                    view.type = mujoco.mjtCamera.mjCAMERA_FREE
                    view.lookat[:] = [1.5, 1.5, .7]
                    view.distance = 11
                    view.azimuth = 147
                    view.elevation = -76
    sim.start()


if __name__ == "__main__":
    main()
