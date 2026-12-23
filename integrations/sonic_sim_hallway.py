"""L-shaped hallway with a closed office door for the NaVIDA demo."""

import math
import xml.etree.ElementTree as ET

import cv2
import numpy as np


def add_potted_plant(world, asset):
    def numbers(values):
        return " ".join(f"{value:.5g}" for value in values)

    origin = np.array([3.61, -.69, 0.0])
    pot_vertices = []
    sides = 24
    for radius, height in ((.15, 0.0), (.22, .35)):
        for side in range(sides):
            angle = math.tau * side / sides
            pot_vertices.append((radius * math.cos(angle), radius * math.sin(angle), height))
    pot_faces = []
    for i in range(sides):
        j = (i + 1) % sides
        pot_faces.extend(((i, j, sides + j), (i, sides + j, sides + i)))
    for i in range(1, sides - 1):
        pot_faces.extend(((0, i + 1, i), (sides, sides + i, sides + i + 1)))
    ET.SubElement(asset, "mesh", name="terracotta_pot",
                  vertex=numbers(np.ravel(pot_vertices)), face=numbers(np.ravel(pot_faces)))
    ET.SubElement(world, "geom", name="hall_plant_pot", type="mesh", mesh="terracotta_pot",
                  pos=numbers(origin), rgba=".54 .27 .16 1")
    for name, z, size, color in (
        ("rim", .348, ".229 .024", ".64 .33 .21 1"),
        ("soil", .373, ".193 .004", ".15 .10 .07 1"),
    ):
        ET.SubElement(world, "geom", name=f"hall_plant_{name}", type="cylinder",
                      pos=numbers(origin + [0, 0, z]), size=size, rgba=color)

    # A closed mesh gives each leaf a pointed tip, curved blade and raised center.
    blade = [(0, 0, 0)]
    for along, half_width, bend in ((.24, .77, .04), (.50, 1, .11), (.76, .63, .08)):
        blade += [(along, 0, bend + .035), (along, -half_width, bend),
                  (along, 0, bend - .026), (along, half_width, bend)]
    blade.append((1, 0, -.035))
    faces = []
    for side in range(4):
        next_side = (side + 1) % 4
        faces.append((0, 1 + next_side, 1 + side))
        for ring in (1, 5):
            first, second = ring + side, ring + next_side
            faces.extend(((first, second, second + 4), (first, second + 4, first + 4)))
        faces.append((9 + side, 9 + next_side, 13))
    leaf_sizes = ((.24, .082), (.30, .102), (.36, .112))
    for index, (length, width) in enumerate(leaf_sizes):
        ET.SubElement(asset, "mesh", name=f"plant_leaf_{index}",
                      vertex=numbers(np.ravel(blade)), face=numbers(np.ravel(faces)),
                      scale=numbers((length, width, length)))

    foliage = {"contype": "0", "conaffinity": "0"}
    leaves = (
        (5, .49, .09, .15, 2), (48, .51, .11, .28, 1), (91, .56, .07, .46, 1),
        (137, .50, .10, .12, 2), (181, .54, .12, .20, 2), (223, .57, .08, .28, 1),
        (267, .55, .09, .56, 1), (310, .52, .08, .25, 2),
        (29, .63, .045, .78, 1), (156, .64, .052, .60, 1), (251, .63, .045, .71, 0),
        (340, .71, .025, 1.08, 0),
    )
    colors = (".13 .33 .10 1", ".22 .43 .13 1", ".10 .28 .09 1", ".29 .48 .14 1")
    for i, (bearing, height, spread, incline, size_index) in enumerate(leaves):
        angle = math.radians(bearing)
        radial = np.array([math.cos(angle), math.sin(angle), 0])
        base = origin + radial * spread + [0, 0, height]
        stem_base = origin + radial * .023 + [0, 0, .363]
        axis = radial * math.cos(incline) + [0, 0, math.sin(incline)]
        across = [-radial[1], radial[0], 0]
        ET.SubElement(world, "geom", name=f"hall_plant_stem_{i}", type="capsule",
                      fromto=numbers(np.r_[stem_base, base]), size=".008",
                      rgba=".30 .36 .14 1", **foliage)
        ET.SubElement(world, "geom", name=f"hall_plant_leaf_{i}", type="mesh",
                      mesh=f"plant_leaf_{size_index}", pos=numbers(base),
                      xyaxes=numbers(np.r_[axis, across]), rgba=colors[i % len(colors)], **foliage)
        length = leaf_sizes[size_index][0]
        normal = np.cross(axis, across)
        vein = [base + length * (axis * along + normal * raised)
                for along, raised in ((.04, .023), (.24, .077), (.50, .147), (.76, .116))]
        for j, (start, end) in enumerate(zip(vein, vein[1:])):
            ET.SubElement(world, "geom", name=f"hall_leaf_vein_{i}_{j}", type="capsule",
                          fromto=numbers(np.r_[start, end]), size=".0016",
                          rgba=".37 .49 .22 1", **foliage)


def add_hallway(root, scene_output, *, open_space=False):
    world = root.findall("worldbody")[-1]
    asset = root.find("asset")
    plaque = np.full((96, 320, 3), 224, np.uint8)
    cv2.putText(plaque, "OFFICE 101", (18, 61), cv2.FONT_HERSHEY_SIMPLEX,
                1.35, (35, 40, 47), 3, cv2.LINE_AA)
    plaque_path = scene_output.with_name("office_101.png")
    if not cv2.imwrite(str(plaque_path), plaque):
        raise OSError(f"Cannot save {plaque_path}")
    ET.SubElement(asset, "texture", name="office_sign", type="2d", file=str(plaque_path))
    ET.SubElement(asset, "material", name="office_sign", texture="office_sign")
    ET.SubElement(asset, "texture", name="hall_tiles", type="2d", builtin="checker",
                  width="128", height="128", rgb1=".61 .59 .55", rgb2=".65 .63 .59")
    ET.SubElement(asset, "material", name="hall_floor", texture="hall_tiles",
                  texuniform="true", texrepeat="3 3")
    world.find("geom[@name='floor']").set("material", "hall_floor")

    def box(name, pos, size, color, **attrs):
        return ET.SubElement(world, "geom", name=f"hall_{name}", type="box",
                             pos=pos, size=size, rgba=color, **attrs)

    wall = ".77 .76 .70 1"
    trim = ".34 .27 .19 1"
    if not open_space:
        box("start_wall", "-1.2 0 1.3", ".08 1.15 1.3", wall)
        box("south_wall", "1.45 -1.12 1.3", "2.73 .08 1.3", wall)
        box("north_wall", ".36 1.12 1.3", "1.64 .08 1.3", wall)
        box("inside_turn", "1.92 2.72 1.3", ".08 1.60 1.3", wall)
        box("outside_turn", "4.16 1.60 1.3", ".08 2.80 1.3", wall)
    box("door_wall_left", "2.24 4.28 1.3", ".32 .08 1.3", wall)
    box("door_wall_right", "3.84 4.28 1.3", ".32 .08 1.3", wall)
    box("door_wall_header", "3.04 4.28 2.36", ".48 .08 .24", wall)
    for name, x in (("door_jamb_left", 2.59), ("door_jamb_right", 3.49)):
        box(name, f"{x} 4.25 1.06", ".035 .09 1.06", trim)
    box("door_lintel", "3.04 4.25 2.09", ".48 .09 .035", trim)
    box("closed_door", "3.04 4.26 1.025", ".42 .035 1.025", ".49 .28 .13 1")
    box("door_panel_lower", "3.04 4.221 .52", ".29 .004 .31", ".42 .22 .10 1")
    box("door_panel_upper", "3.04 4.221 1.54", ".29 .004 .29", ".43 .23 .10 1")
    box("door_handle_base", "3.36 4.203 1.02", ".022 .02 .055", ".62 .64 .65 1")
    box("door_handle", "3.315 4.174 1.02", ".067 .014 .013", ".81 .82 .82 1")
    box("office_sign", "3.04 4.199 1.58", ".20 .006 .06", "1 1 1 1",
        material="office_sign", contype="0", conaffinity="0")

    box("cabinet", ".82 .85 .48", ".40 .20 .48", ".24 .42 .56 1")
    for height in (.22, .48, .74):
        box(f"cabinet_pull_{height}", f".82 .637 {height}", ".16 .018 .018", ".76 .76 .73 1")
    add_potted_plant(world, asset)
    for x, y in ((1.0, 0.0), (3.05, 2.7)):
        ET.SubElement(world, "light", pos=f"{x} {y} 2.5", dir="0 0 -1", diffuse=".47 .45 .42")


def scene_contacts(sim_env, path):
    """Record each hallway geom touched by the robot across physics steps."""
    step = sim_env.sim_step
    model, data = sim_env.mj_model, sim_env.mj_data
    names = [model.geom(i).name for i in range(model.ngeom)]
    fixtures = {i for i, name in enumerate(names) if name.startswith("hall_")}
    recorded = set()
    path.write_text("")

    def step_and_record():
        step()
        for contact in data.contact:
            first, second = contact.geom1, contact.geom2
            if first in fixtures and second not in fixtures:
                fixture, other = first, second
            elif second in fixtures and first not in fixtures:
                fixture, other = second, first
            else:
                continue
            if model.geom_bodyid[other] == 0 or fixture in recorded:
                continue
            recorded.add(fixture)
            with path.open("a") as log:
                log.write(f"{names[fixture]}\n")

    sim_env.sim_step = step_and_record


def check_hallway_depth(depth):
    """Keep forward actions bounded by the observed free space in front."""
    height, width = depth.shape
    corridor = depth[int(height * .42):int(height * .67), int(width * .39):int(width * .61)]
    valid = corridor[np.isfinite(corridor) & (corridor > 0)]
    if valid.size < .9 * corridor.size:
        return None
    return float(np.percentile(valid, 10))
