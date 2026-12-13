"""Franka FR3 arm with a two-finger PneuNet soft gripper on its hand.

Two PneuNet soft fingers pinned to the hand inflate and curl toward each other while the arm
swings.

Usage:
    python examples/robotics/franka_pneunet.py               # polyscope
    python examples/robotics/franka_pneunet.py --no-viewer   # headless
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

import trusty
from trusty.robots import franka

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import init_polyscope  # noqa: E402
from common import register_meshes, update_meshes  # noqa: E402
from pneunet_finger import cavity_faces, finger_voxels, voxel_hex_mesh  # noqa: E402

constraints = trusty.constraints

loads = trusty.loads

DT = 0.01
PERIOD = 4.0               # s
NUM_CHAMBERS = 5
MOUNT = 0.06               # m, finger roots below the hand frame, along its axis
OPENING = 0.03             # m, between the two fingers' bases


def build_world(backend: str = "auto"):
    world = trusty.World(backend=backend, timestep=DT, newton=trusty.NewtonConfig(max_iters=50))
    model = franka.model()
    model = replace(model,
                    links={n: link for n, link in model.links.items()
                           if n not in franka.FINGER_LINKS},
                    joints=[j for j in model.joints if j.name not in franka.FINGER_JOINTS],
                    actuators=[a for a in model.actuators if a.joint not in franka.FINGER_JOINTS],
                    joint_positions={n: q for n, q in model.joint_positions.items()
                                     if n not in franka.FINGER_JOINTS})
    robot = trusty.robots.add_robot(world, model)

    material = trusty.StableNeoHookean(youngs_modulus=6e5, poisson_ratio=0.45)
    finger = voxel_hex_mesh(finger_voxels(NUM_CHAMBERS))
    V, hexes = np.asarray(finger.vertices), np.asarray(finger.elements)
    hand = trusty.robots.link_poses(world, robot)[franka.HAND_LINK]
    R, origin = hand[:3, :3], hand[:3, 3]
    fingers, cavities = [], []
    for side in (1.0, -1.0):
        # Finger length along the hand's axis, its base facing the other finger.
        local = np.stack([side * (V[:, 1] - 0.5 * V[:, 1].max()),
                          side * (0.5 * OPENING + V[:, 2]),
                          MOUNT + V[:, 0]], axis=1)
        body = trusty.fem.add_hex_solid(world, trusty.make_hex_mesh(local @ R.T + origin, hexes),
                                        material, density=1080.0)
        root = np.flatnonzero(V[:, 0] == 0.0).tolist()
        constraints.add_pin(world, body, root, to=robot.bodies[franka.HAND_LINK])
        fingers.append(body)
        cavities.append(loads.add_pressure_cavity(world, body, cavity_faces(world, body)))
        trusty.contact.set_self_contact(world, body, False)
    for body in set(robot.bodies.values()):
        trusty.contact.exclude_body_from_contact(world, body)
    trusty.contact.enable(world, trusty.contact.Config(dhat=5e-4))
    return world, robot, fingers, cavities


def drive(world, robot, cavities, t: float, p_max: float):
    w = 2.0 * np.pi / PERIOD
    s, c = np.sin(w * t), np.cos(w * t)
    swing = {"fr3_joint1": 0.8, "fr3_joint4": 0.3}  # rad
    for name, amplitude in swing.items():
        actuator = robot.actuators[name]
        trusty.actuators.set_joint_target(world, actuator, amplitude * s)
        trusty.actuators.set_joint_velocity_target(world, actuator, amplitude * w * c)
    pressure = p_max * 0.5 * (1.0 - np.cos(2.0 * np.pi * t / PERIOD))
    for cavity in cavities:
        loads.set_cavity_pressure(world, cavity, pressure)
    return pressure


def finger_gap(world, fingers):
    """Closest distance (m) between the two fingers' surfaces, sampled at their vertices."""
    surface_points = []
    for f in fingers:
        _, F = trusty.surface.mesh(world, f)
        surface_points.append(np.asarray(trusty.fem.positions(world, f))[np.unique(F)])
    a, b = surface_points
    return float(np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1).min()))


def run_headless(world, robot, fingers, cavities, steps, p_max):
    for i in range(steps):
        p = drive(world, robot, cavities, i * DT, p_max)
        world.step()
        if (i + 1) % 25 == 0:
            print(f"t = {(i + 1) * DT:5.2f} s  newton {world.last_report().iterations:2d}  "
                  f"p = {p / 1e3:5.1f} kPa  finger gap {1e3 * finger_gap(world, fingers):5.2f} mm")


def run_polyscope(world, robot, fingers, cavities, steps, p_max):
    ps = init_polyscope(headless=False)
    ps.set_ground_plane_mode("shadow_only")
    arm = register_meshes(ps, world, robot)
    soft = []
    for i, body in enumerate(fingers):
        m = ps.register_volume_mesh(f"finger_{i}", np.asarray(trusty.fem.positions(world, body)).copy(),
                                    hexes=np.asarray(trusty.fem.elements(world, body)), color=(0.95, 0.55, 0.25))
        m.set_edge_width(0.5)
        soft.append(m)
    ps.look_at((0.95, -0.2, 0.6), (0.3, 0.0, 0.45))
    state = {"i": 0, "playing": False}

    def callback():
        import polyscope.imgui as psim
        _, state["playing"] = psim.Checkbox("play", state["playing"])
        psim.SameLine()
        if (psim.Button("step") or state["playing"]) and state["i"] < steps:
            drive(world, robot, cavities, state["i"] * DT, p_max)
            world.step()
            state["i"] += 1
            update_meshes(world, robot, arm)
            for m, body in zip(soft, fingers):
                m.update_vertex_positions(np.asarray(trusty.fem.positions(world, body)))
        psim.Text(f"t = {state['i'] * DT:.2f} s")

    ps.set_user_callback(callback)
    ps.show()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--backend", choices=["auto", "cpu", "cuda", "accelerate"], default="auto")
    parser.add_argument("--pressure", type=float, default=40e3,
                        help="peak gauge pressure in the fingers (Pa); higher curls further")
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--no-viewer", action="store_true", help="run headless, print progress")
    args = parser.parse_args()

    world, robot, fingers, cavities = build_world(args.backend)
    if args.no_viewer:
        run_headless(world, robot, fingers, cavities, args.steps, args.pressure)
    else:
        run_polyscope(world, robot, fingers, cavities, args.steps, args.pressure)


if __name__ == "__main__":
    main()
