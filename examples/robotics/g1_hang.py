"""Unitree G1 humanoid hanging limp from its welded pelvis, its torso, arms and legs sagging
under gravity.

Usage:
    python examples/robotics/g1_hang.py               # polyscope
    python examples/robotics/g1_hang.py --no-viewer   # headless
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

import trusty

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import init_polyscope  # noqa: E402

DT = 0.01


def build_world(backend: str = "auto"):
    path = trusty.assets.download("unitree_g1") / "mjcf" / "g1_29dof.xml"
    model = trusty.robots.load(path, collision=trusty.robots.CollisionGeometry.ConvexHull)
    world = trusty.World(backend=backend, timestep=DT, time_stepping="bdf2")
    robot = trusty.robots.add_robot(world, replace(model, base=trusty.robots.Base.Fixed))
    return world, robot


def knee_angles(world, robot):
    return [float(trusty.affine.joint_position(world, robot.joints[f"{side}_knee_joint"]))
            for side in ("left", "right")]


def run_headless(world, robot, steps: int):
    for i in range(steps):
        world.step()
        if (i + 1) % 50 == 0:
            left, right = knee_angles(world, robot)
            print(f"t = {(i + 1) * DT:5.2f} s  newton {world.last_report().iterations:2d}  "
                  f"knees {left:+.3f} {right:+.3f} rad")


def run_polyscope(world, robot, steps: int):
    ps = init_polyscope(headless=False)
    ps.set_ground_plane_mode("shadow_only")
    bodies = sorted(set(robot.bodies.values()))
    meshes = []
    for body in bodies:
        _, F = trusty.surface.mesh(world, body)
        V = np.asarray(trusty.affine.surface_positions(world, body))
        meshes.append(ps.register_surface_mesh(f"body {body}", V, np.asarray(F),
                                               color=(0.75, 0.77, 0.82)))
    ps.look_at((1.8, -1.8, 0.4), (0.0, 0.0, -0.3))
    state = {"i": 0, "playing": False}

    def callback():
        import polyscope.imgui as psim
        _, state["playing"] = psim.Checkbox("play", state["playing"])
        psim.SameLine()
        if (psim.Button("step") or state["playing"]) and state["i"] < steps:
            world.step()
            state["i"] += 1
            for body, mesh in zip(bodies, meshes):
                mesh.update_vertex_positions(
                    np.asarray(trusty.affine.surface_positions(world, body)))
        psim.Text(f"t = {state['i'] * DT:.2f} s")

    ps.set_user_callback(callback)
    ps.show()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--backend", choices=["auto", "cpu", "cuda", "accelerate"], default="auto")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--no-viewer", action="store_true", help="run headless, print progress")
    args = parser.parse_args()

    world, robot = build_world(args.backend)
    if args.no_viewer:
        run_headless(world, robot, args.steps)
    else:
        run_polyscope(world, robot, args.steps)


if __name__ == "__main__":
    main()
