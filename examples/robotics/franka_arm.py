"""Franka FR3 arm following a scripted periodic motion.

The arm is fixed at its base and its servos follow joint angles that swing the shoulder, bend
the elbow and roll the wrist, while the fingers open and close.

Usage:
    python examples/robotics/franka_arm.py               # polyscope
    python examples/robotics/franka_arm.py --no-viewer   # headless
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

import trusty
from trusty.robots import franka

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import init_polyscope  # noqa: E402
from common import register_meshes, update_meshes  # noqa: E402

DT = 0.01
PERIOD = 4.0  # s


def build_world(backend: str = "auto"):
    world = trusty.World(backend=backend, timestep=DT)
    robot = trusty.robots.add_robot(world, franka.model())
    return world, robot


def drive(world, robot, t: float):
    w = 2.0 * np.pi / PERIOD
    s, c = np.sin(w * t), np.cos(w * t)
    q = franka.Q_READY + np.array([0.8 * s, 0.3 * c - 0.3, 0.0, 0.5 * s, 0.0, 0.0, 1.2 * s])
    rates = w * np.array([0.8 * c, -0.3 * s, 0.0, 0.5 * c, 0.0, 0.0, 1.2 * c])
    for name, qi, rate in zip(franka.ARM_JOINTS, q, rates):
        actuator = robot.actuators[name]
        trusty.actuators.set_joint_target(world, actuator, qi - robot.model.joint_positions[name])
        trusty.actuators.set_joint_velocity_target(world, actuator, rate)
    franka.set_gripper_target(world, robot, 0.04 + 0.035 * c)
    return q


def run_headless(world, robot, steps: int):
    for i in range(steps):
        q = drive(world, robot, i * DT)
        world.step()
        if (i + 1) % 50 == 0:
            measured = np.array([robot.model.joint_positions[n]
                                 + trusty.affine.joint_position(world, robot.joints[n])
                                 for n in franka.ARM_JOINTS])
            r = world.last_report()
            print(f"t = {(i + 1) * DT:5.2f} s  newton {r.iterations:2d}  "
                  f"max joint lag {np.abs(measured - q).max():.4f} rad")


def run_polyscope(world, robot, steps: int):
    ps = init_polyscope(headless=False)
    ps.set_ground_plane_mode("shadow_only")
    meshes = register_meshes(ps, world, robot)
    ps.look_at((1.6, -1.6, 1.1), (0.3, 0.0, 0.4))
    state = {"i": 0, "playing": False}

    def callback():
        import polyscope.imgui as psim
        _, state["playing"] = psim.Checkbox("play", state["playing"])
        psim.SameLine()
        if (psim.Button("step") or state["playing"]) and state["i"] < steps:
            drive(world, robot, state["i"] * DT)
            world.step()
            state["i"] += 1
            update_meshes(world, robot, meshes)
        psim.Text(f"t = {state['i'] * DT:.2f} s")

    ps.set_user_callback(callback)
    ps.show()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--backend", choices=["auto", "cpu", "cuda", "accelerate"], default="auto")
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--no-viewer", action="store_true", help="run headless, print progress")
    args = parser.parse_args()

    world, robot = build_world(args.backend)
    if args.no_viewer:
        run_headless(world, robot, args.steps)
    else:
        run_polyscope(world, robot, args.steps)


if __name__ == "__main__":
    main()
