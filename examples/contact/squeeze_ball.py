"""A squeeze ball, a soft core inside a stiff skin, squeezed in a press.

Usage:
    python examples/contact/squeeze_ball.py                  # polyscope
    python examples/contact/squeeze_ball.py --no-viewer      # headless
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

import trusty

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import init_polyscope, make_cylinder  # noqa: E402

DENSITY = 1000.0        # kg/m^3
STEEL_DENSITY = 7850.0  # kg/m^3
STEEL = 1.0e11          # Pa: the ram, the platen and their joints, far stiffer than the skin
DRIVE = 1.0e11          # N/m: the ram's servo
FRICTION = 0.5          # rubber on steel
DHAT = 1.0e-3           # m
COMPRESSION = 0.95      # of the ball's height
PRESS_STEPS = 90        # down
HOLD_STEPS = 25         # held at the bottom
RELEASE_STEPS = 90      # back up to the start
TOOL_RADIUS = 3.0       # of the ball's radius: wider than the ball pressed flat
TOOL_HEIGHT = 0.5       # of the ball's radius


def build_world(backend: str = "auto"):
    # The ball's tet mesh, each element labelled core or skin, downloaded on first use.
    data = np.load(trusty.assets.download("squeezeball") / "squeezeball.npz")
    V, T = data["vertices"], data["tets"]
    radius = 0.5 * float(np.ptp(V[:, 2]))
    V = V - [0.0, 0.0, V[:, 2].min() - 2.0 * DHAT]   # just above the platen
    youngs_modulus = data["part_youngs_modulus"]

    world = trusty.World(backend=backend, timestep=0.01,
                         # the contact patches grow every step; give Newton room
                         newton=trusty.NewtonConfig(max_iters=100))
    trusty.contact.enable(world, trusty.contact.Config(dhat=DHAT, kappa=0.1 * youngs_modulus.min()))

    # One material per part, the core's and the skin's.
    material = trusty.fem.ElementMaterials(
        data["element_part"].astype(int),
        [trusty.NeohookeanBW(youngs_modulus=E, poisson_ratio=nu)
         for E, nu in zip(youngs_modulus, data["part_poisson_ratio"])])
    ball = trusty.fem.add_tet_solid(world, trusty.make_tet_mesh(V, T), material,
                                    density=DENSITY, friction_mu=FRICTION)

    # A platen welded in place, and a ram above the ball that slides along z under a servo.
    tool, tool_height = TOOL_RADIUS * radius, TOOL_HEIGHT * radius
    platen_mesh = make_cylinder(tool, tool_height, (0.0, 0.0, -tool_height / 2), 96)
    platen = trusty.affine.add_affine_body(world, *platen_mesh,
                                           density=STEEL_DENSITY, stiffness=STEEL,
                                           friction_mu=FRICTION)
    trusty.affine.add_fixed_joint(world, platen, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0),
                                  stiffness=STEEL)
    face = V[:, 2].max() + 2.0 * DHAT
    ram_mesh = make_cylinder(tool, tool_height, (0.0, 0.0, face + tool_height / 2), 96)
    ram = trusty.affine.add_affine_body(world, *ram_mesh,
                                        density=STEEL_DENSITY, stiffness=STEEL, friction_mu=FRICTION)
    stroke = trusty.affine.add_prismatic_joint(world, ram, (0.0, 0.0, face), (0.0, 0.0, 1.0),
                                               stiffness=STEEL)
    drive = trusty.actuators.add_joint_actuator(world, stroke, stiffness=DRIVE)
    return world, ball, (platen, ram), drive, COMPRESSION * 2.0 * radius


def advance(world, drive, depth, step):
    """Move the ram's target down to `depth` at a steady rate, hold it, then back up."""
    down = min(1.0, (step + 1) / PRESS_STEPS)
    up = max(0.0, (step + 1 - PRESS_STEPS - HOLD_STEPS) / RELEASE_STEPS)
    trusty.actuators.set_joint_target(world, drive, -depth * max(0.0, down - up))
    world.step()


def run_headless(world, ball, drive, depth, steps):
    height = np.ptp(np.asarray(trusty.fem.positions(world, ball))[:, 2])
    print(f"Squeezing a ball {height:.2f} m tall: {steps} steps")
    for step in range(steps):
        advance(world, drive, depth, step)
        if (step + 1) % 10 == 0:
            x = np.asarray(trusty.fem.positions(world, ball))
            force = -trusty.actuators.joint_force(world, drive)
            print(f"  step {step + 1:3d}  height {np.ptp(x[:, 2]):.3f} m  "
                  f"width {np.ptp(x[:, 0]):.3f} m  drive force {force / 1e3:8.1f} kN  "
                  f"iters {world.last_report().iterations}")


def run_polyscope(world, ball, tools, drive, depth, steps):
    ps = init_polyscope(headless=False)
    _, F = trusty.surface.mesh(world, ball)
    ps_ball = ps.register_surface_mesh("ball", np.asarray(trusty.fem.positions(world, ball)), F,
                                       color=(0.95, 0.55, 0.25))
    ps_tools = []
    for name, tool in zip(("platen", "ram"), tools):
        V = np.asarray(trusty.affine.surface_positions(world, tool))
        _, Ft = trusty.surface.mesh(world, tool)
        ps_tools.append((tool, ps.register_surface_mesh(name, V, Ft, color=(0.6, 0.62, 0.66))))
    state = {"i": 0, "playing": False}   # opens paused

    def callback():
        import polyscope.imgui as psim
        _, state["playing"] = psim.Checkbox("play", state["playing"])
        psim.SameLine()
        if (psim.Button("step") or state["playing"]) and state["i"] < steps:
            advance(world, drive, depth, state["i"])
            state["i"] += 1
            ps_ball.update_vertex_positions(np.asarray(trusty.fem.positions(world, ball)))
            for tool, ps_tool in ps_tools:
                ps_tool.update_vertex_positions(np.asarray(trusty.affine.surface_positions(world, tool)))
        psim.Text(f"step {state['i']} / {steps}")
        psim.Text(f"drive force {-trusty.actuators.joint_force(world, drive) / 1e3:.1f} kN  "
                  f"iters {world.last_report().iterations}")

    ps.set_user_callback(callback)
    ps.show()


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--backend", choices=["auto", "cpu", "accelerate", "cuda"], default="auto")
    p.add_argument("--steps", type=int, default=PRESS_STEPS + HOLD_STEPS + RELEASE_STEPS)
    p.add_argument("--no-viewer", action="store_true")
    args = p.parse_args()

    world, ball, tools, drive, depth = build_world(args.backend)
    if args.no_viewer:
        run_headless(world, ball, drive, depth, args.steps)
    else:
        run_polyscope(world, ball, tools, drive, depth, args.steps)


if __name__ == "__main__":
    main()
