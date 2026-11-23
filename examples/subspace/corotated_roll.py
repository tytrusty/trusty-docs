"""A soft reduced ball rolling down a slope, carried by a floating frame.

A corotated basis moves the body as a whole by a frame (a rotation, stretch and
translation) and deforms it by a few vibration modes in that frame, so the ball
can turn through any angle while the modes only describe its squash. Rolling
is the motion a plain modal basis cannot follow: its shapes add linearly, so
a large rotation stretches the body instead of turning it, and the ball sticks
to the slope and slides slowly instead of rolling.

Pick the basis with ``--basis corotated|modal``.

Usage:

    python examples/subspace/corotated_roll.py
    python examples/subspace/corotated_roll.py --basis modal
    python examples/subspace/corotated_roll.py --no-viewer

Install polyscope with ``pip install polyscope``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

import trusty
from trusty.subspace.precompute import build_basis

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import init_polyscope   # noqa: E402

DATA      = Path(__file__).resolve().parent.parent / "data"
RADIUS    = 0.1    # m
SLOPE_DEG = 20.0
MU        = 0.5    # friction of the ball and the slope; above tan(20 deg), so it rolls


def slope_normal():
    a = np.radians(SLOPE_DEG)
    return np.array([np.sin(a), 0.0, np.cos(a)])


def build_world(basis_kind: str, modes: int, backend: str):
    """The ball resting on a slope through the origin, and its basis."""
    ball = trusty.read_tet_msh(str(DATA / "ball.msh"))
    V = np.asarray(ball.vertices, dtype=np.float64)
    V = (V - V.mean(axis=0)) * (RADIUS / np.abs(V[:, 0]).max())
    V += slope_normal() * (RADIUS + 2e-3)
    mesh = trusty.make_tet_mesh(np.ascontiguousarray(V), np.asarray(ball.elements))
    material = trusty.StableNeoHookean(youngs_modulus=2e5, poisson_ratio=0.4)

    pc_world = trusty.World()
    trusty.fem.add_tet_solid(pc_world, mesh, material, density=1000.0)
    U = build_basis.build_eigenmodes(world=pc_world, r_modal=6 + modes).modes
    if basis_kind == "corotated":
        basis = trusty.subspace.Basis.corotated(U)
    else:
        basis = trusty.subspace.Basis.modal(U)

    world = trusty.World(timestep=1.0 / 60.0, backend=backend,
                         newton=trusty.NewtonConfig(tolerance=1e-5, max_iters=100),
                         time_stepping="bdf2")
    trusty.contact.enable(world)
    body = trusty.subspace.add_tet_body(world, mesh, material, density=1000.0,
                                        basis=basis, friction_mu=MU)
    trusty.contact.add_plane(world, origin=np.zeros(3), normal=slope_normal(),
                             friction_mu=MU)
    return world, body, mesh


def slope_quad(extent=6.0, width=1.0):
    a = np.radians(SLOPE_DEG)
    down = np.array([np.cos(a), 0.0, -np.sin(a)])
    side = np.array([0.0, width, 0.0])
    V = np.array([-0.5 * down - side, extent * down - side,
                  extent * down + side, -0.5 * down + side])
    return V, np.array([[0, 1, 2], [0, 2, 3]])


def run_viewer(world, body, mesh, steps: int):
    ps = init_polyscope(headless=False)
    ps_ball = ps.register_volume_mesh("ball", np.asarray(mesh.vertices),
                                      tets=np.asarray(mesh.elements))
    ps.register_surface_mesh("slope", *slope_quad())
    state = {"i": 0, "simulate": False}

    def callback():
        import polyscope.imgui as psim
        _, state["simulate"] = psim.Checkbox("simulate", state["simulate"])
        if state["simulate"] and state["i"] < steps:
            world.step()
            state["i"] += 1
            ps_ball.update_vertex_positions(
                np.asarray(trusty.subspace.deformed_positions(world, body)))
        psim.Text(f"step {state['i']} / {steps}")

    ps.set_user_callback(callback)
    ps.show()


def run_headless(world, body, steps: int):
    x0 = np.asarray(trusty.subspace.deformed_positions(world, body))
    for _ in range(steps):
        world.step()
    x = np.asarray(trusty.subspace.deformed_positions(world, body))
    a = np.radians(SLOPE_DEG)
    travel = (x.mean(axis=0) - x0.mean(axis=0)) @ np.array([np.cos(a), 0.0, -np.sin(a)])
    radius = np.linalg.norm(x - x.mean(axis=0), axis=1).max()
    print(f"{steps} steps: travelled {travel:.2f} m down the slope; "
          f"largest radius {radius:.3f} m (rest {RADIUS} m)")


def main():
    trusty.check_capabilities("subspace", "contact")
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--backend", choices=["auto", "cpu", "accelerate", "cuda"], default="auto",
                   help="simulator backend (default: auto)")
    p.add_argument("--basis", choices=["corotated", "modal"], default="corotated",
                   help="basis kind (default: corotated)")
    p.add_argument("--modes", type=int, default=10,
                   help="deformation modes besides rigid motion (default: 10)")
    p.add_argument("--steps", type=int, default=180,
                   help="simulation steps (default: 180 = 3 s)")
    p.add_argument("--no-viewer", action="store_true",
                   help="run headless and print how far the ball rolled")
    args = p.parse_args()

    world, body, mesh = build_world(args.basis, args.modes, args.backend)
    if args.no_viewer:
        run_headless(world, body, args.steps)
    else:
        run_viewer(world, body, mesh, args.steps)


if __name__ == "__main__":
    main()
