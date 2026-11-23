"""A soft reduced ball bouncing down a zig-zag of ramps, in each kind of basis.

The ball is dropped onto the top ramp, squashes as it lands, rolls off the end
onto the ramp below, which slopes the other way, and so on down to the floor.
It both turns through large angles and deforms, so the basis decides what you
see:

- ``corotated``: a floating frame carries the ball through any rotation and
  its vibration modes squash it within that frame;
- ``skinning``: a few skinning handles, each moving the ball by a smooth
  weight times an affine map, so it can turn and squash;
- ``modal``: the same vibration modes without a frame, which add linearly, so
  turning the ball stretches it instead.

Usage:

    python examples/subspace/bouncing_ball.py
    python examples/subspace/bouncing_ball.py --basis skinning
    python examples/subspace/bouncing_ball.py --basis modal
    python examples/subspace/bouncing_ball.py --no-viewer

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

DATA   = Path(__file__).resolve().parent.parent / "data"
RADIUS = 0.1     # m
YOUNGS = 5e4     # Pa: soft enough that each landing visibly squashes the ball
MU     = 0.6     # friction of the ball and the ramps, so the ball rolls rather than slides
WIDTH  = 1.5     # ramp width across y (m)
DROP   = 0.4     # height of the ball's centre above the top ramp at release (m)
DT     = 1.0 / 120.0
# Each ramp as its (x, z) high end and low end: they alternate direction, and each
# low end overhangs the ramp below, which runs on past where the ball lands on it.
RAMPS = [((-0.60, 1.55), (0.40, 1.20)),
         ((1.50, 1.20), (-0.30, 0.62)),
         ((-2.40, 0.90), (0.50, 0.02))]


def ramp_mesh(high, low):
    """One ramp's top face, a quad from its high end to its low end."""
    (x0, z0), (x1, z1) = high, low
    w = WIDTH / 2
    V = np.array([[x0, -w, z0], [x1, -w, z1], [x1, w, z1], [x0, w, z0]], dtype=np.float64)
    F = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    if np.cross(V[1] - V[0], V[2] - V[0])[2] < 0:   # wind it facing up
        F = F[:, ::-1].copy()
    return V, F


def ball_mesh():
    """The ball, its centre DROP above the top ramp, near its high end."""
    ball = trusty.read_tet_msh(str(DATA / "ball.msh"))
    V = np.asarray(ball.vertices, dtype=np.float64)
    V = (V - V.mean(axis=0)) * (RADIUS / np.abs(V[:, 0]).max())
    (x0, z0), _ = RAMPS[0]
    V += np.array([x0 + 0.15, 0.0, z0 + DROP])
    return trusty.make_tet_mesh(np.ascontiguousarray(V), np.asarray(ball.elements))


def build_world(basis_kind: str, modes: int, handles: int, backend: str):
    """The ball above the ramps, in the chosen basis."""
    mesh = ball_mesh()
    material = trusty.StableNeoHookean(youngs_modulus=YOUNGS, poisson_ratio=0.4)

    pc_world = trusty.World()
    trusty.fem.add_tet_solid(pc_world, mesh, material, density=1000.0)
    if basis_kind == "skinning":
        basis = build_basis.build_skinning_eigenmodes(
            world=pc_world, rest_positions=np.asarray(mesh.vertices), num_handles=handles)
    else:
        U = build_basis.build_eigenmodes(world=pc_world, r_modal=6 + modes).modes
        if basis_kind == "corotated":
            basis = trusty.subspace.Basis.corotated(U)
        else:
            basis = trusty.subspace.Basis.modal(U)

    world = trusty.World(timestep=DT, backend=backend, time_stepping="bdf2",
                         newton=trusty.NewtonConfig(max_iters=50))
    trusty.contact.enable(world)
    body = trusty.subspace.add_tet_body(world, mesh, material, density=1000.0,
                                        basis=basis, friction_mu=MU)
    for i, (high, low) in enumerate(RAMPS):
        V, F = ramp_mesh(high, low)
        trusty.contact.add_wall(world, f"ramp{i}", V, F, friction_mu=MU)
    trusty.add_floor_plane(world, z=0.0)
    return world, body, mesh


def squash(x):
    """How flat the ball is: 1 minus its smallest extent over its largest."""
    e = np.linalg.svd(x - x.mean(axis=0), compute_uv=False)
    return 1.0 - e[-1] / e[0]


def run_viewer(world, body, mesh, steps: int):
    ps = init_polyscope(headless=False)
    ps_ball = ps.register_volume_mesh("ball", np.asarray(mesh.vertices),
                                      tets=np.asarray(mesh.elements))
    for i, (high, low) in enumerate(RAMPS):
        ps.register_surface_mesh(f"ramp{i}", *ramp_mesh(high, low), color=(0.6, 0.6, 0.6))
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
    most = 0.0
    for i in range(steps):
        world.step()
        x = np.asarray(trusty.subspace.deformed_positions(world, body))
        most = max(most, squash(x))
        if (i + 1) % 60 == 0:
            c = x.mean(axis=0)
            print(f"  t={(i + 1) * DT:.1f} s  centre ({c[0]:+.2f}, {c[2]:+.2f}) m  "
                  f"squash {squash(x):.2f}")
    x = np.asarray(trusty.subspace.deformed_positions(world, body))
    radius = np.linalg.norm(x - x.mean(axis=0), axis=1).max()
    print(f"{steps} steps: most squashed {most:.2f}; "
          f"largest radius at the end {radius:.3f} m (rest {RADIUS} m)")


def main():
    trusty.check_capabilities("subspace", "contact")
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--backend", choices=["auto", "cpu", "accelerate", "cuda"], default="auto",
                   help="simulator backend (default: auto)")
    p.add_argument("--basis", choices=["corotated", "skinning", "modal"],
                   default="corotated", help="basis kind (default: corotated)")
    p.add_argument("--modes", type=int, default=12,
                   help="deformation modes besides rigid motion, for corotated and "
                        "modal (default: 12)")
    p.add_argument("--handles", type=int, default=6,
                   help="skinning handles, for skinning (default: 6)")
    p.add_argument("--steps", type=int, default=720,
                   help="simulation steps (default: 720 = 6 s)")
    p.add_argument("--no-viewer", action="store_true",
                   help="run headless and print the ball's path and how much it squashes")
    args = p.parse_args()

    world, body, mesh = build_world(args.basis, args.modes, args.handles, args.backend)
    if args.no_viewer:
        run_headless(world, body, args.steps)
    else:
        run_viewer(world, body, mesh, args.steps)


if __name__ == "__main__":
    main()
