"""A block swinging on four springs from a clamped block.

A clamped block holds four springs at the corners of its bottom face. Their
other ends hold the corners of a second block's top face, which starts off to
one side, so it swings under gravity. Each spring holds the distance between
its two points, so the springs turn with the swing.

Usage:
    python examples/constraints/springs.py              # live polyscope
    python examples/constraints/springs.py --no-viewer  # print the swing
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

import trusty

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import init_polyscope  # noqa: E402

SIZE = (0.2, 0.2, 0.1)   # m, both blocks
TOP_Z = 1.0              # m, the clamped block's bottom face
SPRING_LENGTH = 0.4      # m
START_ANGLE = 0.6        # rad from vertical
STIFFNESS = 2e3          # N/m per spring


def block(world, origin):
    mesh = trusty.transform_mesh(trusty.make_beam_hex_mesh(size=SIZE, res=(1, 1, 1)), t=origin)
    material = trusty.StableNeoHookean(youngs_modulus=1e7, poisson_ratio=0.3)
    return trusty.fem.add_hex_solid(world, mesh, material, density=1000.0)


def build_world(backend: str = "auto"):
    world = trusty.World(backend=backend, timestep=1.0 / 60.0)
    offset = SPRING_LENGTH * np.array([np.sin(START_ANGLE), 0.0, -np.cos(START_ANGLE)])
    top = block(world, (0.0, 0.0, TOP_Z))
    hung = block(world, (offset[0], 0.0, TOP_Z + offset[2] - SIZE[2]))
    X_top = np.asarray(trusty.fem.positions(world, top))
    X_hung = np.asarray(trusty.fem.positions(world, hung))
    trusty.constraints.add_pin(world, top, np.flatnonzero(X_top[:, 2] > TOP_Z + 1e-9).tolist())

    upper = np.flatnonzero(np.abs(X_top[:, 2] - TOP_Z) < 1e-9)
    lower = [np.argmin(np.linalg.norm(X_hung - (X_top[i] + offset), axis=1)) for i in upper]
    trusty.constraints.add_spring(world, top, X_top[upper], hung, X_hung[lower],
                                  stiffness=STIFFNESS)
    return world, top, hung, upper, np.asarray(lower)


def spring_ends(world, top, hung, upper, lower):
    """(8, 3) spring end points, the four upper then the four lower."""
    return np.vstack([np.asarray(trusty.fem.positions(world, top))[upper],
                      np.asarray(trusty.fem.positions(world, hung))[lower]])


def run_headless(backend, steps):
    world, top, hung, upper, lower = build_world(backend)
    print(f"{'step':>4}  {'block x (m)':>11}  {'spring length (m)':>17}")
    for i in range(steps + 1):
        if i % 10 == 0:
            ends = spring_ends(world, top, hung, upper, lower)
            x = float(np.asarray(trusty.fem.positions(world, hung))[:, 0].mean())
            length = float(np.linalg.norm(ends[:4] - ends[4:], axis=1).mean())
            print(f"{i:4d}  {x:11.3f}  {length:17.3f}")
        world.step()


def run_polyscope(backend):
    ps = init_polyscope(headless=False)
    world, top, hung, upper, lower = build_world(backend)
    elements = {b: np.asarray(trusty.fem.elements(world, b)) for b in (top, hung)}
    meshes = {b: ps.register_volume_mesh(f"block {i}", np.asarray(trusty.fem.positions(world, b)),
                                         hexes=elements[b])
              for i, b in enumerate((top, hung))}
    edges = np.array([[i, i + 4] for i in range(4)])
    springs = ps.register_curve_network("springs", spring_ends(world, top, hung, upper, lower),
                                        edges)

    def callback():
        world.step()
        for b, m in meshes.items():
            m.update_vertex_positions(np.asarray(trusty.fem.positions(world, b)))
        springs.update_node_positions(spring_ends(world, top, hung, upper, lower))

    ps.set_user_callback(callback)
    ps.show()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--backend", choices=["auto", "cpu", "cuda", "accelerate"], default="auto")
    ap.add_argument("--no-viewer", action="store_true", help="headless: print the swing")
    ap.add_argument("--steps", type=int, default=120)
    args = ap.parse_args()

    if args.no_viewer:
        run_headless(args.backend, args.steps)
    else:
        run_polyscope(args.backend)


if __name__ == "__main__":
    main()
