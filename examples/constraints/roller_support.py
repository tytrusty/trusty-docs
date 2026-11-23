"""A soft beam fixed at one end and resting on a roller at the other.

The left face is fixed in every direction. The bottom edge of the right end
sits on a roller: it is pinned only vertically, so it cannot drop, but it is free
to slide along the floor. As the beam sags under its own weight, its right end slides
toward the fixed end instead of stretching the beam the way a second fixed
end would.

Usage:
    python examples/constraints/roller_support.py              # polyscope
    python examples/constraints/roller_support.py --no-viewer  # print the sag and the slide
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

import trusty

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import init_polyscope  # noqa: E402


BEAM_SIZE = (1.0, 0.1, 0.1)
BEAM_RES  = (20, 2, 2)


def build_world(backend: str):
    mesh = trusty.make_beam_hex_mesh(size=BEAM_SIZE, res=BEAM_RES)
    material = trusty.StableNeoHookean(youngs_modulus=5e5, poisson_ratio=0.3)

    world = trusty.World(backend=backend, timestep=1.0 / 60.0)
    beam = trusty.fem.add_hex_solid(world, mesh, material, density=1000.0)

    X = np.asarray(trusty.fem.read_positions(world, beam))
    left = np.flatnonzero(np.abs(X[:, 0]) < 1e-6).tolist()
    right = np.flatnonzero((np.abs(X[:, 0] - BEAM_SIZE[0]) < 1e-6) & (np.abs(X[:, 2]) < 1e-6))
    right = right.tolist()
    trusty.constraints.add_pin(world, beam, left)  # fixed
    # A roller: the bottom edge of the right end is pinned along z only, so it slides freely.
    trusty.constraints.add_pin(world, beam, right, plane=[0, 0, 1])

    return world, beam, right


def _register_visuals(ps, world, beam):
    mesh = trusty.fem.read_mesh(world, beam)
    ps_mesh = ps.register_volume_mesh(
        "beam", np.asarray(mesh.vertices).copy(), hexes=np.asarray(mesh.elements))
    ps_mesh.set_edge_width(1.0)
    return ps_mesh


def run_polyscope(backend: str, n_steps: int):
    ps = init_polyscope(headless=False)
    world, beam, _ = build_world(backend)
    ps_mesh = _register_visuals(ps, world, beam)

    state = {"i": 0, "playing": False}

    def callback():
        import polyscope.imgui as psim
        _, state["playing"] = psim.Checkbox("play", state["playing"])
        psim.SameLine()
        if psim.Button("step") or state["playing"]:
            if state["i"] < n_steps:
                world.step()
                state["i"] += 1
                ps_mesh.update_vertex_positions(
                    np.asarray(trusty.fem.read_mesh(world, beam).vertices))
        psim.Text(f"step {state['i']} / {n_steps}")

    ps.set_user_callback(callback)
    ps.show()


def run_headless(backend: str, n_steps: int):
    world, beam, right = build_world(backend)
    X = np.asarray(trusty.fem.read_positions(world, beam))
    print(f"{'step':>4}  {'midspan sag':>11}  {'roller slide x':>14}  {'roller drop z':>13}")
    for i in range(n_steps):
        world.step()
        if i % 10 == 9:
            x = np.asarray(trusty.fem.read_positions(world, beam))
            sag = X[:, 2].min() - x[:, 2].min()
            slide = (x[right, 0] - X[right, 0]).mean()
            drop = np.abs(x[right, 2] - X[right, 2]).max()
            print(f"{i + 1:4d}  {sag:11.4f}  {slide:+14.4f}  {drop:13.2e}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--backend",
                    choices=["auto", "cpu", "cuda", "accelerate"], default="auto")
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--no-viewer", action="store_true",
                    help="headless: print the sag and the roller's slide every 10 steps")
    args = ap.parse_args()

    if args.no_viewer:
        run_headless(args.backend, args.steps)
    else:
        run_polyscope(args.backend, args.steps)


if __name__ == "__main__":
    main()
