"""A cantilever with a soft band of elements in the middle.

A beam is clamped at one end and sags under gravity. Each element gets its own
material parameters, and a band of elements in the middle is much softer than
the rest.

Usage:
    python examples/fem/graded_beam.py              # live polyscope
    python examples/fem/graded_beam.py --no-viewer  # print the sag
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

import trusty

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import init_polyscope  # noqa: E402

LENGTH = 1.0
NU = 0.3
BAND = (0.4, 0.6)       # where along the beam the soft band runs (m)


def element_youngs(mesh):
    """Young's modulus per hex, in mesh order: stiff, with a soft band in the middle."""
    centres_x = np.asarray(mesh.vertices)[np.asarray(mesh.elements), 0].mean(axis=1)
    in_band = (centres_x > BAND[0]) & (centres_x < BAND[1])
    return np.where(in_band, 5e4, 1e7)


def graded_material(mesh):
    E = element_youngs(mesh)                    # one value per hex, in mesh order
    material = trusty.StableNeoHookean(youngs_modulus=E, poisson_ratio=NU)
    return material


def build_world(backend: str = "auto"):
    world = trusty.World(backend=backend,
                         time_stepping="static",   # solve equilibrium each step
                         newton=trusty.NewtonConfig(max_iters=60))

    mesh = trusty.make_beam_hex_mesh(size=(LENGTH, 0.1, 0.1), res=(40, 4, 4))
    beam = trusty.fem.add_hex_solid(world, mesh, graded_material(mesh), density=1000.0)
    X = np.asarray(mesh.vertices)
    trusty.constraints.add_pin(world, beam, np.flatnonzero(np.abs(X[:, 0]) < 1e-6).tolist())
    return world, beam, mesh


def tip_sag(world, beam) -> float:
    return float(-np.asarray(trusty.fem.read_positions(world, beam))[:, 2].min())


def run_viewer(world, beam, mesh, steps: int):
    ps = init_polyscope(headless=False)
    m = ps.register_volume_mesh("beam", trusty.fem.read_positions(world, beam),
                                hexes=np.asarray(mesh.elements))
    m.set_edge_width(1.0)
    m.add_scalar_quantity("log10 Young's modulus", np.log10(element_youngs(mesh)),
                          defined_on="cells", cmap="viridis", enabled=True)
    ps.reset_camera_to_home_view()

    state = {"i": 0, "playing": False}

    def callback():
        import polyscope.imgui as psim
        _, state["playing"] = psim.Checkbox("play", state["playing"])
        psim.SameLine()
        if (psim.Button("step") or state["playing"]) and state["i"] < steps:
            world.step()
            state["i"] += 1
            m.update_vertex_positions(trusty.fem.read_positions(world, beam))
        psim.Text(f"step {state['i']} / {steps}   tip sag {tip_sag(world, beam):.3f} m")

    ps.set_user_callback(callback)
    ps.show()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--backend", default="auto", choices=["auto", "cpu", "accelerate", "cuda"])
    ap.add_argument("--no-viewer", action="store_true", help="headless: print the sag")
    args = ap.parse_args()

    world, beam, mesh = build_world(args.backend)
    if args.no_viewer:
        for _ in range(args.steps):
            world.step()
        print(f"tip sag after {args.steps} steps: {tip_sag(world, beam):.3f} m")
        return
    run_viewer(world, beam, mesh, args.steps)


if __name__ == "__main__":
    main()
