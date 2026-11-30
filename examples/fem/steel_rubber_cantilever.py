"""A cantilever that is steel at its root and rubber at its tip.

A beam is clamped at one end and drops under gravity, swinging before it settles. One mesh carries two materials: the
elements in the half by the clamp are steel, and the elements in the far half are rubber.

Usage:
    python examples/fem/steel_rubber_cantilever.py              # live polyscope
    python examples/fem/steel_rubber_cantilever.py --no-viewer  # print the sag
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
STEEL_COLOR = (0.62, 0.66, 0.72)
RUBBER_COLOR = (0.85, 0.30, 0.25)


def element_materials(mesh):
    steel = trusty.Hencky(youngs_modulus=2e11, poisson_ratio=0.3)
    rubber = trusty.StableNeoHookean(youngs_modulus=1e6, poisson_ratio=0.45)

    centres_x = np.asarray(mesh.vertices)[np.asarray(mesh.elements), 0].mean(axis=1)
    material_id = (centres_x > LENGTH / 2).astype(int)      # 0 = steel, 1 = rubber, per element
    return trusty.fem.ElementMaterials(material_id, [steel, rubber])


def build_world(backend: str = "auto"):
    world = trusty.World(backend=backend)

    mesh = trusty.make_beam_hex_mesh(size=(LENGTH, 0.1, 0.1), res=(40, 4, 4))
    beam = trusty.fem.add_hex_solid(world, mesh, element_materials(mesh), density=1000.0)
    X = np.asarray(mesh.vertices)
    trusty.constraints.add_pin(world, beam, np.flatnonzero(np.abs(X[:, 0]) < 1e-6).tolist())
    return world, beam, mesh


def tip_sag(world, beam) -> float:
    return float(-np.asarray(trusty.fem.positions(world, beam))[:, 2].min())


def run_viewer(world, beam, mesh, steps: int):
    ps = init_polyscope(headless=False)
    m = ps.register_volume_mesh("beam", trusty.fem.positions(world, beam),
                                hexes=np.asarray(mesh.elements))
    m.set_edge_width(1.0)
    centres_x = np.asarray(mesh.vertices)[np.asarray(mesh.elements), 0].mean(axis=1)
    colors = np.where((centres_x > LENGTH / 2)[:, None], RUBBER_COLOR, STEEL_COLOR)
    m.add_color_quantity("material", colors, defined_on="cells", enabled=True)
    ps.reset_camera_to_home_view()

    state = {"i": 0, "playing": False}

    def callback():
        import polyscope.imgui as psim
        _, state["playing"] = psim.Checkbox("play", state["playing"])
        psim.SameLine()
        if (psim.Button("step") or state["playing"]) and state["i"] < steps:
            world.step()
            state["i"] += 1
            m.update_vertex_positions(trusty.fem.positions(world, beam))
        psim.Text(f"step {state['i']} / {steps}   tip sag {tip_sag(world, beam):.3f} m")

    ps.set_user_callback(callback)
    ps.show()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--steps", type=int, default=100)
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
