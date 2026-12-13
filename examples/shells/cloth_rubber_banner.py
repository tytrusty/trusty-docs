"""A banner that is cloth at the top and rubber at the bottom.

A square sheet hangs from its top edge and stretches under its own weight. One
mesh carries two materials: the triangles in the upper half are stiff cloth and
the triangles in the lower half are soft rubber.

Usage:
    python examples/shells/cloth_rubber_banner.py              # live polyscope
    python examples/shells/cloth_rubber_banner.py --no-viewer  # print each half's length
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

import trusty

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import init_polyscope   # noqa: E402

SIDE = 1.0      # m
RES = 24        # quads per side
TOP_Z = 1.5     # m, height of the held top edge
CLOTH_COLOR = (0.35, 0.55, 0.80)
RUBBER_COLOR = (0.85, 0.30, 0.25)


def make_hanging_sheet(side: float, res: int, top_z: float):
    """A square in the y-z plane (x = 0) with its top edge at `top_z`, two triangles per quad."""
    ys = np.linspace(0.0, side, res + 1)
    zs = np.linspace(top_z - side, top_z, res + 1)
    Y, Z = np.meshgrid(ys, zs, indexing="xy")
    V = np.stack([np.zeros(Y.size), Y.ravel(), Z.ravel()], axis=1)

    def vid(i, j):
        return j * (res + 1) + i

    tris = []
    for j in range(res):
        for i in range(res):
            tris.append((vid(i, j), vid(i + 1, j), vid(i + 1, j + 1)))
            tris.append((vid(i, j), vid(i + 1, j + 1), vid(i, j + 1)))
    return V, np.asarray(tris, dtype=np.int32)


def is_rubber(V, F):
    return V[F, 2].mean(axis=1) < TOP_Z - SIDE / 2


def element_materials(V, F):
    cloth = trusty.Koiter(youngs_modulus=1.0e6, poisson_ratio=0.3)
    rubber = trusty.NeoHookeanMembrane(youngs_modulus=1.0e4)

    material_id = is_rubber(V, F).astype(int)      # 0 = cloth, 1 = rubber, per triangle
    return trusty.shells.ElementMaterials(material_id, [cloth, rubber])


def build_world(backend: str = "auto"):
    world = trusty.World(backend=backend, timestep=1.0 / 60.0)
    V, F = make_hanging_sheet(SIDE, RES, TOP_Z)
    config = trusty.shells.ShellConfig()
    config.thickness = 1.0e-3   # m
    config.density = 1000.0     # kg/m^3
    body = trusty.shells.add_shell(world, V, F, element_materials(V, F), config)
    trusty.constraints.add_pin(world, body, np.flatnonzero(np.isclose(V[:, 2], TOP_Z)).tolist())
    return world, body, V, F


def half_lengths(world, body, V):
    """Mean height of the sheet's top, middle and bottom rows -> the cloth and rubber lengths."""
    x = np.asarray(trusty.shells.positions(world, body))
    z = lambda target: x[np.isclose(V[:, 2], target), 2].mean()
    top, middle, bottom = z(TOP_Z), z(TOP_Z - SIDE / 2), z(TOP_Z - SIDE)
    return top - middle, middle - bottom


def run_viewer(world, body, V, F, steps: int):
    ps = init_polyscope(headless=False)
    m = ps.register_surface_mesh("banner", trusty.shells.positions(world, body), F,
                                 smooth_shade=False)
    m.set_edge_width(1.0)
    colors = np.where(is_rubber(V, F)[:, None], RUBBER_COLOR, CLOTH_COLOR)
    m.add_color_quantity("material", colors, defined_on="faces", enabled=True)
    ps.reset_camera_to_home_view()

    state = {"i": 0, "playing": False}

    def callback():
        import polyscope.imgui as psim
        _, state["playing"] = psim.Checkbox("play", state["playing"])
        psim.SameLine()
        if (psim.Button("step") or state["playing"]) and state["i"] < steps:
            world.step()
            state["i"] += 1
            m.update_vertex_positions(trusty.shells.positions(world, body))
        cloth, rubber = half_lengths(world, body, V)
        psim.Text(f"step {state['i']} / {steps}   cloth {cloth:.3f} m   rubber {rubber:.3f} m")

    ps.set_user_callback(callback)
    ps.show()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--backend", default="auto", choices=["auto", "cpu", "accelerate", "cuda"])
    ap.add_argument("--no-viewer", action="store_true", help="headless: print each half's length")
    args = ap.parse_args()

    world, body, V, F = build_world(args.backend)
    if args.no_viewer:
        for _ in range(args.steps):
            world.step()
        cloth, rubber = half_lengths(world, body, V)
        print(f"after {args.steps} steps (each half {SIDE / 2:.3f} m at rest): "
              f"cloth {cloth:.3f} m, rubber {rubber:.3f} m")
        return
    run_viewer(world, body, V, F, args.steps)


if __name__ == "__main__":
    main()
