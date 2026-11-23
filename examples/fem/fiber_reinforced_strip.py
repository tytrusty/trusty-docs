"""Fibers that resist pulling but not pushing.

Two strips of the same soft solid lie side by side, one plain and one with
stiff fibers running along its length. Each is clamped at one end; its other
end is tied by a spring to a handle that moves back and forth along the strip,
pulling it and then pushing it.

Usage:
    python examples/fem/fiber_reinforced_strip.py              # live polyscope
    python examples/fem/fiber_reinforced_strip.py --no-viewer  # print how far each end moved
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

import trusty

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import init_polyscope  # noqa: E402

LENGTH = 0.2             # m
WIDTH = 0.01             # m, square cross-section
CELL = 0.005             # m, element size along the strip
SPACING = 0.1            # m, between the strips, clear of their buckling
DENSITY = 1100.0         # kg/m^3, soft tissue
E_MATRIX = 1e6           # Pa
FIBER_MODULUS = 1e8      # Pa
FIBER = np.array([1.0, 0.0, 0.0])
HANDLE_STIFFNESS = 5e7   # N/m^3 over the end face: 5000 N/m in total
STROKE = 0.3 * LENGTH    # m, how far the handle moves either way
PERIOD = 2.0             # s
DT = 1.0 / 60.0          # s


def build_world(backend: str = "auto"):
    world = trusty.World(backend=backend, timestep=DT,
                         newton=trusty.NewtonConfig(max_iters=100))

    materials = {
        "plain": trusty.StableNeoHookean(youngs_modulus=E_MATRIX, poisson_ratio=0.3),
        "fibers": trusty.FiberReinforced(youngs_modulus=E_MATRIX, poisson_ratio=0.3,
                                         fiber_modulus=FIBER_MODULUS,
                                         fiber_direction=FIBER[None, :]),
    }
    mesh = trusty.make_beam_tet_mesh(size=(LENGTH, WIDTH, WIDTH), res=(int(LENGTH / CELL), 3, 3))
    strips = {}
    for k, (label, material) in enumerate(materials.items()):
        placed = trusty.transform_mesh(mesh, t=(0.0, SPACING * k, 0.0))
        body = trusty.fem.add_tet_solid(world, placed, material, density=DENSITY)
        X = np.asarray(placed.vertices)
        trusty.constraints.add_pin(world, body, np.flatnonzero(X[:, 0] < 1e-9).tolist())
        triangles = np.asarray(trusty.fem.read_surface_triangles(world, body))
        end_faces = np.flatnonzero(X[triangles][:, :, 0].min(axis=1) > LENGTH - 1e-9)
        end = np.unique(triangles[end_faces])
        handle = trusty.constraints.add_pin(world, body, faces=end_faces.tolist(),
                                            targets=X[end], stiffness=HANDLE_STIFFNESS)
        strips[label] = (body, handle, end, X[end])
    return world, strips


def step(world, strips, i: int) -> float:
    """Move each handle to its place at step i, then advance; returns the handle's offset (m)."""
    offset = STROKE * np.sin(2 * np.pi * i * DT / PERIOD)
    for _, handle, _, rest in strips.values():
        trusty.constraints.set_pin_targets(world, handle, rest + [offset, 0.0, 0.0])
    world.step()
    return offset


def end_offset(world, strip) -> float:
    """How far the strip's free end has moved along it (m)."""
    body, _, end, _ = strip
    return float(np.asarray(trusty.fem.read_positions(world, body))[end, 0].mean() - LENGTH)


def fiber_lines(world, body) -> np.ndarray:
    """Segments joining neighbouring nodes along the fibers; each row of nodes along x is one fiber."""
    X = np.asarray(trusty.fem.read_positions(world, body))
    order = np.lexsort((X[:, 0], X[:, 2].round(9), X[:, 1].round(9)))
    same_fiber = np.all(np.isclose(X[order[1:], 1:], X[order[:-1], 1:]), axis=1)
    return np.stack([order[:-1], order[1:]], axis=1)[same_fiber]


def run_viewer(world, strips, steps: int):
    ps = init_polyscope(headless=False)
    meshes = {}
    for label, (body, _, _, _) in strips.items():
        meshes[label] = ps.register_surface_mesh(
            label, trusty.fem.read_positions(world, body),
            trusty.fem.read_surface_triangles(world, body),
            color=(0.8, 0.8, 0.8), transparency=0.25)
    body = strips["fibers"][0]
    edges = fiber_lines(world, body)

    def draw():
        for label, (b, _, _, _) in strips.items():
            meshes[label].update_vertex_positions(trusty.fem.read_positions(world, b))
        x = np.asarray(trusty.fem.read_positions(world, body))
        stretch = np.linalg.norm(x[edges[:, 1]] - x[edges[:, 0]], axis=1) / CELL
        fibers = ps.register_curve_network("fiber field", x, edges, radius=0.002)
        fibers.add_scalar_quantity("fiber stretch", stretch, defined_on="edges",
                                   enabled=True, vminmax=(0.97, 1.03), cmap="coolwarm")

    draw()
    ps.look_at((0.5 * LENGTH, -0.3, 0.1), (0.5 * LENGTH, 0.5 * SPACING, -0.03))
    state = {"i": 0, "playing": False}

    def callback():
        import polyscope.imgui as psim
        _, state["playing"] = psim.Checkbox("play", state["playing"])
        psim.SameLine()
        if (psim.Button("step") or state["playing"]) and state["i"] < steps:
            step(world, strips, state["i"])
            state["i"] += 1
            draw()
        psim.Text(f"t = {state['i'] * DT:.2f} s")
        for label, strip in strips.items():
            psim.Text(f"{label}: end moved {1e3 * end_offset(world, strip):+.1f} mm")

    ps.set_user_callback(callback)
    ps.show()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--steps", type=int, default=int(2 * PERIOD / DT), help="time steps")
    ap.add_argument("--backend", default="auto", choices=["auto", "cpu", "accelerate", "cuda"])
    ap.add_argument("--no-viewer", action="store_true", help="headless: print how far each end moved")
    args = ap.parse_args()

    world, strips = build_world(args.backend)
    if args.no_viewer:
        print(f"{'t (s)':>6} {'handle (mm)':>11}" + "".join(f"{l:>10}" for l in strips))
        for i in range(args.steps):
            offset = step(world, strips, i)
            if i % 10 == 0:
                print(f"{i * DT:6.2f} {1e3 * offset:11.1f}"
                      + "".join(f"{1e3 * end_offset(world, s):10.1f}" for s in strips.values()))
        return
    run_viewer(world, strips, args.steps)


if __name__ == "__main__":
    main()
