"""A block hung from a compliant pin: pin stiffness and the pin's reaction force.

A 16 kg block hangs from its top face, which is held at its rest position by a
compliant pin. A compliant pin gives a little under load: the pinned face
settles below its targets by about weight / (k * A), where k is the pin
stiffness (N/m^3) and A the area of the pinned face. Each step solves for the
hanging equilibrium, so the example builds the block three times with a pin
ten times stiffer each time: the gap shrinks tenfold, while the pin's reaction
force (`reaction_forces`) stays equal to the block's weight.

Usage:
    python examples/constraints/hanging_block.py              # live polyscope
    python examples/constraints/hanging_block.py --no-viewer  # print the table
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

import trusty

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import init_polyscope  # noqa: E402

SIZE = (0.2, 0.2, 0.4)         # m; the block hangs from its top face at z = 0.4
RES = (4, 4, 8)
DENSITY = 1000.0               # kg/m^3, so the block weighs 16 kg
STIFFNESSES = (1e5, 1e6, 1e7)  # N/m^3 of pinned face; the pin is stiffened through these


def build_world(stiffness: float, backend: str = "auto"):
    world = trusty.World(backend=backend,
                         time_stepping="static")  # every step solves for the equilibrium

    mesh = trusty.make_beam_hex_mesh(size=SIZE, res=RES)
    material = trusty.StableNeoHookean(youngs_modulus=1e6, poisson_ratio=0.4)
    body = trusty.fem.add_hex_solid(world, mesh, material, density=DENSITY)

    X = np.asarray(mesh.vertices)
    triangles = np.asarray(trusty.fem.read_surface_triangles(world, body))
    top = np.flatnonzero(X[triangles][:, :, 2].min(axis=1) > SIZE[2] - 1e-9).tolist()
    pin = trusty.constraints.add_pin(world, body, faces=top, stiffness=stiffness)
    return world, body, pin, mesh, np.unique(triangles[top])


def hang(world):
    """Solve for the hanging equilibrium."""
    world.step()


def measure(world, body, pin, mesh, top):
    """The pin's gap below its targets (m), and its reaction force (N)."""
    x = np.asarray(trusty.fem.read_positions(world, body))
    rest = np.asarray(mesh.vertices)
    gap = float(np.mean(rest[top, 2] - x[top, 2]))
    forces = trusty.constraints.reaction_forces(world, pin)  # one row per pinned node
    total = forces.sum(axis=0)  # their sum (fx, fy, fz)
    return gap, forces, np.asarray(total)


def weight():
    return DENSITY * float(np.prod(SIZE)) * trusty.constants.standard_gravity


def run_headless(backend):
    print(f"block weight: {weight():.2f} N")
    print(f"{'stiffness (N/m^3)':>17}  {'gap (m)':>9}  {'reaction fz (N)':>15}")
    for k in STIFFNESSES:
        world, body, pin, mesh, top = build_world(k, backend)
        hang(world)
        gap, _, total = measure(world, body, pin, mesh, top)
        print(f"{k:17.0e}  {gap:9.2e}  {total[2]:15.2f}")


def run_polyscope(backend):
    import polyscope.imgui as psim

    ps = init_polyscope(headless=False)
    state = {"log_k": np.log10(STIFFNESSES[0]), "scene": None}

    def refresh():
        world, body, pin, mesh, top = build_world(10.0 ** state["log_k"], backend)
        hang(world)
        x = np.asarray(trusty.fem.read_positions(world, body))
        ps.register_volume_mesh("block", x, hexes=np.asarray(mesh.elements)).set_edge_width(1.0)
        ps.register_point_cloud("targets", np.asarray(mesh.vertices)[top], radius=0.006)
        gap, forces, total = measure(world, body, pin, mesh, top)
        nodes = ps.register_point_cloud("pinned nodes", x[top], radius=0.004)
        nodes.add_vector_quantity("pin force", forces, enabled=True)
        state["scene"] = (gap, total)

    refresh()

    def callback():
        changed, state["log_k"] = psim.SliderFloat("log10 stiffness (N/m^3)", state["log_k"],
                                                   4.5, 8.0)
        if changed:
            refresh()
        gap, total = state["scene"]
        psim.Text(f"gap below targets {gap:.2e} m")
        psim.Text(f"reaction fz {total[2]:.2f} N   (weight {weight():.2f} N)")

    ps.set_user_callback(callback)
    ps.show()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--backend", choices=["auto", "cpu", "cuda", "accelerate"], default="auto")
    ap.add_argument("--no-viewer", action="store_true",
                    help="headless: step through the stiffnesses and print the table")
    args = ap.parse_args()

    if args.no_viewer:
        run_headless(args.backend)
    else:
        run_polyscope(args.backend)


if __name__ == "__main__":
    main()
