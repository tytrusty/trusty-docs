"""A fusiform muscle: a contracting belly between two tendons.

One spindle-shaped body is thin at both ends and thick in the middle. Its
fibers all run along its length, but only the thick middle, the belly, is
muscle: the thin ends are tendons, which carry the pull without contracting.
One tendon end is held in place and the other is free. The activation pulses
from 0 to 1 and back.

Usage:
    python examples/subspace/fusiform_muscle.py
    python examples/subspace/fusiform_muscle.py --no-viewer

Install polyscope with ``pip install polyscope``.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

import trusty
from trusty.subspace.precompute import build_basis

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import init_polyscope  # noqa: E402

LENGTH = 0.15            # m, tendon to tendon
TENDON_DIAMETER = 0.006  # m
BELLY_DIAMETER = 0.028   # m, at the middle of the belly
BELLY = (0.2, 0.8)       # the belly's span, as fractions of the length
DT = 1.0 / 60.0          # s


def spindle_mesh():
    """A round hex mesh along x, a tendon swelling into an oblong belly and tapering into a tendon."""
    beam = trusty.make_beam_hex_mesh(size=(LENGTH, 2.0, 2.0), res=(60, 6, 6))
    X = np.asarray(beam.vertices).copy()
    u, v = X[:, 1] - 1.0, X[:, 2] - 1.0
    X[:, 1], X[:, 2] = u * np.sqrt(1.0 - 0.5 * v**2), v * np.sqrt(1.0 - 0.5 * u**2)
    s = np.clip((X[:, 0] / LENGTH - BELLY[0]) / (BELLY[1] - BELLY[0]), 0.0, 1.0)
    swell = (1.0 - (2.0 * s - 1.0) ** 4) ** 2
    radius = 0.5 * (TENDON_DIAMETER + (BELLY_DIAMETER - TENDON_DIAMETER) * swell)
    X[:, 1:] *= radius[:, None]
    return trusty.make_hex_mesh(X, np.asarray(beam.elements))


def build_world(stiffness: float, modes: int, backend: str = "auto"):
    mesh = spindle_mesh()
    X = np.asarray(mesh.vertices)
    hexes = np.asarray(mesh.elements)
    centroid_x = X[hexes, 0].mean(axis=1) / LENGTH
    is_belly = (centroid_x > BELLY[0]) & (centroid_x < BELLY[1])
    material = trusty.StableNeoHookean(youngs_modulus=1e6, poisson_ratio=0.45)
    fibers = np.array([[1.0, 0.0, 0.0]])

    stiffness_per_element = np.where(is_belly, stiffness, 0.0)

    # The basis is built with the muscle and the held end, so it can follow the
    # belly shortening while the tendons keep their length.
    pc_world = trusty.World()
    pc_body = trusty.fem.add_hex_solid(pc_world, mesh, material, density=1100.0)
    trusty.actuators.add_fiber_muscle(pc_world, pc_body, fibers, stiffness_per_element)
    trusty.constraints.add_pin(pc_world, pc_body, np.flatnonzero(X[:, 0] < 1e-9).tolist())
    basis = build_basis.build_skinning_eigenmodes(
        world=pc_world, rest_positions=X, num_handles=modes)
    triangles = np.asarray(trusty.fem.read_surface_triangles(pc_world, pc_body))

    world = trusty.World(backend=backend, timestep=DT, gravity=(0.0, 0.0, 0.0))
    body = trusty.subspace.add_hex_body(world, mesh, material, density=1100.0, basis=basis)
    muscle = trusty.actuators.add_fiber_muscle(world, body, fibers, stiffness_per_element)
    return world, body, muscle, X.copy(), triangles


def activation_at(step: int, period: int) -> float:
    """Smooth 0 -> 1 -> 0 pulse."""
    return 0.5 * (1.0 - math.cos(2.0 * math.pi * step / period))


def measure(x: np.ndarray, rest: np.ndarray) -> dict:
    """Length of each segment along x and the belly's width at its middle, relative to rest."""
    def mean_x(at):
        return x[np.abs(rest[:, 0] - at * LENGTH) < 1e-9, 0].mean()

    mid = np.abs(rest[:, 0] - 0.5 * (BELLY[0] + BELLY[1]) * LENGTH) < 1e-9

    def radius(p):
        return np.linalg.norm(p[mid, 1:] - p[mid, 1:].mean(axis=0), axis=1).max()

    return {
        "held tendon": (mean_x(BELLY[0]) - mean_x(0.0)) / (BELLY[0] * LENGTH),
        "belly": (mean_x(BELLY[1]) - mean_x(BELLY[0])) / ((BELLY[1] - BELLY[0]) * LENGTH),
        "free tendon": (mean_x(1.0) - mean_x(BELLY[1])) / ((1.0 - BELLY[1]) * LENGTH),
        "belly width": radius(x) / radius(rest),
    }


def run_headless(world, body, muscle, rest, steps, period):
    print(f"{'step':>5} {'activation':>10} {'held tendon':>12} {'belly':>7} "
          f"{'free tendon':>12} {'belly width':>12}")
    for i in range(1, steps + 1):
        a = activation_at(i, period)
        trusty.actuators.set_muscle_activation(world, muscle, a)
        world.step()
        if i % 10 == 0:
            m = measure(np.asarray(trusty.subspace.deformed_positions(world, body)), rest)
            print(f"{i:>5} {a:>10.2f} {m['held tendon']:>12.3f} {m['belly']:>7.3f} "
                  f"{m['free tendon']:>12.3f} {m['belly width']:>12.3f}")


def tissue_colors(rest, triangles):
    """Red on the belly's faces, off-white on the tendons'."""
    x = rest[triangles, 0].mean(axis=1) / LENGTH
    is_belly = (x > BELLY[0]) & (x < BELLY[1])
    return np.where(is_belly[:, None], [0.80, 0.30, 0.30], [0.95, 0.92, 0.85])


def run_polyscope(world, body, muscle, rest, triangles, steps, period):
    ps = init_polyscope(headless=False)
    tissue = tissue_colors(rest, triangles)

    below = np.array([0.0, 0.0, -1.5 * BELLY_DIAMETER])
    ghost = ps.register_surface_mesh("rest shape", rest + below, triangles, color=(0.7, 0.7, 0.7))
    ghost.add_color_quantity("belly and tendons", 0.6 + 0.4 * tissue, defined_on="faces",
                             enabled=True)
    muscle_mesh = ps.register_surface_mesh("muscle", rest, triangles)
    muscle_mesh.add_color_quantity("belly and tendons", tissue, defined_on="faces", enabled=True)
    # Orthographic, so the muscle and its rest shape below it line up along the length.
    ps.set_view_projection_mode("orthographic")
    ps.set_vertical_fov_degrees(25.0)
    ps.look_at((0.5 * LENGTH, -0.055, -0.012), (0.5 * LENGTH, 0.0, -0.028))
    state = {"i": 0, "playing": True}

    def callback():
        import polyscope.imgui as psim
        _, state["playing"] = psim.Checkbox("play", state["playing"])
        if state["playing"] and state["i"] < steps:
            state["i"] += 1
            trusty.actuators.set_muscle_activation(
                world, muscle, activation_at(state["i"], period))
            world.step()
            muscle_mesh.update_vertex_positions(
                np.asarray(trusty.subspace.deformed_positions(world, body)))
        x = np.asarray(trusty.subspace.deformed_positions(world, body))
        psim.Text(f"activation {trusty.actuators.muscle_activation(world, muscle):.2f}")
        for name, ratio in measure(x, rest).items():
            psim.Text(f"{name}: {100 * ratio:.1f}% of rest")

    ps.set_user_callback(callback)
    ps.show()


def main():
    trusty.check_capabilities("subspace")

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--backend", choices=["auto", "cpu", "cuda", "accelerate"], default="auto",
                   help="solver backend (default: auto)")
    p.add_argument("--stiffness", type=float, default=6e5,
                   help="belly stiffness, Pa; raising it makes the belly pull harder (default: 6e5)")
    p.add_argument("--modes", type=int, default=8,
                   help="skinning-eigenmode handles (default: 8)")
    p.add_argument("--period", type=int, default=180,
                   help="activation pulse period in steps (default: 180)")
    p.add_argument("--steps", type=int, default=360,
                   help="number of steps (default: 360)")
    p.add_argument("--no-viewer", action="store_true",
                   help="run headless and print each segment's length and the belly's width")
    args = p.parse_args()
    world, body, muscle, rest, triangles = build_world(args.stiffness, args.modes, args.backend)
    if args.no_viewer:
        run_headless(world, body, muscle, rest, args.steps, args.period)
    else:
        run_polyscope(world, body, muscle, rest, triangles, args.steps, args.period)


if __name__ == "__main__":
    main()
