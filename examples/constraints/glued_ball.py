"""A ball rolling down a ramp with blocks pinned all over it, near and far.

A soft ball is released at the top of a ramp that runs down onto the floor.
Blocks stick out of it in every direction: some sit on its surface and some
float away from it, each pinned to the ball by its inner face.

Usage:
    python examples/constraints/glued_ball.py                     # polyscope
    python examples/constraints/glued_ball.py --no-viewer         # headless
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

import trusty

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import init_polyscope  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "data"
RADIUS = 0.2          # ball radius, m
SLOPE_DEG = 15.0
RAMP_LENGTH = 6.0     # along the slope, m
RAMP_WIDTH = 4.0
NUM_BLOCKS = 24
MAX_GAP = 0.1         # farthest a block's inner face sits from the ball, m
MU = 0.5


def slope_frame():
    """Downhill direction and outward normal of the ramp, whose foot is at the origin."""
    a = np.radians(SLOPE_DEG)
    return np.array([np.cos(a), 0.0, -np.sin(a)]), np.array([np.sin(a), 0.0, np.cos(a)])


def ramp_mesh():
    """The ramp's top face, from its top edge to just below the floor, so its foot goes through."""
    down, _ = slope_frame()
    across = np.array([0.0, RAMP_WIDTH / 2, 0.0])
    top, foot = -RAMP_LENGTH * down, 0.03 * down
    V = np.array([top - across, foot - across, foot + across, top + across])
    return V, np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)


def frame_along(d):
    """A rotation whose third column is the unit vector `d`."""
    helper = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(helper, d)
    u /= np.linalg.norm(u)
    return np.column_stack([u, np.cross(d, u), d])


def fibonacci_directions(n):
    i = np.arange(n) + 0.5
    polar = np.arccos(1.0 - 2.0 * i / n)
    azimuth = np.pi * (1.0 + 5.0 ** 0.5) * i
    return np.column_stack([np.sin(polar) * np.cos(azimuth),
                            np.sin(polar) * np.sin(azimuth),
                            np.cos(polar)])


def build_world(backend: str = "auto", seed: int = 0):
    rng = np.random.default_rng(seed)
    world = trusty.World(backend=backend, timestep=0.01,
                         newton=trusty.NewtonConfig(max_iters=50))
    trusty.contact.enable(world)
    V, F = ramp_mesh()
    trusty.contact.add_wall(world, "ramp", V, F, friction_mu=MU)
    trusty.add_floor_plane(world, z=0.0, friction_mu=MU)

    # Near the top of the ramp, lifted so the longest block clears it.
    down, normal = slope_frame()
    center = -(RAMP_LENGTH - 0.6) * down + normal * (RADIUS + MAX_GAP + 0.18)
    mesh = trusty.read_tet_msh(str(DATA / "ball.msh"))
    V = np.asarray(mesh.vertices)
    V = V * (RADIUS / np.linalg.norm(V, axis=1).max()) + center
    ball = trusty.fem.add_tet_solid(
        world, trusty.make_tet_mesh(V, np.asarray(mesh.elements)),
        trusty.StableNeoHookean(youngs_modulus=5e5, poisson_ratio=0.4),
        density=500.0, friction_mu=MU)

    block_material = trusty.StableNeoHookean(youngs_modulus=1e6, poisson_ratio=0.3)
    blocks = []
    for d in fibonacci_directions(NUM_BLOCKS):
        width, length = rng.uniform(0.04, 0.07), rng.uniform(0.06, 0.16)
        gap = rng.uniform(0.0, MAX_GAP)
        m = trusty.make_beam_hex_mesh(size=(width, width, length), res=(1, 1, 2))
        local = np.asarray(m.vertices) - np.array([width / 2, width / 2, 0.0])
        Vb = local @ frame_along(d).T + center + d * (RADIUS + gap)
        block = trusty.fem.add_hex_solid(world, trusty.make_hex_mesh(Vb, np.asarray(m.elements)),
                                         block_material, density=500.0, friction_mu=MU)
        inner_face = np.flatnonzero(local[:, 2] < 1e-9).tolist()
        trusty.constraints.add_pin(world, block, inner_face, to=ball)
        blocks.append(block)
    return world, ball, blocks


def run_headless(world, ball, steps: int):
    print(f"Ball with pinned blocks: {steps} steps")
    start = np.asarray(trusty.fem.positions(world, ball)).mean(axis=0)
    for i in range(steps):
        world.step()
        if (i + 1) % 50 == 0:
            c = np.asarray(trusty.fem.positions(world, ball)).mean(axis=0)
            r = world.last_report()
            print(f"  step {i + 1:4d}  ball moved {c[0] - start[0]:.3f} m along x  "
                  f"iters={r.iterations}")


def run_polyscope(world, ball, blocks, steps: int):
    ps = init_polyscope(headless=False)
    V, F = ramp_mesh()
    ps.register_surface_mesh("ramp", V, F, color=(0.6, 0.6, 0.6))
    floor = np.array([[0, -2, 0], [12, -2, 0], [12, 2, 0], [0, 2, 0]], dtype=float)
    ps.register_surface_mesh("floor", floor, np.array([[0, 1, 2], [0, 2, 3]]),
                             color=(0.6, 0.6, 0.6))
    shown = []
    for body, color in [(ball, (0.35, 0.75, 0.70))] + [(b, (0.98, 0.70, 0.30)) for b in blocks]:
        _, F = trusty.surface.mesh(world, body)
        shown.append((ps.register_surface_mesh(
            f"body {len(shown)}", np.asarray(trusty.fem.positions(world, body)), F,
            color=color), body))
    state = {"i": 0, "playing": False}

    def callback():
        import polyscope.imgui as psim
        _, state["playing"] = psim.Checkbox("play", state["playing"])
        psim.SameLine()
        if (psim.Button("step") or state["playing"]) and state["i"] < steps:
            world.step()
            state["i"] += 1
            for mesh, body in shown:
                mesh.update_vertex_positions(np.asarray(trusty.fem.positions(world, body)))
        psim.Text(f"step {state['i']} / {steps}")

    ps.set_user_callback(callback)
    ps.show()


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--backend", choices=["auto", "cpu", "cuda", "accelerate"], default="auto")
    p.add_argument("--steps", type=int, default=450)
    p.add_argument("--no-viewer", action="store_true")
    args = p.parse_args()

    world, ball, blocks = build_world(backend=args.backend)
    if args.no_viewer:
        run_headless(world, ball, args.steps)
    else:
        run_polyscope(world, ball, blocks, args.steps)


if __name__ == "__main__":
    main()
