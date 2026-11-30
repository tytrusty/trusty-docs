"""Wrecking ball: a heavy near-rigid sphere swinging on an elastic rod.

A rod hangs horizontally from a fixed pivot (its first vertex pinned). A heavy
near-rigid affine sphere sits at the far end, and the rod's last vertex is
pinned to the sphere, so it moves with it. Released from horizontal, the
sphere swings down about the pivot and the rod holds it like a chain.

Usage:
    python examples/rods/wrecking_ball.py                # polyscope
    python examples/rods/wrecking_ball.py --no-viewer    # print the swing
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

import trusty

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import init_polyscope  # noqa: E402

PIVOT_Z   = 3.0
ARM_LEN   = 2.0     # horizontal rod length (pivot -> ball)
N_CHAIN   = 14      # rod vertices
ROD_R     = 0.05
BALL_R    = 0.35
BALL_RHO  = 3000.0


def icosphere(radius: float, center, subdiv: int = 1):
    """A closed icosphere surface (outward-wound) for an affine ball body."""
    t = (1.0 + 5.0 ** 0.5) / 2.0
    V = np.array([
        (-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0),
        (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
        (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1),
    ], dtype=np.float64)
    F = np.array([
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ], dtype=np.int32)
    for _ in range(subdiv):
        mid: dict[tuple[int, int], int] = {}
        verts = list(V)
        new_F = []

        def midpoint(a: int, b: int) -> int:
            key = (min(a, b), max(a, b))
            if key not in mid:
                mid[key] = len(verts)
                verts.append((V[a] + V[b]) / 2.0)
            return mid[key]

        for a, b, c in F:
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            new_F += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        V = np.array(verts, dtype=np.float64)
        F = np.array(new_F, dtype=np.int32)
    V = V / np.linalg.norm(V, axis=1, keepdims=True) * radius
    return V + np.asarray(center, dtype=np.float64), F


def build_world(backend: str = "auto"):
    world = trusty.World(backend=backend, timestep=0.005, newton=trusty.NewtonConfig(max_iters=60))

    # Rod chain: horizontal from the pivot to the ball, first vertex pinned.
    ball_c = np.array([ARM_LEN, 0.0, PIVOT_Z])
    X = np.zeros((N_CHAIN, 3))
    X[:, 0] = np.linspace(0.0, ARM_LEN, N_CHAIN)
    X[:, 2] = PIVOT_Z
    mat = trusty.rods.RodMaterial()
    mat.youngs_modulus = 1e8
    mat.radius = ROD_R
    mat.density = 1000.0
    rod = trusty.rods.add_rod(world, X, mat)
    trusty.constraints.add_pin(world, rod, [0])          # the pivot, held in place

    # Heavy affine sphere at the rod's far end.
    ball_V, ball_F = icosphere(BALL_R, ball_c, subdiv=1)
    ball = trusty.affine.add_affine_body(world, ball_V, ball_F,
                                         density=BALL_RHO, stiffness=1e8)

    # The rod's last vertex moves with the ball.
    trusty.constraints.add_pin(world, rod, [N_CHAIN - 1], to=ball)

    mass = BALL_RHO * (4.0 / 3.0) * np.pi * BALL_R ** 3
    print(f"Rod chain ({N_CHAIN} verts) + affine ball (~{mass:.0f} kg); "
          f"last rod vertex pinned to the ball, pivot pinned.")

    return world, rod, ball


def _ball_center(world, ball):
    V = trusty.affine.surface_positions(world, ball)
    _, _ = trusty.surface.mesh(world, ball)
    return np.asarray(V).mean(axis=0)


def run_headless(world, rod, ball, steps: int):
    print(f"Running {steps} steps headless...")
    z0 = _ball_center(world, ball)[2]
    z_min = z0
    for i in range(steps):
        world.step()
        c = _ball_center(world, ball)
        z_min = min(z_min, c[2])
        if (i + 1) % 50 == 0:
            print(f"  step {i + 1:4d}  ball=({c[0]:+.2f},{c[2]:+.2f})  "
                  f"iters={world.last_report().iterations}")
    c = _ball_center(world, ball)
    print(f"Done. ball center z {z0:.2f} -> min {z_min:.2f} during the swing; "
          f"final at x={c[0]:.2f}, z={c[2]:.2f}.")


def _register(ps, world, rod, ball):
    ball_V = trusty.affine.surface_positions(world, ball)
    _, ball_F = trusty.surface.mesh(world, ball)
    ps_ball = ps.register_surface_mesh("ball", np.asarray(ball_V),
                                       np.asarray(ball_F), color=(0.5, 0.5, 0.55))
    X = np.asarray(trusty.rods.positions(world, rod))
    edges = np.array([[i, i + 1] for i in range(len(X) - 1)], dtype=np.int64)
    net = ps.register_curve_network("chain", X, edges, color=(0.3, 0.3, 0.3))
    net.set_radius(ROD_R, relative=False)
    return ps_ball, net


def run_polyscope(world, rod, ball, steps: int):
    ps = init_polyscope(headless=False)
    ps_ball, net = _register(ps, world, rod, ball)
    state = {"i": 0, "playing": False}

    def advance():
        if state["i"] < steps:
            world.step()
            state["i"] += 1
            ps_ball.update_vertex_positions(
                np.asarray(trusty.affine.surface_positions(world, ball)))
            net.update_node_positions(
                np.asarray(trusty.rods.positions(world, rod)))

    def callback():
        import polyscope.imgui as psim
        _, state["playing"] = psim.Checkbox("play", state["playing"])
        psim.SameLine()
        if psim.Button("step"):
            advance()
        elif state["playing"]:
            advance()
        psim.Text(f"step {state['i']} / {steps}")
        r = world.last_report()
        psim.Text(f"solve: iters={r.iterations} res={r.final_residual:.2e}")

    ps.set_user_callback(callback)
    ps.show()


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--backend", choices=["auto", "cpu", "accelerate", "cuda"], default="auto")
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--no-viewer", action="store_true")
    args = p.parse_args()

    world, rod, ball = build_world(backend=args.backend)
    if args.no_viewer:
        run_headless(world, rod, ball, args.steps)
    else:
        run_polyscope(world, rod, ball, args.steps)


if __name__ == "__main__":
    main()
