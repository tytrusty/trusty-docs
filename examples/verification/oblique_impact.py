"""Oblique impact: a sliding block lands on a floor and Coulomb friction takes mu of the normal impulse.

A stiff block moves at v = (v_t, 0, -v_n) toward a floor with friction
coefficient mu, without gravity, and leaves it at (v_t', 0, v_n'). The normal
impulse is m (v_n + v_n'), and while the contact keeps sliding, Coulomb's law
makes the tangential impulse mu times that, so

    v_t' = v_t - mu (v_n + v_n')      (valid while the contact slides throughout)

Backward Euler damps the bounce out (v_n' = 0); BDF2 damps less and the block
rebounds, so the check takes the rebound v_n' the run measured. Without gravity
nothing presses on the floor afterwards, so the whole tangential loss happens during the impact. Friction
freezes its normal force and contact pairs at the start of a solve, when the
block is still in the air, so a single solve per step applies friction a step
late and with the impact's force; `max_lagged_iterations` re-freezes them at
each solve's result until they stop changing.

Usage:
    python examples/verification/oblique_impact.py               # polyscope, one block per setting
    python examples/verification/oblique_impact.py --no-viewer   # print the table
    python examples/verification/oblique_impact.py --steps 100
    python examples/verification/oblique_impact.py --time-stepping bdf2
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

import trusty

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import init_polyscope, print_table  # noqa: E402

trusty.check_capabilities("contact")

MU = 0.5
V_TANGENT, V_NORMAL = 1.0, 1.0
DT, STEPS = 0.01, 10
LAGGED_ITERATIONS = (1, 2, 4, 8)
LANE = 0.2                 # spacing of the blocks across the floor in the viewer (m)
COLORS = ((0.937, 0.325, 0.314), (0.98, 0.70, 0.30), (0.35, 0.75, 0.70), (0.25, 0.45, 0.85))


def coulomb_tangential(rebound: float) -> float:
    """Coulomb's v_t' for a block that leaves the floor at normal speed `rebound` (m/s)."""
    return max(0.0, V_TANGENT - MU * (V_NORMAL + rebound))


def build_world(lagged_iterations: int, backend: str = "auto", y: float = 0.0,
                time_stepping: str = "backward_euler"):
    world = trusty.World(backend=backend, timestep=DT, gravity=(0.0, 0.0, 0.0),
                         time_stepping=time_stepping,
                         newton=trusty.NewtonConfig(max_iters=100, tolerance=1e-5),
                         max_lagged_iterations=lagged_iterations)
    trusty.contact.enable(world, trusty.contact.Config(dhat=1e-4, epsv=1e-2))
    trusty.add_floor_plane(world, 0.0, friction_mu=MU)
    mesh = trusty.make_beam_hex_mesh(size=(0.1, 0.1, 0.1), res=(2, 2, 2))
    V = np.asarray(mesh.vertices) + [0.0, y, 0.005]   # lands within the first step
    block = trusty.fem.add_hex_solid(
        world, trusty.make_hex_mesh(V, np.asarray(mesh.elements)),
        trusty.StableNeoHookean(youngs_modulus=1e8, poisson_ratio=0.3), density=1000.0,
        friction_mu=MU)
    trusty.fem.set_velocity(world, block, np.tile([V_TANGENT, 0.0, -V_NORMAL], (len(V), 1)))
    return world, block


def center(world, block):
    return np.asarray(trusty.fem.read_positions(world, block)).mean(axis=0)


def compute(lagged_iterations: int, backend: str = "auto", steps: int = STEPS,
            time_stepping: str = "backward_euler") -> dict:
    world, block = build_world(lagged_iterations, backend, time_stepping=time_stepping)
    c = center(world, block)
    t0 = time.perf_counter()
    for _ in range(steps):
        world.step()
        previous, c = c, center(world, block)
    v = (c - previous) / DT
    return {"tangential": float(v[0]), "normal": float(v[2]),
            "seconds": time.perf_counter() - t0, "world": world, "body": block}


def run_polyscope(caps, backend: str, steps: int, time_stepping: str):
    ps = init_polyscope(headless=False)
    floor = np.array([[-0.1, -0.1, 0], [0.6, -0.1, 0],
                      [0.6, LANE * len(caps), 0], [-0.1, LANE * len(caps), 0]], float)
    ps.register_surface_mesh("floor", floor, np.array([[0, 1, 2], [0, 2, 3]]),
                             color=(0.6, 0.6, 0.6))
    runs = []
    for k, cap in enumerate(caps):
        world, block = build_world(cap, backend, y=LANE * k, time_stepping=time_stepping)
        mesh = ps.register_surface_mesh(
            f"{cap} lagged iterations", np.asarray(trusty.fem.read_positions(world, block)),
            np.asarray(trusty.fem.read_surface_triangles(world, block)),
            color=COLORS[k % len(COLORS)])
        runs.append((world, block, mesh))
    state = {"i": 0, "playing": False}   # opens paused

    def callback():
        import polyscope.imgui as psim
        _, state["playing"] = psim.Checkbox("play", state["playing"])
        psim.SameLine()
        if (psim.Button("step") or state["playing"]) and state["i"] < steps:
            for world, block, mesh in runs:
                world.step()
                mesh.update_vertex_positions(np.asarray(trusty.fem.read_positions(world, block)))
            state["i"] += 1
        psim.Text(f"step {state['i']} / {steps}")

    ps.set_user_callback(callback)
    ps.show()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--backend", default="auto", choices=["auto", "cpu", "accelerate"])
    ap.add_argument("--lagged-iterations", type=int, nargs="+", default=list(LAGGED_ITERATIONS),
                    help="most solves per step, one block each")
    ap.add_argument("--steps", type=int, default=60, help="steps the viewer runs")
    ap.add_argument("--time-stepping", default="backward_euler", choices=["backward_euler", "bdf2"])
    ap.add_argument("--no-viewer", action="store_true", help="print the table and exit")
    args = ap.parse_args()

    if not args.no_viewer:
        run_polyscope(args.lagged_iterations, args.backend, args.steps, args.time_stepping)
        return

    print(f"mu = {MU}, v = ({V_TANGENT}, 0, -{V_NORMAL}) m/s, {args.time_stepping}")
    rows = []
    for cap in args.lagged_iterations:
        r = compute(cap, args.backend, time_stepping=args.time_stepping)
        v_t = coulomb_tangential(r["normal"])
        rows.append((cap, r["normal"], v_t, r["tangential"], 100 * (r["tangential"] / v_t - 1),
                     f"{r['seconds']:.2f}s"))
    print_table(("lagged iterations", "rebound v_n'", "target v_t'", "trusty v_t'", "error %",
                 "runtime"), rows)


if __name__ == "__main__":
    main()
