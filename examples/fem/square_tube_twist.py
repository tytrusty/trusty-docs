"""A square steel tube twisted and bent into an arc between two grips, then let go.

The two grips turn the tube in opposite directions, then swing up to bend it.
When the right grip lets go, the tube keeps its twist and arc.

Usage:
    python examples/fem/square_tube_twist.py              # live polyscope
    python examples/fem/square_tube_twist.py --no-viewer  # print the springback
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np

import trusty

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import init_polyscope   # noqa: E402

LENGTH    = 0.30                 # m, grips included
WIDTH     = 0.020                # m, outer side of the square section
CELLS     = 6                    # elements across the section; the walls are one element thick
SEGMENTS  = 60                   # elements along the tube
GRIP      = 0.035                # m of tube each grip holds
E, NU     = 200.0e9, 0.30        # steel
YIELD     = 250.0e6              # Pa
HARDENING = 1.0e9                # Pa, isotropic

TWIST       = 1.5 * np.pi        # each grip's turn (rad), opposite ways
BEND        = np.radians(80.0)   # each grip's swing (rad); the arc spans twice this
TWIST_STEPS = 60
BEND_STEPS  = 60


class Grip(NamedTuple):
    pin: int
    nodes: np.ndarray
    rest: np.ndarray     # (len(nodes), 3) rest positions of the held nodes
    side: int            # -1 left, +1 right


class Scene(NamedTuple):
    world: object
    tube: int
    grips: list[Grip]


def tube_mesh() -> trusty.HexMesh:
    """A beam mesh, centred on the origin, with the inner cells of its cross-section removed."""
    beam = trusty.make_beam_hex_mesh(size=(LENGTH, WIDTH, WIDTH), res=(SEGMENTS, CELLS, CELLS))
    V = np.asarray(beam.vertices) - (LENGTH / 2.0, WIDTH / 2.0, WIDTH / 2.0)
    H = np.asarray(beam.elements)
    centres = np.abs(V[H].mean(axis=1)[:, 1:])
    H = H[(centres > WIDTH / 2.0 - WIDTH / CELLS).any(axis=1)]
    used, H = np.unique(H, return_inverse=True)
    return trusty.make_hex_mesh(V[used], H.reshape(-1, 8))


def build_scene(backend: str) -> Scene:
    world = trusty.World(backend=backend, gravity=(0.0, 0.0, 0.0), time_stepping="quasi_static")
    steel = trusty.HenckyVonMises(youngs_modulus=E, poisson_ratio=NU, yield_stress=YIELD,
                                  isotropic_hardening=HARDENING, kinematic_hardening=0.0)
    # Quadratic hexes: each wall is one element thick and has to bend.
    tube = trusty.fem.add_hex_solid(world, tube_mesh(), steel, density=7850.0,
                                    order=trusty.fem.ElementOrder.QuadraticSerendipity)
    rest = np.asarray(trusty.fem.read_positions(world, tube))
    grips = []
    for side in (-1, 1):
        nodes = np.flatnonzero(side * rest[:, 0] > LENGTH / 2.0 - GRIP)
        # N/m per node: ten times the held length's axial stiffness, shared by its nodes
        stiffness = 10.0 * E * 4.0 * WIDTH * (WIDTH / CELLS) / GRIP / len(nodes)
        pin = trusty.constraints.add_pin(world, tube, nodes.tolist(), targets=rest[nodes],
                                         stiffness=stiffness)
        grips.append(Grip(pin, nodes, rest[nodes], side))
    return Scene(world, tube, grips)


def rotation(axis: int, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    R = np.eye(3)
    R[i, i], R[i, j], R[j, i], R[j, j] = c, -s, s, c
    return R


def schedule(step: int) -> tuple[float, float, bool]:
    """(twist, bend, released) after `step`: twist, then bend, then let go."""
    twist = TWIST * min(1.0, (step + 1) / TWIST_STEPS)
    bend = BEND * np.clip((step + 1 - TWIST_STEPS) / BEND_STEPS, 0.0, 1.0)
    return twist, bend, step >= TWIST_STEPS + BEND_STEPS


def grip_motion(side: int, twist: float, bend: float) -> tuple[np.ndarray, np.ndarray]:
    """(R, t) taking a grip's rest points p to R p + t: turned about the tube's axis,
    then swung to the end of an arc as long as the tube between the grips."""
    half = LENGTH / 2.0 - GRIP
    end = np.array([side * half, 0.0, 0.0])
    if bend > 0.0:
        r = half / bend
        arc_end = np.array([side * r * np.sin(bend), 0.0, r * (1.0 - np.cos(bend))])
    else:
        arc_end = end
    R = rotation(1, -side * bend) @ rotation(0, side * twist)
    return R, arc_end - R @ end


def advance(s: Scene, step: int) -> None:
    twist, bend, released = schedule(step)
    right = s.grips[1]
    if released and s.world.alive(right.pin):
        s.world.destroy(right.pin)
    for grip in s.grips:
        if s.world.alive(grip.pin):
            R, t = grip_motion(grip.side, twist, bend)
            trusty.constraints.set_pin_targets(s.world, grip.pin, grip.rest @ R.T + t)
    s.world.step()


def run_viewer(backend: str, steps: int) -> None:
    ps = init_polyscope(headless=False)
    s = build_scene(backend)
    m = ps.register_surface_mesh("tube", np.asarray(trusty.fem.read_positions(s.world, s.tube)),
                                 np.asarray(trusty.fem.read_surface_triangles(s.world, s.tube)))
    state = {"i": 0, "playing": False}

    def callback():
        import polyscope.imgui as psim
        _, state["playing"] = psim.Checkbox("play", state["playing"])
        psim.SameLine()
        if (psim.Button("step") or state["playing"]) and state["i"] < steps:
            advance(s, state["i"])
            state["i"] += 1
            m.update_vertex_positions(np.asarray(trusty.fem.read_positions(s.world, s.tube)))
            m.add_scalar_quantity("plastic strain",
                                  np.asarray(trusty.fem.read_plastic_strain(s.world, s.tube)),
                                  cmap="viridis", enabled=True)
        psim.Text(f"step {state['i']} / {steps}")

    ps.set_user_callback(callback)
    ps.show()


def run_headless(backend: str, steps: int) -> None:
    s = build_scene(backend)
    held = None
    for i in range(steps):
        advance(s, i)
        eps = np.asarray(trusty.fem.read_plastic_strain(s.world, s.tube))
        print(f"step {i:3d}  peak plastic strain {eps.max():.3f}")
        if i == TWIST_STEPS + BEND_STEPS - 1:
            held = np.asarray(trusty.fem.read_positions(s.world, s.tube))[s.grips[1].nodes]
    if held is not None and steps > TWIST_STEPS + BEND_STEPS:
        x = np.asarray(trusty.fem.read_positions(s.world, s.tube))[s.grips[1].nodes]
        print(f"springback of the released end: "
              f"{1e3 * np.linalg.norm(x - held, axis=1).mean():.1f} mm")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--steps", type=int, default=TWIST_STEPS + BEND_STEPS + 1,
                    help=f"{TWIST_STEPS} twisting, {BEND_STEPS} bending, then one to let go")
    ap.add_argument("--backend", default="auto", choices=["auto", "cpu", "accelerate", "cuda"])
    ap.add_argument("--no-viewer", action="store_true", help="headless: print the springback")
    args = ap.parse_args()
    if args.no_viewer:
        run_headless(args.backend, args.steps)
    else:
        run_viewer(args.backend, args.steps)


if __name__ == "__main__":
    main()
