"""A punch presses a steel blank through a die into a cup, which it keeps.

The blank's rim is pinned; the punch is driven down through the die's hole and
lifted clear.

Usage:
    python examples/fem/plate_stamp_plastic.py              # live polyscope
    python examples/fem/plate_stamp_plastic.py --no-viewer  # print the springback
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

trusty.check_capabilities("fem", "contact")

BLANK_SIZE = (0.044, 0.044, 0.0015)
BLANK_RES  = (21, 21, 2)
E, NU      = 200.0e9, 0.30            # steel
YIELD      = 250.0e6                  # Pa
HARDENING  = 1.5e9                    # Pa, both isotropic and kinematic

DIE_HOLE_R  = 0.012
DIE_FILLET  = 0.003                   # entry radius the blank bends over
DIE_OUTER_R = 0.032
DIE_BORE    = 0.016

PUNCH_R    = 0.009                    # 3 mm radial clearance to the die bore
PUNCH_NOSE = 0.003
PUNCH_H    = 0.012
PUNCH_RES  = (24, 24, 2)
PUNCH_GRADE = 0.5                     # < 1 crowds the radial divisions into the nose
DEPTH      = 0.008                    # stroke below first touch (m)
DRIVE_STIFFNESS = 10.0 * E            # Pa: 10 times the punch's own axial stiffness, so it is rigid

GAP  = 1.5e-4                         # initial stand-off, clear of the contact distance
DHAT = 5.0e-5                         # contact distance (m)
MU   = 0.12                           # lubricated steel on steel

PRESS_STEPS   = 80
RELEASE_STEPS = 40


class Scene(NamedTuple):
    world: object
    blank: int
    punch: int
    punch_pin: int
    punch_rest: np.ndarray
    probe: int
    probe_z0: float


def die_wall() -> tuple[np.ndarray, np.ndarray]:
    """The die as a surface of revolution: flat top, entry fillet, straight bore."""
    t = 0.5 * np.pi * np.arange(1, 9) / 8
    fillet = np.stack([DIE_HOLE_R + DIE_FILLET * (1.0 - np.sin(t)),
                       -DIE_FILLET * (1.0 - np.cos(t))], axis=1)
    bore = np.stack([np.full(4, DIE_HOLE_R),
                     -np.linspace(DIE_FILLET, DIE_BORE, 5)[1:]], axis=1)
    prof = np.vstack([[DIE_OUTER_R, 0.0], fillet, bore])

    n_theta, n_p = 64, len(prof)
    th = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    V = np.stack([np.outer(np.cos(th), prof[:, 0]).ravel(),
                  np.outer(np.sin(th), prof[:, 0]).ravel(),
                  np.tile(prof[:, 1], n_theta)], axis=1)
    i, k = np.meshgrid(np.arange(n_theta), np.arange(n_p - 1), indexing="ij")
    a, b = (i * n_p + k).ravel(), (((i + 1) % n_theta) * n_p + k).ravel()
    F = np.concatenate([np.stack([a, b, b + 1], 1), np.stack([a, b + 1, a + 1], 1)])
    return V, F.astype(np.int32)


def punch_mesh(z0: float) -> trusty.HexMesh:
    """A box mesh mapped onto a cylinder, its bottom rim lifted into a round nose."""
    mesh = trusty.make_beam_hex_mesh(size=(2.0, 2.0, PUNCH_H), res=PUNCH_RES)
    v = np.asarray(mesh.vertices).copy()
    u, w = v[:, 0] - 1.0, v[:, 1] - 1.0
    v[:, 0] = PUNCH_R * u * np.sqrt(1.0 - w * w / 2.0)
    v[:, 1] = PUNCH_R * w * np.sqrt(1.0 - u * u / 2.0)
    r = np.hypot(v[:, 0], v[:, 1]) / PUNCH_R
    v[:, :2] *= (np.where(r > 0.0, r, 1.0) ** (PUNCH_GRADE - 1.0))[:, None]

    over = np.clip(np.hypot(v[:, 0], v[:, 1]) - (PUNCH_R - PUNCH_NOSE), 0.0, PUNCH_NOSE)
    lift = PUNCH_NOSE - np.sqrt(PUNCH_NOSE**2 - over**2)
    v[:, 2] += lift * (PUNCH_H - v[:, 2]) / PUNCH_H + z0
    return trusty.make_hex_mesh(v, np.asarray(mesh.elements))


def blank_mesh(z0: float) -> trusty.HexMesh:
    mesh = trusty.make_beam_hex_mesh(size=BLANK_SIZE, res=BLANK_RES)
    v = np.asarray(mesh.vertices) + (-BLANK_SIZE[0] / 2.0, -BLANK_SIZE[1] / 2.0, z0)
    return trusty.make_hex_mesh(v, np.asarray(mesh.elements))


def build_scene(backend: str) -> Scene:
    world = trusty.World(backend=backend,
                         gravity=(0.0, 0.0, 0.0),      # the press dwarfs the blank's weight
                         time_stepping="quasi_static",
                         # tighter than the default, so the printed punch force is smooth
                         newton=trusty.NewtonConfig(max_iters=150, tolerance=1e-4))
    trusty.contact.enable(world, trusty.contact.Config(dhat=DHAT))
    V, F = die_wall()
    trusty.contact.add_wall(world, "die", V, F)

    steel = trusty.HenckyVonMises(youngs_modulus=E, poisson_ratio=NU,
                                  yield_stress=YIELD,
                                  isotropic_hardening=HARDENING,
                                  kinematic_hardening=HARDENING)
    # Quadratic hexes: forming is bending through the thickness, where linear hexes lock.
    blank = trusty.fem.add_hex_solid(world, blank_mesh(GAP), steel, density=7850.0,
                                     order=trusty.fem.ElementOrder.QuadraticSerendipity,
                                     friction_mu=MU)
    rest = np.asarray(trusty.fem.read_positions(world, blank))
    rim = np.flatnonzero((np.abs(np.abs(rest[:, 0]) - BLANK_SIZE[0] / 2.0) < 1e-9)
                         | (np.abs(np.abs(rest[:, 1]) - BLANK_SIZE[1] / 2.0) < 1e-9))
    trusty.constraints.add_pin(world, blank, rim.tolist())

    punch = trusty.fem.add_hex_solid(world, punch_mesh(2.0 * GAP + BLANK_SIZE[2]),
                                     trusty.Hencky(youngs_modulus=E, poisson_ratio=NU),
                                     density=7850.0, friction_mu=MU)
    punch_rest = np.asarray(trusty.fem.read_positions(world, punch)).copy()
    per_node = DRIVE_STIFFNESS * np.pi * PUNCH_R**2 / PUNCH_H / len(punch_rest)
    punch_pin = trusty.constraints.add_pin(
        world, punch, list(range(len(punch_rest))), targets=punch_rest, stiffness=per_node)

    x = np.asarray(trusty.fem.read_positions(world, blank))
    top = np.flatnonzero(x[:, 2] > GAP + BLANK_SIZE[2] - 1e-9)
    probe = int(top[np.argmin(np.hypot(x[top, 0], x[top, 1]))])
    return Scene(world, blank, punch, punch_pin, punch_rest, probe, float(x[probe, 2]))


def punch_depth(step: int) -> float:
    """Ramp the punch down over PRESS_STEPS, then lift it clear."""
    if step < PRESS_STEPS:
        return DEPTH * (step + 1) / PRESS_STEPS
    lifted = (step - PRESS_STEPS + 1) / RELEASE_STEPS
    return DEPTH * (1.0 - lifted) - GAP * lifted


def advance(s: Scene, step: int) -> None:
    targets = s.punch_rest.copy()
    targets[:, 2] -= GAP + punch_depth(step)
    trusty.constraints.set_pin_targets(s.world, s.punch_pin, targets)
    s.world.step()


def cup_depth(s: Scene) -> float:
    """How far (m) the centre of the blank's top face sits below where it started."""
    return s.probe_z0 - float(np.asarray(trusty.fem.read_positions(s.world, s.blank))[s.probe, 2])


def report(s: Scene, step: int) -> str:
    force = -np.asarray(trusty.constraints.reaction_forces(s.world, s.punch_pin))[:, 2].sum()
    return (f"step {step:3d}  punch {1e3 * punch_depth(step):+6.2f} mm  "
            f"force {1e-3 * float(force):8.3f} kN  cup {1e3 * cup_depth(s):6.3f} mm")


def springback(pressed: float, released: float) -> str:
    return (f"cup {1e3 * pressed:.3f} mm at full stroke, {1e3 * released:.3f} mm "
            f"after release: springback {1e3 * (pressed - released):.3f} mm")


def run_viewer(backend: str, steps: int) -> None:
    ps = init_polyscope(headless=False)
    s = build_scene(backend)
    V, F = die_wall()
    ps.register_surface_mesh("die", V, F, smooth_shade=True, color=(0.35, 0.37, 0.40))
    meshes = {body: ps.register_surface_mesh(
                  name, np.asarray(trusty.fem.read_positions(s.world, body)),
                  np.asarray(trusty.fem.read_surface_triangles(s.world, body)))
              for name, body in (("blank", s.blank), ("punch", s.punch))}
    state = {"i": 0, "playing": False, "pressed": None}

    def callback():
        import polyscope.imgui as psim
        _, state["playing"] = psim.Checkbox("play", state["playing"])
        psim.SameLine()
        if (psim.Button("step") or state["playing"]) and state["i"] < steps:
            advance(s, state["i"])
            state["i"] += 1
            if state["i"] == PRESS_STEPS:
                state["pressed"] = cup_depth(s)
            for body, m in meshes.items():
                m.update_vertex_positions(np.asarray(trusty.fem.read_positions(s.world, body)))
            meshes[s.blank].add_scalar_quantity(
                "accumulated plastic strain",
                np.asarray(trusty.fem.read_plastic_strain(s.world, s.blank)),
                enabled=True, cmap="turbo")
        phase = "pressing" if state["i"] < PRESS_STEPS else "releasing"
        psim.Text(f"step {state['i']} / {steps}  ({phase})   "
                  f"cup {1e3 * cup_depth(s):.3f} mm")
        if state["pressed"] is not None and state["i"] > PRESS_STEPS:
            psim.Text(springback(state["pressed"], cup_depth(s)))

    ps.set_user_callback(callback)
    ps.show()


def run_headless(backend: str, steps: int) -> None:
    s = build_scene(backend)
    pressed = None
    for i in range(steps):
        advance(s, i)
        print(report(s, i), flush=True)
        if i == PRESS_STEPS - 1:
            pressed = cup_depth(s)
    if pressed is not None and steps > PRESS_STEPS:
        print(springback(pressed, cup_depth(s)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--steps", type=int, default=PRESS_STEPS + RELEASE_STEPS,
                    help=f"the first {PRESS_STEPS} press, the rest release")
    ap.add_argument("--backend", default="auto", choices=["auto", "cpu", "accelerate", "cuda"])
    ap.add_argument("--no-viewer", action="store_true", help="headless: print the springback")
    args = ap.parse_args()

    if args.no_viewer:
        run_headless(args.backend, args.steps)
    else:
        run_viewer(args.backend, args.steps)


if __name__ == "__main__":
    main()
