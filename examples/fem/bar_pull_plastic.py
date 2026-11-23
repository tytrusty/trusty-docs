"""Two bars pulled past yield and released: one elastic, one plastic.

The plastic bar keeps the strain it took past yield, so back at its rest length
it is in compression. It is coloured by plastic strain.

Usage:
    python examples/fem/bar_pull_plastic.py              # live polyscope
    python examples/fem/bar_pull_plastic.py --no-viewer  # PNG frames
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

BAR_SIZE = (1.0, 0.1, 0.1)
BAR_RES  = (16, 1, 1)
E, NU    = 1.0e6, 0.0
# N/m^3 of pulled face: 10 times the half element's E / (h / 2), stiff against the bar
PIN_STIFFNESS = 10 * E / (0.5 * BAR_SIZE[0] / BAR_RES[0])
YIELD    = 1.0e4
ISOTROPIC_HARDENING = 6.0e4
KINEMATIC_HARDENING = 4.0e4
GAP      = 0.18              # y offset between the two bars (render only)
PULL     = 0.05              # peak stretch of the far face (5% strain)
PERIOD   = 160               # steps per pull/release cycle


class Bar(NamedTuple):
    label: str
    body: int
    pin: int


def build_world(backend: str):
    mesh = trusty.make_beam_hex_mesh(size=BAR_SIZE, res=BAR_RES)
    verts = np.asarray(mesh.vertices)
    x_min, x_max = float(verts[:, 0].min()), float(verts[:, 0].max())
    fixed = np.flatnonzero(np.abs(verts[:, 0] - x_min) < 1e-9).tolist()

    materials = [
        ("elastic", trusty.Hencky(youngs_modulus=E, poisson_ratio=NU)),
        ("plastic", trusty.HenckyVonMises(youngs_modulus=E, poisson_ratio=NU,
                                          yield_stress=YIELD,
                                          isotropic_hardening=ISOTROPIC_HARDENING,
                                          kinematic_hardening=KINEMATIC_HARDENING)),
    ]

    world = trusty.World(backend=backend,
                         gravity=(0.0, 0.0, 0.0),      # isolate the tensile response
                         time_stepping="static")
    bars = []
    for label, material in materials:
        body = trusty.fem.add_hex_solid(world, mesh, material, density=1000.0)
        trusty.constraints.add_pin(world, body, fixed)
        triangles = np.asarray(trusty.fem.read_surface_triangles(world, body))
        pulled_faces = np.flatnonzero(verts[triangles][:, :, 0].min(axis=1) > x_max - 1e-9).tolist()
        face_rest = verts[np.unique(triangles[pulled_faces])].copy()
        pin = trusty.constraints.add_pin(
            world, body, faces=pulled_faces, targets=face_rest, stiffness=PIN_STIFFNESS)
        bars.append(Bar(label, body, pin))

    return world, bars, face_rest


def pull_targets(step: int, face_rest: np.ndarray):
    """Ramp to PULL over the first half of the period, back to zero over the second."""
    phase = (step % PERIOD) / PERIOD
    dx = PULL * (2.0 * phase if phase < 0.5 else 2.0 * (1.0 - phase))
    targets = face_rest.copy()
    targets[:, 0] += dx
    return targets


def axial_stress(world, pin) -> float:
    """Nominal axial stress (Pa) = reaction / rest cross-section."""
    forces = np.asarray(trusty.constraints.reaction_forces(world, pin))
    return float(forces[:, 0].sum()) / (BAR_SIZE[1] * BAR_SIZE[2])


def axial_strain(world, body, rest: np.ndarray) -> float:
    """Log strain over an interior stretch of the bar, away from the pinned faces."""
    x = np.asarray(trusty.fem.read_positions(world, body))
    lo, hi = 0.50 * BAR_SIZE[0], 0.75 * BAR_SIZE[0]
    at_lo = np.abs(rest[:, 0] - lo) < 1e-9
    at_hi = np.abs(rest[:, 0] - hi) < 1e-9
    return float(np.log((x[at_hi, 0].mean() - x[at_lo, 0].mean()) / (hi - lo)))


def _register_visuals(ps, world, bars):
    ps_meshes = []
    for i, bar in enumerate(bars):
        m = trusty.fem.read_mesh(world, bar.body)
        verts = np.asarray(m.vertices).copy()
        verts[:, 1] += i * GAP
        pm = ps.register_volume_mesh(bar.label, verts, hexes=np.asarray(m.elements))
        pm.set_edge_width(1.0)
        ps_meshes.append(pm)
    return ps_meshes


def _update_visuals(ps_meshes, world, bars):
    for i, (pm, bar) in enumerate(zip(ps_meshes, bars)):
        verts = np.asarray(trusty.fem.read_positions(world, bar.body)).copy()
        verts[:, 1] += i * GAP
        pm.update_vertex_positions(verts)
    ps_meshes[1].add_scalar_quantity(
        "plastic strain", np.asarray(trusty.fem.read_plastic_strain(world, bars[1].body)),
        defined_on="vertices", cmap="viridis", enabled=True)


def _report(world, bars, rest):
    return [f"{bar.label}: stress = {axial_stress(world, bar.pin):9.1f} Pa  "
            f"strain = {axial_strain(world, bar.body, rest):7.4f}" for bar in bars]


def run_polyscope(backend: str, steps: int):
    ps = init_polyscope(headless=False)
    world, bars, face_rest = build_world(backend)
    rest = np.asarray(trusty.fem.read_positions(world, bars[0].body))
    ps_meshes = _register_visuals(ps, world, bars)
    state = {"i": 0, "playing": False}

    def callback():
        import polyscope.imgui as psim
        _, state["playing"] = psim.Checkbox("play", state["playing"])
        psim.SameLine()
        if (psim.Button("step") or state["playing"]) and state["i"] < steps:
            for bar in bars:
                trusty.constraints.set_pin_targets(
                    world, bar.pin, pull_targets(state["i"], face_rest))
            world.step()
            state["i"] += 1
            _update_visuals(ps_meshes, world, bars)
        psim.Text(f"step {state['i']} / {steps}  (yield stress {YIELD:.0f} Pa)")
        for line in _report(world, bars, rest):
            psim.Text(line)

    ps.set_user_callback(callback)
    ps.show()


def run_screenshots(backend: str, n_steps: int, out_dir: Path):
    ps = init_polyscope(headless=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    world, bars, face_rest = build_world(backend)
    rest = np.asarray(trusty.fem.read_positions(world, bars[0].body))
    ps_meshes = _register_visuals(ps, world, bars)
    ps.reset_camera_to_home_view()

    for i in range(n_steps):
        for bar in bars:
            trusty.constraints.set_pin_targets(
                world, bar.pin, pull_targets(i, face_rest))
        world.step()
        _update_visuals(ps_meshes, world, bars)
        ps.screenshot(str(out_dir / f"bar_pull_plastic_{i:04d}.png"),
                      transparent_bg=False)
        if i % 10 == 0 or i == n_steps - 1:
            print(f"step {i:4d}  " + " | ".join(_report(world, bars, rest)))
    print(f"Wrote {n_steps} screenshots to {out_dir}/")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--steps", type=int, default=PERIOD,
                    help=f"{PERIOD} steps per pull and release")
    ap.add_argument("--backend", default="auto", choices=["auto", "cpu", "accelerate", "cuda"])
    ap.add_argument("--no-viewer", action="store_true",
                    help="headless: write PNG screenshots instead of showing polyscope")
    ap.add_argument("--out", type=Path, default=Path("out_bar_pull_plastic"))
    args = ap.parse_args()

    if args.no_viewer:
        run_screenshots(args.backend, args.steps, args.out)
    else:
        run_polyscope(args.backend, args.steps)


if __name__ == "__main__":
    main()
