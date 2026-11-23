"""Two cantilevers bent back and forth: kinematic vs isotropic hardening.

The kinematic bar keeps yielding every cycle; the isotropic one yields less
each time and settles into an elastic response. Coloured by plastic strain.

Usage:
    python examples/fem/bar_bend_plastic.py              # live polyscope
    python examples/fem/bar_bend_plastic.py --no-viewer  # PNG frames
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

import trusty

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import init_polyscope   # noqa: E402

BAR_SIZE  = (0.4, 0.1, 0.08)
BAR_RES   = (8, 1, 4)        # 4 through the thickness, to resolve the strain profile
E, NU     = 1.0e6, 0.0
# N/m^3 of tip face: 10 times the half element's E / (h / 2), stiff against the bar
PIN_STIFFNESS = 10 * E / (0.5 * BAR_SIZE[0] / BAR_RES[0])
YIELD     = 1.0e4
HARDENING = 1.0e5
GAP       = 0.18             # y offset between the two bars (render only)
AMPLITUDE = 0.030            # peak tip deflection in z
PERIOD    = 80               # steps per full bend cycle


def build_world(backend: str):
    mesh = trusty.make_beam_hex_mesh(size=BAR_SIZE, res=BAR_RES)
    verts = np.asarray(mesh.vertices)
    x_min, x_max = float(verts[:, 0].min()), float(verts[:, 0].max())
    fixed = np.flatnonzero(np.abs(verts[:, 0] - x_min) < 1e-9).tolist()

    world = trusty.World(backend=backend,
                         gravity=(0.0, 0.0, 0.0),      # isolate the imposed bend
                         time_stepping="static")
    bars = []
    materials = [
        ("kinematic hardening", 0.0, HARDENING),
        ("isotropic hardening", HARDENING, 0.0),
    ]
    for label, isotropic, kinematic in materials:
        material = trusty.HenckyVonMises(youngs_modulus=E, poisson_ratio=NU,
                                         yield_stress=YIELD,
                                         isotropic_hardening=isotropic,
                                         kinematic_hardening=kinematic)
        body = trusty.fem.add_hex_solid(world, mesh, material, density=1000.0)
        trusty.constraints.add_pin(world, body, fixed)
        triangles = np.asarray(trusty.fem.read_surface_triangles(world, body))
        tip_faces = np.flatnonzero(verts[triangles][:, :, 0].min(axis=1) > x_max - 1e-9).tolist()
        tip_rest = verts[np.unique(triangles[tip_faces])].copy()
        pin = trusty.constraints.add_pin(
            world, body, faces=tip_faces, targets=tip_rest, stiffness=PIN_STIFFNESS)
        bars.append((label, body, pin))

    return world, bars, tip_rest


def bend_targets(step: int, tip_rest: np.ndarray):
    dz = AMPLITUDE * np.sin(2.0 * np.pi * step / PERIOD)
    targets = tip_rest.copy()
    targets[:, 2] += dz
    return targets


def _register_visuals(ps, world, bars):
    ps_meshes = []
    for i, (label, body, _) in enumerate(bars):
        m = trusty.fem.read_mesh(world, body)
        verts = np.asarray(m.vertices).copy()
        verts[:, 1] += i * GAP
        pm = ps.register_volume_mesh(label, verts, hexes=np.asarray(m.elements))
        pm.set_edge_width(1.0)
        ps_meshes.append(pm)
    return ps_meshes


def _update_visuals(ps_meshes, world, bars):
    fields = [np.asarray(trusty.fem.read_plastic_strain(world, body)) for _, body, _ in bars]
    hi = max(1e-4, max(float(f.max()) for f in fields))
    for i, (pm, (_, body, _)) in enumerate(zip(ps_meshes, bars)):
        verts = np.asarray(trusty.fem.read_positions(world, body)).copy()
        verts[:, 1] += i * GAP
        pm.update_vertex_positions(verts)
        pm.add_scalar_quantity("plastic strain", fields[i], defined_on="vertices",
                               vminmax=(0.0, hi), cmap="viridis", enabled=True)


def _peaks(world, bars):
    return [float(np.max(trusty.fem.read_plastic_strain(world, body))) for _, body, _ in bars]


def run_polyscope(backend: str, steps: int):
    ps = init_polyscope(headless=False)
    world, bars, tip_rest = build_world(backend)
    ps_meshes = _register_visuals(ps, world, bars)
    state = {"i": 0, "playing": False}

    def callback():
        import polyscope.imgui as psim
        _, state["playing"] = psim.Checkbox("play", state["playing"])
        psim.SameLine()
        if (psim.Button("step") or state["playing"]) and state["i"] < steps:
            for _, _, pin in bars:
                trusty.constraints.set_pin_targets(
                    world, pin, bend_targets(state["i"], tip_rest))
            world.step()
            state["i"] += 1
            _update_visuals(ps_meshes, world, bars)
        psim.Text(f"step {state['i']} / {steps}  cycle {state['i'] / PERIOD:.2f}")
        for (label, _, _), peak in zip(bars, _peaks(world, bars)):
            psim.Text(f"{label}: peak plastic strain = {peak:.5f}")

    ps.set_user_callback(callback)
    ps.show()


def run_screenshots(backend: str, n_steps: int, out_dir: Path):
    ps = init_polyscope(headless=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    world, bars, tip_rest = build_world(backend)
    ps_meshes = _register_visuals(ps, world, bars)
    ps.reset_camera_to_home_view()

    for i in range(n_steps):
        for _, _, pin in bars:
            trusty.constraints.set_pin_targets(
                world, pin, bend_targets(i, tip_rest))
        world.step()
        _update_visuals(ps_meshes, world, bars)
        ps.screenshot(str(out_dir / f"bar_bend_plastic_{i:04d}.png"),
                      transparent_bg=False)
        if (i + 1) % PERIOD == 0:
            print(f"cycle {(i + 1) // PERIOD} peak plastic strain: " + "  ".join(
                f"{label} {peak:.5f}" for (label, _, _), peak in zip(bars, _peaks(world, bars))))
    print(f"Wrote {n_steps} screenshots to {out_dir}/")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--steps", type=int, default=5 * PERIOD,
                    help=f"{PERIOD} steps per bend cycle; the two bars part over the first few")
    ap.add_argument("--backend", default="auto", choices=["auto", "cpu", "accelerate", "cuda"])
    ap.add_argument("--no-viewer", action="store_true",
                    help="headless: write PNG screenshots instead of showing polyscope")
    ap.add_argument("--out", type=Path, default=Path("out_bar_bend_plastic"))
    args = ap.parse_args()

    if args.no_viewer:
        run_screenshots(args.backend, args.steps, args.out)
    else:
        run_polyscope(args.backend, args.steps)


if __name__ == "__main__":
    main()
