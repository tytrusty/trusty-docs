"""A square sheet dropped onto a fixed sphere, with contact.

A flat sheet falls under gravity and lands on a sphere, a fixed contact wall,
then drapes over it. ``--no-viewer`` prints where the sheet rests and how
far its corners hang.

Usage:
    python examples/shells/shell_drop.py
    python examples/shells/shell_drop.py --backend accelerate
    python examples/shells/shell_drop.py --no-viewer --steps 240
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

import trusty

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import init_polyscope, make_sphere   # noqa: E402


SIDE = 1.0
RES  = 16
DROP_Z = 0.6
SPHERE_CENTER = (0.5, 0.5, 0.0)
SPHERE_RADIUS = 0.25


def make_square_sheet(side: float, res: int, z0: float):
    xs = np.linspace(0.0, side, res + 1)
    ys = np.linspace(0.0, side, res + 1)
    X, Y = np.meshgrid(xs, ys, indexing="xy")
    Z    = np.full_like(X, z0)
    V = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1).astype(np.float64)

    def vid(i, j):
        return j * (res + 1) + i

    tris = []
    for j in range(res):
        for i in range(res):
            tris.append((vid(i, j),     vid(i + 1, j),     vid(i + 1, j + 1)))
            tris.append((vid(i, j),     vid(i + 1, j + 1), vid(i,     j + 1)))
    return V, np.asarray(tris, dtype=np.int32)


def build_world(backend: str = "auto"):

    V_sh, F_sh = make_square_sheet(SIDE, RES, DROP_Z)
    world  = trusty.World(backend=backend,
                          timestep=1.0 / 120.0,
                          newton=trusty.NewtonConfig(max_iters=50),
                          time_stepping="bdf2")
    trusty.contact.enable(world, trusty.contact.Config(kappa=1.0e4))
    sh_material = trusty.Koiter(youngs_modulus=1.0e5, poisson_ratio=0.3)
    sh_cfg = trusty.shells.ShellConfig()
    sh_cfg.thickness      = 1.0e-3
    sh_cfg.density        = 1.0e3
    body = trusty.shells.add_shell(world, V_sh, F_sh, sh_material, sh_cfg)

    V_sp, F_sp = make_sphere(SPHERE_RADIUS, SPHERE_CENTER, subdivisions=3)
    trusty.contact.add_wall(world, "sphere", V_sp, F_sp)
    return world, body, (V_sp, F_sp)


def _register_visuals(ps, world, body, sphere):
    V = np.asarray(trusty.shells.positions(world, body))
    _, F = trusty.surface.mesh(world, body)
    ps_sheet = ps.register_surface_mesh("shell", V, F, smooth_shade=False)
    ps_sheet.set_edge_width(1.0)
    V_sp, F_sp = sphere
    ps.register_surface_mesh("sphere", V_sp, F_sp, color=(0.6, 0.6, 0.6))
    return ps_sheet


def run_polyscope(world, body, sphere, steps: int):
    ps = init_polyscope(headless=False)
    ps_mesh = _register_visuals(ps, world, body, sphere)
    state = {"i": 0, "playing": False}

    def advance_one():
        if state["i"] < steps:
            world.step()
            state["i"] += 1
            ps_mesh.update_vertex_positions(
                np.asarray(trusty.shells.positions(world, body)))

    def callback():
        import polyscope.imgui as psim
        _, state["playing"] = psim.Checkbox("play", state["playing"])
        psim.SameLine()
        if psim.Button("step"):
            advance_one()
        elif state["playing"]:
            advance_one()
        psim.Text(f"step {state['i']} / {steps}")
        report = world.last_report()
        psim.Text(
            f"last solve: iters={report.iterations}  "
            f"residual={report.final_residual:.3e}"
        )

    ps.set_user_callback(callback)
    ps.show()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--backend",
                        choices=["auto", "cpu", "cuda", "accelerate"], default="auto")
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--no-viewer", action="store_true",
                        help="headless: print where the sheet ends up")
    args = parser.parse_args()

    world, body, sphere = build_world(backend=args.backend)
    if args.no_viewer:
        for _ in range(args.steps):
            world.step()
        x = trusty.shells.positions(world, body)
        top = SPHERE_CENTER[2] + SPHERE_RADIUS
        print(f"after {args.steps} steps: the sheet rests at z = {x[:, 2].max():.4f} m "
              f"on the sphere's top at {top:.4f} m; its corners hang down to "
              f"z = {x[:, 2].min():.3f} m.")
    else:
        run_polyscope(world, body, sphere, args.steps)


if __name__ == "__main__":
    main()
