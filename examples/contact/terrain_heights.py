"""A ball rolling over bumpy terrain, with the terrain heights measured beneath it.

The terrain is a static triangle mesh with rolling bumps. A near-rigid ball is
launched across it and rolls over the bumps under gravity and friction. Each
step, a grid of rays cast straight down around the ball measures the terrain
height beneath it.

Usage:
    python examples/contact/terrain_heights.py                # polyscope
    python examples/contact/terrain_heights.py --no-viewer    # headless
    python examples/contact/terrain_heights.py --speed 3.0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

import trusty

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import init_polyscope, make_sphere  # noqa: E402

LENGTH, WIDTH = 4.0, 1.5     # terrain extent along x and y, m
SPACING = 0.03               # terrain grid spacing, m
RADIUS = 0.12                # ball radius, m
GRID_SIZE = 0.6              # side of the square ray grid, m
GRID_RAYS = 11               # rays per side of the ray grid
RAY_HEIGHT = 1.0             # rays start this far above the ball's centre, m


def terrain_height(x, y):
    return (0.025 * np.sin(2.0 * np.pi * x / 1.3) * np.cos(2.0 * np.pi * y / 1.1)
            + 0.015 * np.sin(2.0 * np.pi * (x + 0.6 * y) / 0.7))


def terrain_mesh():
    nx, ny = round(LENGTH / SPACING), round(WIDTH / SPACING)
    gx, gy = np.meshgrid(np.linspace(0.0, LENGTH, nx + 1),
                         np.linspace(-WIDTH / 2, WIDTH / 2, ny + 1), indexing="ij")
    V = np.stack([gx.ravel(), gy.ravel(), terrain_height(gx, gy).ravel()], axis=1)
    v00 = (np.arange(nx)[:, None] * (ny + 1) + np.arange(ny)[None, :]).ravel()
    v10 = v00 + ny + 1
    F = np.concatenate([np.stack([v00, v10, v10 + 1], axis=1),
                        np.stack([v00, v10 + 1, v00 + 1], axis=1)])
    return V, F.astype(np.int32)


def build_world(speed: float, mu: float, backend: str):
    world = trusty.World(backend=backend, timestep=0.01,
                         newton=trusty.NewtonConfig(max_iters=50))
    trusty.contact.enable(world)
    V, F = terrain_mesh()
    trusty.contact.add_wall(world, "terrain", V, F, friction_mu=mu)
    terrain_bvh = trusty.contact.MeshBvh(V, F)
    start = np.array([0.3, 0.0, terrain_height(0.3, 0.0) + RADIUS + 0.01])
    Vb, Fb = make_sphere(RADIUS, start)
    ball = trusty.affine.add_affine_body(world, Vb, Fb, density=1000.0,
                                         stiffness=1e8, friction_mu=mu)
    trusty.affine.set_velocity(world, ball, np.array([speed, 0.0, 0.0]),
                               np.array([0.0, speed / RADIUS, 0.0]))
    return world, ball, terrain_bvh


def ball_center(world, ball):
    return np.asarray(trusty.affine.surface_positions(world, ball)).mean(axis=0)


def terrain_heights(terrain_bvh, center):
    s = np.linspace(-GRID_SIZE / 2, GRID_SIZE / 2, GRID_RAYS)
    gx, gy = np.meshgrid(s, s, indexing="ij")
    origins = np.stack([center[0] + gx.ravel(), center[1] + gy.ravel(),
                        np.full(gx.size, center[2] + RAY_HEIGHT)], axis=1)
    down = np.tile([0.0, 0.0, -1.0], (len(origins), 1))
    distance = terrain_bvh.intersect_rays_first(origins, down)
    return origins, origins[:, 2] - distance


def run_headless(world, ball, terrain_bvh, steps: int):
    print(f"Terrain heights: {steps} steps, {GRID_RAYS}x{GRID_RAYS} rays")
    for i in range(steps):
        world.step()
        if (i + 1) % 25 == 0:
            c = ball_center(world, ball)
            _, heights = terrain_heights(terrain_bvh, c)
            below = heights[len(heights) // 2]
            hit = heights[np.isfinite(heights)]
            print(f"  step {i + 1:4d}  x={c[0]:.3f} m  terrain below={below:+.4f} m  "
                  f"height range [{hit.min():+.3f}, {hit.max():+.3f}] m")


def run_polyscope(world, ball, terrain_bvh, steps: int):
    ps = init_polyscope(headless=False)
    V, F = terrain_mesh()
    ps.register_surface_mesh("terrain", V, F, color=(0.6, 0.6, 0.6))
    _, Fb = trusty.surface.mesh(world, ball)
    ball_view = ps.register_surface_mesh(
        "ball", np.asarray(trusty.affine.surface_positions(world, ball)), Fb,
        color=(0.98, 0.70, 0.30))

    def show_heights():
        origins, heights = terrain_heights(terrain_bvh, ball_center(world, ball))
        hits = np.c_[origins[:, :2], heights][np.isfinite(heights)]
        cloud = ps.register_point_cloud("heights", hits, radius=0.004)
        cloud.add_scalar_quantity("height", hits[:, 2], enabled=True)

    show_heights()
    state = {"i": 0, "playing": False}

    def callback():
        import polyscope.imgui as psim
        _, state["playing"] = psim.Checkbox("play", state["playing"])
        psim.SameLine()
        if (psim.Button("step") or state["playing"]) and state["i"] < steps:
            world.step()
            state["i"] += 1
            ball_view.update_vertex_positions(
                np.asarray(trusty.affine.surface_positions(world, ball)))
            show_heights()
        psim.Text(f"step {state['i']} / {steps}")

    ps.set_user_callback(callback)
    ps.show()


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--backend", choices=["auto", "cpu", "accelerate"], default="auto")
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--speed", type=float, default=2.0, help="launch speed along x, m/s")
    p.add_argument("--mu", type=float, default=0.5, help="friction coefficient")
    p.add_argument("--no-viewer", action="store_true")
    args = p.parse_args()
    world, ball, terrain_bvh = build_world(args.speed, args.mu, args.backend)
    if args.no_viewer:
        run_headless(world, ball, terrain_bvh, args.steps)
    else:
        run_polyscope(world, ball, terrain_bvh, args.steps)


if __name__ == "__main__":
    main()
