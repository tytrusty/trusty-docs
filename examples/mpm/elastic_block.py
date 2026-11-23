"""Elastic block: an MPM solid dropped onto the floor.

A cube of MPM particles made of an elastic material starts above a floor
plane and falls onto it under gravity, colliding with it through contact.

Usage:
    python examples/mpm/elastic_block.py                 # polyscope viewer
    python examples/mpm/elastic_block.py --no-viewer     # print the block's height
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

import trusty

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import init_polyscope  # noqa: E402

SPACING = 0.02    # particle spacing (m)
CELL_SIZE = 0.04  # grid cell size (m)


def build_world(args):
    trusty.check_capabilities("mpm", "contact")

    lo, hi = np.array([-0.1, -0.1, 0.3]), np.array([0.1, 0.1, 0.5])
    positions = trusty.generate_particle_grid(lo, hi, SPACING, mode="uniform")
    particle_volume = np.prod(hi - lo) / len(positions)

    world = trusty.World(backend=args.backend, timestep=1.0 / 240.0)
    trusty.contact.enable(world, trusty.contact.Config(dhat=5e-3))  # particles collide with the floor
    trusty.add_floor_plane(world, 0.0)

    # A soft elastic solid: it resists shearing as well as compression, so it
    # keeps its shape where water would flow.
    lame = trusty.LameParams.from_young_poisson(1e5, 0.3)  # Young's modulus (Pa), Poisson's ratio
    material = trusty.mpm.MpmMaterial(
        model=trusty.MaterialModel.StableNeoHookean,
        density=1000.0,   # kg/m³
        mu=lame.mu, lam=lame.lam)
    trusty.mpm.add_mpm_particles(world, positions, particle_volume, material,
                                 cell_size=CELL_SIZE)
    return world


def run_headless(world, steps):
    """Step and print the block's lowest and highest points."""
    print(f"{'step':>5} {'bottom z':>9} {'top z':>7} {'iters':>5}")
    for i in range(1, steps + 1):
        world.step()
        if i % 20 == 0 or i == steps:
            X = np.asarray(trusty.mpm.read_particles(world))
            print(f"{i:5d} {X[:, 2].min():9.3f} {X[:, 2].max():7.3f} "
                  f"{world.last_report().iterations:5d}")


def run_polyscope(world, steps):
    ps = init_polyscope(headless=False)
    import polyscope.imgui as psim

    X = np.asarray(trusty.mpm.read_particles(world))
    cloud = ps.register_point_cloud("block", X, radius=0.006, color=(0.9, 0.5, 0.3))
    state = {"i": 0, "playing": False}

    def callback():
        _, state["playing"] = psim.Checkbox("play", state["playing"])
        psim.SameLine()
        stepped = psim.Button("step")
        if (stepped or state["playing"]) and state["i"] < steps:
            world.step()
            state["i"] += 1
            cloud.update_point_positions(np.asarray(trusty.mpm.read_particles(world)))
        psim.Text(f"step {state['i']} / {steps}   iters={world.last_report().iterations}")

    ps.set_user_callback(callback)
    ps.show()


def make_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--backend", choices=("auto", "cpu", "accelerate", "cuda"),
                   default="auto")
    p.add_argument("--steps", type=int, default=240)
    p.add_argument("--no-viewer", action="store_true",
                   help="run headless and print the block's height instead of the viewer")
    return p


def main(argv=None):
    args = make_parser().parse_args(argv)
    world = build_world(args)
    if args.no_viewer:
        run_headless(world, args.steps)
    else:
        run_polyscope(world, args.steps)


if __name__ == "__main__":
    main()
