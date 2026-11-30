"""Quickstart: a soft cantilever beam sagging under gravity.

The smallest complete TrustySim script: a hex-mesh beam, clamped at one
end, stepped for one second, then shown in the polyscope viewer.

Setup, in a fresh environment (see the Install page of the docs):
    python -m venv .venv && source .venv/bin/activate
    pip install trusty-sim polyscope

Usage, with the environment active; the viewer opens on the sagged beam:
    python examples/quickstart.py

With uv, from the repository root, this makes the environment for you:
    uv run examples/quickstart.py
"""
import numpy as np
import polyscope as ps
import trusty

mesh = trusty.make_beam_hex_mesh(size=(1.0, 0.1, 0.1), res=(20, 2, 2))
material = trusty.StableNeoHookean(youngs_modulus=1e6, poisson_ratio=0.3)

world = trusty.World(timestep=1.0 / 60.0)
beam = trusty.fem.add_hex_solid(world, mesh, material, density=1000.0)
X = np.asarray(mesh.vertices)
clamp = np.flatnonzero(np.abs(X[:, 0]) < 1e-6).tolist()  # the x = 0 end
trusty.constraints.add_pin(world, beam, clamp)

for _ in range(60):  # one second
    world.step()

ps.init()
ps.set_up_dir("z_up")
ps.register_volume_mesh("beam", trusty.fem.positions(world, beam),
                        hexes=trusty.fem.elements(world, beam))
ps.show()
