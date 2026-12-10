"""Make the 26 mm test dome used for the reference cards: python examples/make_dome.py dome.stl"""
import sys

import manifold3d as mf
import numpy as np
import trimesh

R = float(sys.argv[2]) if len(sys.argv) > 2 else 13.0
dome = mf.Manifold.sphere(1.0, 192).scale([R, R, R]) ^ mf.Manifold.cube([4 * R, 4 * R, 2 * R]).translate([-2 * R, -2 * R, 0])
m = dome.to_mesh()
trimesh.Trimesh(np.asarray(m.vert_properties)[:, :3], np.asarray(m.tri_verts)).export(sys.argv[1] if len(sys.argv) > 1 else "dome.stl")
