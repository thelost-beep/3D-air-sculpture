"""shapes.py – Primitive mesh generators: cube, sphere, cylinder, cone, torus."""

import numpy as np
from typing import Tuple


# ── Cube ──────────────────────────────────────────────────────────────
def cube_mesh(size: float = 0.12) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    s = size / 2.0
    # 6 faces × 4 verts (duplicated for correct normals)
    faces_def = [
        # (normal,  4 corners)
        ([0, 0, 1],  [(-s,-s, s),( s,-s, s),( s, s, s),(-s, s, s)]),   # front
        ([0, 0,-1],  [( s,-s,-s),(-s,-s,-s),(-s, s,-s),( s, s,-s)]),   # back
        ([-1, 0, 0], [(-s,-s,-s),(-s,-s, s),(-s, s, s),(-s, s,-s)]),   # left
        ([1, 0, 0],  [( s,-s, s),( s,-s,-s),( s, s,-s),( s, s, s)]),   # right
        ([0, 1, 0],  [(-s, s, s),( s, s, s),( s, s,-s),(-s, s,-s)]),   # top
        ([0,-1, 0],  [(-s,-s,-s),( s,-s,-s),( s,-s, s),(-s,-s, s)]),   # bottom
    ]
    verts, norms, indices = [], [], []
    for norm, corners in faces_def:
        base = len(verts)
        for c in corners:
            verts.append(c)
            norms.append(norm)
        indices += [base, base+1, base+2, base, base+2, base+3]

    return (np.array(verts, dtype=np.float32),
            np.array(norms, dtype=np.float32),
            np.array(indices, dtype=np.uint32))


# ── Sphere ────────────────────────────────────────────────────────────
def sphere_mesh(radius: float = 0.1, rings: int = 16, sectors: int = 16) -> Tuple:
    verts, norms, indices = [], [], []
    for r in range(rings + 1):
        phi   = np.pi * r / rings
        for s in range(sectors + 1):
            theta = 2.0 * np.pi * s / sectors
            x = np.cos(theta) * np.sin(phi)
            y = np.cos(phi)
            z = np.sin(theta) * np.sin(phi)
            verts.append([x * radius, y * radius, z * radius])
            norms.append([x, y, z])

    for r in range(rings):
        for s in range(sectors):
            a = r * (sectors + 1) + s
            b = a + sectors + 1
            indices += [a, b, a+1, b, b+1, a+1]

    return (np.array(verts, dtype=np.float32),
            np.array(norms, dtype=np.float32),
            np.array(indices, dtype=np.uint32))


# ── Cylinder ──────────────────────────────────────────────────────────
def cylinder_mesh(radius: float = 0.08, height: float = 0.16,
                  segments: int = 20) -> Tuple:
    verts, norms, indices = [], [], []
    h = height / 2.0
    angles = np.linspace(0, 2 * np.pi, segments, endpoint=False)

    # Side
    for i, a in enumerate(angles):
        nx, nz = np.cos(a), np.sin(a)
        for y in (-h, h):
            verts.append([nx * radius, y, nz * radius])
            norms.append([nx, 0, nz])
        base = i * 2
        next_base = ((i + 1) % segments) * 2
        indices += [base, base+1, next_base, next_base, base+1, next_base+1]

    # Caps
    top_base = len(verts)
    c_top = len(verts)
    verts.append([0, h, 0])
    norms.append([0, 1, 0])
    for a in angles:
        verts.append([np.cos(a) * radius, h, np.sin(a) * radius])
        norms.append([0, 1, 0])
    for i in range(segments):
        j = (i + 1) % segments
        indices += [c_top, c_top + 1 + i, c_top + 1 + j]

    c_bot = len(verts)
    verts.append([0, -h, 0])
    norms.append([0, -1, 0])
    for a in angles:
        verts.append([np.cos(a) * radius, -h, np.sin(a) * radius])
        norms.append([0, -1, 0])
    for i in range(segments):
        j = (i + 1) % segments
        indices += [c_bot, c_bot + 1 + j, c_bot + 1 + i]

    return (np.array(verts, dtype=np.float32),
            np.array(norms, dtype=np.float32),
            np.array(indices, dtype=np.uint32))


# ── Cone ──────────────────────────────────────────────────────────────
def cone_mesh(radius: float = 0.09, height: float = 0.18, segments: int = 20) -> Tuple:
    verts, norms, indices = [], [], []
    h = height
    angles = np.linspace(0, 2 * np.pi, segments, endpoint=False)

    # Tip + base ring
    tip = len(verts)
    verts.append([0, h/2, 0])
    norms.append([0, 1, 0])

    for a in angles:
        x, z  = np.cos(a) * radius, np.sin(a) * radius
        sl    = np.hypot(radius, h)
        nx, nz = np.cos(a) * h / sl, np.sin(a) * h / sl
        ny     = radius / sl
        verts.append([x, -h/2, z])
        norms.append([nx, ny, nz])

    for i in range(segments):
        j = (i + 1) % segments
        indices += [tip, 1 + i, 1 + j]

    # Base cap
    bc = len(verts)
    verts.append([0, -h/2, 0])
    norms.append([0, -1, 0])
    for a in angles:
        verts.append([np.cos(a)*radius, -h/2, np.sin(a)*radius])
        norms.append([0, -1, 0])
    for i in range(segments):
        j = (i + 1) % segments
        indices += [bc, bc+1+j, bc+1+i]

    return (np.array(verts, dtype=np.float32),
            np.array(norms, dtype=np.float32),
            np.array(indices, dtype=np.uint32))


# ── Torus ─────────────────────────────────────────────────────────────
def torus_mesh(R: float = 0.08, r: float = 0.03,
               n_major: int = 24, n_minor: int = 12) -> Tuple:
    verts, norms, indices = [], [], []
    for i in range(n_major):
        phi = 2 * np.pi * i / n_major
        cp, sp = np.cos(phi), np.sin(phi)
        cx, cz = R * cp, R * sp
        for j in range(n_minor):
            theta = 2 * np.pi * j / n_minor
            ct, st = np.cos(theta), np.sin(theta)
            x = (R + r * ct) * cp
            y = r * st
            z = (R + r * ct) * sp
            nx = ct * cp
            ny = st
            nz = ct * sp
            verts.append([x, y, z])
            norms.append([nx, ny, nz])

    for i in range(n_major):
        for j in range(n_minor):
            a = i * n_minor + j
            b = ((i + 1) % n_major) * n_minor + j
            c = i * n_minor + (j + 1) % n_minor
            d = ((i + 1) % n_major) * n_minor + (j + 1) % n_minor
            indices += [a, b, c, b, d, c]

    return (np.array(verts, dtype=np.float32),
            np.array(norms, dtype=np.float32),
            np.array(indices, dtype=np.uint32))


# ── Registry ──────────────────────────────────────────────────────────
SHAPE_BUILDERS = {
    "cube":     lambda: cube_mesh(0.14),
    "sphere":   lambda: sphere_mesh(0.10),
    "cylinder": lambda: cylinder_mesh(0.08, 0.16),
    "cone":     lambda: cone_mesh(0.09, 0.18),
    "torus":    lambda: torus_mesh(0.09, 0.035),
}
SHAPE_NAMES = list(SHAPE_BUILDERS.keys())
