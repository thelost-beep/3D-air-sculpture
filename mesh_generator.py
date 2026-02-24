"""mesh_generator.py – Converts 3-D stroke polylines into GPU-ready tube meshes."""

import numpy as np
from scipy.interpolate import CubicSpline
from typing import Tuple


# Cross-section quality (higher = rounder tube, but more vertices)
TUBE_SEGMENTS = 10      # number of sides on the circular cross-section
SPLINE_SAMPLES = 120    # max points sampled along the spline


def build_tube_mesh(
    points: np.ndarray,   # (N, 3) raw stroke points
    radius: float = 6.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert a polyline into a tube mesh.

    Returns:
        vertices  – (V, 3) float32
        normals   – (V, 3) float32
        indices   – (I,)   uint32   (triangles, CCW winding)
    """
    # ---- 1. Spline interpolation for ultra-smooth curves ----
    pts = _resample_spline(points)
    n   = len(pts)
    if n < 2:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32), np.zeros(0, np.uint32)

    # ---- 2. Frenet–Serret frames ----
    frames = _compute_frames(pts)   # list of (tangent, normal, binormal) per point

    # ---- 3. Generate ring vertices ----
    verts   = []
    norms   = []
    angles  = np.linspace(0, 2 * np.pi, TUBE_SEGMENTS, endpoint=False)

    for i, (p, (T, N, B)) in enumerate(zip(pts, frames)):
        for a in angles:
            cos_a, sin_a = np.cos(a), np.sin(a)
            offset = radius * (cos_a * N + sin_a * B)
            verts.append(p + offset)
            norms.append(offset / (radius + 1e-9))   # unit outward normal

    # ---- 4. Stitch rings with triangles ----
    indices = []
    S = TUBE_SEGMENTS
    for i in range(n - 1):
        for j in range(S):
            j_next = (j + 1) % S
            a  = i * S + j
            b  = i * S + j_next
            c  = (i + 1) * S + j
            d  = (i + 1) * S + j_next
            # Two triangles per quad (CCW)
            indices.extend([a, c, b, b, c, d])

    # ---- 5. End caps (simple fan) ----
    def _cap(ring_start, flip=False):
        center = pts[0 if not flip else -1]
        ci = len(verts)
        verts.append(center)
        norms.append(np.array([0, 0, -1 if not flip else 1], dtype=np.float32))
        for j in range(S):
            j_next = (j + 1) % S
            vi = ring_start + j
            vj = ring_start + j_next
            if flip:
                indices.extend([ci, vi, vj])
            else:
                indices.extend([ci, vj, vi])

    _cap(0, flip=False)
    _cap((n - 1) * S, flip=True)

    return (
        np.array(verts,   dtype=np.float32),
        np.array(norms,   dtype=np.float32),
        np.array(indices, dtype=np.uint32),
    )


# ------------------------------------------------------------------
# Private helpers
# ------------------------------------------------------------------

def _resample_spline(points: np.ndarray) -> np.ndarray:
    """Fit a CubicSpline and resample to at most SPLINE_SAMPLES uniform points."""
    n = len(points)
    if n < 3:
        return points.astype(np.float32)

    # Parameterise by cumulative chord length
    diffs  = np.diff(points, axis=0)
    dists  = np.linalg.norm(diffs, axis=1)
    dists  = np.where(dists < 1e-9, 1e-9, dists)   # avoid zero segments
    t      = np.concatenate([[0], np.cumsum(dists)])
    t     /= t[-1]

    if np.unique(t).size < n:
        # Deduplicate
        _, idx = np.unique(t, return_index=True)
        t      = t[idx]
        points = points[idx]

    cs     = CubicSpline(t, points, axis=0, bc_type='natural')
    t_new  = np.linspace(0, 1, min(SPLINE_SAMPLES, max(n * 3, 30)))
    return cs(t_new).astype(np.float32)


def _compute_frames(pts: np.ndarray):
    """
    Rotation-minimising frames along the spline using parallel transport.
    Returns list of (T, N, B) unit vectors.
    """
    n      = len(pts)
    frames = []

    # Tangents
    tangents = np.zeros((n, 3), dtype=np.float64)
    tangents[:-1] = pts[1:] - pts[:-1]
    tangents[-1]  = tangents[-2]
    norms_t = np.linalg.norm(tangents, axis=1, keepdims=True)
    norms_t = np.where(norms_t < 1e-9, 1e-9, norms_t)
    tangents /= norms_t

    # Initial normal – pick an arbitrary vector not parallel to T[0]
    T0 = tangents[0]
    if abs(T0[0]) < 0.9:
        up = np.array([1.0, 0.0, 0.0])
    else:
        up = np.array([0.0, 1.0, 0.0])
    N0 = np.cross(T0, up)
    N0 /= (np.linalg.norm(N0) + 1e-9)
    B0 = np.cross(T0, N0)

    frames.append((T0, N0, B0))

    # Parallel transport
    for i in range(1, n):
        T_prev, N_prev, _ = frames[-1]
        T_curr = tangents[i]
        v      = np.cross(T_prev, T_curr)
        vlen   = np.linalg.norm(v)
        if vlen > 1e-7:
            v    /= vlen
            angle = np.arctan2(vlen, np.dot(T_prev, T_curr))
            # Rodrigues rotation of N_prev around v by angle
            N_curr = (N_prev * np.cos(angle)
                      + np.cross(v, N_prev) * np.sin(angle)
                      + v * np.dot(v, N_prev) * (1 - np.cos(angle)))
        else:
            N_curr = N_prev.copy()

        N_curr /= (np.linalg.norm(N_curr) + 1e-9)
        B_curr  = np.cross(T_curr, N_curr)
        frames.append((T_curr, N_curr, B_curr))

    return frames
