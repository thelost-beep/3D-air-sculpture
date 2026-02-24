"""export_engine.py – Exports all sculpted strokes to STL, OBJ, or PLY."""

import os
import numpy as np
from typing import List

from stroke_recorder import Stroke
from mesh_generator  import build_tube_mesh


def export(strokes: List[Stroke], path: str) -> bool:
    """
    Merge all stroke tube meshes and write to file.
    Format is inferred from the file extension (.stl / .obj / .ply).
    Returns True on success.
    """
    if not strokes:
        print("[Export] Nothing to export – draw some strokes first.")
        return False

    # Build and merge meshes
    all_verts   = []
    all_norms   = []
    all_faces   = []
    vert_offset = 0

    for stroke in strokes:
        if len(stroke.points) < 3:
            continue
        v, n, idx = build_tube_mesh(stroke.points, radius=stroke.thickness)
        if len(v) == 0:
            continue
        all_verts.append(v)
        all_norms.append(n)
        all_faces.append(idx.reshape(-1, 3) + vert_offset)
        vert_offset += len(v)

    if not all_verts:
        print("[Export] All strokes too short to export.")
        return False

    verts = np.concatenate(all_verts, axis=0)
    norms = np.concatenate(all_norms, axis=0)
    faces = np.concatenate(all_faces, axis=0)

    ext = os.path.splitext(path)[1].lower()

    try:
        if ext == ".stl":
            _write_stl(verts, faces, path)
        elif ext == ".obj":
            _write_obj(verts, norms, faces, path)
        elif ext == ".ply":
            _write_ply(verts, norms, faces, path)
        else:
            print(f"[Export] Unknown extension '{ext}'. Use .stl / .obj / .ply")
            return False
        print(f"[Export] Saved → {path}  ({len(faces)} faces)")
        return True
    except Exception as e:
        print(f"[Export] Failed: {e}")
        return False


# ------------------------------------------------------------------
# Format writers (no external mesh library needed)
# ------------------------------------------------------------------

def _write_stl(verts: np.ndarray, faces: np.ndarray, path: str):
    """Binary STL."""
    with open(path, "wb") as f:
        f.write(b"\x00" * 80)                          # header
        f.write(np.uint32(len(faces)).tobytes())        # triangle count
        for tri in faces:
            v0, v1, v2 = verts[tri[0]], verts[tri[1]], verts[tri[2]]
            normal = np.cross(v1 - v0, v2 - v0)
            norm_len = np.linalg.norm(normal)
            if norm_len > 1e-9:
                normal /= norm_len
            f.write(normal.astype(np.float32).tobytes())
            f.write(v0.astype(np.float32).tobytes())
            f.write(v1.astype(np.float32).tobytes())
            f.write(v2.astype(np.float32).tobytes())
            f.write(b"\x00\x00")                        # attribute byte count


def _write_obj(verts: np.ndarray, norms: np.ndarray, faces: np.ndarray, path: str):
    """Wavefront OBJ with normals."""
    with open(path, "w") as f:
        f.write("# 3D Air Sculpting – OBJ Export\n")
        for v in verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for n in norms:
            f.write(f"vn {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}\n")
        for tri in faces:
            a, b, c = tri[0] + 1, tri[1] + 1, tri[2] + 1
            f.write(f"f {a}//{a} {b}//{b} {c}//{c}\n")


def _write_ply(verts: np.ndarray, norms: np.ndarray, faces: np.ndarray, path: str):
    """ASCII PLY with vertex normals."""
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(verts)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property float nx\nproperty float ny\nproperty float nz\n")
        f.write(f"element face {len(faces)}\n")
        f.write("property list uchar int vertex_indices\n")
        f.write("end_header\n")
        for v, n in zip(verts, norms):
            f.write(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f} {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}\n")
        for tri in faces:
            f.write(f"3 {tri[0]} {tri[1]} {tri[2]}\n")
