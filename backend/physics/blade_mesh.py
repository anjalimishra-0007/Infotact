"""Week 1 & 2: Parametric 3D NACA-inspired twisted turbine blade surface mesh generator."""

from dataclasses import dataclass
import numpy as np


@dataclass
class BladeMesh:
    """Triangle surface mesh of a 3D twisted turbine blade."""

    vertices: np.ndarray  # (V, 3) float32/float64 array of [x, y, z]
    faces: np.ndarray  # (F, 3) int32 triangle indices
    normals: np.ndarray  # (V, 3) vertex normals


def _naca_half_thickness(s: np.ndarray, max_thickness: float) -> np.ndarray:
    """Symmetric NACA 4-digit airfoil half-thickness distribution for normalized chord s in [0, 1]."""
    s_clamped = np.clip(s, 0.0, 1.0)
    return 5.0 * max_thickness * (
        0.2969 * np.sqrt(s_clamped)
        - 0.1260 * s_clamped
        - 0.3516 * (s_clamped**2)
        + 0.2843 * (s_clamped**3)
        - 0.1036 * (s_clamped**4)
    )


def generate_turbine_blade_mesh(
    n_span: int = 36,
    n_chord: int = 40,
    span_height: float = 1.0,
) -> BladeMesh:
    """Generate a smooth twisted, tapered 3D turbine blade surface mesh.

    The blade spans z in [0, span_height], with chord aligned roughly along x in [-0.28, 0.28]
    and camber/thickness along y.
    """
    z_vals = np.linspace(0.0, span_height, n_span)
    # Closed airfoil profile parameter theta in [0, 2*pi) mapped so leading edge is sharp/smooth
    theta = np.linspace(0.0, 2.0 * np.pi, n_chord, endpoint=False)
    s = 0.5 * (1.0 - np.cos(theta))  # Cosine spacing concentrates points at leading & trailing edges
    upper_sign = np.where(theta <= np.pi, 1.0, -1.0)

    vertices = []
    for z in z_vals:
        taper = 1.0 - 0.32 * (z / span_height)  # Root wider than tip
        chord_len = 0.52 * taper
        twist_rad = np.deg2rad(26.0 * (z / span_height))  # Aerodynamic twist from root to tip
        camber = 0.055 * (1.0 - 0.3 * (z / span_height)) * np.sin(np.pi * s)
        half_t = _naca_half_thickness(s, max_thickness=0.16 * taper)

        x_local = (s - 0.45) * chord_len
        y_local = camber + upper_sign * half_t * chord_len

        cos_tw, sin_tw = np.cos(twist_rad), np.sin(twist_rad)
        x_world = x_local * cos_tw - y_local * sin_tw
        y_world = x_local * sin_tw + y_local * cos_tw
        z_world = np.full_like(x_world, z)

        ring = np.stack([x_world, y_world, z_world], axis=-1)
        vertices.append(ring)

    verts = np.vstack(vertices).astype(np.float32)

    faces = []
    for i in range(n_span - 1):
        row_a = i * n_chord
        row_b = (i + 1) * n_chord
        for j in range(n_chord):
            j_next = (j + 1) % n_chord
            v00 = row_a + j
            v01 = row_a + j_next
            v10 = row_b + j
            v11 = row_b + j_next
            faces.append([v00, v10, v11])
            faces.append([v00, v11, v01])

    # Cap root (z=0) and tip (z=span_height) around their centroids
    root_center_idx = len(verts)
    root_center = verts[:n_chord].mean(axis=0, keepdims=True)
    tip_center_idx = len(verts) + 1
    tip_center = verts[(n_span - 1) * n_chord : n_span * n_chord].mean(axis=0, keepdims=True)
    verts = np.vstack([verts, root_center, tip_center]).astype(np.float32)

    for j in range(n_chord):
        j_next = (j + 1) % n_chord
        faces.append([root_center_idx, j_next, j])
        top_a = (n_span - 1) * n_chord + j
        top_b = (n_span - 1) * n_chord + j_next
        faces.append([tip_center_idx, top_a, top_b])

    faces_arr = np.asarray(faces, dtype=np.int32)
    normals = _compute_vertex_normals(verts, faces_arr)
    return BladeMesh(vertices=verts, faces=faces_arr, normals=normals)


def _compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute smooth area-weighted vertex normals for Three.js rendering."""
    normals = np.zeros_like(vertices, dtype=np.float32)
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)

    for corner in range(3):
        np.add.at(normals, faces[:, corner], face_normals)

    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    norms = np.where(norms > 1e-8, norms, 1.0)
    return (normals / norms).astype(np.float32)
