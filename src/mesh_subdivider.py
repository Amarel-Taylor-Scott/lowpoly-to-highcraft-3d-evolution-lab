"""Procedural 3D mesh topology generator, midpoint subdivider, manifold verifier, and Wavefront OBJ/MTL exporter."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np


@dataclass
class SubMesh:
    """Closed manifold geometric component with per-face material tags and refinement flag."""

    component_id: str
    vertices: np.ndarray
    faces: np.ndarray
    face_materials: List[str]
    hero_refine: bool = False
    tag: str = "solid"


@dataclass
class SceneMesh:
    """Merged multi-component 3D mesh for one evolution generation."""

    generation_index: int
    generation_id: str
    vertices: np.ndarray
    faces: np.ndarray
    face_materials: List[str]
    vertex_normals: np.ndarray
    face_normals: np.ndarray
    uvs: np.ndarray
    has_smooth_normals: bool
    has_uvs: bool
    component_count: int
    topology_metrics: Dict[str, Any] = field(default_factory=dict)


def _rotate_y_points(verts: np.ndarray, yaw_rad: float, c: Mapping[str, Any]) -> np.ndarray:
    cos_a = math.cos(yaw_rad)
    sin_a = math.sin(yaw_rad)
    ix = int(c["idx_x"])
    iy = int(c["idx_y"])
    iz = int(c["idx_z"])
    out = verts.copy()
    vx = verts[:, ix]
    vz = verts[:, iz]
    out[:, ix] = vx * cos_a - vz * sin_a
    out[:, iy] = verts[:, iy]
    out[:, iz] = vx * sin_a + vz * cos_a
    return out


def _rotate_z_points(verts: np.ndarray, roll_rad: float, c: Mapping[str, Any]) -> np.ndarray:
    cos_a = math.cos(roll_rad)
    sin_a = math.sin(roll_rad)
    ix = int(c["idx_x"])
    iy = int(c["idx_y"])
    iz = int(c["idx_z"])
    out = verts.copy()
    vx = verts[:, ix]
    vy = verts[:, iy]
    out[:, ix] = vx * cos_a - vy * sin_a
    out[:, iy] = vx * sin_a + vy * cos_a
    out[:, iz] = verts[:, iz]
    return out


def _ensure_outward_winding(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, -1]]
    signed_vol6 = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))))
    if signed_vol6 < 0.0:
        flipped = faces.copy()
        flipped[:, 1] = faces[:, -1]
        flipped[:, -1] = faces[:, 1]
        return flipped
    return faces


def build_prism_solid(
    component_id: str,
    sides: int,
    r_bottom: float,
    r_top: float,
    y_bottom: float,
    y_top: float,
    cx: float,
    cz: float,
    material: str,
    c: Mapping[str, Any],
    hero_refine: bool = False,
    tag: str = "prism",
) -> SubMesh:
    """Build a closed oriented N-sided frustum prism with 4*N triangles."""
    two_pi = float(c["two_pi"])
    verts: List[Tuple[float, float, float]] = []
    for idx in range(sides):
        angle = two_pi * float(idx) / float(sides)
        verts.append((cx + r_bottom * math.cos(angle), y_bottom, cz + r_bottom * math.sin(angle)))
    for idx in range(sides):
        angle = two_pi * float(idx) / float(sides)
        verts.append((cx + r_top * math.cos(angle), y_top, cz + r_top * math.sin(angle)))
    bot_center = sides + sides
    top_center = bot_center + 1
    verts.append((cx, y_bottom, cz))
    verts.append((cx, y_top, cz))

    faces: List[Tuple[int, int, int]] = []
    for idx in range(sides):
        nxt = (idx + 1) % sides
        b0 = idx
        b1 = nxt
        t0 = sides + idx
        t1 = sides + nxt
        faces.append((bot_center, b0, b1))
        faces.append((top_center, t1, t0))
        faces.append((b0, t0, b1))
        faces.append((t0, t1, b1))

    v_arr = np.array(verts, dtype=np.float64)
    f_arr = _ensure_outward_winding(v_arr, np.array(faces, dtype=np.int64))
    return SubMesh(
        component_id=component_id,
        vertices=v_arr,
        faces=f_arr,
        face_materials=[material for _ in range(len(f_arr))],
        hero_refine=hero_refine,
        tag=tag,
    )


def build_pyramid_solid(
    component_id: str,
    sides: int,
    radius: float,
    y_base: float,
    y_apex: float,
    cx: float,
    cz: float,
    material: str,
    c: Mapping[str, Any],
    hero_refine: bool = False,
    tag: str = "pyramid",
) -> SubMesh:
    """Build a closed oriented N-sided pyramid with 2*N triangles."""
    two_pi = float(c["two_pi"])
    verts: List[Tuple[float, float, float]] = []
    for idx in range(sides):
        angle = two_pi * float(idx) / float(sides)
        verts.append((cx + radius * math.cos(angle), y_base, cz + radius * math.sin(angle)))
    base_center = sides
    apex_idx = sides + 1
    verts.append((cx, y_base, cz))
    verts.append((cx, y_apex, cz))

    faces: List[Tuple[int, int, int]] = []
    for idx in range(sides):
        nxt = (idx + 1) % sides
        faces.append((base_center, idx, nxt))
        faces.append((idx, apex_idx, nxt))

    v_arr = np.array(verts, dtype=np.float64)
    f_arr = _ensure_outward_winding(v_arr, np.array(faces, dtype=np.int64))
    return SubMesh(
        component_id=component_id,
        vertices=v_arr,
        faces=f_arr,
        face_materials=[material for _ in range(len(f_arr))],
        hero_refine=hero_refine,
        tag=tag,
    )


def build_box_solid(
    component_id: str,
    center: Sequence[float],
    size: Sequence[float],
    material: str,
    c: Mapping[str, Any],
    yaw_deg: float = 0.0,
    roll_deg: float = 0.0,
    top_taper: float = 1.0,
    lean_xz: Sequence[float] = (0.0, 0.0),
    hero_refine: bool = False,
    tag: str = "box",
) -> SubMesh:
    """Build a closed oriented 12-triangle box or tapered prism solid."""
    half = float(c["half"])
    deg_to_rad = float(c["deg_to_rad"])
    sx, sy, sz = float(size[0]) * half, float(size[1]) * half, float(size[-1]) * half
    lx, lz = float(lean_xz[0]), float(lean_xz[-1])
    tx = sx * top_taper
    tz = sz * top_taper

    local_verts = np.array(
        [
            [-sx, -sy, -sz],
            [sx, -sy, -sz],
            [sx, -sy, sz],
            [-sx, -sy, sz],
            [-tx + lx, sy, -tz + lz],
            [tx + lx, sy, -tz + lz],
            [tx + lx, sy, tz + lz],
            [-tx + lx, sy, tz + lz],
        ],
        dtype=np.float64,
    )
    if roll_deg != 0.0:
        local_verts = _rotate_z_points(local_verts, roll_deg * deg_to_rad, c)
    if yaw_deg != 0.0:
        local_verts = _rotate_y_points(local_verts, yaw_deg * deg_to_rad, c)

    cx, cy, cz = float(center[0]), float(center[1]), float(center[-1])
    verts = local_verts + np.array([cx, cy, cz], dtype=np.float64)

    i0 = 0
    i1 = 1
    i2 = int(c["two"])
    i3 = int(c["three"])
    i4 = int(c["four"])
    i5 = int(c["five"])
    i6 = int(c["six"])
    i7 = int(c["seven"])
    faces = np.array(
        [
            [i0, i1, i2],
            [i0, i2, i3],
            [i4, i6, i5],
            [i4, i7, i6],
            [i3, i2, i6],
            [i3, i6, i7],
            [i1, i0, i4],
            [i1, i4, i5],
            [i2, i1, i5],
            [i2, i5, i6],
            [i0, i3, i7],
            [i0, i7, i4],
        ],
        dtype=np.int64,
    )
    faces = _ensure_outward_winding(verts, faces)
    return SubMesh(
        component_id=component_id,
        vertices=verts,
        faces=faces,
        face_materials=[material for _ in range(len(faces))],
        hero_refine=hero_refine,
        tag=tag,
    )


def build_octahedron_solid(
    component_id: str,
    center: Sequence[float],
    scale: Sequence[float],
    material: str,
    c: Mapping[str, Any],
    hero_refine: bool = False,
    tag: str = "octahedron",
) -> SubMesh:
    """Build a closed oriented 8-triangle octahedron solid."""
    sx, sy, sz = float(scale[0]), float(scale[1]), float(scale[-1])
    cx, cy, cz = float(center[0]), float(center[1]), float(center[-1])
    verts = np.array(
        [
            [cx + sx, cy, cz],
            [cx - sx, cy, cz],
            [cx, cy + sy, cz],
            [cx, cy - sy, cz],
            [cx, cy, cz + sz],
            [cx, cy, cz - sz],
        ],
        dtype=np.float64,
    )
    i0 = 0
    i1 = 1
    i2 = int(c["two"])
    i3 = int(c["three"])
    i4 = int(c["four"])
    i5 = int(c["five"])
    faces = np.array(
        [
            [i0, i2, i4],
            [i4, i2, i1],
            [i1, i2, i5],
            [i5, i2, i0],
            [i4, i3, i0],
            [i1, i3, i4],
            [i5, i3, i1],
            [i0, i3, i5],
        ],
        dtype=np.int64,
    )
    faces = _ensure_outward_winding(verts, faces)
    return SubMesh(
        component_id=component_id,
        vertices=verts,
        faces=faces,
        face_materials=[material for _ in range(len(faces))],
        hero_refine=hero_refine,
        tag=tag,
    )


def subdivide_midpoint_manifold(mesh: SubMesh, c: Mapping[str, Any], spherize_center: Sequence[float] | None = None, spherize_scale: Sequence[float] | None = None) -> SubMesh:
    """Perform exact 1-to-4 midpoint triangle subdivision preserving closed 2-manifold topology."""
    half = float(c["half"])
    eps = float(c["eps"])
    verts_list: List[np.ndarray] = [v.copy() for v in mesh.vertices]
    edge_mid: Dict[Tuple[int, int], int] = {}
    new_faces: List[Tuple[int, int, int]] = []
    new_mats: List[str] = []

    def get_midpoint(ia: int, ib: int) -> int:
        key = (ia, ib) if ia < ib else (ib, ia)
        if key in edge_mid:
            return edge_mid[key]
        mid = (verts_list[ia] + verts_list[ib]) * half
        if spherize_center is not None and spherize_scale is not None:
            ctr = np.array([float(spherize_center[0]), float(spherize_center[1]), float(spherize_center[-1])], dtype=np.float64)
            scl = np.array([float(spherize_scale[0]), float(spherize_scale[1]), float(spherize_scale[-1])], dtype=np.float64)
            rel = (mid - ctr) / np.maximum(scl, eps)
            nrm = float(np.linalg.norm(rel))
            if nrm > eps:
                mid = ctr + (rel / nrm) * scl
        idx = len(verts_list)
        verts_list.append(mid)
        edge_mid[key] = idx
        return idx

    for f_idx in range(len(mesh.faces)):
        a, b, d = int(mesh.faces[f_idx, 0]), int(mesh.faces[f_idx, 1]), int(mesh.faces[f_idx, -1])
        mat = mesh.face_materials[f_idx]
        mab = get_midpoint(a, b)
        mbd = get_midpoint(b, d)
        mda = get_midpoint(d, a)
        new_faces.append((a, mab, mda))
        new_faces.append((mab, b, mbd))
        new_faces.append((mda, mbd, d))
        new_faces.append((mab, mbd, mda))
        new_mats.append(mat)
        new_mats.append(mat)
        new_mats.append(mat)
        new_mats.append(mat)

    v_arr = np.array(verts_list, dtype=np.float64)
    f_arr = _ensure_outward_winding(v_arr, np.array(new_faces, dtype=np.int64))
    return SubMesh(
        component_id=mesh.component_id,
        vertices=v_arr,
        faces=f_arr,
        face_materials=new_mats,
        hero_refine=mesh.hero_refine,
        tag=mesh.tag,
    )


def apply_bevel_relaxation(mesh: SubMesh, relax_factor: float) -> SubMesh:
    """Apply volume-aware Laplacian edge-bevel relaxation to soften sharp polyhedral corners."""
    n_verts = len(mesh.vertices)
    neighbors: List[set[int]] = [set() for _ in range(n_verts)]
    for face in mesh.faces:
        a, b, d = int(face[0]), int(face[1]), int(face[-1])
        neighbors[a].add(b)
        neighbors[a].add(d)
        neighbors[b].add(a)
        neighbors[b].add(d)
        neighbors[d].add(a)
        neighbors[d].add(b)

    old_centroid = np.mean(mesh.vertices, axis=0)
    old_spread = float(np.mean(np.linalg.norm(mesh.vertices - old_centroid, axis=1)))

    new_verts = mesh.vertices.copy()
    keep = 1.0 - relax_factor
    for v_idx in range(n_verts):
        nbrs = list(neighbors[v_idx])
        if nbrs:
            avg = np.mean(mesh.vertices[nbrs], axis=0)
            new_verts[v_idx] = mesh.vertices[v_idx] * keep + avg * relax_factor

    new_centroid = np.mean(new_verts, axis=0)
    new_spread = float(np.mean(np.linalg.norm(new_verts - new_centroid, axis=1)))
    if new_spread > 0.0 and old_spread > 0.0:
        scale_restore = old_spread / new_spread
        new_verts = old_centroid + (new_verts - new_centroid) * scale_restore

    return SubMesh(
        component_id=mesh.component_id,
        vertices=new_verts,
        faces=mesh.faces.copy(),
        face_materials=list(mesh.face_materials),
        hero_refine=mesh.hero_refine,
        tag=mesh.tag,
    )


def apply_strata_displacement(
    mesh: SubMesh,
    amp: float,
    freq_x: float,
    freq_z: float,
    step_scale: float,
    seed: int,
    c: Mapping[str, Any],
    assign_crown_material: str | None = None,
    crown_y_threshold: float | None = None,
) -> SubMesh:
    """Apply deterministic procedural terrain strata and radial outcrop sculpting."""
    ix = int(c["idx_x"])
    iy = int(c["idx_y"])
    iz = int(c["idx_z"])
    half = float(c["half"])
    eps = float(c["eps"])

    verts = mesh.vertices.copy()
    centroid = np.mean(verts, axis=0)
    phase_a = float(seed) * float(c["deg_to_rad"])
    phase_b = phase_a * float(c["three_f"])

    for idx in range(len(verts)):
        vx, vy, vz = float(verts[idx, ix]), float(verts[idx, iy]), float(verts[idx, iz])
        wave_a = math.sin(vx * freq_x + phase_a) * math.cos(vz * freq_z + phase_b)
        wave_b = math.sin((vx + vz) * freq_x * half + phase_b) * half
        strata = math.sin(vy * float(c["eight_f"]) + phase_a) * step_scale
        disp = (wave_a + wave_b + strata) * amp
        radial = np.array([vx - float(centroid[ix]), 0.0, vz - float(centroid[iz])], dtype=np.float64)
        rad_len = float(np.linalg.norm(radial))
        if rad_len > eps:
            rdir = radial / rad_len
            verts[idx, ix] = vx + float(rdir[ix]) * disp * half
            verts[idx, iz] = vz + float(rdir[iz]) * disp * half
        verts[idx, iy] = vy + disp * half

    face_mats = list(mesh.face_materials)
    if assign_crown_material is not None and crown_y_threshold is not None:
        third = float(c["third"])
        for f_idx in range(len(mesh.faces)):
            a, b, d = int(mesh.faces[f_idx, 0]), int(mesh.faces[f_idx, 1]), int(mesh.faces[f_idx, -1])
            avg_y = (float(verts[a, iy]) + float(verts[b, iy]) + float(verts[d, iy])) * third
            e1 = verts[b] - verts[a]
            e2 = verts[d] - verts[a]
            nrm = np.cross(e1, e2)
            n_len = float(np.linalg.norm(nrm))
            up_dot = float(nrm[iy]) / n_len if n_len > eps else 0.0
            if avg_y >= crown_y_threshold and up_dot > half:
                face_mats[f_idx] = assign_crown_material

    return SubMesh(
        component_id=mesh.component_id,
        vertices=verts,
        faces=mesh.faces.copy(),
        face_materials=face_mats,
        hero_refine=mesh.hero_refine,
        tag=mesh.tag,
    )


def verify_manifold_topology(
    vertices: np.ndarray,
    faces: np.ndarray,
    c: Mapping[str, Any],
) -> Dict[str, Any]:
    """Verify watertight 2-manifold edges, zero degenerate triangles, zero NaNs, and outward signed volume."""
    eps = float(c["eps"])
    area_eps = float(c["area_eps"])
    half = float(c["half"])
    r6 = int(c["round_6"])
    r4 = int(c["round_4"])

    nan_count = int(np.isnan(vertices).sum() + np.isinf(vertices).sum())
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, -1]]
    cross = np.cross(v1 - v0, v2 - v0)
    areas = np.linalg.norm(cross, axis=1) * half
    degenerate_count = int(np.sum(areas <= area_eps))
    signed_volume = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2)))) / float(c["six_f"])

    directed_counts: Dict[Tuple[int, int], int] = {}
    undirected_counts: Dict[Tuple[int, int], int] = {}
    for face in faces:
        a, b, d = int(face[0]), int(face[1]), int(face[-1])
        for u, w in ((a, b), (b, d), (d, a)):
            directed_counts[(u, w)] = directed_counts.get((u, w), 0) + 1
            key = (u, w) if u < w else (w, u)
            undirected_counts[key] = undirected_counts.get(key, 0) + 1

    two = int(c["two"])
    boundary_edges = sum(1 for cnt in undirected_counts.values() if cnt == 1)
    non_manifold_edges = sum(1 for cnt in undirected_counts.values() if cnt > two)
    orientation_mismatches = sum(
        1 for (u, w), cnt in directed_counts.items() if cnt != 1 or directed_counts.get((w, u), 0) != 1
    )

    bbox_min = np.min(vertices, axis=0)
    bbox_max = np.max(vertices, axis=0)
    extent = bbox_max - bbox_min
    is_clean = (
        nan_count == 0
        and degenerate_count == 0
        and boundary_edges == 0
        and non_manifold_edges == 0
        and orientation_mismatches == 0
        and signed_volume > eps
    )

    return {
        "vertex_count": int(len(vertices)),
        "triangle_count": int(len(faces)),
        "edge_count": int(len(undirected_counts)),
        "nan_or_inf_values": nan_count,
        "degenerate_triangles": degenerate_count,
        "boundary_edges": int(boundary_edges),
        "non_manifold_edges": int(non_manifold_edges),
        "orientation_mismatches": int(orientation_mismatches),
        "signed_volume": round(signed_volume, r4),
        "min_triangle_area": round(float(np.min(areas)), r6),
        "total_surface_area": round(float(np.sum(areas)), r4),
        "bbox_extent": [round(float(x), r4) for x in extent.tolist()],
        "clean_manifold": bool(is_clean),
    }


def _merge_submeshes(
    gen_spec: Mapping[str, Any],
    submeshes: Sequence[SubMesh],
    c: Mapping[str, Any],
) -> SceneMesh:
    eps = float(c["eps"])
    two_pi = float(c["two_pi"])
    half = float(c["half"])
    ix = int(c["idx_x"])
    iy = int(c["idx_y"])
    iz = int(c["idx_z"])

    all_verts: List[np.ndarray] = []
    all_faces: List[np.ndarray] = []
    all_mats: List[str] = []
    offset = 0
    for sm in submeshes:
        all_verts.append(sm.vertices)
        all_faces.append(sm.faces + offset)
        all_mats.extend(sm.face_materials)
        offset += len(sm.vertices)

    verts = np.vstack(all_verts).astype(np.float64)
    faces = np.vstack(all_faces).astype(np.int64)

    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, -1]]
    raw_fn = np.cross(v1 - v0, v2 - v0)
    fn_len = np.linalg.norm(raw_fn, axis=1, keepdims=True)
    face_normals = raw_fn / np.maximum(fn_len, eps)

    v_normals = np.zeros_like(verts)
    for f_idx in range(len(faces)):
        a, b, d = int(faces[f_idx, 0]), int(faces[f_idx, 1]), int(faces[f_idx, -1])
        fn = raw_fn[f_idx]
        v_normals[a] += fn
        v_normals[b] += fn
        v_normals[d] += fn
    vn_len = np.linalg.norm(v_normals, axis=1, keepdims=True)
    v_normals = v_normals / np.maximum(vn_len, eps)

    # Cylindrical + planar blended UVs for seamless PBR tiling
    vx = verts[:, ix]
    vy = verts[:, iy]
    vz = verts[:, iz]
    angles = np.arctan2(vz, vx)
    u_cyl = (angles / two_pi) + half
    v_coord = (vy * half) + half
    up_weight = np.abs(v_normals[:, iy])
    u_planar = (vx * half) + half
    v_planar = (vz * half) + half
    u_final = np.where(up_weight > half, u_planar, u_cyl)
    v_final = np.where(up_weight > half, v_planar, v_coord)
    uvs = np.column_stack([u_final, v_final]).astype(np.float64)

    metrics = verify_manifold_topology(verts, faces, c)
    metrics["component_count"] = int(len(submeshes))
    metrics["material_group_count"] = int(len(set(all_mats)))
    metrics["has_smooth_normals"] = bool(gen_spec["has_smooth_normals"])
    metrics["has_uvs"] = bool(gen_spec["has_uvs"])

    return SceneMesh(
        generation_index=int(gen_spec["index"]),
        generation_id=str(gen_spec["id"]),
        vertices=verts,
        faces=faces,
        face_materials=all_mats,
        vertex_normals=v_normals,
        face_normals=face_normals,
        uvs=uvs,
        has_smooth_normals=bool(gen_spec["has_smooth_normals"]),
        has_uvs=bool(gen_spec["has_uvs"]),
        component_count=int(len(submeshes)),
        topology_metrics=metrics,
    )


def _build_gen0_submeshes(cell: Mapping[str, Any]) -> List[SubMesh]:
    mp = cell["mesh_profile"]
    c = cell["constants"]
    bt = mp["base_terrain"]
    cp = mp["central_pedestal"]
    ap = mp["apex_pyramid"]
    mat = "raw_clay"

    base = build_prism_solid(
        component_id="base_terrain",
        sides=int(bt["sides"]),
        r_bottom=float(bt["bottom_radius"]),
        r_top=float(bt["top_radius"]),
        y_bottom=float(bt["y_bottom"]),
        y_top=float(bt["y_top"]),
        cx=0.0,
        cz=0.0,
        material=mat,
        c=c,
        tag="terrain",
    )
    pedestal = build_box_solid(
        component_id="central_pedestal",
        center=cp["center"],
        size=cp["size"],
        material=mat,
        c=c,
        hero_refine=True,
        tag="pedestal",
    )
    apex = build_pyramid_solid(
        component_id="apex_pyramid",
        sides=int(ap["sides"]),
        radius=float(ap["radius"]),
        y_base=float(ap["y_base"]),
        y_apex=float(ap["y_apex"]),
        cx=float(ap["center_x"]),
        cz=float(ap["center_z"]),
        material=mat,
        c=c,
        tag="roof",
    )
    return [base, pedestal, apex]


def _build_gen1_submeshes(gen0_subs: Sequence[SubMesh], cell: Mapping[str, Any]) -> List[SubMesh]:
    c = cell["constants"]
    relax = float(cell["axes"]["bevel_relax_factor"])
    out: List[SubMesh] = []
    for sm in gen0_subs:
        sub = subdivide_midpoint_manifold(sm, c)
        sub = apply_bevel_relaxation(sub, relax)
        mat_name = "subdivided_crown" if sm.component_id == "apex_pyramid" else "subdivided_stone"
        sub.face_materials = [mat_name for _ in range(len(sub.faces))]
        out.append(sub)
    return out


def _build_gen2_submeshes(gen1_subs: Sequence[SubMesh], cell: Mapping[str, Any]) -> List[SubMesh]:
    c = cell["constants"]
    mp = cell["mesh_profile"]
    bt = mp["base_terrain"]
    amp = float(cell["axes"]["displacement_amplitude"])
    half = float(c["half"])

    out: List[SubMesh] = []
    for sm in gen1_subs:
        cloned = copy.deepcopy(sm)
        if cloned.component_id == "base_terrain":
            cloned.face_materials = ["stone_pbr" for _ in range(len(cloned.faces))]
            cloned = apply_strata_displacement(
                cloned,
                amp=amp,
                freq_x=float(bt["strata_freq_x"]),
                freq_z=float(bt["strata_freq_z"]),
                step_scale=float(bt["strata_step_scale"]),
                seed=int(cell["axes"]["critic_seed"]) % int(c["two_fifty_six"]),
                c=c,
                assign_crown_material="moss_pbr",
                crown_y_threshold=float(bt["crown_moss_y_threshold"]),
            )
        elif cloned.component_id == "apex_pyramid":
            cloned.face_materials = ["carved_roof" for _ in range(len(cloned.faces))]
        else:
            cloned.face_materials = ["stone_pbr" for _ in range(len(cloned.faces))]
        out.append(cloned)

    for idx, outcrop in enumerate(mp["perimeter_outcrops"]):
        oct_mesh = build_octahedron_solid(
            component_id=f"outcrop_{idx}",
            center=outcrop["center"],
            scale=outcrop["scale"],
            material="stone_pbr",
            c=c,
            tag="outcrop",
        )
        oct_sub = subdivide_midpoint_manifold(
            oct_mesh,
            c,
            spherize_center=outcrop["center"],
            spherize_scale=outcrop["scale"],
        )
        oct_sculpted = apply_strata_displacement(
            oct_sub,
            amp=amp * half,
            freq_x=float(bt["strata_freq_x"]),
            freq_z=float(bt["strata_freq_z"]),
            step_scale=float(bt["strata_step_scale"]),
            seed=int(outcrop["seed"]),
            c=c,
            assign_crown_material="moss_pbr",
            crown_y_threshold=float(outcrop["center"][1]) + float(outcrop["scale"][1]) * half,
        )
        out.append(oct_sculpted)

    return out


def _build_gen3_submeshes(gen2_subs: Sequence[SubMesh], cell: Mapping[str, Any]) -> List[SubMesh]:
    c = cell["constants"]
    mp = cell["mesh_profile"]
    deg_to_rad = float(c["deg_to_rad"])
    out: List[SubMesh] = [copy.deepcopy(sm) for sm in gen2_subs]

    # Carved Stone Archway (2x32 pillars + 2x12 capstones + 4x12 voussoirs + 1x12 keystone = 148 tris)
    arch = mp["arch_assembly"]
    lp_x, lp_z = float(arch["left_pillar_xz"][0]), float(arch["left_pillar_xz"][-1])
    rp_x, rp_z = float(arch["right_pillar_xz"][0]), float(arch["right_pillar_xz"][-1])
    out.append(
        build_prism_solid(
            component_id="arch_pillar_left",
            sides=int(arch["pillar_sides"]),
            r_bottom=float(arch["pillar_radius_bottom"]),
            r_top=float(arch["pillar_radius_top"]),
            y_bottom=float(arch["pillar_y_bottom"]),
            y_top=float(arch["pillar_y_top"]),
            cx=lp_x,
            cz=lp_z,
            material="carved_stone",
            c=c,
            tag="arch",
        )
    )
    out.append(
        build_prism_solid(
            component_id="arch_pillar_right",
            sides=int(arch["pillar_sides"]),
            r_bottom=float(arch["pillar_radius_bottom"]),
            r_top=float(arch["pillar_radius_top"]),
            y_bottom=float(arch["pillar_y_bottom"]),
            y_top=float(arch["pillar_y_top"]),
            cx=rp_x,
            cz=rp_z,
            material="carved_stone",
            c=c,
            tag="arch",
        )
    )
    out.append(
        build_box_solid(
            component_id="arch_cap_left",
            center=[lp_x, float(arch["capstone_y"]), lp_z],
            size=arch["capstone_size"],
            material="carved_stone",
            c=c,
            tag="arch",
        )
    )
    out.append(
        build_box_solid(
            component_id="arch_cap_right",
            center=[rp_x, float(arch["capstone_y"]), rp_z],
            size=arch["capstone_size"],
            material="carved_stone",
            c=c,
            tag="arch",
        )
    )
    arch_r = float(arch["arch_radius"])
    arch_cy = float(arch["arch_center_y"])
    arch_z = float(arch["arch_z"])
    quarter_turn = float(c["pi"]) * float(c["half"])
    for idx, deg_val in enumerate(arch["voussoir_angles_deg"]):
        rad = float(deg_val) * deg_to_rad
        vx = math.cos(rad) * arch_r
        vy = arch_cy + math.sin(rad) * arch_r
        roll_deg = float(deg_val)
        out.append(
            build_box_solid(
                component_id=f"arch_voussoir_{idx}",
                center=[vx, vy, arch_z],
                size=arch["voussoir_size"],
                material="carved_stone",
                c=c,
                roll_deg=roll_deg,
                tag="arch",
            )
        )
    out.append(
        build_box_solid(
            component_id="arch_keystone",
            center=arch["keystone_pos"],
            size=arch["keystone_size"],
            material="carved_stone",
            c=c,
            tag="arch",
        )
    )

    # Beacon Assembly (12 base + 12 post + 32 glowing core + 24 hex cap = 80 tris)
    bcn = mp["beacon_assembly"]
    out.append(
        build_box_solid(
            component_id="beacon_base",
            center=bcn["base_pos"],
            size=bcn["base_size"],
            material="carved_stone",
            c=c,
            tag="beacon",
        )
    )
    out.append(
        build_box_solid(
            component_id="beacon_post",
            center=bcn["post_pos"],
            size=bcn["post_size"],
            material="carved_stone",
            c=c,
            tag="beacon",
        )
    )
    core_oct = build_octahedron_solid(
        component_id="beacon_core",
        center=bcn["core_pos"],
        scale=bcn["core_scale"],
        material="beacon_glow",
        c=c,
        tag="beacon_emissive",
    )
    out.append(
        subdivide_midpoint_manifold(
            core_oct,
            c,
            spherize_center=bcn["core_pos"],
            spherize_scale=bcn["core_scale"],
        )
    )
    out.append(
        build_prism_solid(
            component_id="beacon_cap",
            sides=int(bcn["cap_sides"]),
            r_bottom=float(bcn["cap_bottom_r"]),
            r_top=float(bcn["cap_top_r"]),
            y_bottom=float(bcn["cap_y_bottom"]),
            y_top=float(bcn["cap_y_top"]),
            cx=float(bcn["cap_xz"][0]),
            cz=float(bcn["cap_xz"][-1]),
            material="carved_roof",
            c=c,
            tag="beacon",
        )
    )

    # Water Basin Mesh (12-sided prism = 48 tris + 4x12 rim stones = 96 tris)
    wb = mp["water_basin"]
    out.append(
        build_prism_solid(
            component_id="water_basin_surface",
            sides=int(wb["sides"]),
            r_bottom=float(wb["radius"]),
            r_top=float(wb["radius"]),
            y_bottom=float(wb["y_bottom"]),
            y_top=float(wb["y_top"]),
            cx=0.0,
            cz=0.0,
            material="water_basin",
            c=c,
            tag="water",
        )
    )
    for idx, rim in enumerate(wb["rim_stones"]):
        out.append(
            build_box_solid(
                component_id=f"basin_rim_{idx}",
                center=rim["center"],
                size=rim["size"],
                material="carved_stone",
                c=c,
                yaw_deg=float(rim["yaw_deg"]),
                tag="basin_rim",
            )
        )

    # Terraced Steps (5x12 = 60 tris)
    for idx, step in enumerate(mp["terrace_steps"]):
        out.append(
            build_box_solid(
                component_id=f"terrace_step_{idx}",
                center=step["center"],
                size=step["size"],
                material="carved_stone",
                c=c,
                tag="steps",
            )
        )

    return out


def _build_gen4_submeshes(gen3_subs: Sequence[SubMesh], cell: Mapping[str, Any]) -> List[SubMesh]:
    c = cell["constants"]
    mp = cell["mesh_profile"]
    half = float(c["half"])
    quarter = float(c["quarter"])
    out: List[SubMesh] = [copy.deepcopy(sm) for sm in gen3_subs]

    # Articulated Companion Actor (32 torso + 32 head + 24 ears + 48 legs + 36 tail + 12 amulet = 184 tris)
    act = mp["articulated_actor"]
    torso = build_octahedron_solid(
        component_id="actor_torso",
        center=act["torso_pos"],
        scale=act["torso_scale"],
        material="actor_shell",
        c=c,
        hero_refine=True,
        tag="actor",
    )
    out.append(subdivide_midpoint_manifold(torso, c, spherize_center=act["torso_pos"], spherize_scale=act["torso_scale"]))

    head = build_octahedron_solid(
        component_id="actor_head",
        center=act["head_pos"],
        scale=act["head_scale"],
        material="actor_shell",
        c=c,
        hero_refine=True,
        tag="actor",
    )
    out.append(subdivide_midpoint_manifold(head, c, spherize_center=act["head_pos"], spherize_scale=act["head_scale"]))

    for idx, ear in enumerate(act["ears"]):
        out.append(
            build_box_solid(
                component_id=f"actor_ear_{idx}",
                center=ear["center"],
                size=ear["size"],
                material="actor_shell",
                c=c,
                top_taper=quarter,
                tag="actor",
            )
        )
    for idx, leg in enumerate(act["legs"]):
        out.append(
            build_box_solid(
                component_id=f"actor_leg_{idx}",
                center=leg["center"],
                size=leg["size"],
                material="actor_shell",
                c=c,
                top_taper=float(c["three_quarters"]),
                tag="actor",
            )
        )
    for idx, seg in enumerate(act["tail_segments"]):
        out.append(
            build_box_solid(
                component_id=f"actor_tail_{idx}",
                center=seg["center"],
                size=seg["size"],
                material="actor_shell",
                c=c,
                top_taper=half,
                tag="actor",
            )
        )
    out.append(
        build_box_solid(
            component_id="actor_amulet",
            center=act["amulet"]["center"],
            size=act["amulet"]["size"],
            material="actor_accent",
            c=c,
            tag="actor_emissive",
        )
    )

    # Foliage Stalks (10x12 = 120 tris)
    water_y = float(mp["water_basin"]["y_top"])
    for idx, stalk in enumerate(mp["foliage_stalks"]):
        sx, sz = float(stalk["xz"][0]), float(stalk["xz"][-1])
        h_val = float(stalk["height"])
        w_val = float(stalk["width"])
        out.append(
            build_box_solid(
                component_id=f"foliage_stalk_{idx}",
                center=[sx, water_y + h_val * half, sz],
                size=[w_val, h_val, w_val],
                material="reed_foliage",
                c=c,
                top_taper=quarter,
                lean_xz=stalk["lean"],
                tag="foliage",
            )
        )

    # Pathway Stones (4x12 = 48 tris)
    for idx, stone in enumerate(mp["pathway_stones"]):
        out.append(
            build_box_solid(
                component_id=f"pathway_stone_{idx}",
                center=stone["center"],
                size=stone["size"],
                material="pathway_stone",
                c=c,
                yaw_deg=float(stone["yaw_deg"]),
                top_taper=float(c["three_quarters"]),
                tag="pathway",
            )
        )

    # Ambient Orbs (4x8 = 32 tris)
    for idx, orb in enumerate(mp["ambient_orbs"]):
        out.append(
            build_octahedron_solid(
                component_id=f"ambient_orb_{idx}",
                center=orb["center"],
                scale=orb["scale"],
                material="ambient_orb",
                c=c,
                hero_refine=bool(orb["hero_refine"]),
                tag="orb_emissive",
            )
        )

    return out


def _build_gen5_submeshes(gen4_subs: Sequence[SubMesh], cell: Mapping[str, Any]) -> List[SubMesh]:
    c = cell["constants"]
    mp = cell["mesh_profile"]
    micro_relax = float(mp["hero_micro_bevel_relax"])
    out: List[SubMesh] = []
    for sm in gen4_subs:
        cloned = copy.deepcopy(sm)
        if cloned.hero_refine:
            cloned = subdivide_midpoint_manifold(cloned, c)
            cloned = apply_bevel_relaxation(cloned, micro_relax)
        elif cloned.tag in ("arch", "beacon", "steps", "pathway"):
            cloned = apply_bevel_relaxation(cloned, micro_relax * float(c["half"]))
        out.append(cloned)
    return out


def export_wavefront_obj_mtl(
    scene_mesh: SceneMesh,
    obj_path: Path,
    mtl_path: Path,
    cell: Mapping[str, Any],
) -> Dict[str, Any]:
    """Export SceneMesh to valid Wavefront .obj and .mtl files."""
    c = cell["constants"]
    mats_spec = cell["mesh_profile"]["materials"]
    used_mats = sorted(set(scene_mesh.face_materials))

    mtl_lines: List[str] = [
        f"# Procedural material library for {scene_mesh.generation_id}",
        "",
    ]
    for mat_name in used_mats:
        spec = mats_spec[mat_name]
        kd = spec["kd"]
        ks = spec["ks"]
        ke = spec["ke"]
        mtl_lines.append(f"newmtl {mat_name}")
        mtl_lines.append(f"Kd {float(kd[0]):.4f} {float(kd[1]):.4f} {float(kd[-1]):.4f}")
        mtl_lines.append(f"Ks {float(ks[0]):.4f} {float(ks[1]):.4f} {float(ks[-1]):.4f}")
        mtl_lines.append(f"Ke {float(ke[0]):.4f} {float(ke[1]):.4f} {float(ke[-1]):.4f}")
        mtl_lines.append(f"Ns {float(spec['ns']):.2f}")
        mtl_lines.append(f"Pr {float(spec['roughness']):.3f}")
        mtl_lines.append(f"Pm {float(spec['metallic']):.3f}")
        mtl_lines.append("d 1.0000")
        tex_kind = str(spec["texture_kind"])
        if scene_mesh.has_uvs and tex_kind == "stone":
            mtl_lines.append("map_Kd ../textures/stone_albedo.png")
            mtl_lines.append("map_Bump ../textures/stone_normal.png")
            mtl_lines.append("map_Pr ../textures/stone_roughness.png")
            mtl_lines.append("map_Ka ../textures/stone_ao.png")
        elif scene_mesh.has_uvs and tex_kind == "moss":
            mtl_lines.append("map_Kd ../textures/moss_foliage_albedo.png")
        elif scene_mesh.has_uvs and tex_kind == "water":
            mtl_lines.append("map_Kd ../textures/water_caustics_albedo.png")
            mtl_lines.append("map_Bump ../textures/water_normal.png")
        mtl_lines.append("")

    mtl_path.parent.mkdir(parents=True, exist_ok=True)
    mtl_path.write_text("\n".join(mtl_lines), encoding="utf-8")

    ix = int(c["idx_x"])
    iy = int(c["idx_y"])
    iz = int(c["idx_z"])
    obj_lines: List[str] = [
        f"# Wavefront OBJ exported by mesh_subdivider for {scene_mesh.generation_id}",
        f"mtllib {mtl_path.name}",
        f"o diorama_{scene_mesh.generation_id}",
    ]
    for v in scene_mesh.vertices:
        obj_lines.append(f"v {float(v[ix]):.5f} {float(v[iy]):.5f} {float(v[iz]):.5f}")

    if scene_mesh.has_uvs:
        for uv in scene_mesh.uvs:
            obj_lines.append(f"vt {float(uv[0]):.5f} {float(uv[1]):.5f}")

    if scene_mesh.has_smooth_normals:
        for vn in scene_mesh.vertex_normals:
            obj_lines.append(f"vn {float(vn[ix]):.5f} {float(vn[iy]):.5f} {float(vn[iz]):.5f}")
    else:
        for fn in scene_mesh.face_normals:
            obj_lines.append(f"vn {float(fn[ix]):.5f} {float(fn[iy]):.5f} {float(fn[iz]):.5f}")

    current_mat = ""
    for f_idx in range(len(scene_mesh.faces)):
        mat_name = scene_mesh.face_materials[f_idx]
        if mat_name != current_mat:
            obj_lines.append(f"g grp_{mat_name}")
            obj_lines.append(f"usemtl {mat_name}")
            current_mat = mat_name
        a = int(scene_mesh.faces[f_idx, 0]) + 1
        b = int(scene_mesh.faces[f_idx, 1]) + 1
        d = int(scene_mesh.faces[f_idx, -1]) + 1
        if scene_mesh.has_uvs and scene_mesh.has_smooth_normals:
            obj_lines.append(f"f {a}/{a}/{a} {b}/{b}/{b} {d}/{d}/{d}")
        elif scene_mesh.has_smooth_normals:
            obj_lines.append(f"f {a}//{a} {b}//{b} {d}//{d}")
        else:
            fn_idx = f_idx + 1
            obj_lines.append(f"f {a}//{fn_idx} {b}//{fn_idx} {d}//{fn_idx}")

    obj_path.write_text("\n".join(obj_lines) + "\n", encoding="utf-8")
    return {
        "obj_path": str(obj_path),
        "mtl_path": str(mtl_path),
        "obj_bytes": int(obj_path.stat().st_size),
        "mtl_bytes": int(mtl_path.stat().st_size),
    }


def generate_evolution_meshes(
    repo_root: Path,
    cell: Mapping[str, Any],
) -> Tuple[List[SceneMesh], List[Dict[str, Any]]]:
    """Generate and export all 6 evolution generations from Gen 0 (48 tris) to Gen 5 (1,536 tris)."""
    c = cell["constants"]
    meshes_dir = repo_root / str(cell["outputs"]["meshes_dir"])
    meshes_dir.mkdir(parents=True, exist_ok=True)

    g0 = _build_gen0_submeshes(cell)
    g1 = _build_gen1_submeshes(g0, cell)
    g2 = _build_gen2_submeshes(g1, cell)
    g3 = _build_gen3_submeshes(g2, cell)
    g4 = _build_gen4_submeshes(g3, cell)
    g5 = _build_gen5_submeshes(g4, cell)

    all_submesh_lists = [g0, g1, g2, g3, g4, g5]
    scenes: List[SceneMesh] = []
    summaries: List[Dict[str, Any]] = []

    for gen_spec, sub_list in zip(cell["generations"], all_submesh_lists):
        scene = _merge_submeshes(gen_spec, sub_list, c)
        expected_tris = int(gen_spec["target_triangles"])
        actual_tris = int(scene.topology_metrics["triangle_count"])
        if actual_tris != expected_tris:
            raise ValueError(
                f"Generation {scene.generation_id} triangle count mismatch: expected {expected_tris}, got {actual_tris}"
            )
        if not scene.topology_metrics["clean_manifold"]:
            raise ValueError(
                f"Generation {scene.generation_id} failed manifold topology verification: {scene.topology_metrics}"
            )
        obj_path = meshes_dir / str(gen_spec["obj_filename"])
        mtl_path = meshes_dir / str(gen_spec["mtl_filename"])
        io_info = export_wavefront_obj_mtl(scene, obj_path, mtl_path, cell)
        summary = dict(scene.topology_metrics)
        summary.update(io_info)
        summary["generation_index"] = scene.generation_index
        summary["generation_id"] = scene.generation_id
        summary["materials_used"] = sorted(set(scene.face_materials))
        scenes.append(scene)
        summaries.append(summary)

    return scenes, summaries
