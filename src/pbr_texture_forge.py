"""Procedural CPU-synthesized tileable PBR texture generator and deterministic surface-map quality verifier."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, Sequence, Tuple

import numpy as np
from PIL import Image


def _periodic_value_noise(size: int, freq: int, rng: np.random.Generator, c: Mapping[str, Any]) -> np.ndarray:
    """Synthesize a seamless periodic 2D value-noise field on [0, 1) via cubic Hermite interpolation."""
    three_f = float(c["three_f"])
    two_f = float(c["two_f"])
    grid = rng.random((freq, freq), dtype=np.float64)
    coords = np.linspace(0.0, float(freq), size, endpoint=False, dtype=np.float64)
    gx = np.floor(coords).astype(np.int64)
    fx = coords - gx
    sx = fx * fx * (three_f - two_f * fx)

    ix0 = gx % freq
    ix1 = (gx + 1) % freq

    # Vectorized 2D bilinear/cubic periodic gather
    c00 = grid[np.ix_(ix0, ix0)]
    c10 = grid[np.ix_(ix0, ix1)]
    c01 = grid[np.ix_(ix1, ix0)]
    c11 = grid[np.ix_(ix1, ix1)]

    s_row = sx[:, None]
    s_col = sx[None, :]
    top = c00 * (1.0 - s_col) + c10 * s_col
    bot = c01 * (1.0 - s_col) + c11 * s_col
    return top * (1.0 - s_row) + bot * s_row


def _periodic_fbm(size: int, octaves: Sequence[Mapping[str, Any]], seed: int, c: Mapping[str, Any]) -> np.ndarray:
    """Multi-octave seamlessly tileable fractal Brownian motion normalized to [0, 1]."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((size, size), dtype=np.float64)
    w_sum = 0.0
    for oct_spec in octaves:
        freq = int(oct_spec["freq"])
        weight = float(oct_spec["weight"])
        acc += _periodic_value_noise(size, freq, rng, c) * weight
        w_sum += weight
    eps = float(c["eps"])
    acc /= max(w_sum, eps)
    lo = float(np.min(acc))
    hi = float(np.max(acc))
    return (acc - lo) / max(hi - lo, eps)


def _periodic_voronoi(size: int, cells: int, seed: int, c: Mapping[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Compute seamless periodic Voronoi F1 distance and F2-F1 cellular ridge edge map."""
    half = float(c["half"])
    eps = float(c["eps"])
    rng = np.random.default_rng(seed)
    pts_y = rng.random((cells, cells), dtype=np.float64)
    pts_x = rng.random((cells, cells), dtype=np.float64)

    lin = np.linspace(0.0, float(cells), size, endpoint=False, dtype=np.float64)
    yy, xx = np.meshgrid(lin, lin, indexing="ij")
    cy = np.floor(yy).astype(np.int64)
    cx = np.floor(xx).astype(np.int64)

    big = float(c["ten_f"])
    d1 = np.full((size, size), big, dtype=np.float64)
    d2 = np.full((size, size), big, dtype=np.float64)

    offsets = (-1, 0, 1)
    for dy in offsets:
        for dx in offsets:
            ny = (cy + dy) % cells
            nx = (cx + dx) % cells
            py = cy.astype(np.float64) + float(dy) + pts_y[ny, nx]
            px = cx.astype(np.float64) + float(dx) + pts_x[ny, nx]
            dist = np.sqrt((yy - py) * (yy - py) + (xx - px) * (xx - px))
            closer1 = dist < d1
            d2 = np.where(closer1, d1, np.minimum(d2, dist))
            d1 = np.where(closer1, dist, d1)

    edge = np.clip((d2 - d1) * (1.0 / max(half, eps)), 0.0, 1.0)
    f1 = np.clip(d1, 0.0, 1.0)
    return f1, edge


def _periodic_box_blur(field: np.ndarray, radius: int, c: Mapping[str, Any]) -> np.ndarray:
    """Separable periodic box blur preserving seamless tile boundaries."""
    two = int(c["two"])
    width = radius * two + 1
    out = np.zeros_like(field)
    for shift in range(-radius, radius + 1):
        out += np.roll(field, shift, axis=0)
    out /= float(width)
    out2 = np.zeros_like(out)
    for shift in range(-radius, radius + 1):
        out2 += np.roll(out, shift, axis=1)
    out2 /= float(width)
    return out2


def _sobel_tangent_normal_map(height: np.ndarray, strength: float, tp: Mapping[str, Any], c: Mapping[str, Any]) -> np.ndarray:
    """Compute true periodic tangent-space Sobel normal map encoded as RGB uint8 centered around (128,128,255)."""
    w_mid = float(tp["sobel_center_weight"])
    div = float(tp["sobel_divisor"])
    half = float(c["half"])
    byte_max = float(c["byte_max"])
    eps = float(c["eps"])

    tl = np.roll(np.roll(height, 1, axis=0), 1, axis=1)
    tc = np.roll(height, 1, axis=0)
    tr = np.roll(np.roll(height, 1, axis=0), -1, axis=1)
    ml = np.roll(height, 1, axis=1)
    mr = np.roll(height, -1, axis=1)
    bl = np.roll(np.roll(height, -1, axis=0), 1, axis=1)
    bc = np.roll(height, -1, axis=0)
    br = np.roll(np.roll(height, -1, axis=0), -1, axis=1)

    dx = ((tr + w_mid * mr + br) - (tl + w_mid * ml + bl)) / div
    dy = ((bl + w_mid * bc + br) - (tl + w_mid * tc + tr)) / div

    nx = -dx * strength
    ny = -dy * strength
    nz = np.ones_like(height)
    inv_len = 1.0 / np.maximum(np.sqrt(nx * nx + ny * ny + nz * nz), eps)
    nx *= inv_len
    ny *= inv_len
    nz *= inv_len

    rgb = np.stack([nx * half + half, ny * half + half, nz * half + half], axis=-1)
    return np.clip(np.rint(rgb * byte_max), 0.0, byte_max).astype(np.uint8)


def _blend_color_ramp(field: np.ndarray, low_rgb: Sequence[float], mid_rgb: Sequence[float], high_rgb: Sequence[float], c: Mapping[str, Any]) -> np.ndarray:
    half = float(c["half"])
    two_f = float(c["two_f"])
    c_low = np.array(low_rgb, dtype=np.float64)[None, None, :]
    c_mid = np.array(mid_rgb, dtype=np.float64)[None, None, :]
    c_high = np.array(high_rgb, dtype=np.float64)[None, None, :]
    t_lo = np.clip(field * two_f, 0.0, 1.0)[:, :, None]
    t_hi = np.clip((field - half) * two_f, 0.0, 1.0)[:, :, None]
    lower = c_low * (1.0 - t_lo) + c_mid * t_lo
    upper = c_mid * (1.0 - t_hi) + c_high * t_hi
    return np.where(field[:, :, None] < half, lower, upper)


def _compute_shannon_entropy(img_u8: np.ndarray, bins: int, c: Mapping[str, Any]) -> float:
    eps = float(c["eps"])
    if img_u8.ndim == int(c["three"]):
        gray = (
            img_u8[:, :, 0].astype(np.float64) * float(c["luma_r"])
            + img_u8[:, :, 1].astype(np.float64) * float(c["luma_g"])
            + img_u8[:, :, -1].astype(np.float64) * float(c["luma_b"])
        )
    else:
        gray = img_u8.astype(np.float64)
    hist, _ = np.histogram(gray, bins=bins, range=(0.0, float(c["byte_max"]) + 1.0))
    probs = hist.astype(np.float64) / max(float(hist.sum()), eps)
    nz = probs[probs > 0.0]
    return float(-np.sum(nz * np.log2(nz)))


def _compute_seam_continuity(img_u8: np.ndarray, c: Mapping[str, Any]) -> float:
    byte_max = float(c["byte_max"])
    scale = float(c["score_scale"])
    half = float(c["half"])
    arr = img_u8.astype(np.float64)
    v_mae = float(np.mean(np.abs(arr[0] - arr[-1]))) / byte_max
    h_mae = float(np.mean(np.abs(arr[:, 0] - arr[:, -1]))) / byte_max
    seam_err = (v_mae + h_mae) * half
    return float(np.clip((1.0 - seam_err * float(c["four_f"])) * scale, 0.0, scale))


def _verify_normal_map_metrics(norm_u8: np.ndarray, c: Mapping[str, Any]) -> Dict[str, float]:
    byte_max = float(c["byte_max"])
    two_f = float(c["two_f"])
    scale = float(c["score_scale"])
    r4 = int(c["round_4"])
    r2 = int(c["round_2"])
    ix = int(c["idx_x"])
    iy = int(c["idx_y"])
    iz = int(c["idx_z"])

    decoded = (norm_u8.astype(np.float64) / byte_max) * two_f - 1.0
    lengths = np.linalg.norm(decoded, axis=-1)
    unit_err = float(np.mean(np.abs(lengths - 1.0)))
    fidelity = float(np.clip((1.0 - unit_err * float(c["ten_f"])) * scale, 0.0, scale))
    pos_z_ratio = float(np.mean(decoded[:, :, iz] > 0.0)) * scale
    return {
        "mean_r_u8": round(float(np.mean(norm_u8[:, :, ix])), r2),
        "mean_g_u8": round(float(np.mean(norm_u8[:, :, iy])), r2),
        "mean_b_u8": round(float(np.mean(norm_u8[:, :, iz])), r2),
        "unit_length_mean": round(float(np.mean(lengths)), r4),
        "unit_vector_fidelity_0_100": round(fidelity, r2),
        "positive_z_hemisphere_pct": round(pos_z_ratio, r2),
    }


def _save_png(arr_u8: np.ndarray, path: Path, compress_level: int) -> int:
    mode = "RGB" if arr_u8.ndim == (1 + 1 + 1) else "L"
    img = Image.fromarray(arr_u8, mode=mode)
    img.save(path, format="PNG", optimize=True, compress_level=compress_level)
    return int(path.stat().st_size)


def forge_pbr_textures(
    repo_root: Path,
    cell: Mapping[str, Any],
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Generate all 7 procedural 256x256 tileable PBR PNG textures and verify deterministic quality metrics."""
    axes = cell["axes"]
    c = cell["constants"]
    tp = cell["texture_profile"]
    size = int(axes["texture_resolution"])
    compress = int(axes["png_compress_level"])
    byte_max = float(c["byte_max"])
    half = float(c["half"])
    r2 = int(c["round_2"])
    r4 = int(c["round_4"])

    tex_dir = repo_root / str(cell["outputs"]["textures_dir"])
    tex_dir.mkdir(parents=True, exist_ok=True)

    # 1. Stone heightfield + Albedo + Normal + Roughness + AO
    stone_fbm = _periodic_fbm(size, tp["octaves"], int(tp["seed_stone"]), c)
    _, stone_vor_edge = _periodic_voronoi(size, int(tp["stone_voronoi_cells"]), int(tp["seed_stone"]) + 1, c)
    vmix = float(tp["stone_voronoi_mix"])
    stone_height = np.clip(stone_fbm * (1.0 - vmix) + stone_vor_edge * vmix, 0.0, 1.0)

    stone_rgb_f = _blend_color_ramp(
        stone_height,
        tp["stone_dark_rgb"],
        tp["stone_mid_rgb"],
        tp["stone_light_rgb"],
        c,
    )
    lichen_noise = _periodic_fbm(size, tp["octaves"], int(tp["seed_stone"]) + int(c["seven"]), c)
    lichen_mask = np.clip(
        (lichen_noise - float(tp["stone_lichen_thresh"])) / max(1.0 - float(tp["stone_lichen_thresh"]), float(c["eps"])),
        0.0,
        1.0,
    )[:, :, None] * float(tp["stone_lichen_mix"])
    lichen_col = np.array(tp["stone_lichen_rgb"], dtype=np.float64)[None, None, :]
    stone_albedo_f = np.clip(stone_rgb_f * (1.0 - lichen_mask) + lichen_col * lichen_mask, 0.0, 1.0)
    stone_albedo_u8 = np.rint(stone_albedo_f * byte_max).astype(np.uint8)

    stone_normal_u8 = _sobel_tangent_normal_map(stone_height, float(axes["stone_normal_strength"]), tp, c)

    rough_lo = float(tp["stone_roughness_min"])
    rough_hi = float(tp["stone_roughness_max"])
    micro_grain = _periodic_fbm(size, tp["octaves"], int(tp["seed_stone"]) + int(c["twelve"]), c)
    rough_raw = (1.0 - stone_height) * half + (1.0 - stone_vor_edge) * float(c["quarter"]) + micro_grain * float(c["quarter"])
    r_min = float(np.min(rough_raw))
    r_max = float(np.max(rough_raw))
    rough_norm = (rough_raw - r_min) / max(r_max - r_min, float(c["eps"]))
    stone_rough_f = np.clip(rough_lo + rough_norm * (rough_hi - rough_lo), rough_lo, rough_hi)
    stone_rough_u8 = np.rint(stone_rough_f * byte_max).astype(np.uint8)

    blurred_h = _periodic_box_blur(stone_height, int(tp["stone_ao_blur_radius"]), c)
    cavity = np.clip(half + (stone_height - blurred_h) * float(c["three_f"]) + stone_vor_edge * float(c["quarter"]), 0.0, 1.0)
    ao_lo = float(tp["stone_ao_min"])
    ao_hi = float(tp["stone_ao_max"])
    stone_ao_f = np.clip(ao_lo + cavity * (ao_hi - ao_lo), ao_lo, ao_hi)
    stone_ao_u8 = np.rint(stone_ao_f * byte_max).astype(np.uint8)

    # 2. Water Caustics Albedo + Water Normal
    water_fbm = _periodic_fbm(size, tp["octaves"], int(tp["seed_water"]), c)
    wf1, w_edge = _periodic_voronoi(size, int(tp["water_voronoi_cells"]), int(tp["seed_water"]) + 1, c)
    caustic_ridge = np.power(np.clip(1.0 - w_edge, 0.0, 1.0), float(tp["water_caustic_power"]))
    water_height = np.clip(water_fbm * float(c["two_thirds"]) + (1.0 - wf1) * float(c["third"]), 0.0, 1.0)

    water_base = _blend_color_ramp(water_height, tp["water_deep_rgb"], tp["water_mid_rgb"], tp["water_caustic_rgb"], c)
    caustic_col = np.array(tp["water_caustic_rgb"], dtype=np.float64)[None, None, :]
    water_albedo_f = np.clip(water_base + caustic_col * caustic_ridge[:, :, None] * float(c["three_quarters"]), 0.0, 1.0)
    water_albedo_u8 = np.rint(water_albedo_f * byte_max).astype(np.uint8)
    water_normal_u8 = _sobel_tangent_normal_map(water_height, float(axes["water_normal_strength"]), tp, c)

    # 3. Moss Foliage Albedo
    moss_fbm = _periodic_fbm(size, tp["octaves"], int(tp["seed_moss"]), c)
    rng_tuft = np.random.default_rng(int(tp["seed_moss"]) + int(c["nine"]))
    moss_tuft = _periodic_value_noise(size, int(tp["moss_tuft_freq"]), rng_tuft, c)
    moss_field = np.clip(moss_fbm * float(c["two_thirds"]) + moss_tuft * float(c["third"]), 0.0, 1.0)
    moss_albedo_f = _blend_color_ramp(moss_field, tp["moss_dark_rgb"], tp["moss_mid_rgb"], tp["moss_tip_rgb"], c)
    moss_albedo_u8 = np.rint(moss_albedo_f * byte_max).astype(np.uint8)

    textures: Dict[str, np.ndarray] = {
        "stone_albedo.png": stone_albedo_u8,
        "stone_normal.png": stone_normal_u8,
        "stone_roughness.png": stone_rough_u8,
        "stone_ao.png": stone_ao_u8,
        "water_caustics_albedo.png": water_albedo_u8,
        "water_normal.png": water_normal_u8,
        "moss_foliage_albedo.png": moss_albedo_u8,
    }

    bins = int(tp["entropy_bins"])
    report: Dict[str, Any] = {"resolution": size, "maps": {}, "total_bytes": 0}
    for fname, arr in textures.items():
        fpath = tex_dir / fname
        fbytes = _save_png(arr, fpath, compress)
        report["total_bytes"] += fbytes
        entropy = _compute_shannon_entropy(arr, bins, c)
        seam_cont = _compute_seam_continuity(arr, c)
        entry: Dict[str, Any] = {
            "path": str(fpath),
            "bytes": fbytes,
            "width": int(arr.shape[1]),
            "height": int(arr.shape[0]),
            "shannon_entropy_bits": round(entropy, r4),
            "seam_continuity_0_100": round(seam_cont, r2),
        }
        if "normal" in fname:
            entry["normal_metrics"] = _verify_normal_map_metrics(arr, c)
        if "roughness" in fname:
            rf = arr.astype(np.float64) / byte_max
            blur_rf = _periodic_box_blur(rf, int(c["two"]), c)
            micro_contrast = float(np.std(rf - blur_rf))
            global_std = float(np.std(rf))
            entry["roughness_micro_contrast"] = round(micro_contrast, r4)
            entry["roughness_global_std"] = round(global_std, r4)
            entry["roughness_dynamic_range"] = round(float(np.max(rf) - np.min(rf)), r4)
        report["maps"][fname] = entry

    return textures, report
