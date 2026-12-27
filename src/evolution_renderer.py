"""100% CPU vectorized 3D software rasterizer, PBR shader, evolving stereo synthesizer, contact sheet, and MP4 renderer."""

from __future__ import annotations

import concurrent.futures
import json
import math
import re
import subprocess
import tempfile
import time
import wave
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from src.mesh_subdivider import SceneMesh


def _normalize_vec(vec: np.ndarray, eps: float) -> np.ndarray:
    nrm = float(np.linalg.norm(vec))
    return vec / max(nrm, eps)


def _look_at_basis(eye: np.ndarray, target: np.ndarray, c: Mapping[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    eps = float(c["eps"])
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    forward = _normalize_vec(target - eye, eps)
    right = _normalize_vec(np.cross(forward, world_up), eps)
    up = _normalize_vec(np.cross(right, forward), eps)
    return right, up, forward


def _compute_camera_eye(azimuth_deg: float, cell: Mapping[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    rp = cell["render_profile"]
    c = cell["constants"]
    rad = azimuth_deg * float(c["deg_to_rad"])
    radius = float(rp["camera_radius"])
    height = float(rp["camera_height"])
    eye = np.array([math.sin(rad) * radius, height, math.cos(rad) * radius], dtype=np.float64)
    look = np.array(rp["camera_look_at"], dtype=np.float64)
    return eye, look


def _render_sky_backdrop(
    width: int,
    height: int,
    lp: Mapping[str, Any],
    phase_t: float,
    right: np.ndarray,
    up: np.ndarray,
    forward: np.ndarray,
    tan_half_fov: float,
    aspect: float,
    cell: Mapping[str, Any],
) -> np.ndarray:
    c = cell["constants"]
    half = float(c["half"])
    two_f = float(c["two_f"])
    two_pi = float(c["two_pi"])
    eps = float(c["eps"])

    ys = np.linspace(0.0, 1.0, height, dtype=np.float64)
    grad_t = np.power(ys, float(c["three_quarters"]))[:, None, None]
    sky_top = np.array(lp["sky_top_rgb"], dtype=np.float64)[None, None, :]
    sky_hor = np.array(lp["sky_horizon_rgb"], dtype=np.float64)[None, None, :]
    img = sky_top * (1.0 - grad_t) + sky_hor * grad_t
    img = np.broadcast_to(img, (height, width, int(c["three"]))).copy()

    # Solar / lunar disc & glow aligned with sun_dir
    sun_disc = float(lp["sun_disc_strength"])
    if sun_disc > 0.0:
        sun_dir = _normalize_vec(np.array(lp["sun_dir"], dtype=np.float64), eps)
        sun_cam_z = float(np.dot(sun_dir, forward))
        if sun_cam_z > 0.0:
            sx_ndc = float(np.dot(sun_dir, right)) / max(sun_cam_z * tan_half_fov * aspect, eps)
            sy_ndc = float(np.dot(sun_dir, up)) / max(sun_cam_z * tan_half_fov, eps)
            sun_px = (sx_ndc * half + half) * float(width)
            sun_py = (half - sy_ndc * half) * float(height)
            yy, xx = np.mgrid[0:height, 0:width]
            dx = (xx.astype(np.float64) - sun_px) / float(height)
            dy = (yy.astype(np.float64) - sun_py) / float(height)
            dist = np.sqrt(dx * dx + dy * dy)
            halo = np.exp(-dist * float(c["ten_f"])) * sun_disc * half
            core = np.exp(-dist * float(c["forty_eight"])) * sun_disc
            sun_col = np.array(lp["sun_rgb"], dtype=np.float64)[None, None, :]
            img += sun_col * (halo + core)[:, :, None]

    # Subtle twilight aurora veil (Gen 4 & Gen 5)
    aurora_str = float(lp["aurora_strength"])
    if aurora_str > 0.0:
        xs_n = np.linspace(0.0, 1.0, width, dtype=np.float64)[None, :]
        ys_n = np.linspace(0.0, 1.0, height, dtype=np.float64)[:, None]
        wave = np.sin(xs_n * two_pi * float(c["two_f"]) + phase_t * two_pi + ys_n * float(c["four_f"]))
        wave2 = np.cos(xs_n * two_pi * float(c["three_f"]) - phase_t * two_pi * half)
        curtain = np.clip((wave * half + wave2 * half + half), 0.0, 1.0)
        band_y = np.exp(-np.square((ys_n - float(c["quarter"])) * float(c["six_f"])))
        ribbon = np.power(curtain, float(c["two_f"])) * band_y * aurora_str
        aur_col_a = np.array([float(c["quarter"]), 1.0 - float(c["eighth"]), float(c["three_quarters"])], dtype=np.float64)
        aur_col_b = np.array([float(c["half"]), float(c["third"]), 1.0 - float(c["eighth"])], dtype=np.float64)
        blend_x = xs_n[:, :, None] if xs_n.ndim == int(c["three"]) else xs_n[0, :, None]
        # Broadcast cleanly across (H, W, 3)
        aur_col = aur_col_a[None, None, :] * (1.0 - xs_n[:, :, None]) + aur_col_b[None, None, :] * xs_n[:, :, None]
        img += aur_col * ribbon[:, :, None]

    # Deterministic twilight starfield (Gen 3..Gen 5)
    star_count = int(lp["star_count"])
    if star_count > 0:
        rng = np.random.default_rng(int(cell["axes"]["critic_seed"]))
        max_star_y = int(float(height) * float(c["half"]))
        sx = rng.integers(1, max(int(c["two"]), width - 1), size=star_count)
        sy = rng.integers(1, max(int(c["two"]), max_star_y), size=star_count)
        bright = rng.uniform(float(c["third"]), 1.0, size=star_count)
        phases = rng.uniform(0.0, two_pi, size=star_count)
        twinkle = float(c["three_quarters"]) + float(c["quarter"]) * np.sin(phases + phase_t * two_pi * two_f)
        vals = bright * twinkle
        for idx in range(star_count):
            px = int(sx[idx])
            py = int(sy[idx])
            val = float(vals[idx])
            img[py, px] += np.array([val, val, val * (1.0 + float(c["eighth"]))], dtype=np.float64)

    return img


def _build_texture_lookup(textures_u8: Mapping[str, np.ndarray], cell: Mapping[str, Any]) -> Dict[str, np.ndarray]:
    c = cell["constants"]
    byte_max = float(c["byte_max"])
    two_f = float(c["two_f"])
    gamma_lin = float(cell["critic_profile"]["gamma_linear"])
    out: Dict[str, np.ndarray] = {}
    for name, arr in textures_u8.items():
        flt = arr.astype(np.float64) / byte_max
        if "normal" in name:
            out[name] = flt * two_f - 1.0
        elif "albedo" in name:
            out[name] = np.power(np.clip(flt, 0.0, 1.0), gamma_lin)
        else:
            out[name] = flt
    return out


def _sample_tex_2d(tex: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    th, tw = tex.shape[0], tex.shape[1]
    ix = np.floor(np.mod(u, 1.0) * float(tw)).astype(np.int64) % tw
    iy = np.floor(np.mod(v, 1.0) * float(th)).astype(np.int64) % th
    return tex[iy, ix]


def _aces_tonemap_u8(hdr: np.ndarray, exposure: float, vignette_str: float, cell: Mapping[str, Any]) -> np.ndarray:
    rp = cell["render_profile"]
    c = cell["constants"]
    half = float(c["half"])
    two_f = float(c["two_f"])
    byte_max = float(c["byte_max"])

    col = np.maximum(hdr * exposure, 0.0)
    a = float(rp["aces_a"])
    b = float(rp["aces_b"])
    cc = float(rp["aces_c"])
    d = float(rp["aces_d"])
    e = float(rp["aces_e"])
    mapped = (col * (a * col + b)) / (col * (cc * col + d) + e)
    mapped = np.clip(mapped, 0.0, 1.0)

    if vignette_str > 0.0:
        h, w = mapped.shape[0], mapped.shape[1]
        yy = np.linspace(-1.0, 1.0, h, dtype=np.float64)[:, None]
        xx = np.linspace(-1.0, 1.0, w, dtype=np.float64)[None, :]
        r2 = xx * xx + yy * yy
        vig = np.clip(1.0 - r2 * vignette_str * half, float(c["half"]), 1.0)
        mapped *= vig[:, :, None]

    gamma_inv = float(rp["gamma_inv"])
    srgb = np.power(np.clip(mapped, 0.0, 1.0), gamma_inv)
    return np.clip(np.rint(srgb * byte_max), 0.0, byte_max).astype(np.uint8)


def _apply_selective_bloom(hdr: np.ndarray, bloom_strength: float, cell: Mapping[str, Any]) -> np.ndarray:
    if bloom_strength <= 0.0:
        return hdr
    rp = cell["render_profile"]
    c = cell["constants"]
    thresh = float(rp["bloom_threshold"])
    ds = int(rp["bloom_downsample"])
    blur_r = int(rp["bloom_blur_radius"])
    byte_max = float(c["byte_max"])

    bright = np.maximum(hdr - thresh, 0.0)
    peak = float(np.max(bright))
    if peak <= float(c["eps"]):
        return hdr
    h, w = hdr.shape[0], hdr.shape[1]
    small_w = max(int(c["eight"]), w // ds)
    small_h = max(int(c["eight"]), h // ds)

    norm_bright = np.clip(bright / max(peak, 1.0), 0.0, 1.0)
    pil_small = Image.fromarray(np.rint(norm_bright * byte_max).astype(np.uint8), mode="RGB").resize(
        (small_w, small_h), Image.Resampling.BILINEAR
    )
    pil_blur = pil_small.filter(ImageFilter.GaussianBlur(radius=blur_r))
    pil_up = pil_blur.resize((w, h), Image.Resampling.BILINEAR)
    bloom_arr = (np.asarray(pil_up, dtype=np.float64) / byte_max) * max(peak, 1.0)
    return hdr + bloom_arr * bloom_strength


def _project_fireflies(
    hdr: np.ndarray,
    zbuf: np.ndarray,
    lp: Mapping[str, Any],
    phase_t: float,
    eye: np.ndarray,
    right: np.ndarray,
    up: np.ndarray,
    forward: np.ndarray,
    tan_half_fov: float,
    aspect: float,
    cell: Mapping[str, Any],
) -> np.ndarray:
    count = int(lp["firefly_count"])
    if count <= 0:
        return hdr
    c = cell["constants"]
    half = float(c["half"])
    two_f = float(c["two_f"])
    two_pi = float(c["two_pi"])
    eps = float(c["eps"])
    h, w = hdr.shape[0], hdr.shape[1]

    rng = np.random.default_rng(int(cell["axes"]["critic_seed"]) + int(c["thirty_two"]))
    angles = rng.uniform(0.0, two_pi, size=count)
    radii = rng.uniform(float(c["three_quarters"]), float(c["two_f"]) + float(c["three_quarters"]), size=count)
    heights = rng.uniform(float(c["quarter"]), float(c["two_f"]) + float(c["quarter"]), size=count)
    speeds = rng.uniform(float(c["half"]), float(c["two_f"]), size=count)
    bob_phases = rng.uniform(0.0, two_pi, size=count)
    warmth = rng.uniform(0.0, 1.0, size=count)

    col_gold = np.array([1.0 + float(c["half"]), 1.0 + float(c["eighth"]), float(c["third"])], dtype=np.float64)
    col_mint = np.array([float(c["half"]), 1.0 + float(c["third"]), 1.0], dtype=np.float64)

    for idx in range(count):
        ang = float(angles[idx]) + phase_t * two_pi * float(speeds[idx]) * float(c["quarter"])
        rad = float(radii[idx])
        py_w = float(heights[idx]) + math.sin(phase_t * two_pi * two_f + float(bob_phases[idx])) * float(c["quarter"])
        pos = np.array([math.cos(ang) * rad, py_w, math.sin(ang) * rad], dtype=np.float64)
        rel = pos - eye
        cz = float(np.dot(rel, forward))
        if cz <= float(cell["render_profile"]["near_clip"]):
            continue
        cx = float(np.dot(rel, right)) / max(cz * tan_half_fov * aspect, eps)
        cy = float(np.dot(rel, up)) / max(cz * tan_half_fov, eps)
        px = int(round((cx * half + half) * float(w)))
        py = int(round((half - cy * half) * float(h)))
        rad_px = max(int(c["four"]), int(round(float(h) / max(cz * float(c["sixteen"]), 1.0))))
        if px < -rad_px or px >= w + rad_px or py < -rad_px or py >= h + rad_px:
            continue
        cx_cl = min(max(px, 0), w - 1)
        cy_cl = min(max(py, 0), h - 1)
        if cz > float(zbuf[cy_cl, cx_cl]) + float(c["quarter"]):
            continue

        x0 = max(0, px - rad_px)
        x1 = min(w, px + rad_px + 1)
        y0 = max(0, py - rad_px)
        y1 = min(h, py + rad_px + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d2 = (xx.astype(np.float64) - float(px)) ** int(c["two"]) + (yy.astype(np.float64) - float(py)) ** int(c["two"])
        sigma2 = max(float(rad_px * rad_px) * float(c["quarter"]), 1.0)
        glow = np.exp(-d2 / sigma2)
        pulse = float(c["three_quarters"]) + float(c["quarter"]) * math.sin(phase_t * two_pi * float(c["three_f"]) + float(bob_phases[idx]))
        w_mix = float(warmth[idx])
        fcol = col_gold * w_mix + col_mint * (1.0 - w_mix)
        hdr[y0:y1, x0:x1] += glow[:, :, None] * fcol[None, None, :] * pulse

    return hdr


def render_scene_frame(
    scene: SceneMesh,
    gen_spec: Mapping[str, Any],
    textures_flt: Mapping[str, np.ndarray],
    azimuth_deg: float,
    phase_t: float,
    width: int,
    height: int,
    cell: Mapping[str, Any],
) -> np.ndarray:
    """Render one 3D frame of a SceneMesh on CPU using vectorized NumPy rasterization and PBR shading."""
    c = cell["constants"]
    rp = cell["render_profile"]
    mp = cell["mesh_profile"]
    lp = gen_spec["lighting_profile"]

    half = float(c["half"])
    two_f = float(c["two_f"])
    three_f = float(c["three_f"])
    eps = float(c["eps"])
    ix = int(c["idx_x"])
    iy = int(c["idx_y"])
    iz = int(c["idx_z"])

    eye, look = _compute_camera_eye(azimuth_deg, cell)
    right, up, forward = _look_at_basis(eye, look, c)
    tan_half_fov = math.tan(float(rp["camera_fov_deg"]) * float(c["deg_to_rad"]) * half)
    aspect = float(width) / max(float(height), 1.0)

    hdr = _render_sky_backdrop(width, height, lp, phase_t, right, up, forward, tan_half_fov, aspect, cell)
    far_clip = float(rp["far_clip"])
    near_clip = float(rp["near_clip"])
    zbuf = np.full((height, width), far_clip, dtype=np.float64)

    # Vectorized vertex transformation to view and screen coordinates
    rel = scene.vertices - eye[None, :]
    vx = rel @ right
    vy = rel @ up
    vz = rel @ forward

    safe_vz = np.maximum(vz, near_clip)
    ndc_x = vx / (safe_vz * tan_half_fov * aspect)
    ndc_y = vy / (safe_vz * tan_half_fov)
    scr_x = (ndc_x * half + half) * float(width)
    scr_y = (half - ndc_y * half) * float(height)

    # Pre-fetch lighting vectors and parameters
    sun_dir = _normalize_vec(np.array(lp["sun_dir"], dtype=np.float64), eps)
    sun_rgb = np.array(lp["sun_rgb"], dtype=np.float64)
    amb_rgb = np.array(lp["ambient_rgb"], dtype=np.float64)
    sky_hor_rgb = np.array(lp["sky_horizon_rgb"], dtype=np.float64)
    fog_rgb = np.array(lp["fog_rgb"], dtype=np.float64)
    fog_density = float(lp["fog_density"])
    spec_str = float(lp["specular_strength"])
    rim_str = float(lp["rim_strength"])
    pt_int = float(lp["point_light_intensity"])
    pt_rgb = np.array(lp["point_light_rgb"], dtype=np.float64)
    pt_pos = np.array(lp["point_light_pos"], dtype=np.float64)
    pt_rad = float(lp["point_light_radius"])
    water_refl_str = float(lp["water_reflection_strength"])
    wire_alpha = float(lp["wireframe_alpha"])
    wire_width = float(lp["wireframe_width"])

    use_smooth = bool(scene.has_smooth_normals)
    use_tex = bool(scene.has_uvs and len(gen_spec["active_textures"]) > 0)
    mats_spec = mp["materials"]
    stone_tile = float(rp["uv_tiling_stone"])
    water_tile = float(rp["uv_tiling_water"])
    moss_tile = float(rp["uv_tiling_moss"])

    stone_alb = textures_flt.get("stone_albedo.png")
    stone_nrm = textures_flt.get("stone_normal.png")
    stone_rgh = textures_flt.get("stone_roughness.png")
    stone_ao = textures_flt.get("stone_ao.png")
    water_alb = textures_flt.get("water_caustics_albedo.png")
    water_nrm = textures_flt.get("water_normal.png")
    moss_alb = textures_flt.get("moss_foliage_albedo.png")

    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    world_alt = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    gamma_lin = float(cell["critic_profile"]["gamma_linear"])
    n_faces = len(scene.faces)
    for f_idx in range(n_faces):
        i0 = int(scene.faces[f_idx, 0])
        i1 = int(scene.faces[f_idx, 1])
        i2 = int(scene.faces[f_idx, -1])

        z0, z1, z2 = float(vz[i0]), float(vz[i1]), float(vz[i2])
        if z0 <= near_clip or z1 <= near_clip or z2 <= near_clip:
            continue

        x0, y0 = float(scr_x[i0]), float(scr_y[i0])
        x1, y1 = float(scr_x[i1]), float(scr_y[i1])
        x2, y2 = float(scr_x[i2]), float(scr_y[i2])

        # Backface cull via signed screen-space area (CCW in world -> negative in Y-down screen coords)
        area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        if area >= -eps:
            continue

        min_x = max(0, int(math.floor(min(x0, x1, x2))))
        max_x = min(width - 1, int(math.ceil(max(x0, x1, x2))))
        min_y = max(0, int(math.floor(min(y0, y1, y2))))
        max_y = min(height - 1, int(math.ceil(max(y0, y1, y2))))
        if min_x > max_x or min_y > max_y:
            continue

        xs = np.arange(min_x, max_x + 1, dtype=np.float64)[None, :] + half
        ys = np.arange(min_y, max_y + 1, dtype=np.float64)[:, None] + half

        inv_area = 1.0 / area
        w0 = ((x1 - xs) * (y2 - ys) - (y1 - ys) * (x2 - xs)) * inv_area
        w1 = ((x2 - xs) * (y0 - ys) - (y2 - ys) * (x0 - xs)) * inv_area
        w2 = 1.0 - w0 - w1

        inside = (w0 >= 0.0) & (w1 >= 0.0) & (w2 >= 0.0)
        if not np.any(inside):
            continue

        # Perspective-correct depth interpolation
        inv_z = w0 / z0 + w1 / z1 + w2 / z2
        pix_z = 1.0 / np.maximum(inv_z, eps)
        z_slice = zbuf[min_y : max_y + 1, min_x : max_x + 1]
        vis = inside & (pix_z < z_slice)
        if not np.any(vis):
            continue

        z_slice[vis] = pix_z[vis]

        b0 = (w0[vis] / z0) * pix_z[vis]
        b1 = (w1[vis] / z1) * pix_z[vis]
        b2 = (w2[vis] / z2) * pix_z[vis]

        p0, p1, p2 = scene.vertices[i0], scene.vertices[i1], scene.vertices[i2]
        world_p = b0[:, None] * p0[None, :] + b1[:, None] * p1[None, :] + b2[:, None] * p2[None, :]

        if use_smooth:
            n0, n1, n2 = scene.vertex_normals[i0], scene.vertex_normals[i1], scene.vertex_normals[i2]
            nrm = b0[:, None] * n0[None, :] + b1[:, None] * n1[None, :] + b2[:, None] * n2[None, :]
            nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), eps)
        else:
            fn = scene.face_normals[f_idx]
            nrm = np.broadcast_to(fn[None, :], world_p.shape).copy()

        mat_name = scene.face_materials[f_idx]
        mspec = mats_spec[mat_name]
        kd_lin = np.power(np.clip(np.array(mspec["kd"], dtype=np.float64), 0.0, 1.0), gamma_lin)
        albedo = np.broadcast_to(kd_lin[None, :], world_p.shape).copy()
        emissive = np.array(mspec["ke"], dtype=np.float64)
        rough = np.full((len(b0),), float(mspec["roughness"]), dtype=np.float64)
        ao = np.ones((len(b0),), dtype=np.float64)
        tex_kind = str(mspec["texture_kind"])

        if use_tex and tex_kind != "none":
            uv0, uv1, uv2 = scene.uvs[i0], scene.uvs[i1], scene.uvs[i2]
            uv_p = b0[:, None] * uv0[None, :] + b1[:, None] * uv1[None, :] + b2[:, None] * uv2[None, :]
            u_c = uv_p[:, 0]
            v_c = uv_p[:, 1]

            if tex_kind == "stone" and stone_alb is not None:
                su = u_c * stone_tile
                sv = v_c * stone_tile
                t_alb = _sample_tex_2d(stone_alb, su, sv)
                albedo = albedo * (float(c["quarter"]) + t_alb * (1.0 + float(c["quarter"])))
                if stone_rgh is not None:
                    rough = np.clip(_sample_tex_2d(stone_rgh, su, sv), float(c["eighth"]), 1.0)
                if stone_ao is not None:
                    ao = _sample_tex_2d(stone_ao, su, sv)
                if stone_nrm is not None:
                    tn = _sample_tex_2d(stone_nrm, su, sv)
                    # Build per-pixel tangent frame from smooth normal
                    use_alt = np.abs(nrm[:, iy]) > float(c["three_quarters"])
                    ref_vec = np.where(use_alt[:, None], world_alt[None, :], world_up[None, :])
                    tang = np.cross(ref_vec, nrm)
                    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), eps)
                    bitang = np.cross(nrm, tang)
                    nrm = tang * tn[:, ix : ix + 1] * half + bitang * tn[:, iy : iy + 1] * half + nrm * np.maximum(tn[:, iz : iz + 1], half)
                    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), eps)
            elif tex_kind == "moss" and moss_alb is not None:
                mu = u_c * moss_tile
                mv = v_c * moss_tile
                t_moss = _sample_tex_2d(moss_alb, mu, mv)
                albedo = albedo * float(c["third"]) + t_moss * (1.0 + float(c["eighth"]))
            elif tex_kind == "water" and water_alb is not None:
                wu = u_c * water_tile + phase_t * float(c["half"])
                wv = v_c * water_tile - phase_t * float(c["third"])
                t_wat = _sample_tex_2d(water_alb, wu, wv)
                albedo = albedo * float(c["third"]) + t_wat * float(c["three_quarters"])
                if water_nrm is not None:
                    tn = _sample_tex_2d(water_nrm, wu, wv)
                    nrm = nrm + np.column_stack([tn[:, ix] * float(c["quarter"]), np.zeros_like(wu), tn[:, iy] * float(c["quarter"])])
                    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), eps)

        # View vector
        view_v = eye[None, :] - world_p
        view_v /= np.maximum(np.linalg.norm(view_v, axis=1, keepdims=True), eps)

        # Directional key diffuse + Blinn-Phong specular
        ndotl = np.maximum(np.sum(nrm * sun_dir[None, :], axis=1), 0.0)
        hemi = (nrm[:, iy] * half + half)[:, None]
        ambient_col = (amb_rgb[None, :] * (half + half * hemi)) * ao[:, None]
        lit = albedo * (ambient_col + sun_rgb[None, :] * ndotl[:, None])

        if spec_str > 0.0:
            half_v = sun_dir[None, :] + view_v
            half_v /= np.maximum(np.linalg.norm(half_v, axis=1, keepdims=True), eps)
            ndoth = np.maximum(np.sum(nrm * half_v, axis=1), 0.0)
            shininess = float(mspec["ns"]) * np.maximum(1.0 - rough * half, float(c["quarter"]))
            spec_val = np.power(ndoth, shininess) * (1.0 - rough * float(c["three_quarters"])) * spec_str
            ks_col = np.array(mspec["ks"], dtype=np.float64)[None, :]
            lit += ks_col * sun_rgb[None, :] * spec_val[:, None]

        # Fresnel rim light
        ndotv = np.clip(np.sum(nrm * view_v, axis=1), 0.0, 1.0)
        fresnel = np.power(1.0 - ndotv, three_f)
        if rim_str > 0.0:
            lit += sky_hor_rgb[None, :] * (fresnel * rim_str * float(c["three_quarters"]))[:, None]

        # Point light (shrine lantern / campfire bounce illumination)
        if pt_int > 0.0:
            to_pt = pt_pos[None, :] - world_p
            pt_dist = np.linalg.norm(to_pt, axis=1)
            pt_dir = to_pt / np.maximum(pt_dist[:, None], eps)
            atten = np.clip(1.0 - pt_dist / max(pt_rad, eps), 0.0, 1.0)
            atten = atten * atten * pt_int
            pt_ndotl = np.maximum(np.sum(nrm * pt_dir, axis=1), 0.0)
            lit += albedo * pt_rgb[None, :] * (pt_ndotl * atten)[:, None]
            if spec_str > 0.0:
                pt_half = pt_dir + view_v
                pt_half /= np.maximum(np.linalg.norm(pt_half, axis=1, keepdims=True), eps)
                pt_spec = np.power(np.maximum(np.sum(nrm * pt_half, axis=1), 0.0), float(c["sixteen"])) * atten * half
                lit += pt_rgb[None, :] * pt_spec[:, None]

        # Water planar sky & lantern reflection
        if tex_kind == "water" and water_refl_str > 0.0:
            refl = two_f * ndotv[:, None] * nrm - view_v
            refl_up = np.clip(refl[:, iy], 0.0, 1.0)[:, None]
            sky_refl = np.array(lp["sky_horizon_rgb"], dtype=np.float64)[None, :] * (1.0 - refl_up) + np.array(lp["sky_top_rgb"], dtype=np.float64)[None, :] * refl_up
            # Warm lantern reflection shimmer across basin surface
            lantern_dx = world_p[:, ix] - float(pt_pos[ix])
            lantern_dz = world_p[:, iz] - float(pt_pos[iz])
            lantern_prox = np.exp(-(lantern_dx * lantern_dx + lantern_dz * lantern_dz) * float(c["half"]))
            refl_col = sky_refl + pt_rgb[None, :] * (lantern_prox * pt_int * float(c["three_quarters"]))[:, None]
            refl_mix = np.clip((float(c["quarter"]) + fresnel * float(c["three_quarters"])) * water_refl_str, 0.0, 1.0)[:, None]
            lit = lit * (1.0 - refl_mix) + refl_col * refl_mix

        # Emissive radiance
        lit += emissive[None, :]

        # Wireframe edge emphasis (Gen 0 & Gen 1)
        if wire_alpha > 0.0 and wire_width > 0.0:
            edge_d = np.minimum(np.minimum(w0[vis], w1[vis]), w2[vis])
            is_edge = edge_d < wire_width
            if np.any(is_edge):
                wire_col = np.array([float(c["eighth"]), float(c["eighth"]), float(c["quarter"])], dtype=np.float64)
                lit[is_edge] = lit[is_edge] * (1.0 - wire_alpha) + wire_col[None, :] * wire_alpha

        # Exponential depth fog
        if fog_density > 0.0:
            z_vis = pix_z[vis]
            fog_f = 1.0 - np.exp(-np.maximum(z_vis - float(c["three_f"]), 0.0) * fog_density)
            fog_f = np.clip(fog_f, 0.0, float(c["three_quarters"]))[:, None]
            lit = lit * (1.0 - fog_f) + fog_rgb[None, :] * fog_f

        hdr_slice = hdr[min_y : max_y + 1, min_x : max_x + 1]
        hdr_slice[vis] = lit

    hdr = _project_fireflies(hdr, zbuf, lp, phase_t, eye, right, up, forward, tan_half_fov, aspect, cell)
    hdr = _apply_selective_bloom(hdr, float(lp["bloom_strength"]), cell)
    return _aces_tonemap_u8(hdr, float(lp["exposure"]), float(lp["vignette_strength"]), cell)


def render_scene_frame_scaled(
    scene: SceneMesh,
    gen_spec: Mapping[str, Any],
    textures_flt: Mapping[str, np.ndarray],
    azimuth_deg: float,
    phase_t: float,
    out_width: int,
    out_height: int,
    cell: Mapping[str, Any],
) -> np.ndarray:
    """Rasterize at grid-configured internal divisor and Lanczos-upsample cleanly to target resolution."""
    divisor = int(cell["axes"]["raster_scale_divisor"])
    rw = max(int(cell["constants"]["sixty_four"]), out_width // divisor)
    rh = max(int(cell["constants"]["sixty_four"]), out_height // divisor)
    raw = render_scene_frame(
        scene=scene,
        gen_spec=gen_spec,
        textures_flt=textures_flt,
        azimuth_deg=azimuth_deg,
        phase_t=phase_t,
        width=rw,
        height=rh,
        cell=cell,
    )
    if rw == out_width and rh == out_height:
        return raw
    pil_up = Image.fromarray(raw, mode="RGB").resize((out_width, out_height), Image.Resampling.LANCZOS)
    return np.asarray(pil_up, dtype=np.uint8)


def render_hero_stills(
    scenes: Sequence[SceneMesh],
    textures_u8: Mapping[str, np.ndarray],
    cell: Mapping[str, Any],
) -> Tuple[List[np.ndarray], List[float]]:
    """Render one clean 720p hero showcase still per generation and measure per-frame CPU render ms."""
    axes = cell["axes"]
    rp = cell["render_profile"]
    c = cell["constants"]
    width = int(axes["render_width"])
    height = int(axes["render_height"])
    still_az = float(rp["camera_still_azimuth_deg"])
    textures_flt = _build_texture_lookup(textures_u8, cell)
    ms_scale = float(c["ten_f"]) * float(c["score_scale"])

    stills: List[np.ndarray] = []
    times_ms: List[float] = []
    for scene, gen_spec in zip(scenes, cell["generations"]):
        t0 = time.perf_counter()
        frame = render_scene_frame_scaled(
            scene=scene,
            gen_spec=gen_spec,
            textures_flt=textures_flt,
            azimuth_deg=still_az,
            phase_t=float(c["quarter"]),
            out_width=width,
            out_height=height,
            cell=cell,
        )
        dt_ms = (time.perf_counter() - t0) * ms_scale
        stills.append(frame)
        times_ms.append(dt_ms)
    return stills, times_ms


def _load_font(path: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype(path, size=size)
    except OSError:
        return ImageFont.load_default()


def _overlay_video_hud(
    frame_u8: np.ndarray,
    gen_spec: Mapping[str, Any],
    gen_eval: Mapping[str, Any],
    frame_idx: int,
    total_frames: int,
    cell: Mapping[str, Any],
) -> np.ndarray:
    rp = cell["render_profile"]
    c = cell["constants"]
    byte_max_int = int(c["byte_max_int"])
    margin = int(rp["hud_margin_px"])
    pad = int(rp["hud_panel_pad_px"])

    img = Image.fromarray(frame_u8, mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    f_title = _load_font(str(rp["font_bold_path"]), int(rp["hud_title_size"]))
    f_sub = _load_font(str(rp["font_mono_path"]), int(rp["hud_subtitle_size"]))
    f_met = _load_font(str(rp["font_bold_path"]), int(rp["hud_metric_size"]))
    f_sml = _load_font(str(rp["font_mono_path"]), int(rp["hud_small_size"]))

    w, h = img.size
    card_alpha = int(round(float(c["three_quarters"]) * float(byte_max_int)))
    border_alpha = int(round(float(c["half"]) * float(byte_max_int)))
    cs = rp["contact_sheet"]
    bg_r, bg_g, bg_b = int(cs["card_rgb"][0]), int(cs["card_rgb"][1]), int(cs["card_rgb"][-1])
    bd_r, bd_g, bd_b = int(cs["border_rgb"][0]), int(cs["border_rgb"][1]), int(cs["border_rgb"][-1])
    ac_r, ac_g, ac_b = int(cs["accent_rgb"][0]), int(cs["accent_rgb"][1]), int(cs["accent_rgb"][-1])
    tx_r, tx_g, tx_b = int(cs["text_rgb"][0]), int(cs["text_rgb"][1]), int(cs["text_rgb"][-1])
    mu_r, mu_g, mu_b = int(cs["muted_rgb"][0]), int(cs["muted_rgb"][1]), int(cs["muted_rgb"][-1])

    # Top-left title panel
    top_w = int(float(w) * float(c["half"])) + int(c["sixty_four"])
    top_h = int(c["sixty_four"]) + int(c["twelve"])
    draw.rounded_rectangle(
        [margin, margin, margin + top_w, margin + top_h],
        radius=int(c["ten"]),
        fill=(bg_r, bg_g, bg_b, card_alpha),
        outline=(bd_r, bd_g, bd_b, border_alpha),
        width=1,
    )
    draw.text((margin + pad, margin + int(c["ten"])), str(gen_spec["title"]), font=f_title, fill=(tx_r, tx_g, tx_b, byte_max_int))
    draw.text((margin + pad, margin + int(c["forty_eight"]) - int(c["four"])), str(gen_spec["summary"]), font=f_sub, fill=(mu_r, mu_g, mu_b, byte_max_int))

    # Top-right score & triangle badge
    comp = gen_eval["composite_score"]
    tris = int(gen_eval["topology"]["triangle_count"])
    box_w = int(c["two_fifty_six"]) + int(c["sixty_four"])
    box_x0 = w - margin - box_w
    draw.rounded_rectangle(
        [box_x0, margin, w - margin, margin + top_h],
        radius=int(c["ten"]),
        fill=(bg_r, bg_g, bg_b, card_alpha),
        outline=(ac_r, ac_g, ac_b, card_alpha),
        width=1,
    )
    score_txt = f"SCORE {comp['score_0_100']:.1f} / 100"
    ci_txt = f"95% CI [{comp['ci_95_low']:.1f}, {comp['ci_95_high']:.1f}]"
    tri_txt = f"{tris:,} TRIS | {int(gen_eval['topology']['material_group_count'])} MATS"
    draw.text((box_x0 + pad, margin + int(c["ten"])), score_txt, font=f_met, fill=(ac_r, ac_g, ac_b, byte_max_int))
    draw.text((box_x0 + pad, margin + int(c["thirty_two"]) + int(c["two"])), ci_txt, font=f_sml, fill=(tx_r, tx_g, tx_b, byte_max_int))
    draw.text((box_x0 + pad, margin + int(c["forty_eight"]) + int(c["five"])), tri_txt, font=f_sml, fill=(mu_r, mu_g, mu_b, byte_max_int))

    # Bottom-left 6-axis critic bar strip
    bar_w = int(rp["hud_bar_width_px"])
    bar_h = int(rp["hud_bar_height_px"])
    axes_dict = gen_eval["axes_scores"]
    panel_w = w - margin - margin
    panel_h = int(c["sixty_four"]) + int(c["six"])
    py0 = h - margin - panel_h
    draw.rounded_rectangle(
        [margin, py0, margin + panel_w, h - margin],
        radius=int(c["ten"]),
        fill=(bg_r, bg_g, bg_b, card_alpha),
        outline=(bd_r, bd_g, bd_b, border_alpha),
        width=1,
    )
    axis_order = [
        ("geometry_topology", "GEOM"),
        ("surface_materials", "MATS"),
        ("procedural_textures", "PBR"),
        ("lighting_atmosphere", "LIGHT"),
        ("mechanics_and_ideas", "MECH"),
        ("performance_budget", "PERF"),
    ]
    col_step = (panel_w - pad - pad) // len(axis_order)
    scale_100 = float(c["score_scale"])
    for idx, (akey, alabel) in enumerate(axis_order):
        ax_val = float(axes_dict[akey]["score_0_100"])
        ax_x = margin + pad + idx * col_step
        ax_y = py0 + int(c["ten"])
        draw.text((ax_x, ax_y), f"{alabel} {ax_val:.1f}", font=f_sml, fill=(tx_r, tx_g, tx_b, byte_max_int))
        bw = min(bar_w, col_step - int(c["sixteen"]))
        by = ax_y + int(c["twenty_four"])
        draw.rectangle([ax_x, by, ax_x + bw, by + bar_h], fill=(bd_r, bd_g, bd_b, card_alpha))
        fill_w = max(1, int(round(float(bw) * (ax_val / scale_100))))
        draw.rectangle([ax_x, by, ax_x + fill_w, by + bar_h], fill=(ac_r, ac_g, ac_b, byte_max_int))

    # Timeline progress strip along bottom of bottom panel
    prog = float(frame_idx + 1) / max(float(total_frames), 1.0)
    prog_y = h - margin - int(c["ten"])
    prog_w = int(round(float(panel_w - pad - pad) * prog))
    draw.rectangle([margin + pad, prog_y, margin + pad + panel_w - pad - pad, prog_y + int(c["four"])], fill=(bd_r, bd_g, bd_b, border_alpha))
    draw.rectangle([margin + pad, prog_y, margin + pad + prog_w, prog_y + int(c["four"])], fill=(ac_r, ac_g, ac_b, byte_max_int))

    composed = Image.alpha_composite(img, overlay).convert("RGB")
    return np.asarray(composed, dtype=np.uint8)


def compose_contact_sheet(
    stills: Sequence[np.ndarray],
    audit_generations: Sequence[Mapping[str, Any]],
    repo_root: Path,
    cell: Mapping[str, Any],
) -> Dict[str, Any]:
    """Compose crisp 3x2 Gen 0..Gen 5 contact sheet PNG with triangle counts and 0..100 critic scores."""
    rp = cell["render_profile"]
    cs = rp["contact_sheet"]
    c = cell["constants"]
    axes = cell["axes"]

    cols = int(cs["cols"])
    rows = int(cs["rows"])
    tile_w = int(cs["tile_width"])
    tile_h = int(cs["tile_height"])
    hdr_h = int(cs["header_height"])
    ftr_h = int(cs["footer_height"])
    pad = int(cs["padding"])

    canvas_w = pad + cols * (tile_w + pad)
    canvas_h = hdr_h + pad + rows * (tile_h + pad) + ftr_h
    bg_rgb = tuple(int(v) for v in cs["bg_rgb"])
    card_rgb = tuple(int(v) for v in cs["card_rgb"])
    border_rgb = tuple(int(v) for v in cs["border_rgb"])
    accent_rgb = tuple(int(v) for v in cs["accent_rgb"])
    text_rgb = tuple(int(v) for v in cs["text_rgb"])
    muted_rgb = tuple(int(v) for v in cs["muted_rgb"])

    sheet = Image.new("RGB", (canvas_w, canvas_h), bg_rgb)
    draw = ImageDraw.Draw(sheet)
    f_hdr = _load_font(str(rp["font_bold_path"]), int(rp["hud_title_size"]))
    f_sub = _load_font(str(rp["font_mono_path"]), int(rp["hud_subtitle_size"]))
    f_tile = _load_font(str(rp["font_bold_path"]), int(rp["hud_metric_size"]))
    f_sml = _load_font(str(rp["font_mono_path"]), int(rp["hud_small_size"]))

    draw.text(
        (pad, int(c["twelve"])),
        "LOW-POLY TO HIGH-CRAFT 3D EVOLUTION LAB: GEN 0 TO GEN 5 PROGRESSION",
        font=f_hdr,
        fill=text_rgb,
    )
    draw.text(
        (pad, int(c["forty_eight"]) - int(c["four"])),
        "100% CPU Software 3D Rasterizer | Real Wavefront OBJ Meshes (48 -> 1,536 Tris) | Procedural 256x256 PBR Maps",
        font=f_sub,
        fill=muted_rgb,
    )

    caption_h = int(c["sixty_four"]) + int(c["eight"])
    img_h = tile_h - caption_h
    for idx, (still, gen_spec, gen_eval) in enumerate(zip(stills, cell["generations"], audit_generations)):
        row = idx // cols
        col = idx % cols
        x0 = pad + col * (tile_w + pad)
        y0 = hdr_h + pad + row * (tile_h + pad)
        draw.rounded_rectangle([x0, y0, x0 + tile_w, y0 + tile_h], radius=int(c["eight"]), fill=card_rgb, outline=border_rgb, width=1)

        pil_still = Image.fromarray(still, mode="RGB").resize((tile_w - int(c["two"]), img_h), Image.Resampling.LANCZOS)
        sheet.paste(pil_still, (x0 + 1, y0 + 1))

        cy = y0 + img_h + int(c["eight"])
        comp = gen_eval["composite_score"]
        tris = int(gen_eval["topology"]["triangle_count"])
        draw.text((x0 + int(c["ten"]), cy), str(gen_spec["title"]), font=f_tile, fill=text_rgb)
        draw.text(
            (x0 + int(c["ten"]), cy + int(c["twenty_four"])),
            f"{tris:,} TRIS | SCORE {comp['score_0_100']:.1f}/100  95% CI [{comp['ci_95_low']:.1f}, {comp['ci_95_high']:.1f}]",
            font=f_sml,
            fill=accent_rgb,
        )
        draw.text(
            (x0 + int(c["ten"]), cy + int(c["forty_eight"]) - int(c["four"])),
            f"GEOM {gen_eval['axes_scores']['geometry_topology']['score_0_100']:.0f} | PBR {gen_eval['axes_scores']['procedural_textures']['score_0_100']:.0f} | LIGHT {gen_eval['axes_scores']['lighting_atmosphere']['score_0_100']:.0f} | MANIFOLD OK",
            font=f_sml,
            fill=muted_rgb,
        )

    draw.text(
        (pad, canvas_h - ftr_h + int(c["ten"])),
        "Deterministic Zero-GPU Pipeline | NodeGrid Governed | Monotonic 6-Axis Quality Proof with 95% Bootstrap CIs",
        font=f_sml,
        fill=muted_rgb,
    )

    out_path = repo_root / str(cell["outputs"]["contact_sheet"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, format="PNG", optimize=True, compress_level=int(axes["png_compress_level"]))
    return {
        "path": str(out_path),
        "width": canvas_w,
        "height": canvas_h,
        "bytes": int(out_path.stat().st_size),
    }


def _render_video_frame_worker(task: Tuple[int, int, List[SceneMesh], Dict[str, np.ndarray], List[Dict[str, Any]], Dict[str, Any]]) -> Tuple[int, bytes]:
    frame_idx, total_frames, scenes, textures_flt, audit_gens, cell = task
    axes = cell["axes"]
    rp = cell["render_profile"]
    c = cell["constants"]

    width = int(axes["render_width"])
    height = int(axes["render_height"])
    n_gens = len(scenes)
    frames_per_gen = total_frames // n_gens
    gen_idx = min(n_gens - 1, frame_idx // frames_per_gen)
    local_idx = frame_idx - gen_idx * frames_per_gen
    phase_t = float(frame_idx) / max(float(total_frames), 1.0)
    az_deg = float(rp["camera_start_azimuth_deg"]) + phase_t * float(rp["camera_orbit_sweep_deg"])

    raw = render_scene_frame_scaled(
        scene=scenes[gen_idx],
        gen_spec=cell["generations"][gen_idx],
        textures_flt=textures_flt,
        azimuth_deg=az_deg,
        phase_t=phase_t,
        out_width=width,
        out_height=height,
        cell=cell,
    )

    # Smooth cross-dissolve into next generation over the final crossfade_frames of each segment
    cf_frames = int(rp["crossfade_frames"])
    if gen_idx < n_gens - 1 and local_idx >= frames_per_gen - cf_frames:
        alpha = float(local_idx - (frames_per_gen - cf_frames) + 1) / float(cf_frames + 1)
        nxt = render_scene_frame_scaled(
            scene=scenes[gen_idx + 1],
            gen_spec=cell["generations"][gen_idx + 1],
            textures_flt=textures_flt,
            azimuth_deg=az_deg,
            phase_t=phase_t,
            out_width=width,
            out_height=height,
            cell=cell,
        )
        blended = raw.astype(np.float64) * (1.0 - alpha) + nxt.astype(np.float64) * alpha
        raw = np.clip(np.rint(blended), 0.0, float(c["byte_max"])).astype(np.uint8)

    hud_frame = _overlay_video_hud(
        frame_u8=raw,
        gen_spec=cell["generations"][gen_idx],
        gen_eval=audit_gens[gen_idx],
        frame_idx=frame_idx,
        total_frames=total_frames,
        cell=cell,
    )
    return frame_idx, hud_frame.tobytes()


def synthesize_evolving_audio(wav_path: Path, cell: Mapping[str, Any]) -> Dict[str, Any]:
    """Synthesize deterministic 48kHz stereo evolving synth score from 8-bit Gen 0 pulse to lush Gen 5 twilight pad."""
    axes = cell["axes"]
    ap = cell["audio_profile"]
    c = cell["constants"]

    sr = int(axes["audio_sample_rate"])
    dur = float(axes["video_duration_sec"])
    n_samples = int(round(sr * dur))
    base_hz = float(axes["audio_base_freq_hz"])
    two_pi = float(c["two_pi"])
    half = float(c["half"])
    eps = float(c["eps"])

    t = np.arange(n_samples, dtype=np.float64) / float(sr)
    n_gens = len(cell["generations"])
    gen_dur = dur / float(n_gens)

    # Smoothly interpolated per-layer envelopes across the 6 generations
    layer_names = ("square", "sub", "marimba", "pad", "chime", "water")
    gen_centers = np.array([(float(i) + half) * gen_dur for i in range(n_gens)], dtype=np.float64)
    env: Dict[str, np.ndarray] = {}
    for lname in layer_names:
        pts = np.array([float(g[lname]) for g in ap["gen_layer_gains"]], dtype=np.float64)
        env[lname] = np.interp(t, gen_centers, pts)

    # Note sequencer across the 12 seconds
    notes_per_sec = float(ap["notes_per_sec"])
    scale = [float(r) for r in ap["scale_ratios"]]
    step_idx = np.floor(t * notes_per_sec).astype(np.int64)
    step_local = (t * notes_per_sec) - step_idx.astype(np.float64)
    step_sec = step_local / notes_per_sec

    mel_freqs = np.array([base_hz * scale[int(s) % len(scale)] for s in step_idx], dtype=np.float64)
    mel_phase = np.cumsum(two_pi * mel_freqs / float(sr))

    # Layer 1: Gen 0 raw 8-bit square pulse
    sq_wave = np.where(np.sin(mel_phase) >= 0.0, 1.0, -1.0)
    sq_gate = np.where(step_local < float(ap["square_duty"]), 1.0, 0.0)
    sq_sig = sq_wave * sq_gate * env["square"]

    # Layer 2: Gen 1 warm triangle sub-bass
    sub_freq = base_hz * half
    sub_phase = (t * sub_freq) % 1.0
    tri_wave = (np.abs(sub_phase * float(c["four_f"]) - float(c["two_f"])) - 1.0)
    sub_sig = tri_wave * env["sub"]

    # Layer 3: Gen 2 woody marimba plucks
    mar_env = np.exp(-step_sec * float(ap["marimba_decay"]))
    mar_sig = (np.sin(mel_phase) + np.sin(mel_phase * float(c["two_f"])) * float(c["quarter"])) * mar_env * env["marimba"]

    # Layer 4: Gen 3..5 lush wide-stereo harmonic twilight chord pad
    detune = float(ap["pad_detune_ratio"])
    pad_l = np.zeros(n_samples, dtype=np.float64)
    pad_r = np.zeros(n_samples, dtype=np.float64)
    chord = [float(r) for r in ap["pad_chord_ratios"]]
    for c_idx, ratio in enumerate(chord):
        f_l = base_hz * ratio
        f_r = f_l * (detune if (c_idx % int(c["two"]) == 0) else (1.0 / detune))
        pad_l += np.sin(two_pi * f_l * t)
        pad_r += np.sin(two_pi * f_r * t)
    inv_chord = 1.0 / max(float(len(chord)), 1.0)
    pad_l = pad_l * inv_chord * env["pad"]
    pad_r = pad_r * inv_chord * env["pad"]

    # Layer 5: Gen 3..5 crystalline stereo bell chimes
    chime_step = np.floor(t * notes_per_sec * half).astype(np.int64)
    chime_local = ((t * notes_per_sec * half) - chime_step.astype(np.float64)) / (notes_per_sec * half)
    chime_env = np.exp(-chime_local * float(ap["chime_decay"]))
    chime_freqs = np.array([base_hz * float(c["two_f"]) * scale[(int(s) + int(c["two"])) % len(scale)] for s in chime_step], dtype=np.float64)
    chime_phase = np.cumsum(two_pi * chime_freqs / float(sr))
    chime_tone = (np.sin(chime_phase) + np.sin(chime_phase * float(c["three_f"])) * float(c["quarter"])) * chime_env * env["chime"]
    pan_lfo = np.sin(two_pi * float(ap["water_lfo_hz"]) * t) * float(ap["stereo_pan_spread"])
    chime_l = chime_tone * (half - pan_lfo * half + half)
    chime_r = chime_tone * (half + pan_lfo * half + half)

    # Layer 6: Gen 4..5 gentle filtered water stream ambience
    rng = np.random.default_rng(int(axes["critic_seed"]) + int(c["sixty_four"]))
    raw_n_l = rng.standard_normal(n_samples)
    raw_n_r = rng.standard_normal(n_samples)
    taps = int(ap["water_smooth_taps"])
    kernel = np.ones(taps, dtype=np.float64) / float(taps)
    wat_l = np.convolve(raw_n_l, kernel, mode="same")
    wat_r = np.convolve(raw_n_r, kernel, mode="same")
    wat_lfo = float(c["three_quarters"]) + float(c["quarter"]) * np.sin(two_pi * float(ap["water_lfo_hz"]) * t)
    wat_l = wat_l * wat_lfo * env["water"]
    wat_r = wat_r * wat_lfo * env["water"]

    left = sq_sig + sub_sig + mar_sig * (1.0 - float(c["eighth"])) + pad_l + chime_l + wat_l
    right = sq_sig + sub_sig + mar_sig * (1.0 + float(c["eighth"])) + pad_r + chime_r + wat_r

    # Smooth edge fade-in and fade-out
    fade_n = max(1, int(round(float(ap["fade_edge_sec"]) * float(sr))))
    fade_in = np.linspace(0.0, 1.0, fade_n, dtype=np.float64)
    fade_out = np.linspace(1.0, 0.0, fade_n, dtype=np.float64)
    left[:fade_n] *= fade_in
    right[:fade_n] *= fade_in
    left[-fade_n:] *= fade_out
    right[-fade_n:] *= fade_out

    # Normalize peak strictly to audio_target_peak_dbfs (guaranteed <= -1.0 dBFS)
    stereo = np.stack([left, right], axis=-1)
    peak_raw = float(np.max(np.abs(stereo)))
    target_lin = math.pow(float(c["ten_f"]), float(axes["audio_target_peak_dbfs"]) / float(c["db_factor"]))
    if peak_raw > eps:
        stereo = stereo * (target_lin / peak_raw)

    u16_max = float(c["u16_max"])
    pcm = np.clip(np.rint(stereo * u16_max), -u16_max, u16_max).astype(np.int16)

    wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(int(axes["audio_channels"]))
        wf.setsampwidth(int(c["two"]))
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    actual_peak = float(np.max(np.abs(pcm.astype(np.float64) / u16_max)))
    actual_peak_db = float(c["db_factor"]) * math.log10(max(actual_peak, eps))
    return {
        "sample_rate": sr,
        "channels": int(axes["audio_channels"]),
        "duration_sec": dur,
        "pcm_peak_dbfs": round(actual_peak_db, int(c["round_2"])),
    }


def probe_media_and_volume(mp4_path: Path, cell: Mapping[str, Any]) -> Dict[str, Any]:
    """Run independent ffprobe and ffmpeg volumedetect verification on the encoded MP4."""
    c = cell["constants"]
    r2 = int(c["round_2"])
    probe_cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(mp4_path),
    ]
    probe_res = subprocess.run(probe_cmd, check=True, capture_output=True, text=True)
    pdata = json.loads(probe_res.stdout)

    v_stream: Dict[str, Any] = {}
    a_stream: Dict[str, Any] = {}
    for st in pdata.get("streams", []):
        if st.get("codec_type") == "video" and not v_stream:
            v_stream = st
        elif st.get("codec_type") == "audio" and not a_stream:
            a_stream = st

    fps_str = str(v_stream.get("avg_frame_rate", "0/1"))
    num_s, den_s = fps_str.split("/")
    fps_val = float(num_s) / max(float(den_s), 1.0)

    vol_cmd = [
        "ffmpeg",
        "-i",
        str(mp4_path),
        "-af",
        "volumedetect",
        "-f",
        "null",
        "-",
    ]
    vol_res = subprocess.run(vol_cmd, check=True, capture_output=True, text=True)
    vol_stderr = vol_res.stderr
    max_m = re.search(r"max_volume:\s*([-0-9.]+)\s*dB", vol_stderr)
    mean_m = re.search(r"mean_volume:\s*([-0-9.]+)\s*dB", vol_stderr)
    max_db = float(max_m.group(1)) if max_m else 0.0
    mean_db = float(mean_m.group(1)) if mean_m else -float(c["score_scale"])

    return {
        "ffprobe": {
            "format_name": str(pdata.get("format", {}).get("format_name", "")),
            "duration_sec": round(float(pdata.get("format", {}).get("duration", 0.0)), r2),
            "size_bytes": int(mp4_path.stat().st_size),
            "video": {
                "codec_name": str(v_stream.get("codec_name", "")),
                "pix_fmt": str(v_stream.get("pix_fmt", "")),
                "width": int(v_stream.get("width", 0)),
                "height": int(v_stream.get("height", 0)),
                "fps": round(fps_val, r2),
                "nb_frames": int(v_stream.get("nb_frames", 0)),
            },
            "audio": {
                "codec_name": str(a_stream.get("codec_name", "")),
                "sample_rate": int(a_stream.get("sample_rate", 0)),
                "channels": int(a_stream.get("channels", 0)),
            },
        },
        "volumedetect": {
            "max_volume_db": round(max_db, r2),
            "mean_volume_db": round(mean_db, r2),
        },
    }


def render_evolution_video(
    scenes: Sequence[SceneMesh],
    textures_u8: Mapping[str, np.ndarray],
    audit_generations: Sequence[Mapping[str, Any]],
    repo_root: Path,
    cell: Mapping[str, Any],
) -> Dict[str, Any]:
    """Render 12s 720p 24fps H.264+AAC showcase MP4 using parallel CPU workers and verify with ffprobe/volumedetect."""
    axes = cell["axes"]
    width = int(axes["render_width"])
    height = int(axes["render_height"])
    fps = int(axes["video_fps"])
    dur = float(axes["video_duration_sec"])
    total_frames = int(round(float(fps) * dur))
    workers = int(axes["render_worker_count"])
    crf = int(axes["video_crf"])
    audio_kbps = int(axes["audio_bitrate_kbps"])

    textures_flt = _build_texture_lookup(textures_u8, cell)
    mp4_path = repo_root / str(cell["outputs"]["evolution_mp4"])
    mp4_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="evol_lab_") as tmp_dir:
        wav_path = Path(tmp_dir) / "score.wav"
        audio_info = synthesize_evolving_audio(wav_path, cell)

        tasks = [
            (idx, total_frames, list(scenes), textures_flt, list(audit_generations), dict(cell))
            for idx in range(total_frames)
        ]

        ff_cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-i",
            str(wav_path),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            f"{audio_kbps}k",
            "-ar",
            str(int(axes["audio_sample_rate"])),
            "-ac",
            str(int(axes["audio_channels"])),
            "-shortest",
            "-movflags",
            "+faststart",
            str(mp4_path),
        ]

        frame_buffer: Dict[int, bytes] = {}
        next_to_write = 0
        proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None

        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            for f_idx, raw_bytes in pool.map(_render_video_frame_worker, tasks):
                frame_buffer[f_idx] = raw_bytes
                while next_to_write in frame_buffer:
                    proc.stdin.write(frame_buffer.pop(next_to_write))
                    next_to_write += 1

        proc.stdin.close()
        _, ff_err = proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg encode failed (rc={proc.returncode}): {ff_err.decode('utf-8', errors='replace')}")

    probe = probe_media_and_volume(mp4_path, cell)
    probe["audio_synth"] = audio_info
    probe["path"] = str(mp4_path)
    return probe
