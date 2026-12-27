"""End-to-end verification tests for meshes, PBR textures, 6-axis critic, contact sheet, MP4, disk budget, and Playwright Studio."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image

from src.evolution_renderer import probe_media_and_volume
from src.grid_runtime import default_grid_path, resolve_grid_profile
from src.mesh_subdivider import verify_manifold_topology
from src.run_evolution import measure_assets_and_renders_disk, verify_studio_with_playwright

REPO_ROOT = Path(__file__).resolve().parent.parent


def _parse_obj_file(obj_path: Path) -> Tuple[np.ndarray, np.ndarray, int, int, List[str]]:
    verts: List[Tuple[float, float, float]] = []
    faces: List[Tuple[int, int, int]] = []
    vt_count = 0
    vn_count = 0
    usemtls: List[str] = []
    for raw_line in obj_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line.startswith("v "):
            parts = line.split()
            verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif line.startswith("vt "):
            vt_count += 1
        elif line.startswith("vn "):
            vn_count += 1
        elif line.startswith("usemtl "):
            usemtls.append(line.split(maxsplit=1)[1])
        elif line.startswith("f "):
            parts = line.split()[1:]
            assert len(parts) == 3, f"Expected triangulated face in {obj_path.name}: {line}"
            tri = tuple(int(tok.split("/")[0]) - 1 for tok in parts)
            faces.append(tri)
    return np.array(verts, dtype=np.float64), np.array(faces, dtype=np.int64), vt_count, vn_count, usemtls


def test_all_six_obj_meshes_exact_tris_manifold_zero_nan_zero_degenerate() -> None:
    """Verify Gen 0..Gen 5 Wavefront .obj/.mtl files hit exact triangle counts and clean manifold topology."""
    _, cell = resolve_grid_profile(grid_path=default_grid_path(REPO_ROOT))
    meshes_dir = REPO_ROOT / "assets" / "meshes"
    expected_sequence = [
        ("gen0_lowpoly.obj", "gen0_lowpoly.mtl", 48, False, 1),
        ("gen1_subdivided.obj", "gen1_subdivided.mtl", 192, False, 2),
        ("gen2_sculpted.obj", "gen2_sculpted.mtl", 384, True, 3),
        ("gen3_architectural.obj", "gen3_architectural.mtl", 768, True, 6),
        ("gen4_organic_props.obj", "gen4_organic_props.mtl", 1152, True, 11),
        ("gen5_highcraft.obj", "gen5_highcraft.mtl", 1536, True, 11),
    ]
    for obj_name, mtl_name, exp_tris, exp_uv, exp_mats in expected_sequence:
        obj_path = meshes_dir / obj_name
        mtl_path = meshes_dir / mtl_name
        assert obj_path.exists(), f"Missing mesh {obj_path}"
        assert mtl_path.exists(), f"Missing material library {mtl_path}"

        verts, faces, vt_count, vn_count, usemtls = _parse_obj_file(obj_path)
        topo = verify_manifold_topology(verts, faces, cell["constants"])
        assert topo["triangle_count"] == exp_tris, f"{obj_name}: expected {exp_tris} tris, got {topo['triangle_count']}"
        assert topo["nan_or_inf_values"] == 0, f"{obj_name}: NaN/Inf vertices found"
        assert topo["degenerate_triangles"] == 0, f"{obj_name}: degenerate triangles found"
        assert topo["boundary_edges"] == 0, f"{obj_name}: open boundary edges found"
        assert topo["non_manifold_edges"] == 0, f"{obj_name}: non-manifold edges found"
        assert topo["clean_manifold"] is True, f"{obj_name}: failed clean manifold check"
        assert topo["signed_volume"] > 0.0, f"{obj_name}: inward winding detected"
        assert vn_count > 0, f"{obj_name}: missing vertex/face normals"
        if exp_uv:
            assert vt_count == len(verts), f"{obj_name}: expected UV coordinates per vertex"
        assert len(set(usemtls)) == exp_mats, f"{obj_name}: expected {exp_mats} material groups, got {len(set(usemtls))}"


def test_pbr_png_textures_entropy_normal_fidelity_and_roughness_contrast() -> None:
    """Verify all 7 256x256 procedural PBR PNGs, tangent-space normal map validity, entropy, and roughness contrast."""
    tex_dir = REPO_ROOT / "assets" / "textures"
    required_maps = [
        "stone_albedo.png",
        "stone_normal.png",
        "stone_roughness.png",
        "stone_ao.png",
        "water_caustics_albedo.png",
        "water_normal.png",
        "moss_foliage_albedo.png",
    ]
    for fname in required_maps:
        path = tex_dir / fname
        assert path.exists(), f"Missing PBR texture {path}"
        img = Image.open(path)
        assert img.size == (256, 256), f"{fname}: expected 256x256, got {img.size}"
        arr = np.asarray(img)
        gray = arr.mean(axis=-1) if arr.ndim == 3 else arr.astype(np.float64)
        hist, _ = np.histogram(gray, bins=256, range=(0, 256))
        probs = hist / float(hist.sum())
        nz = probs[probs > 0]
        entropy = float(-np.sum(nz * np.log2(nz)))
        assert entropy > 4.2, f"{fname}: flat or low-entropy texture ({entropy:.2f} bits)"

        if "normal" in fname:
            assert arr.ndim == 3 and arr.shape[2] == 3
            mean_r = float(arr[:, :, 0].mean())
            mean_g = float(arr[:, :, 1].mean())
            mean_b = float(arr[:, :, 2].mean())
            assert 116.0 <= mean_r <= 140.0, f"{fname}: normal R mean {mean_r} not centered around 128"
            assert 116.0 <= mean_g <= 140.0, f"{fname}: normal G mean {mean_g} not centered around 128"
            assert mean_b >= 225.0, f"{fname}: normal B mean {mean_b} should point in +Z tangent hemisphere"
            decoded = (arr.astype(np.float64) / 255.0) * 2.0 - 1.0
            lens = np.linalg.norm(decoded, axis=-1)
            assert abs(float(lens.mean()) - 1.0) < 0.02, f"{fname}: normal vectors not unit length"
            assert float(np.mean(decoded[:, :, 2] > 0.0)) == 1.0, f"{fname}: negative Z normal detected"

        if "roughness" in fname:
            rf = arr.astype(np.float64) / 255.0
            assert float(rf.max() - rf.min()) >= 0.40, f"{fname}: insufficient roughness dynamic range"
            assert float(rf.std()) >= 0.08, f"{fname}: insufficient roughness contrast"


def test_six_generation_monotonic_critic_and_non_overlapping_95_cis() -> None:
    """Verify reports/evolution_audit.json & EVOLUTION_REPORT.md show strict monotonic Gen 0 -> Gen 5 gains and CI separation."""
    audit_path = REPO_ROOT / "reports" / "evolution_audit.json"
    report_path = REPO_ROOT / "reports" / "EVOLUTION_REPORT.md"
    assert audit_path.exists()
    assert report_path.exists()

    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    gens = audit["generations"]
    assert len(gens) == 6

    expected_axes = {
        "geometry_topology",
        "surface_materials",
        "procedural_textures",
        "lighting_atmosphere",
        "mechanics_and_ideas",
        "performance_budget",
    }
    composites: List[float] = []
    for g in gens:
        assert set(g["axes_scores"].keys()) == expected_axes
        for ax_name, ax_ci in g["axes_scores"].items():
            assert 0.0 <= ax_ci["ci_95_low"] <= ax_ci["score_0_100"] <= ax_ci["ci_95_high"] <= 100.0, ax_name
        comp = g["composite_score"]
        assert 0.0 <= comp["ci_95_low"] <= comp["score_0_100"] <= comp["ci_95_high"] <= 100.0
        composites.append(float(comp["score_0_100"]))

    # Strict monotonic increase Gen 0 < Gen 1 < Gen 2 < Gen 3 < Gen 4 < Gen 5
    for idx in range(len(composites) - 1):
        assert composites[idx] < composites[idx + 1], f"Non-monotonic transition at Gen {idx} -> Gen {idx+1}: {composites}"
        assert gens[idx]["composite_score"]["ci_95_high"] < gens[idx + 1]["composite_score"]["ci_95_low"], (
            f"Overlapping 95% CIs at Gen {idx} -> Gen {idx+1}"
        )

    assert 18.0 <= composites[0] <= 26.0, f"Gen 0 composite {composites[0]} outside ~20-25/100 target"
    assert composites[-1] >= 94.0, f"Gen 5 composite {composites[-1]} below >= 94/100 target"
    assert audit["monotonicity_proof"]["strictly_monotonic"] is True
    assert audit["monotonicity_proof"]["non_overlapping_early_vs_final_ci"] is True


def test_contact_sheet_mp4_ffprobe_clip_safe_audio_and_disk_budget() -> None:
    """Verify 3x2 contact sheet PNG, 12s 720p H.264+AAC MP4 via ffprobe/volumedetect, and renders/+assets/ <= 4.5 MiB."""
    _, cell = resolve_grid_profile(grid_path=default_grid_path(REPO_ROOT))
    cs_path = REPO_ROOT / "renders" / "evolution_contact_sheet.png"
    mp4_path = REPO_ROOT / "renders" / "evolution_gen0_to_gen5.mp4"
    assert cs_path.exists()
    assert mp4_path.exists()

    cs_img = Image.open(cs_path)
    assert cs_img.mode == "RGB"
    assert cs_img.width >= 1200 and cs_img.height >= 700
    assert float(np.asarray(cs_img).std()) > 20.0

    probe = probe_media_and_volume(mp4_path, cell)
    v = probe["ffprobe"]["video"]
    a = probe["ffprobe"]["audio"]
    assert v["codec_name"] == "h264"
    assert v["pix_fmt"] == "yuv420p"
    assert v["width"] == 1280 and v["height"] == 720
    assert math.isclose(v["fps"], 24.0, abs_tol=0.1)
    assert v["nb_frames"] == 288
    assert math.isclose(probe["ffprobe"]["duration_sec"], 12.0, abs_tol=0.15)
    assert a["codec_name"] == "aac"
    assert a["channels"] == 2
    assert a["sample_rate"] == 48000
    assert probe["volumedetect"]["max_volume_db"] <= -1.0
    assert probe["volumedetect"]["mean_volume_db"] >= -34.0

    disk = measure_assets_and_renders_disk(REPO_ROOT, cell)
    assert disk["within_budget"] is True, f"renders/+assets/ exceeded 4.5 MiB: {disk['total_mib']} MiB"
    assert disk["total_bytes"] <= int(4.5 * 1024 * 1024)


def test_playwright_interactive_studio_desktop_and_mobile() -> None:
    """Verify dist/Game-Evolution-Studio.html via headless Chromium on 1280x900 and 390x844."""
    _, cell = resolve_grid_profile(grid_path=default_grid_path(REPO_ROOT))
    studio_path = REPO_ROOT / "dist" / "Game-Evolution-Studio.html"
    assert studio_path.exists()

    pw = verify_studio_with_playwright(studio_path, cell)
    assert pw["all_passed"] is True, f"Playwright verification failed: {pw}"
    for vp_name in ("desktop_1280x900", "mobile_390x844"):
        vp = pw["viewports"][vp_name]
        assert vp["console_error_count"] == 0
        assert vp["page_error_count"] == 0
        assert vp["external_request_count"] == 0
        assert vp["horizontal_overflow_px"] == 0
        assert vp["generations_switched"] == 6
        assert vp["gen5_richness_index"] > vp["gen0_richness_index"]
        assert vp["richness_gain_ratio"] >= 1.15


def test_verification_receipt_integrity() -> None:
    """Verify VERIFICATION_RECEIPT.json exists and every recorded SHA-256 matches disk."""
    receipt_path = REPO_ROOT / "VERIFICATION_RECEIPT.json"
    assert receipt_path.exists()
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["queue_item"] == "Q-39"
    assert receipt["cpu_only_verified"] is True
    assert receipt["zero_cdn_verified"] is True
    assert receipt["grid_ledger_state"] == "promoted"

    def _check_entry(entry: dict) -> None:
        fp = Path(entry["path"])
        assert fp.exists(), f"Missing deliverable {fp}"
        digest = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert digest == entry["sha256"], f"SHA-256 mismatch for {fp}"
        assert fp.stat().st_size == entry["bytes"], f"Byte mismatch for {fp}"

    deliv = receipt["deliverables"]
    for key in ("settings_grid_json", "contact_sheet_png", "evolution_mp4", "evolution_audit_json", "evolution_report_md", "studio_html"):
        _check_entry(deliv[key])
    for entry in deliv["meshes"].values():
        _check_entry(entry)
    for entry in deliv["textures"].values():
        _check_entry(entry)
