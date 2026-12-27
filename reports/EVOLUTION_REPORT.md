# Low-Poly to High-Craft 3D Iterative Evolution Audit Report

## Overview

- Schema ID: `procedural_mesh_evolution_settings_grid_v1` (Cell `f40eb1d24aec1937`, Regime `cpu_evolution_lab_reference`)
- Rendering Backend: 100% CPU Vectorized NumPy + Pillow Software 3D Rasterizer (zero GPU dependency)
- Strict Monotonic Progression Verified: `True`
- Early-to-Final 95% CI Separation Verified: `True`
- Consecutive 95% CI Separation Verified: `True`

## Generation-by-Generation Quality Progression (0 to 100 Scale with 95% Bootstrap CIs)

| Gen | Triangles | Vertices | Clean Manifold | Geom | Mats | PBR Tex | Light | Mech | Perf | Composite (95% CI) |
| --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| GEN0 | 48 | 30 | YES | 24.0 | 12.0 | 0.0 | 21.7 | 14.3 | 85.3 | **21.85** [21.52, 22.17] |
| GEN1 | 192 | 102 | YES | 36.1 | 12.0 | 8.0 | 40.5 | 28.6 | 85.7 | **31.65** [31.30, 32.02] |
| GEN2 | 384 | 210 | YES | 71.0 | 47.1 | 84.5 | 47.9 | 42.9 | 86.7 | **62.09** [61.66, 62.43] |
| GEN3 | 768 | 448 | YES | 89.1 | 78.2 | 96.3 | 70.0 | 57.1 | 87.9 | **79.81** [79.47, 80.14] |
| GEN4 | 1,152 | 700 | YES | 96.5 | 99.4 | 98.7 | 84.0 | 85.7 | 91.1 | **92.71** [92.34, 93.05] |
| GEN5 | 1,536 | 892 | YES | 99.2 | 99.2 | 99.3 | 93.6 | 99.2 | 92.0 | **97.37** [97.16, 97.62] |

## Procedural PBR Texture Telemetry (256x256 Seamless Tileable PNGs)

| Map | Bytes | Shannon Entropy (bits) | Seam Continuity (0..100) | Normal Unit Fidelity / Roughness Contrast |
| --- | ---: | ---: | ---: | --- |
| `moss_foliage_albedo.png` | 52,398 | 5.7548 | 99.12 | albedo / cavity map |
| `stone_albedo.png` | 55,854 | 6.1147 | 97.23 | albedo / cavity map |
| `stone_ao.png` | 35,233 | 6.2915 | 91.78 | albedo / cavity map |
| `stone_normal.png` | 109,689 | 6.1896 | 90.25 | unit_len=1.0001, fidelity=98.07/100, mean_rgb=(127.5, 127.5, 249.0) |
| `stone_roughness.png` | 29,459 | 7.2303 | 92.33 | micro_contrast=0.0117, range=0.7608 |
| `water_caustics_albedo.png` | 98,469 | 7.2229 | 87.00 | albedo / cavity map |
| `water_normal.png` | 102,386 | 5.5077 | 92.21 | unit_len=1.0001, fidelity=98.06/100, mean_rgb=(127.5, 127.5, 252.8) |

## Methodology Notes

- Every generation exports real closed oriented 2-manifold Wavefront `.obj` and `.mtl` files with zero NaN vertices and zero degenerate zero-area triangles.
- Lighting and atmosphere metrics are computed directly from raw CPU-rendered 1280x720 RGB stills across a 4x4 spatial patch grid prior to HUD composition.
- Bootstrap 95% confidence intervals use deterministic seeded resampling configured in `config/settings_grid.json`.
