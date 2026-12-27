# Low-Poly to High-Craft 3D Game Iterative Evolution Lab (Gen 0 to Gen 5)

Standalone, 100% CPU-rendered, zero-CDN 3D asset evolution pipeline demonstrating measurable, verifiable progression from a 48-triangle raw low-poly blockout (`Gen 0`) to a 1,536-triangle micro-beveled, PBR-textured, twilight-lit high-craft showcase (`Gen 5`).

## Repository Structure

- `config/settings_grid.json`: Declarative `NodeGrid` configuration settings grid governing every geometric, PBR texture, lighting, critic, audio, video, and verification parameter.
- `src/grid_runtime.py`: `NodeGrid`, `ParameterBounds`, fail-closed `GridLedger`, `OperationCostLedger`, and boundary auto-expansion runtime.
- `src/mesh_subdivider.py`: Procedural 3D mesh generator, exact 1-to-4 midpoint triangle subdivider, Laplacian bevel relaxer, terrain strata sculptor, closed 2-manifold topology verifier, and Wavefront `.obj`/`.mtl` exporter.
- `src/pbr_texture_forge.py`: Seamless tileable 256x256 CPU PBR map generator (`stone_albedo.png`, `stone_normal.png`, `stone_roughness.png`, `stone_ao.png`, `water_caustics_albedo.png`, `water_normal.png`, `moss_foliage_albedo.png`) with deterministic entropy, Sobel tangent-space unit-vector normal fidelity, roughness micro-contrast, and seam continuity verification.
- `src/evolution_renderer.py`: 100% CPU vectorized NumPy + Pillow 3D software rasterizer/shader, evolving stereo PCM synthesizer, 3x2 contact sheet composer, and 12s 720p 24fps H.264+AAC showcase MP4 renderer.
- `src/evolution_evaluator.py`: 6-generation continuous `0 to 100` multi-axis critic with seeded `95%` bootstrap CIs emitting `reports/evolution_audit.json` and `reports/EVOLUTION_REPORT.md`.
- `src/studio_builder.py`: Zero-CDN interactive playable HTML5 WebGL2/Canvas2D 3D Game Evolution Studio (`dist/Game-Evolution-Studio.html`) with live Gen 0 to Gen 5 switching, WASD/Arrow/Autopilot beacon exploration, Web Audio synth, and embedded 6-axis critic dashboard.
- `src/run_evolution.py`: End-to-end orchestrator, headless Playwright verifier (`1280x900` and `390x844`), and `VERIFICATION_RECEIPT.json` emitter.
- `tests/test_evolution_lab.py` & `tests/test_conformance.py`: Full geometry, PBR, critic, `ffprobe`, `volumedetect`, disk budget (`<= 4.5 MiB`), Playwright, AST zero-magic-literal, domain-agnostic naming, and hygiene verification gates.

## Quick Reproduction

```bash
python3 -m src.run_evolution
pytest -v
```
