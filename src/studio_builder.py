"""Zero-CDN interactive playable 3D Game Evolution Studio HTML builder."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

from src.mesh_subdivider import SceneMesh


def _encode_png_data_uri(path: Path) -> str:
    raw = path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _serialize_scene_for_studio(scene: SceneMesh, cell: Mapping[str, Any]) -> Dict[str, Any]:
    """Serialize SceneMesh with non-indexed per-triangle attributes for fast WebGL2 and Canvas2D rendering."""
    c = cell["constants"]
    r3 = int(c["round_3"])
    mats_list = sorted(cell["mesh_profile"]["materials"].keys())
    mat_to_idx = {name: idx for idx, name in enumerate(mats_list)}

    ix = int(c["idx_x"])
    iy = int(c["idx_y"])
    iz = int(c["idx_z"])

    pos_flat: List[float] = []
    nrm_flat: List[float] = []
    uv_flat: List[float] = []
    mat_ids: List[int] = []

    use_smooth = bool(scene.has_smooth_normals)
    for f_idx in range(len(scene.faces)):
        a = int(scene.faces[f_idx, 0])
        b = int(scene.faces[f_idx, 1])
        d = int(scene.faces[f_idx, -1])
        fn = scene.face_normals[f_idx]
        m_id = mat_to_idx[scene.face_materials[f_idx]]
        mat_ids.append(m_id)

        for v_idx in (a, b, d):
            v = scene.vertices[v_idx]
            pos_flat.append(round(float(v[ix]), r3))
            pos_flat.append(round(float(v[iy]), r3))
            pos_flat.append(round(float(v[iz]), r3))
            n = scene.vertex_normals[v_idx] if use_smooth else fn
            nrm_flat.append(round(float(n[ix]), r3))
            nrm_flat.append(round(float(n[iy]), r3))
            nrm_flat.append(round(float(n[iz]), r3))
            uv = scene.uvs[v_idx]
            uv_flat.append(round(float(uv[0]), r3))
            uv_flat.append(round(float(uv[1]), r3))

    return {
        "id": scene.generation_id,
        "index": scene.generation_index,
        "triangle_count": int(len(scene.faces)),
        "vertex_count": int(len(scene.vertices)),
        "has_smooth_normals": use_smooth,
        "has_uvs": bool(scene.has_uvs),
        "positions": pos_flat,
        "normals": nrm_flat,
        "uvs": uv_flat,
        "face_mat_ids": mat_ids,
    }


def _build_studio_html_document(payload_json: str) -> str:
    """Assemble the complete zero-CDN standalone HTML5 WebGL2/Canvas2D interactive studio."""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Low-Poly to High-Craft 3D Game Evolution Studio</title>
<style>
*, *::before, *::after {{ box-sizing: border-box; }}
:root {{
  --bg: #0b1018;
  --panel: #121a26;
  --panel-alt: #182334;
  --border: #27374f;
  --text: #e9f0fa;
  --muted: #93a7c4;
  --accent: #f4b44a;
  --accent-2: #4fd1c5;
  --good: #4ade80;
}}
html, body {{
  margin: 0;
  padding: 0;
  width: 100%;
  max-width: 100%;
  overflow-x: hidden;
  background: var(--bg);
  color: var(--text);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "DejaVu Sans", sans-serif;
  line-height: 1.45;
}}
.shell {{
  max-width: 1240px;
  margin: 0 auto;
  padding: 16px;
  display: flex;
  flex-direction: column;
  gap: 14px;
}}
.topbar {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 14px 16px;
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 12px;
}}
.brand h1 {{
  margin: 0;
  font-size: 1.18rem;
  letter-spacing: 0.01em;
}}
.brand p {{
  margin: 2px 0 0;
  font-size: 0.82rem;
  color: var(--muted);
}}
.badges {{
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}}
.badge {{
  font-family: ui-monospace, SFMono-Regular, Menlo, "DejaVu Sans Mono", monospace;
  font-size: 0.74rem;
  padding: 5px 10px;
  border-radius: 999px;
  background: var(--panel-alt);
  border: 1px solid var(--border);
  color: var(--accent-2);
}}
.gen-bar {{
  display: grid;
  grid-template-columns: repeat(6, minmax(0, 1fr));
  gap: 8px;
}}
.gen-btn {{
  cursor: pointer;
  background: var(--panel);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 10px 8px;
  text-align: left;
  transition: border-color 0.15s ease, background 0.15s ease, transform 0.12s ease;
}}
.gen-btn:hover {{
  border-color: var(--accent);
}}
.gen-btn.active {{
  background: #1d2b40;
  border-color: var(--accent);
  box-shadow: 0 0 0 1px var(--accent) inset;
}}
.gen-btn .g-id {{
  display: block;
  font-weight: 700;
  font-size: 0.84rem;
  color: var(--accent);
}}
.gen-btn .g-meta {{
  display: block;
  font-family: ui-monospace, SFMono-Regular, Menlo, "DejaVu Sans Mono", monospace;
  font-size: 0.72rem;
  color: var(--muted);
  margin-top: 2px;
}}
.main-grid {{
  display: grid;
  grid-template-columns: minmax(0, 1.55fr) minmax(0, 1fr);
  gap: 14px;
  align-items: start;
}}
.stage-card, .dash-card {{
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 14px;
  min-width: 0;
}}
.viewport-wrap {{
  position: relative;
  width: 100%;
  aspect-ratio: 16 / 9;
  border-radius: 10px;
  overflow: hidden;
  border: 1px solid var(--border);
  background: #090d14;
}}
#stage-canvas {{
  display: block;
  width: 100%;
  height: 100%;
  touch-action: none;
  cursor: grab;
}}
#stage-canvas:active {{ cursor: grabbing; }}
.hud-overlay {{
  position: absolute;
  top: 10px;
  left: 10px;
  right: 10px;
  display: flex;
  justify-content: space-between;
  gap: 8px;
  pointer-events: none;
  flex-wrap: wrap;
}}
.hud-pill {{
  background: rgba(11, 16, 24, 0.78);
  border: 1px solid rgba(244, 180, 74, 0.45);
  color: var(--text);
  padding: 5px 10px;
  border-radius: 8px;
  font-family: ui-monospace, SFMono-Regular, Menlo, "DejaVu Sans Mono", monospace;
  font-size: 0.75rem;
}}
.controls-row {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-top: 10px;
}}
.btn-group {{
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}}
.ctrl-btn {{
  cursor: pointer;
  background: var(--panel-alt);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 7px 12px;
  font-size: 0.80rem;
  font-weight: 600;
}}
.ctrl-btn:hover, .ctrl-btn.on {{
  border-color: var(--accent-2);
  color: var(--accent-2);
}}
.hint {{
  font-size: 0.76rem;
  color: var(--muted);
}}
.kpi-grid {{
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 8px;
  margin-bottom: 12px;
}}
.kpi {{
  background: var(--panel-alt);
  border: 1px solid var(--border);
  border-radius: 9px;
  padding: 9px 10px;
}}
.kpi .k-lbl {{
  font-size: 0.70rem;
  color: var(--muted);
  text-transform: uppercase;
  letter-spacing: 0.05em;
}}
.kpi .k-val {{
  font-family: ui-monospace, SFMono-Regular, Menlo, "DejaVu Sans Mono", monospace;
  font-size: 1.05rem;
  font-weight: 700;
  color: var(--accent);
  margin-top: 2px;
}}
.kpi .k-sub {{
  font-family: ui-monospace, SFMono-Regular, Menlo, "DejaVu Sans Mono", monospace;
  font-size: 0.72rem;
  color: var(--muted);
}}
.axes-list {{
  display: flex;
  flex-direction: column;
  gap: 8px;
}}
.axis-row {{
  display: flex;
  flex-direction: column;
  gap: 3px;
}}
.axis-head {{
  display: flex;
  justify-content: space-between;
  font-size: 0.77rem;
  font-family: ui-monospace, SFMono-Regular, Menlo, "DejaVu Sans Mono", monospace;
}}
.bar-track {{
  width: 100%;
  height: 8px;
  border-radius: 999px;
  background: #0d1420;
  border: 1px solid var(--border);
  overflow: hidden;
}}
.bar-fill {{
  height: 100%;
  border-radius: 999px;
  background: linear-gradient(90deg, var(--accent-2), var(--accent));
  transition: width 0.2s ease;
}}
.chart-box {{
  margin-top: 12px;
  padding-top: 10px;
  border-top: 1px solid var(--border);
}}
.chart-box h3, .tex-strip h3 {{
  margin: 0 0 8px;
  font-size: 0.82rem;
  color: var(--muted);
  text-transform: uppercase;
  letter-spacing: 0.05em;
}}
#curve-svg {{
  width: 100%;
  height: auto;
  display: block;
  background: #0d1420;
  border: 1px solid var(--border);
  border-radius: 8px;
}}
.tex-strip {{
  margin-top: 12px;
  padding-top: 10px;
  border-top: 1px solid var(--border);
}}
.tex-grid {{
  display: grid;
  grid-template-columns: repeat(7, minmax(0, 1fr));
  gap: 6px;
}}
.tex-tile {{
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 4px;
  background: #0d1420;
  border: 1px solid var(--border);
  border-radius: 7px;
  padding: 5px;
  opacity: 0.35;
  transition: opacity 0.18s ease, border-color 0.18s ease;
}}
.tex-tile.active {{
  opacity: 1;
  border-color: var(--accent-2);
}}
.tex-tile img {{
  width: 100%;
  aspect-ratio: 1 / 1;
  border-radius: 4px;
  display: block;
  object-fit: cover;
}}
.tex-tile span {{
  font-family: ui-monospace, SFMono-Regular, Menlo, "DejaVu Sans Mono", monospace;
  font-size: 0.62rem;
  color: var(--muted);
  text-align: center;
  word-break: break-word;
}}
@media (max-width: 960px) {{
  .main-grid {{ grid-template-columns: minmax(0, 1fr); }}
  .gen-bar {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
  .tex-grid {{ grid-template-columns: repeat(4, minmax(0, 1fr)); }}
}}
@media (max-width: 480px) {{
  .shell {{ padding: 10px; }}
  .gen-bar {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .viewport-wrap {{ aspect-ratio: 4 / 3; }}
  .tex-grid {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
}}
</style>
</head>
<body>
<main class="shell">
  <header class="topbar">
    <div class="brand">
      <h1>Low-Poly to High-Craft 3D Game Evolution Studio</h1>
      <p id="gen-subtitle">Interactive zero-CDN 3D diorama: switch Gen 0 to Gen 5 live and collect glowing beacons</p>
    </div>
    <div class="badges">
      <span class="badge" id="renderer-badge">ENGINE: INIT</span>
      <span class="badge" id="beacon-badge">BEACONS: 0 / 6</span>
      <span class="badge">ZERO-CDN OFFLINE</span>
    </div>
  </header>

  <nav class="gen-bar" aria-label="Generation switcher" id="gen-bar"></nav>

  <section class="main-grid">
    <div class="stage-card">
      <div class="viewport-wrap">
        <canvas id="stage-canvas" width="800" height="450" aria-label="Interactive 3D diorama viewport"></canvas>
        <div class="hud-overlay">
          <div class="hud-pill" id="hud-title">GEN 0</div>
          <div class="hud-pill" id="hud-mesh">48 TRIS | 30 VERTS</div>
        </div>
      </div>
      <div class="controls-row">
        <div class="btn-group">
          <button type="button" class="ctrl-btn on" id="btn-autopilot">Autopilot: ON</button>
          <button type="button" class="ctrl-btn" id="btn-audio">Audio Synth: OFF</button>
          <button type="button" class="ctrl-btn" id="btn-reset">Reset Beacons</button>
          <button type="button" class="ctrl-btn" id="btn-step">Step Forward</button>
        </div>
        <span class="hint">Keys: WASD / Arrows to explore, 0-5 switch Gen, drag to orbit, click to move</span>
      </div>
      <div class="tex-strip">
        <h3>Procedural 256x256 PBR Texture Maps (Active Highlighted)</h3>
        <div class="tex-grid" id="tex-grid"></div>
      </div>
    </div>

    <aside class="dash-card">
      <div class="kpi-grid">
        <div class="kpi">
          <div class="k-lbl">Composite Score</div>
          <div class="k-val" id="stat-score">0.0 / 100</div>
          <div class="k-sub" id="stat-ci">95% CI [0.0, 0.0]</div>
        </div>
        <div class="kpi">
          <div class="k-lbl">Mesh Topology</div>
          <div class="k-val" id="stat-tris">48 tris</div>
          <div class="k-sub" id="stat-mats">1 mat | Manifold OK</div>
        </div>
      </div>

      <div class="axes-list" id="axes-list"></div>

      <div class="chart-box">
        <h3>Monotonic Gen 0 to Gen 5 Trajectory (95% CI Band)</h3>
        <svg id="curve-svg" viewBox="0 0 380 140" role="img" aria-label="Composite score progression chart"></svg>
      </div>
    </aside>
  </section>
</main>

<script id="studio-payload" type="application/json">{payload_json}</script>
<script>
(() => {{
  const PAYLOAD = JSON.parse(document.getElementById("studio-payload").textContent);
  const canvas = document.getElementById("stage-canvas");
  const rendererBadge = document.getElementById("renderer-badge");
  const beaconBadge = document.getElementById("beacon-badge");
  const hudTitle = document.getElementById("hud-title");
  const hudMesh = document.getElementById("hud-mesh");
  const genSubtitle = document.getElementById("gen-subtitle");
  const statScore = document.getElementById("stat-score");
  const statCi = document.getElementById("stat-ci");
  const statTris = document.getElementById("stat-tris");
  const statMats = document.getElementById("stat-mats");
  const genBar = document.getElementById("gen-bar");
  const axesList = document.getElementById("axes-list");
  const texGrid = document.getElementById("tex-grid");
  const curveSvg = document.getElementById("curve-svg");
  const btnAutopilot = document.getElementById("btn-autopilot");
  const btnAudio = document.getElementById("btn-audio");
  const btnReset = document.getElementById("btn-reset");
  const btnStep = document.getElementById("btn-step");

  const AXIS_META = [
    ["geometry_topology", "Geometry & Topology"],
    ["surface_materials", "Surface Materials"],
    ["procedural_textures", "Procedural PBR Maps"],
    ["lighting_atmosphere", "Lighting & Atmosphere"],
    ["mechanics_and_ideas", "Mechanics & Ideas"],
    ["performance_budget", "Performance Budget"]
  ];

  const state = {{
    genIdx: 0,
    azimuth: 0.48,
    pitch: 0.36,
    camRadius: 6.0,
    timeSec: 0.0,
    autopilot: true,
    audioOn: false,
    dragging: false,
    lastPointerX: 0,
    lastPointerY: 0,
    keys: Object.create(null),
    player: {{ x: PAYLOAD.studio.player_start[0], y: PAYLOAD.studio.player_start[1], z: PAYLOAD.studio.player_start[2] }},
    target: null,
    beacons: PAYLOAD.studio.collectible_beacons.map(b => ({{ ...b, collected: false }})),
    bursts: []
  }};

  // Build generation switcher buttons
  PAYLOAD.generations.forEach((g, idx) => {{
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "gen-btn";
    btn.id = "btn-gen-" + idx;
    btn.dataset.genIndex = String(idx);
    btn.innerHTML = `<span class="g-id">GEN ${{idx}}</span><span class="g-meta">${{g.topology.triangle_count.toLocaleString()}} tris | ${{g.composite_score.score_0_100.toFixed(1)}}</span>`;
    btn.addEventListener("click", () => selectGeneration(idx));
    genBar.appendChild(btn);
  }});

  // Build texture preview tiles
  const texOrder = [
    ["stone_albedo.png", "Stone Alb"],
    ["stone_normal.png", "Stone Nrm"],
    ["stone_roughness.png", "Stone Rgh"],
    ["stone_ao.png", "Stone AO"],
    ["moss_foliage_albedo.png", "Moss Alb"],
    ["water_caustics_albedo.png", "Water Alb"],
    ["water_normal.png", "Water Nrm"]
  ];
  const texTileEls = {{}};
  const loadedImages = {{}};
  const texPixelData = {{}};
  texOrder.forEach(([fname, label]) => {{
    const tile = document.createElement("div");
    tile.className = "tex-tile";
    const img = document.createElement("img");
    img.src = PAYLOAD.textures[fname];
    img.alt = label;
    const sp = document.createElement("span");
    sp.textContent = label;
    tile.appendChild(img);
    tile.appendChild(sp);
    texGrid.appendChild(tile);
    texTileEls[fname] = tile;

    img.addEventListener("load", () => {{
      loadedImages[fname] = img;
      try {{
        const off = document.createElement("canvas");
        off.width = 64;
        off.height = 64;
        const octx = off.getContext("2d");
        octx.drawImage(img, 0, 0, 64, 64);
        texPixelData[fname] = octx.getImageData(0, 0, 64, 64).data;
      }} catch (_e) {{}}
      uploadTextureToGL(fname, img);
      renderFrame();
    }});
  }});

  // Build 6-axis DOM rows
  const axisBarFills = {{}};
  const axisValLabels = {{}};
  AXIS_META.forEach(([key, label]) => {{
    const row = document.createElement("div");
    row.className = "axis-row";
    row.innerHTML = `<div class="axis-head"><span>${{label}}</span><span id="ax-val-${{key}}">0.0</span></div><div class="bar-track"><div class="bar-fill" id="ax-bar-${{key}}" style="width:0%"></div></div>`;
    axesList.appendChild(row);
    axisBarFills[key] = row.querySelector("#ax-bar-" + key);
    axisValLabels[key] = row.querySelector("#ax-val-" + key);
  }});

  // Build progression SVG chart
  function drawProgressionCurve(activeIdx) {{
    const W = 380, H = 140, padL = 32, padR = 14, padT = 14, padB = 24;
    const gens = PAYLOAD.generations;
    const xOf = i => padL + (i / (gens.length - 1)) * (W - padL - padR);
    const yOf = v => padT + (1 - v / 100) * (H - padT - padB);
    let bandPts = "";
    gens.forEach((g, i) => {{ bandPts += `${{xOf(i).toFixed(1)}},${{yOf(g.composite_score.ci_95_high).toFixed(1)}} `; }});
    for (let i = gens.length - 1; i >= 0; i--) {{
      bandPts += `${{xOf(i).toFixed(1)}},${{yOf(gens[i].composite_score.ci_95_low).toFixed(1)}} `;
    }}
    const linePts = gens.map((g, i) => `${{xOf(i).toFixed(1)}},${{yOf(g.composite_score.score_0_100).toFixed(1)}}`).join(" ");
    let gridHtml = "";
    [0, 25, 50, 75, 100].forEach(tick => {{
      const y = yOf(tick).toFixed(1);
      gridHtml += `<line x1="${{padL}}" y1="${{y}}" x2="${{W - padR}}" y2="${{y}}" stroke="#1e2d44" stroke-width="1"/>`;
      gridHtml += `<text x="4" y="${{(Number(y) + 3).toFixed(1)}}" fill="#7d92b0" font-size="9" font-family="monospace">${{tick}}</text>`;
    }});
    let dotsHtml = "";
    gens.forEach((g, i) => {{
      const cx = xOf(i).toFixed(1);
      const cy = yOf(g.composite_score.score_0_100).toFixed(1);
      const isAct = i === activeIdx;
      dotsHtml += `<circle cx="${{cx}}" cy="${{cy}}" r="${{isAct ? 5.5 : 3.2}}" fill="${{isAct ? "#f4b44a" : "#4fd1c5"}}" stroke="#0b1018" stroke-width="1.5"/>`;
      dotsHtml += `<text x="${{cx}}" y="${{H - 6}}" text-anchor="middle" fill="${{isAct ? "#f4b44a" : "#8ea4c4"}}" font-size="9" font-family="monospace">G${{i}}</text>`;
    }});
    curveSvg.innerHTML = `${{gridHtml}}<polygon points="${{bandPts}}" fill="rgba(79,209,197,0.22)"/><polyline points="${{linePts}}" fill="none" stroke="#4fd1c5" stroke-width="2.2"/>${{dotsHtml}}`;
  }}

  // Web Audio evolving synth (triggered on user button click)
  let audioCtx = null;
  let audioNodes = null;
  function initAudio() {{
    if (audioCtx) return;
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return;
    audioCtx = new AC();
    const master = audioCtx.createGain();
    master.gain.value = 0.0;
    master.connect(audioCtx.destination);

    const oscSq = audioCtx.createOscillator();
    oscSq.type = "square";
    oscSq.frequency.value = 220;
    const gSq = audioCtx.createGain();
    gSq.gain.value = 0.0;
    oscSq.connect(gSq).connect(master);
    oscSq.start();

    const oscPad1 = audioCtx.createOscillator();
    oscPad1.type = "sine";
    oscPad1.frequency.value = 220;
    const oscPad2 = audioCtx.createOscillator();
    oscPad2.type = "triangle";
    oscPad2.frequency.value = 329.63;
    const oscPad3 = audioCtx.createOscillator();
    oscPad3.type = "sine";
    oscPad3.frequency.value = 493.88;
    const gPad = audioCtx.createGain();
    gPad.gain.value = 0.0;
    oscPad1.connect(gPad);
    oscPad2.connect(gPad);
    oscPad3.connect(gPad);
    gPad.connect(master);
    oscPad1.start();
    oscPad2.start();
    oscPad3.start();

    audioNodes = {{ master, gSq, gPad, oscSq }};
  }}

  function syncAudioForGen() {{
    if (!audioCtx || !audioNodes) return;
    const now = audioCtx.currentTime;
    audioNodes.master.gain.setTargetAtTime(state.audioOn ? 0.14 : 0.0, now, 0.08);
    const sqGain = state.genIdx <= 1 ? 0.22 : (state.genIdx === 2 ? 0.06 : 0.0);
    const padGain = state.genIdx >= 2 ? 0.12 + state.genIdx * 0.05 : 0.02;
    audioNodes.gSq.gain.setTargetAtTime(sqGain, now, 0.1);
    audioNodes.gPad.gain.setTargetAtTime(padGain, now, 0.1);
  }}

  function playCollectChime() {{
    if (!audioCtx || !state.audioOn) return;
    const now = audioCtx.currentTime;
    const osc = audioCtx.createOscillator();
    const g = audioCtx.createGain();
    osc.type = "sine";
    osc.frequency.setValueAtTime(523.25, now);
    osc.frequency.exponentialRampToValueAtTime(1046.5, now + 0.18);
    g.gain.setValueAtTime(0.16, now);
    g.gain.exponentialRampToValueAtTime(0.001, now + 0.35);
    osc.connect(g).connect(audioCtx.destination);
    osc.start(now);
    osc.stop(now + 0.36);
  }}

  // Dual 3D Renderer: WebGL2 primary + full 3D Canvas2D software fallback
  const matNames = Object.keys(PAYLOAD.materials).sort();
  const matSpecs = matNames.map(k => PAYLOAD.materials[k]);

  let gl = null;
  let glProg = null;
  let skyProg = null;
  let glMeshes = [];
  let glTextures = {{}};
  let ctx2d = null;

  function compileShader(type, src) {{
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {{
      throw new Error(gl.getShaderInfoLog(s));
    }}
    return s;
  }}

  function createProgram(vs, fs) {{
    const p = gl.createProgram();
    gl.attachShader(p, compileShader(gl.VERTEX_SHADER, vs));
    gl.attachShader(p, compileShader(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {{
      throw new Error(gl.getProgramInfoLog(p));
    }}
    return p;
  }}

  function uploadTextureToGL(name, img) {{
    if (!gl) return;
    const tex = glTextures[name] || gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    glTextures[name] = tex;
  }}

  function createFallbackGLTex(r, g, b) {{
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([r, g, b, 255]));
    return tex;
  }}

  function initWebGL2() {{
    try {{
      gl = canvas.getContext("webgl2", {{ antialias: true, preserveDrawingBuffer: true }});
    }} catch (_e) {{
      gl = null;
    }}
    if (!gl) return false;

    const skyVS = `#version 300 es
    const vec2 P[3] = vec2[3](vec2(-1.0,-1.0), vec2(3.0,-1.0), vec2(-1.0,3.0));
    out vec2 vUv;
    void main() {{
      gl_Position = vec4(P[gl_VertexID], 0.999, 1.0);
      vUv = P[gl_VertexID] * 0.5 + 0.5;
    }}`;
    const skyFS = `#version 300 es
    precision highp float;
    in vec2 vUv;
    out vec4 fragColor;
    uniform vec3 uTop;
    uniform vec3 uHor;
    uniform float uTime;
    uniform float uAurora;
    uniform float uStars;
    uniform float uSunDisc;
    uniform vec3 uSunCol;
    float hash21(vec2 p) {{
      p = fract(p * vec2(123.34, 456.21));
      p += dot(p, p + 45.32);
      return fract(p.x * p.y);
    }}
    void main() {{
      float y = clamp(vUv.y, 0.0, 1.0);
      vec3 col = mix(uHor, uTop, pow(y, 0.72));
      if (uSunDisc > 0.01) {{
        vec2 sd = vUv - vec2(0.76, 0.68);
        float d = length(sd * vec2(1.77, 1.0));
        col += uSunCol * (exp(-d * 7.5) * 0.45 + exp(-d * 34.0)) * uSunDisc;
      }}
      if (uAurora > 0.01) {{
        float w = sin(vUv.x * 11.0 + uTime * 0.9 + vUv.y * 4.0) * 0.5 + cos(vUv.x * 17.0 - uTime * 0.5) * 0.5;
        float band = exp(-pow((vUv.y - 0.74) * 6.5, 2.0));
        float rib = pow(clamp(w * 0.5 + 0.5, 0.0, 1.0), 2.0) * band * uAurora;
        col += mix(vec3(0.22, 0.88, 0.72), vec3(0.55, 0.36, 0.92), vUv.x) * rib;
      }}
      if (uStars > 0.5 && vUv.y > 0.44) {{
        vec2 sc = vUv * vec2(150.0, 84.0);
        vec2 gv = floor(sc);
        vec2 fv = fract(sc) - 0.5;
        float h = hash21(gv);
        if (h > 1.0 - uStars * 0.00016) {{
          float tw = 0.65 + 0.35 * sin(uTime * 3.0 + h * 90.0);
          float starDot = smoothstep(0.26, 0.04, length(fv));
          col += vec3(0.95, 0.97, 1.0) * tw * starDot * 0.95;
        }}
      }}
      fragColor = vec4(col, 1.0);
    }}`;

    const meshVS = `#version 300 es
    layout(location=0) in vec3 aPos;
    layout(location=1) in vec3 aNrm;
    layout(location=2) in vec2 aUv;
    layout(location=3) in vec3 aBary;
    layout(location=4) in vec3 aKd;
    layout(location=5) in vec3 aKe;
    layout(location=6) in vec2 aProps;
    uniform mat4 uViewProj;
    out vec3 vWorld;
    out vec3 vNrm;
    out vec2 vUv;
    out vec3 vBary;
    out vec3 vKd;
    out vec3 vKe;
    out vec2 vProps;
    void main() {{
      vWorld = aPos;
      vNrm = aNrm;
      vUv = aUv;
      vBary = aBary;
      vKd = aKd;
      vKe = aKe;
      vProps = aProps;
      gl_Position = uViewProj * vec4(aPos, 1.0);
    }}`;

    const meshFS = `#version 300 es
    precision highp float;
    in vec3 vWorld;
    in vec3 vNrm;
    in vec2 vUv;
    in vec3 vBary;
    in vec3 vKd;
    in vec3 vKe;
    in vec2 vProps;
    out vec4 fragColor;

    uniform vec3 uEye;
    uniform vec3 uSunDir;
    uniform vec3 uSunCol;
    uniform vec3 uAmbCol;
    uniform vec3 uSkyHor;
    uniform vec3 uSkyTop;
    uniform vec3 uFogCol;
    uniform float uFogDensity;
    uniform float uSpecStr;
    uniform float uRimStr;
    uniform float uPtInt;
    uniform vec3 uPtPos;
    uniform vec3 uPtCol;
    uniform float uPtRad;
    uniform float uWaterRefl;
    uniform float uWireAlpha;
    uniform float uWireWidth;
    uniform float uUseTex;
    uniform float uTime;
    uniform float uExposure;
    uniform float uBloomStr;

    uniform sampler2D uStoneAlb;
    uniform sampler2D uStoneNrm;
    uniform sampler2D uStoneRgh;
    uniform sampler2D uStoneAo;
    uniform sampler2D uMossAlb;
    uniform sampler2D uWaterAlb;
    uniform sampler2D uWaterNrm;

    void main() {{
      vec3 N = normalize(vNrm);
      vec3 V = normalize(uEye - vWorld);
      vec3 albedo = pow(clamp(vKd, 0.0, 1.0), vec3(2.2));
      float rough = vProps.x;
      float texKind = vProps.y;
      float ao = 1.0;

      if (uUseTex > 0.5) {{
        if (texKind > 0.5 && texKind < 1.5) {{
          vec2 suv = vUv * 2.5;
          vec3 ta = pow(texture(uStoneAlb, suv).rgb, vec3(2.2));
          vec3 tn = texture(uStoneNrm, suv).rgb * 2.0 - 1.0;
          rough = clamp(texture(uStoneRgh, suv).r, 0.18, 1.0);
          ao = texture(uStoneAo, suv).r;
          albedo = albedo * (0.28 + ta * 1.25);
          vec3 upRef = abs(N.y) > 0.78 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0);
          vec3 T = normalize(cross(upRef, N));
          vec3 B = cross(N, T);
          N = normalize(T * tn.x * 0.55 + B * tn.y * 0.55 + N * max(tn.z, 0.5));
        }} else if (texKind > 1.5 && texKind < 2.5) {{
          vec3 tm = pow(texture(uMossAlb, vUv * 3.0).rgb, vec3(2.2));
          albedo = albedo * 0.35 + tm * 1.15;
        }} else if (texKind > 2.5) {{
          vec2 wuv = vUv * 3.4 + vec2(uTime * 0.08, -uTime * 0.05);
          vec3 tw = pow(texture(uWaterAlb, wuv).rgb, vec3(2.2));
          vec3 wn = texture(uWaterNrm, wuv).rgb * 2.0 - 1.0;
          albedo = albedo * 0.35 + tw * 0.85;
          N = normalize(N + vec3(wn.x * 0.25, 0.0, wn.y * 0.25));
        }}
      }}

      vec3 L = normalize(uSunDir);
      float ndotl = max(dot(N, L), 0.0);
      float hemi = N.y * 0.5 + 0.5;
      vec3 lit = albedo * (uAmbCol * (0.5 + 0.5 * hemi) * ao + uSunCol * ndotl);

      if (uSpecStr > 0.01) {{
        vec3 H = normalize(L + V);
        float spec = pow(max(dot(N, H), 0.0), mix(14.0, 96.0, 1.0 - rough)) * (1.0 - rough * 0.7) * uSpecStr;
        lit += uSunCol * spec * 0.65;
      }}

      float ndotv = clamp(dot(N, V), 0.0, 1.0);
      float fres = pow(1.0 - ndotv, 3.0);
      lit += uSkyHor * fres * uRimStr * 0.75;

      if (uPtInt > 0.01) {{
        vec3 toP = uPtPos - vWorld;
        float dist = length(toP);
        vec3 pDir = toP / max(dist, 0.0001);
        float att = clamp(1.0 - dist / uPtRad, 0.0, 1.0);
        att = att * att * uPtInt;
        lit += albedo * uPtCol * max(dot(N, pDir), 0.0) * att;
        vec3 pH = normalize(pDir + V);
        lit += uPtCol * pow(max(dot(N, pH), 0.0), 20.0) * att * 0.45 * uSpecStr;
      }}

      if (texKind > 2.5 && uWaterRefl > 0.01) {{
        vec3 R = reflect(-V, N);
        vec3 skyR = mix(uSkyHor, uSkyTop, clamp(R.y, 0.0, 1.0));
        float lDist2 = dot(vWorld.xz - uPtPos.xz, vWorld.xz - uPtPos.xz);
        vec3 reflCol = skyR + uPtCol * exp(-lDist2 * 0.55) * uPtInt * 0.85;
        float rMix = clamp((0.25 + fres * 0.75) * uWaterRefl, 0.0, 0.95);
        lit = mix(lit, reflCol, rMix);
      }}

      lit += vKe * (1.0 + uBloomStr * 0.75);

      if (uWireAlpha > 0.01) {{
        float edgeD = min(min(vBary.x, vBary.y), vBary.z);
        if (edgeD < uWireWidth) {{
          lit = mix(lit, vec3(0.11, 0.13, 0.18), uWireAlpha);
        }}
      }}

      if (uFogDensity > 0.001) {{
        float distCam = length(uEye - vWorld);
        float fogF = clamp(1.0 - exp(-max(distCam - 3.0, 0.0) * uFogDensity), 0.0, 0.75);
        lit = mix(lit, uFogCol, fogF);
      }}

      vec3 col = max(lit * uExposure, 0.0);
      col = (col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14);
      col = pow(clamp(col, 0.0, 1.0), vec3(0.4545));
      fragColor = vec4(col, 1.0);
    }}`;

    skyProg = createProgram(skyVS, skyFS);
    glProg = createProgram(meshVS, meshFS);

    glTextures["stone_albedo.png"] = createFallbackGLTex(145, 140, 134);
    glTextures["stone_normal.png"] = createFallbackGLTex(128, 128, 255);
    glTextures["stone_roughness.png"] = createFallbackGLTex(160, 160, 160);
    glTextures["stone_ao.png"] = createFallbackGLTex(220, 220, 220);
    glTextures["moss_foliage_albedo.png"] = createFallbackGLTex(84, 142, 68);
    glTextures["water_caustics_albedo.png"] = createFallbackGLTex(64, 152, 184);
    glTextures["water_normal.png"] = createFallbackGLTex(128, 128, 255);

    const kindMap = {{ none: 0.0, stone: 1.0, moss: 2.0, water: 3.0 }};
    glMeshes = PAYLOAD.meshes.map(m => {{
      const nTri = m.triangle_count;
      const nVerts = nTri * 3;
      const bary = new Float32Array(nVerts * 3);
      const kdArr = new Float32Array(nVerts * 3);
      const keArr = new Float32Array(nVerts * 3);
      const prArr = new Float32Array(nVerts * 2);
      for (let t = 0; t < nTri; t++) {{
        const ms = matSpecs[m.face_mat_ids[t]];
        const tk = kindMap[ms.texture_kind] || 0.0;
        const bs = [[1,0,0],[0,1,0],[0,0,1]];
        for (let k = 0; k < 3; k++) {{
          const vi = t * 3 + k;
          bary[vi*3] = bs[k][0]; bary[vi*3+1] = bs[k][1]; bary[vi*3+2] = bs[k][2];
          kdArr[vi*3] = ms.kd[0]; kdArr[vi*3+1] = ms.kd[1]; kdArr[vi*3+2] = ms.kd[2];
          keArr[vi*3] = ms.ke[0]; keArr[vi*3+1] = ms.ke[1]; keArr[vi*3+2] = ms.ke[2];
          prArr[vi*2] = ms.roughness; prArr[vi*2+1] = tk;
        }}
      }}
      const vao = gl.createVertexArray();
      gl.bindVertexArray(vao);
      function bindBuf(loc, data, size) {{
        const b = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, b);
        gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
        gl.enableVertexAttribArray(loc);
        gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 0, 0);
      }}
      bindBuf(0, new Float32Array(m.positions), 3);
      bindBuf(1, new Float32Array(m.normals), 3);
      bindBuf(2, new Float32Array(m.uvs), 2);
      bindBuf(3, bary, 3);
      bindBuf(4, kdArr, 3);
      bindBuf(5, keArr, 3);
      bindBuf(6, prArr, 2);
      gl.bindVertexArray(null);
      return {{ vao, count: nVerts }};
    }});
    return true;
  }}

  function mat4Mul(a, b) {{
    const o = new Float32Array(16);
    for (let c = 0; c < 4; c++) {{
      for (let r = 0; r < 4; r++) {{
        o[c*4+r] = a[r]*b[c*4] + a[4+r]*b[c*4+1] + a[8+r]*b[c*4+2] + a[12+r]*b[c*4+3];
      }}
    }}
    return o;
  }}

  function perspective(fovRad, aspect, near, far) {{
    const f = 1.0 / Math.tan(fovRad * 0.5);
    const nf = 1.0 / (near - far);
    return new Float32Array([
      f / aspect, 0, 0, 0,
      0, f, 0, 0,
      0, 0, (far + near) * nf, -1,
      0, 0, 2 * far * near * nf, 0
    ]);
  }}

  function lookAt(eye, ctr) {{
    let fx = ctr[0] - eye[0], fy = ctr[1] - eye[1], fz = ctr[2] - eye[2];
    let fl = Math.hypot(fx, fy, fz) || 1;
    fx /= fl; fy /= fl; fz /= fl;
    let sx = fy * 0 - fz * 1, sy = fz * 0 - fx * 0, sz = fx * 1 - fy * 0;
    // cross(f, (0,1,0)) = (-fz, 0, fx)
    sx = -fz; sy = 0; sz = fx;
    let sl = Math.hypot(sx, sy, sz) || 1;
    sx /= sl; sy /= sl; sz /= sl;
    const ux = sy * fz - sz * fy;
    const uy = sz * fx - sx * fz;
    const uz = sx * fy - sy * fx;
    return new Float32Array([
      sx, ux, -fx, 0,
      sy, uy, -fy, 0,
      sz, uz, -fz, 0,
      -(sx*eye[0]+sy*eye[1]+sz*eye[2]),
      -(ux*eye[0]+uy*eye[1]+uz*eye[2]),
      (fx*eye[0]+fy*eye[1]+fz*eye[2]),
      1
    ]);
  }}

  function projectPoint(pt, vp, w, h) {{
    const x = vp[0]*pt[0] + vp[4]*pt[1] + vp[8]*pt[2] + vp[12];
    const y = vp[1]*pt[0] + vp[5]*pt[1] + vp[9]*pt[2] + vp[13];
    const z = vp[2]*pt[0] + vp[6]*pt[1] + vp[10]*pt[2] + vp[14];
    const ww = vp[3]*pt[0] + vp[7]*pt[1] + vp[11]*pt[2] + vp[15];
    if (ww <= 0.1) return null;
    return {{ x: (x / ww * 0.5 + 0.5) * w, y: (0.5 - y / ww * 0.5) * h, z: z / ww, w: ww }};
  }}

  // Create overlay 2D canvas for crisp interactive beacons, fireflies & explorer avatar on top of WebGL2
  const fxCanvas = document.createElement("canvas");
  fxCanvas.style.cssText = "position:absolute;inset:0;width:100%;height:100%;pointer-events:none;";
  canvas.parentElement.appendChild(fxCanvas);
  const fxCtx = fxCanvas.getContext("2d");

  const useGL = initWebGL2();
  if (useGL) {{
    rendererBadge.textContent = "ENGINE: WEBGL2 PBR";
  }} else {{
    ctx2d = canvas.getContext("2d");
    rendererBadge.textContent = "ENGINE: CANVAS2D 3D";
  }}

  function rgbCss(arr, a) {{
    const r = Math.min(255, Math.max(0, Math.round(arr[0] * 255)));
    const g = Math.min(255, Math.max(0, Math.round(arr[1] * 255)));
    const b = Math.min(255, Math.max(0, Math.round(arr[2] * 255)));
    return a === undefined ? `rgb(${{r}},${{g}},${{b}})` : `rgba(${{r}},${{g}},${{b}},${{a}})`;
  }}

  function renderCanvas2DFallback(genCfg, lp, eye, vp, W, H) {{
    const gSky = ctx2d.createLinearGradient(0, 0, 0, H);
    gSky.addColorStop(0, rgbCss(lp.sky_top_rgb));
    gSky.addColorStop(1, rgbCss(lp.sky_horizon_rgb));
    ctx2d.fillStyle = gSky;
    ctx2d.fillRect(0, 0, W, H);

    const mesh = PAYLOAD.meshes[state.genIdx];
    const tris = [];
    const sunL = lp.sun_dir;
    const sunLen = Math.hypot(sunL[0], sunL[1], sunL[2]) || 1;
    const lx = sunL[0] / sunLen, ly = sunL[1] / sunLen, lz = sunL[2] / sunLen;

    for (let t = 0; t < mesh.triangle_count; t++) {{
      const base = t * 9;
      const p0 = [mesh.positions[base], mesh.positions[base+1], mesh.positions[base+2]];
      const p1 = [mesh.positions[base+3], mesh.positions[base+4], mesh.positions[base+5]];
      const p2 = [mesh.positions[base+6], mesh.positions[base+7], mesh.positions[base+8]];
      const s0 = projectPoint(p0, vp, W, H);
      const s1 = projectPoint(p1, vp, W, H);
      const s2 = projectPoint(p2, vp, W, H);
      if (!s0 || !s1 || !s2) continue;
      const area = (s1.x - s0.x) * (s2.y - s0.y) - (s1.y - s0.y) * (s2.x - s0.x);
      if (area >= 0) continue;
      const nx = (mesh.normals[base] + mesh.normals[base+3] + mesh.normals[base+6]) / 3;
      const ny = (mesh.normals[base+1] + mesh.normals[base+4] + mesh.normals[base+7]) / 3;
      const nz = (mesh.normals[base+2] + mesh.normals[base+5] + mesh.normals[base+8]) / 3;
      const ms = matSpecs[mesh.face_mat_ids[t]];
      const ndotl = Math.max(0, nx * lx + ny * ly + nz * lz);
      const cx = (p0[0]+p1[0]+p2[0])/3, cy = (p0[1]+p1[1]+p2[1])/3, cz = (p0[2]+p1[2]+p2[2])/3;
      let ptBoost = 0;
      if (lp.point_light_intensity > 0.01) {{
        const pd = Math.hypot(cx - lp.point_light_pos[0], cy - lp.point_light_pos[1], cz - lp.point_light_pos[2]);
        const att = Math.max(0, 1 - pd / lp.point_light_radius);
        ptBoost = att * att * lp.point_light_intensity * 0.65;
      }}
      const r = Math.min(1, ms.kd[0] * (lp.ambient_rgb[0] + lp.sun_rgb[0] * ndotl + lp.point_light_rgb[0] * ptBoost) + ms.ke[0]);
      const g = Math.min(1, ms.kd[1] * (lp.ambient_rgb[1] + lp.sun_rgb[1] * ndotl + lp.point_light_rgb[1] * ptBoost) + ms.ke[1]);
      const b = Math.min(1, ms.kd[2] * (lp.ambient_rgb[2] + lp.sun_rgb[2] * ndotl + lp.point_light_rgb[2] * ptBoost) + ms.ke[2]);
      tris.push({{ depth: (s0.w + s1.w + s2.w) / 3, s0, s1, s2, fill: rgbCss([r, g, b]) }});
    }}
    tris.sort((a, b) => b.depth - a.depth);
    for (const tri of tris) {{
      ctx2d.beginPath();
      ctx2d.moveTo(tri.s0.x, tri.s0.y);
      ctx2d.lineTo(tri.s1.x, tri.s1.y);
      ctx2d.lineTo(tri.s2.x, tri.s2.y);
      ctx2d.closePath();
      ctx2d.fillStyle = tri.fill;
      ctx2d.fill();
      if (lp.wireframe_alpha > 0.01) {{
        ctx2d.strokeStyle = `rgba(18,22,30,${{lp.wireframe_alpha}})`;
        ctx2d.lineWidth = 1;
        ctx2d.stroke();
      }}
    }}
  }}

  function renderOverlayFX(lp, vp, W, H) {{
    fxCanvas.width = W;
    fxCanvas.height = H;
    fxCtx.clearRect(0, 0, W, H);

    // Draw fireflies for Gen 4 and Gen 5
    const fCount = lp.firefly_count || 0;
    for (let i = 0; i < fCount; i++) {{
      const ang = i * 2.39996 + state.timeSec * (0.28 + (i % 5) * 0.06);
      const rad = 0.9 + (i % 7) * 0.28;
      const py = 0.35 + ((i * 37) % 100) * 0.02 + Math.sin(state.timeSec * 2.1 + i) * 0.16;
      const sp = projectPoint([Math.cos(ang) * rad, py, Math.sin(ang) * rad], vp, W, H);
      if (!sp) continue;
      const pulse = 0.55 + 0.45 * Math.sin(state.timeSec * 3.4 + i * 1.7);
      const rPx = (state.genIdx >= 5 ? 9 : 6) * pulse;
      const gr = fxCtx.createRadialGradient(sp.x, sp.y, 0.5, sp.x, sp.y, rPx);
      gr.addColorStop(0, i % 3 === 0 ? "rgba(130,255,230,0.95)" : "rgba(255,220,110,0.95)");
      gr.addColorStop(1, "rgba(255,190,70,0)");
      fxCtx.fillStyle = gr;
      fxCtx.beginPath();
      fxCtx.arc(sp.x, sp.y, rPx, 0, Math.PI * 2);
      fxCtx.fill();
    }}

    // Draw collectible beacons
    for (const b of state.beacons) {{
      if (b.collected) continue;
      const bob = Math.sin(state.timeSec * 2.8 + b.x) * 0.10;
      const sp = projectPoint([b.x, b.y + bob, b.z], vp, W, H);
      if (!sp) continue;
      const rad = state.genIdx >= 3 ? 16 : 11;
      const gr = fxCtx.createRadialGradient(sp.x, sp.y, 2, sp.x, sp.y, rad);
      gr.addColorStop(0, "rgba(255,244,180,0.95)");
      gr.addColorStop(0.5, "rgba(244,180,74,0.48)");
      gr.addColorStop(1, "rgba(244,180,74,0)");
      fxCtx.fillStyle = gr;
      fxCtx.beginPath();
      fxCtx.arc(sp.x, sp.y, rad, 0, Math.PI * 2);
      fxCtx.fill();
    }}

    // Draw controllable explorer avatar
    const pSp = projectPoint([state.player.x, state.player.y, state.player.z], vp, W, H);
    if (pSp) {{
      fxCtx.beginPath();
      fxCtx.arc(pSp.x, pSp.y, 7, 0, Math.PI * 2);
      fxCtx.fillStyle = "#4fd1c5";
      fxCtx.fill();
      fxCtx.lineWidth = 2;
      fxCtx.strokeStyle = "#ffffff";
      fxCtx.stroke();
    }}

    // Subtle twilight bloom vignette glow for Gen 5
    if (lp.bloom_strength > 0.2) {{
      const lSp = projectPoint(lp.point_light_pos, vp, W, H);
      if (lSp) {{
        const glowR = 54 + lp.bloom_strength * 55;
        const gr = fxCtx.createRadialGradient(lSp.x, lSp.y, 3, lSp.x, lSp.y, glowR);
        gr.addColorStop(0, `rgba(255,196,96,${{(lp.bloom_strength * 0.58).toFixed(2)}})`);
        gr.addColorStop(1, "rgba(255,140,40,0)");
        fxCtx.fillStyle = gr;
        fxCtx.beginPath();
        fxCtx.arc(lSp.x, lSp.y, glowR, 0, Math.PI * 2);
        fxCtx.fill();
      }}
    }}
  }}

  function renderFrame() {{
    const rect = canvas.getBoundingClientRect();
    const W = Math.max(320, Math.round(rect.width || 800));
    const H = Math.max(220, Math.round(rect.height || 450));
    if (canvas.width !== W || canvas.height !== H) {{
      canvas.width = W;
      canvas.height = H;
    }}

    const genCfg = PAYLOAD.gen_configs[state.genIdx];
    const lp = genCfg.lighting_profile;
    const eye = [
      Math.sin(state.azimuth) * Math.cos(state.pitch) * state.camRadius,
      0.85 + Math.sin(state.pitch) * state.camRadius,
      Math.cos(state.azimuth) * Math.cos(state.pitch) * state.camRadius
    ];
    const look = [0.0, 0.72, 0.10];
    const proj = perspective(40 * Math.PI / 180, W / H, 0.2, 40.0);
    const view = lookAt(eye, look);
    const vp = mat4Mul(proj, view);

    if (useGL) {{
      gl.viewport(0, 0, W, H);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

      // Sky pass
      gl.disable(gl.DEPTH_TEST);
      gl.useProgram(skyProg);
      gl.uniform3fv(gl.getUniformLocation(skyProg, "uTop"), lp.sky_top_rgb);
      gl.uniform3fv(gl.getUniformLocation(skyProg, "uHor"), lp.sky_horizon_rgb);
      gl.uniform1f(gl.getUniformLocation(skyProg, "uTime"), state.timeSec);
      gl.uniform1f(gl.getUniformLocation(skyProg, "uAurora"), lp.aurora_strength || 0.0);
      gl.uniform1f(gl.getUniformLocation(skyProg, "uStars"), lp.star_count || 0.0);
      gl.uniform1f(gl.getUniformLocation(skyProg, "uSunDisc"), lp.sun_disc_strength || 0.0);
      gl.uniform3fv(gl.getUniformLocation(skyProg, "uSunCol"), lp.sun_rgb);
      gl.drawArrays(gl.TRIANGLES, 0, 3);

      // 3D Mesh pass
      gl.enable(gl.DEPTH_TEST);
      gl.enable(gl.CULL_FACE);
      gl.cullFace(gl.BACK);
      gl.useProgram(glProg);
      gl.uniformMatrix4fv(gl.getUniformLocation(glProg, "uViewProj"), false, vp);
      gl.uniform3fv(gl.getUniformLocation(glProg, "uEye"), eye);
      gl.uniform3fv(gl.getUniformLocation(glProg, "uSunDir"), lp.sun_dir);
      gl.uniform3fv(gl.getUniformLocation(glProg, "uSunCol"), lp.sun_rgb);
      gl.uniform3fv(gl.getUniformLocation(glProg, "uAmbCol"), lp.ambient_rgb);
      gl.uniform3fv(gl.getUniformLocation(glProg, "uSkyHor"), lp.sky_horizon_rgb);
      gl.uniform3fv(gl.getUniformLocation(glProg, "uSkyTop"), lp.sky_top_rgb);
      gl.uniform3fv(gl.getUniformLocation(glProg, "uFogCol"), lp.fog_rgb);
      gl.uniform1f(gl.getUniformLocation(glProg, "uFogDensity"), lp.fog_density);
      gl.uniform1f(gl.getUniformLocation(glProg, "uSpecStr"), lp.specular_strength);
      gl.uniform1f(gl.getUniformLocation(glProg, "uRimStr"), lp.rim_strength);
      gl.uniform1f(gl.getUniformLocation(glProg, "uPtInt"), lp.point_light_intensity);
      gl.uniform3fv(gl.getUniformLocation(glProg, "uPtPos"), lp.point_light_pos);
      gl.uniform3fv(gl.getUniformLocation(glProg, "uPtCol"), lp.point_light_rgb);
      gl.uniform1f(gl.getUniformLocation(glProg, "uPtRad"), lp.point_light_radius);
      gl.uniform1f(gl.getUniformLocation(glProg, "uWaterRefl"), lp.water_reflection_strength);
      gl.uniform1f(gl.getUniformLocation(glProg, "uWireAlpha"), lp.wireframe_alpha);
      gl.uniform1f(gl.getUniformLocation(glProg, "uWireWidth"), lp.wireframe_width);
      gl.uniform1f(gl.getUniformLocation(glProg, "uUseTex"), genCfg.active_textures.length > 0 ? 1.0 : 0.0);
      gl.uniform1f(gl.getUniformLocation(glProg, "uTime"), state.timeSec);
      gl.uniform1f(gl.getUniformLocation(glProg, "uExposure"), lp.exposure);
      gl.uniform1f(gl.getUniformLocation(glProg, "uBloomStr"), lp.bloom_strength);

      const texBindings = [
        ["uStoneAlb", "stone_albedo.png"],
        ["uStoneNrm", "stone_normal.png"],
        ["uStoneRgh", "stone_roughness.png"],
        ["uStoneAo", "stone_ao.png"],
        ["uMossAlb", "moss_foliage_albedo.png"],
        ["uWaterAlb", "water_caustics_albedo.png"],
        ["uWaterNrm", "water_normal.png"]
      ];
      texBindings.forEach(([uName, fName], unit) => {{
        gl.activeTexture(gl.TEXTURE0 + unit);
        gl.bindTexture(gl.TEXTURE_2D, glTextures[fName]);
        gl.uniform1i(gl.getUniformLocation(glProg, uName), unit);
      }});

      const gm = glMeshes[state.genIdx];
      gl.bindVertexArray(gm.vao);
      gl.drawArrays(gl.TRIANGLES, 0, gm.count);
      gl.bindVertexArray(null);
    }} else {{
      renderCanvas2DFallback(genCfg, lp, eye, vp, W, H);
    }}

    renderOverlayFX(lp, vp, W, H);
  }}

  function updateGameStep(dt) {{
    state.timeSec += dt;
    let dx = 0, dz = 0;
    if (state.keys["KeyW"] || state.keys["ArrowUp"]) dz -= 1;
    if (state.keys["KeyS"] || state.keys["ArrowDown"]) dz += 1;
    if (state.keys["KeyA"] || state.keys["ArrowLeft"]) dx -= 1;
    if (state.keys["KeyD"] || state.keys["ArrowRight"]) dx += 1;

    if (dx !== 0 || dz !== 0) {{
      state.autopilot = false;
      btnAutopilot.textContent = "Autopilot: OFF";
      btnAutopilot.classList.remove("on");
      const len = Math.hypot(dx, dz) || 1;
      state.player.x += (dx / len) * PAYLOAD.studio.move_speed * dt;
      state.player.z += (dz / len) * PAYLOAD.studio.move_speed * dt;
    }} else if (state.autopilot) {{
      state.azimuth += dt * 0.24;
      const nextB = state.beacons.find(b => !b.collected);
      if (nextB) {{
        const vx = nextB.x - state.player.x;
        const vz = nextB.z - state.player.z;
        const d = Math.hypot(vx, vz);
        if (d > 0.05) {{
          const step = Math.min(d, PAYLOAD.studio.move_speed * 0.55 * dt);
          state.player.x += (vx / d) * step;
          state.player.z += (vz / d) * step;
        }}
      }}
    }}

    // Clamp player to diorama radius
    const pr = Math.hypot(state.player.x, state.player.z);
    if (pr > 2.65) {{
      state.player.x = state.player.x / pr * 2.65;
      state.player.z = state.player.z / pr * 2.65;
    }}

    // Collect nearby beacons
    let collectedCount = 0;
    for (const b of state.beacons) {{
      if (!b.collected) {{
        const dist = Math.hypot(state.player.x - b.x, state.player.z - b.z);
        if (dist <= PAYLOAD.studio.collect_radius) {{
          b.collected = true;
          playCollectChime();
        }}
      }}
      if (b.collected) collectedCount++;
    }}
    beaconBadge.textContent = `BEACONS: ${{collectedCount}} / ${{state.beacons.length}}`;
  }}

  function selectGeneration(idx) {{
    state.genIdx = Math.max(0, Math.min(PAYLOAD.generations.length - 1, idx));
    const genEval = PAYLOAD.generations[state.genIdx];
    const genCfg = PAYLOAD.gen_configs[state.genIdx];

    document.querySelectorAll(".gen-btn").forEach((b, i) => {{
      b.classList.toggle("active", i === state.genIdx);
    }});

    hudTitle.textContent = genCfg.title.toUpperCase();
    hudMesh.textContent = `${{genEval.topology.triangle_count.toLocaleString()}} TRIS | ${{genEval.topology.vertex_count.toLocaleString()}} VERTS`;
    genSubtitle.textContent = genCfg.summary;
    statScore.textContent = `${{genEval.composite_score.score_0_100.toFixed(1)}} / 100`;
    statCi.textContent = `95% CI [${{genEval.composite_score.ci_95_low.toFixed(1)}}, ${{genEval.composite_score.ci_95_high.toFixed(1)}}]`;
    statTris.textContent = `${{genEval.topology.triangle_count.toLocaleString()}} tris`;
    statMats.textContent = `${{genEval.topology.material_group_count}} mats | ${{genEval.topology.clean_manifold ? "Manifold OK" : "Check"}}`;

    AXIS_META.forEach(([key]) => {{
      const s = genEval.axes_scores[key];
      axisBarFills[key].style.width = `${{s.score_0_100.toFixed(1)}}%`;
      axisValLabels[key].textContent = `${{s.score_0_100.toFixed(1)}} [${{s.ci_95_low.toFixed(0)}}-${{s.ci_95_high.toFixed(0)}}]`;
    }});

    const activeSet = new Set(genCfg.active_textures);
    Object.entries(texTileEls).forEach(([fname, el]) => {{
      el.classList.toggle("active", activeSet.has(fname));
    }});

    drawProgressionCurve(state.genIdx);
    syncAudioForGen();
    renderFrame();
  }}

  // Interactive controls
  window.addEventListener("keydown", e => {{
    state.keys[e.code] = true;
    if (e.key >= "0" && e.key <= "5") {{
      selectGeneration(Number(e.key));
    }}
  }});
  window.addEventListener("keyup", e => {{
    state.keys[e.code] = false;
  }});

  canvas.addEventListener("pointerdown", e => {{
    state.dragging = true;
    state.lastPointerX = e.clientX;
    state.lastPointerY = e.clientY;
  }});
  window.addEventListener("pointermove", e => {{
    if (!state.dragging) return;
    const dx = e.clientX - state.lastPointerX;
    const dy = e.clientY - state.lastPointerY;
    state.lastPointerX = e.clientX;
    state.lastPointerY = e.clientY;
    state.azimuth -= dx * 0.008;
    state.pitch = Math.max(0.12, Math.min(1.15, state.pitch + dy * 0.006));
    renderFrame();
  }});
  window.addEventListener("pointerup", () => {{ state.dragging = false; }});

  btnAutopilot.addEventListener("click", () => {{
    state.autopilot = !state.autopilot;
    btnAutopilot.textContent = state.autopilot ? "Autopilot: ON" : "Autopilot: OFF";
    btnAutopilot.classList.toggle("on", state.autopilot);
  }});
  btnAudio.addEventListener("click", () => {{
    initAudio();
    if (audioCtx && audioCtx.state === "suspended") audioCtx.resume();
    state.audioOn = !state.audioOn;
    btnAudio.textContent = state.audioOn ? "Audio Synth: ON" : "Audio Synth: OFF";
    btnAudio.classList.toggle("on", state.audioOn);
    syncAudioForGen();
  }});
  btnReset.addEventListener("click", () => {{
    state.beacons.forEach(b => {{ b.collected = false; }});
    state.player.x = PAYLOAD.studio.player_start[0];
    state.player.z = PAYLOAD.studio.player_start[2];
    beaconBadge.textContent = `BEACONS: 0 / ${{state.beacons.length}}`;
    renderFrame();
  }});
  btnStep.addEventListener("click", () => {{
    updateGameStep(0.6);
    renderFrame();
  }});

  // Expose deterministic inspection hook for automated Playwright QA
  window.__EVOLUTION_STUDIO__ = {{
    selectGeneration,
    getState: () => ({{
      genIdx: state.genIdx,
      renderer: useGL ? "webgl2" : "canvas2d",
      collectedBeacons: state.beacons.filter(b => b.collected).length,
      totalBeacons: state.beacons.length
    }}),
    measureViewportRichness: () => {{
      renderFrame();
      const tmp = document.createElement("canvas");
      const sw = 160, sh = 90;
      tmp.width = sw;
      tmp.height = sh;
      const tctx = tmp.getContext("2d");
      tctx.drawImage(canvas, 0, 0, sw, sh);
      tctx.drawImage(fxCanvas, 0, 0, sw, sh);
      const d = tctx.getImageData(0, 0, sw, sh).data;
      let sumChroma = 0, sumLuma = 0, sumLuma2 = 0, sumEdge = 0;
      const n = sw * sh;
      for (let i = 0; i < n; i++) {{
        const r = d[i*4], g = d[i*4+1], b = d[i*4+2];
        const l = 0.299 * r + 0.587 * g + 0.114 * b;
        sumLuma += l;
        sumLuma2 += l * l;
        sumChroma += Math.max(r, g, b) - Math.min(r, g, b);
        if (i % sw > 0) {{
          const pr = d[(i-1)*4], pg = d[(i-1)*4+1], pb = d[(i-1)*4+2];
          sumEdge += Math.abs(r - pr) + Math.abs(g - pg) + Math.abs(b - pb);
        }}
      }}
      const meanL = sumLuma / n;
      const stdL = Math.sqrt(Math.max(0, sumLuma2 / n - meanL * meanL));
      const meanChroma = sumChroma / n;
      const meanEdge = sumEdge / n;
      return {{
        luma_std: Number(stdL.toFixed(3)),
        chroma_mean: Number(meanChroma.toFixed(3)),
        edge_energy: Number(meanEdge.toFixed(3)),
        richness_index: Number((stdL * 0.45 + meanChroma * 1.15 + meanEdge * 0.55).toFixed(3))
      }};
    }}
  }};

  let lastTs = performance.now();
  function tick(ts) {{
    const dt = Math.min(0.05, Math.max(0.001, (ts - lastTs) / 1000));
    lastTs = ts;
    updateGameStep(dt);
    renderFrame();
    requestAnimationFrame(tick);
  }}

  selectGeneration(0);
  requestAnimationFrame(tick);
}})();
</script>
</body>
</html>
"""


def build_studio_html(
    scenes: Sequence[SceneMesh],
    audit: Mapping[str, Any],
    repo_root: Path,
    cell: Mapping[str, Any],
) -> Dict[str, Any]:
    """Compile the zero-CDN standalone interactive 3D Game Evolution Studio HTML artifact."""
    tex_dir = repo_root / str(cell["outputs"]["textures_dir"])
    tex_uris: Dict[str, str] = {}
    for fname in sorted(audit["pbr_textures"]["maps"].keys()):
        tex_uris[fname] = _encode_png_data_uri(tex_dir / fname)

    payload = {
        "schema_id": "evolution_studio_payload_v1",
        "meshes": [_serialize_scene_for_studio(s, cell) for s in scenes],
        "materials": cell["mesh_profile"]["materials"],
        "gen_configs": cell["generations"],
        "generations": audit["generations"],
        "textures": tex_uris,
        "studio": cell["studio_profile"],
    }
    payload_json = json.dumps(payload, separators=(",", ":"), sort_keys=True)
    html_text = _build_studio_html_document(payload_json)

    out_path = repo_root / str(cell["outputs"]["studio_html"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_text, encoding="utf-8")
    return {
        "path": str(out_path),
        "bytes": int(out_path.stat().st_size),
    }
