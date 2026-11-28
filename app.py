"""FastAPI service and CAD/CAM inspection UI for deterministic CNC Image-to-SVG/DXF reconstruction."""

from __future__ import annotations

import base64
import time
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response

from vectorizer import EngineMode, SymmetryMode, export_dxf, vectorize_cnc

app = FastAPI(
    title="VectorForge CNC CAD/CAM Reconstruction Engine",
    description="Deterministic CNC CAD Centerline, Polygonal Fretwork, Graphic Contour, Shapely CAM Validator, and R2010 DXF exporter.",
    version="4.0.0",
)

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


@app.get("/health")
def health() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok"}


@app.post("/vectorize")
async def vectorize_endpoint(
    file: UploadFile = File(...),
    target_width_mm: float = Form(100.0),
    mode: EngineMode = Form("auto"),
    kerf_mm: float = Form(0.2),
    min_bridge_mm: float = Form(1.0),
    min_hole_mm: float = Form(0.8),
    symmetry_mode: SymmetryMode = Form("none"),
    angle_snap: bool = Form(True),
    snap_hole_diameters: bool = Form(True),
    response_format: Literal["json", "svg", "dxf"] = Form("json"),
) -> Response:
    """Reconstruct CAD/CAM SVG or R2010 DXF geometry in millimeters with manufacturability checks."""
    filename = file.filename or "upload.png"
    suffix = Path(filename).suffix.lower()
    if suffix and suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{suffix}'. Allowed: PNG, JPG, WebP.",
        )

    if target_width_mm <= 0 or target_width_mm > 10000:
        raise HTTPException(
            status_code=422,
            detail="target_width_mm must be between 0 and 10000 mm.",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    started = time.perf_counter()
    try:
        result = vectorize_cnc(
            raw_bytes,
            target_width_mm=target_width_mm,
            mode=mode,
            kerf_mm=kerf_mm,
            min_bridge_mm=min_bridge_mm,
            min_hole_mm=min_hole_mm,
            symmetry_mode=symmetry_mode,
            angle_snap=angle_snap,
            snap_hole_diameters=snap_hole_diameters,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Vectorization failed: {exc}") from exc

    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
    stem = Path(filename).stem or "cnc-part"

    if response_format == "svg":
        return Response(
            content=result.svg,
            media_type="image/svg+xml",
            headers={"Content-Disposition": f'attachment; filename="{stem}.svg"'},
        )
    if response_format == "dxf":
        dxf_bytes = export_dxf(result.svg)
        return Response(
            content=dxf_bytes,
            media_type="application/dxf",
            headers={"Content-Disposition": f'attachment; filename="{stem}.dxf"'},
        )

    preprocessed_b64 = base64.b64encode(result.preprocessed.png_bytes).decode("ascii")
    return JSONResponse(
        content={
            "filename": f"{stem}.svg",
            "svg": result.svg,
            "width_mm": result.width_mm,
            "height_mm": result.height_mm,
            "pixel_width": result.pixel_width,
            "pixel_height": result.pixel_height,
            "original_width": result.original_width,
            "original_height": result.original_height,
            "upscale_factor": result.upscale_factor,
            "requested_mode": result.requested_mode,
            "resolved_mode": result.resolved_mode,
            "outer_count": result.outer_count,
            "hole_count": result.hole_count,
            "feature_count": result.feature_count,
            "line_count": result.line_count,
            "circle_count": result.circle_count,
            "arc_count": result.arc_count,
            "bezier_count": result.bezier_count,
            "deduped_segments": result.deduped_segments,
            "symmetry_mode": result.symmetry_mode,
            "validation": asdict(result.validation),
            "otsu_threshold": result.preprocessed.otsu_threshold,
            "svg_bytes": len(result.svg.encode("utf-8")),
            "elapsed_ms": elapsed_ms,
            "preprocessed_data_url": f"data:image/png;base64,{preprocessed_b64}",
        }
    )


@app.post("/export-dxf")
async def export_dxf_endpoint(
    svg: str = Form(...),
    filename: str = Form("cnc-part.dxf"),
) -> Response:
    """Convert a VectorForge millimeter SVG into an ASCII R2010 DXF file."""
    if not svg.strip():
        raise HTTPException(status_code=400, detail="SVG payload is empty.")
    try:
        dxf_bytes = export_dxf(svg)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"DXF export failed: {exc}") from exc
    safe_name = Path(filename).stem or "cnc-part"
    return Response(
        content=dxf_bytes,
        media_type="application/dxf",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}.dxf"'},
    )


_INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>VectorForge — CNC CAD/CAM Vectorizer</title>
  <style>
    :root { --bg: #f8fafc; --surface: #ffffff; --border: #e2e8f0; --ink: #0f172a; --muted: #475569; --accent: #2563eb; }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--ink); }
    header { display: flex; align-items: center; justify-content: space-between; padding: 14px 24px; background: var(--surface); border-bottom: 1px solid var(--border); gap: 12px; }
    header h1 { margin: 0; font-size: 17px; font-weight: 600; }
    .actions { display: flex; gap: 8px; }
    .layout { display: grid; grid-template-columns: 310px 1fr; min-height: calc(100vh - 55px); }
    aside { background: var(--surface); border-right: 1px solid var(--border); padding: 20px; display: flex; flex-direction: column; gap: 14px; }
    label { display: block; font-size: 12px; font-weight: 600; margin-bottom: 5px; }
    input[type="file"], input[type="number"], select { width: 100%; padding: 8px 10px; border: 1px solid var(--border); border-radius: 6px; font-size: 13px; background: var(--surface); font-variant-numeric: tabular-nums; }
    .row3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; }
    .btn { padding: 9px 14px; border-radius: 6px; border: 1px solid var(--border); background: var(--surface); font-size: 13px; font-weight: 600; cursor: pointer; }
    .btn-primary { background: var(--accent); color: #fff; border-color: transparent; }
    .btn:disabled { opacity: 0.45; cursor: not-allowed; }
    main { padding: 20px 24px; display: flex; flex-direction: column; gap: 14px; }
    .tabs { display: inline-flex; gap: 4px; background: #e2e8f0; padding: 4px; border-radius: 6px; align-self: flex-start; }
    .tab-btn { border: none; background: transparent; padding: 6px 12px; font-size: 12px; font-weight: 600; color: var(--muted); border-radius: 4px; cursor: pointer; }
    .tab-btn.active { background: var(--surface); color: var(--ink); }
    .metrics { display: flex; flex-wrap: wrap; gap: 16px; font-size: 12px; color: var(--muted); font-variant-numeric: tabular-nums; background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 10px 16px; }
    .metrics strong { color: var(--ink); }
    .compare { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; flex: 1; }
    .pane { background: var(--surface); border: 1px solid var(--border); border-radius: 8px; display: flex; flex-direction: column; overflow: hidden; min-height: 460px; }
    .pane-head { padding: 10px 14px; border-bottom: 1px solid var(--border); font-size: 12px; font-weight: 600; display: flex; justify-content: space-between; }
    .pane-body { flex: 1; display: flex; align-items: center; justify-content: center; padding: 16px; background: #f8fafc; overflow: auto; }
    .pane-body img, .pane-body svg { max-width: 100%; max-height: 64vh; height: auto; background: #fff; border: 1px solid var(--border); }
    pre { margin: 0; padding: 16px; font-size: 12px; font-family: ui-monospace, monospace; background: #f8fafc; overflow: auto; flex: 1; white-space: pre-wrap; word-break: break-all; }
    .warn-box { font-size: 12px; padding: 10px; border-radius: 6px; background: #fffbeb; border: 1px solid #fde68a; color: #78350f; }
    .hidden { display: none !important; }
  </style>
</head>
<body>
  <header>
    <h1>VectorForge CNC CAD/CAM Engine</h1>
    <div class="actions">
      <button id="downloadDxfBtn" class="btn" disabled>Download DXF</button>
      <button id="downloadBtn" class="btn btn-primary" disabled>Download SVG</button>
    </div>
  </header>
  <div class="layout">
    <aside>
      <div>
        <label for="fileInput">Source Drawing / Fretwork / Logo</label>
        <input id="fileInput" type="file" accept=".png,.jpg,.jpeg,.webp" />
      </div>
      <div>
        <label for="modeSelect">Reconstruction Mode</label>
        <select id="modeSelect">
          <option value="auto" selected>Auto (CAD / Fretwork / Graphic)</option>
          <option value="cad_centerline">CAD Centerline (Technical)</option>
          <option value="polygonal_fretwork">Polygonal / Fretwork (Straight + Arcs)</option>
          <option value="contour_logo">Graphic / Illustration Fill</option>
        </select>
      </div>
      <div>
        <label for="widthMmInput">Target Physical Width (mm)</label>
        <input id="widthMmInput" type="number" min="1" max="5000" step="1" value="100" />
      </div>
      <div>
        <label for="presetSelect">CNC Machine Preset</label>
        <select id="presetSelect">
          <option value="laser">CO2 / Fiber Laser (0.2 / 1.0 mm)</option>
          <option value="plasma">Plasma Cutter (1.5 / 2.5 mm)</option>
          <option value="router">CNC Router (3.175 / 3.2 mm)</option>
        </select>
      </div>
      <div class="row3">
        <div><label>Kerf</label><input id="kerfInput" type="number" step="0.05" value="0.2" /></div>
        <div><label>Bridge</label><input id="bridgeInput" type="number" step="0.1" value="1.0" /></div>
        <div><label>Min Ø</label><input id="holeInput" type="number" step="0.1" value="0.8" /></div>
      </div>
      <button id="runBtn" class="btn btn-primary" disabled>Reconstruct CAM Vector</button>
      <div id="warnBox" class="warn-box hidden"></div>
    </aside>
    <main>
      <div class="tabs" role="tablist">
        <button class="tab-btn active" data-view="side-by-side" type="button">Side-by-Side</button>
        <button class="tab-btn" data-view="xml" type="button">SVG XML</button>
      </div>
      <div class="metrics" id="metricsBar">
        <span>Mode: <strong>—</strong></span>
        <span>Size: <strong>—</strong></span>
        <span>Outer / Pockets / Score: <strong>—</strong></span>
        <span>L / ◯ / A / C: <strong>—</strong></span>
        <span>Hazards: <strong>—</strong></span>
      </div>
      <div id="sideView" class="compare">
        <div class="pane"><div class="pane-head"><span>Original Raster</span></div><div class="pane-body" id="origPane">Upload an image to begin.</div></div>
        <div class="pane"><div class="pane-head"><span>CAM SVG (mm)</span><span id="svgMeta"></span></div><div class="pane-body" id="svgPane">No SVG yet.</div></div>
      </div>
      <div id="xmlView" class="pane hidden"><div class="pane-head"><span>CAM-Ready SVG XML</span></div><pre id="xmlCode"></pre></div>
    </main>
  </div>
  <script>
    const fileInput = document.getElementById("fileInput");
    const modeSelect = document.getElementById("modeSelect");
    const widthMmInput = document.getElementById("widthMmInput");
    const presetSelect = document.getElementById("presetSelect");
    const kerfInput = document.getElementById("kerfInput");
    const bridgeInput = document.getElementById("bridgeInput");
    const holeInput = document.getElementById("holeInput");
    const runBtn = document.getElementById("runBtn");
    const downloadBtn = document.getElementById("downloadBtn");
    const downloadDxfBtn = document.getElementById("downloadDxfBtn");
    const warnBox = document.getElementById("warnBox");
    let currentSvg = "";
    let currentFilename = "cnc-part.svg";
    presetSelect.onchange = () => {
      const m = { laser: [0.2, 1.0, 0.8], plasma: [1.5, 2.5, 3.0], router: [3.175, 3.2, 3.2] }[presetSelect.value];
      kerfInput.value = m[0]; bridgeInput.value = m[1]; holeInput.value = m[2];
    };
    document.querySelectorAll(".tab-btn").forEach((b) => b.onclick = () => {
      document.querySelectorAll(".tab-btn").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      document.getElementById("sideView").classList.toggle("hidden", b.dataset.view !== "side-by-side");
      document.getElementById("xmlView").classList.toggle("hidden", b.dataset.view !== "xml");
    });
    fileInput.onchange = () => {
      const f = fileInput.files && fileInput.files[0];
      if (!f) return;
      runBtn.disabled = false;
      document.getElementById("origPane").innerHTML = `<img src="${URL.createObjectURL(f)}" />`;
      runVectorize();
    };
    async function runVectorize() {
      const f = fileInput.files && fileInput.files[0];
      if (!f) return;
      const form = new FormData();
      form.append("file", f);
      form.append("target_width_mm", widthMmInput.value || "100");
      form.append("mode", modeSelect.value);
      form.append("kerf_mm", kerfInput.value);
      form.append("min_bridge_mm", bridgeInput.value);
      form.append("min_hole_mm", holeInput.value);
      form.append("response_format", "json");
      const res = await fetch("/vectorize", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) return;
      currentSvg = data.svg; currentFilename = data.filename;
      downloadBtn.disabled = false; downloadDxfBtn.disabled = false;
      document.getElementById("svgPane").innerHTML = data.svg;
      document.getElementById("xmlCode").textContent = data.svg;
      document.getElementById("svgMeta").textContent = `${data.width_mm} x ${data.height_mm} mm`;
      const warns = (data.validation && data.validation.warnings) || [];
      warnBox.classList.toggle("hidden", warns.length === 0);
      warnBox.textContent = warns.length ? `${warns.length} CAM hazard(s): ${warns[0].title}` : "";
      document.getElementById("metricsBar").innerHTML = `
        <span>Mode: <strong>${data.resolved_mode}</strong></span>
        <span>Size: <strong>${data.width_mm} x ${data.height_mm} mm</strong></span>
        <span>Outer / Pockets / Score: <strong>${data.outer_count} / ${data.hole_count} / ${data.feature_count}</strong></span>
        <span>L / ◯ / A / C: <strong>${data.line_count} / ${data.circle_count} / ${data.arc_count} / ${data.bezier_count}</strong></span>
        <span>Hazards: <strong>${warns.length}</strong></span>
      `;
    }
    runBtn.onclick = runVectorize;
    downloadBtn.onclick = () => {
      const a = document.createElement("a");
      a.href = URL.createObjectURL(new Blob([currentSvg], { type: "image/svg+xml" }));
      a.download = currentFilename; a.click();
    };
    downloadDxfBtn.onclick = async () => {
      const form = new FormData();
      form.append("svg", currentSvg);
      form.append("filename", currentFilename.replace(/\\.svg$/, ".dxf"));
      const res = await fetch("/export-dxf", { method: "POST", body: form });
      const blob = await res.blob();
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = currentFilename.replace(/\\.svg$/, ".dxf"); a.click();
    };
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    """Serve the CNC CAD/CAM inspection web interface."""
    return HTMLResponse(content=_INDEX_HTML)
