async function api(path, opts = {}) {
  const res = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
  if (!res.ok) throw new Error(`${res.status}: ${await res.text()}`);
  return res.json();
}

let currentBounds = null;

function updateLayerVisibility() {
  document.getElementById("img-sar").style.display = document.getElementById("chk-sar").checked ? "block" : "none";
  document.getElementById("img-pred").style.display = document.getElementById("chk-pred").checked ? "block" : "none";
  document.getElementById("img-unc").style.display = document.getElementById("chk-unc").checked ? "block" : "none";
  document.getElementById("img-gt").style.display = document.getElementById("chk-gt").checked ? "block" : "none";
  document.getElementById("img-jrc").style.display = document.getElementById("chk-jrc").checked ? "block" : "none";
}

for (const id of ["chk-sar", "chk-pred", "chk-unc", "chk-gt", "chk-jrc"]) {
  document.getElementById(id).onchange = updateLayerVisibility;
}

document.getElementById("map-viewport").onmousemove = (ev) => {
  if (!currentBounds) return;
  const rect = ev.currentTarget.getBoundingClientRect();
  const rx = Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width));
  const ry = Math.max(0, Math.min(1, 1.0 - (ev.clientY - rect.top) / rect.height));
  const [minLon, minLat, maxLon, maxLat] = currentBounds;
  const lon = (minLon + rx * (maxLon - minLon)).toFixed(4);
  const lat = (minLat + ry * (maxLat - minLat)).toFixed(4);
  document.getElementById("coord-readout").textContent = `EPSG:4326 Lat=${lat}, Lon=${lon} | Bounds=[${currentBounds.map((v) => v.toFixed(3)).join(", ")}]`;
};

async function runInference() {
  const chipId = document.getElementById("chip-select").value;
  const modelName = document.getElementById("model-select").value;
  if (!chipId) return;
  const res = await api(`/api/chips/${chipId}/infer`, {
    method: "POST",
    body: JSON.stringify({ model_name: modelName }),
  });
  currentBounds = res.bounds_wgs84;
  document.getElementById("coord-readout").textContent = `Bounds [${res.bounds_wgs84.map((v) => v.toFixed(3)).join(", ")}]`;
  document.getElementById("img-sar").src = res.overlays.sar_composite;
  document.getElementById("img-pred").src = res.overlays.flood_prediction;
  document.getElementById("img-unc").src = res.overlays.uncertainty;
  if (res.overlays.ground_truth) document.getElementById("img-gt").src = res.overlays.ground_truth;
  if (res.overlays.jrc_perm_water) document.getElementById("img-jrc").src = res.overlays.jrc_perm_water;

  document.getElementById("kpi-iou").textContent = res.iou !== null ? `${res.iou.toFixed(3)} / ${res.dice.toFixed(3)}` : "N/A";
  document.getElementById("kpi-latency").textContent = `${res.inference_ms.toFixed(1)} ms (${res.model_name})`;
  document.getElementById("kpi-area").textContent = `${res.predicted_flood_area_km2.toFixed(2)} km^2`;
  document.getElementById("kpi-area-err").textContent = `True=${res.true_flood_area_km2.toFixed(2)} km^2 (err=${res.area_error_km2.toFixed(2)} km^2)`;
  document.getElementById("kpi-unc").textContent = `H=${res.mean_uncertainty_entropy.toFixed(3)} | JRC FP=${res.perm_water_fp_rate !== null ? (res.perm_water_fp_rate * 100).toFixed(1) + "%" : "N/A"}`;
  document.getElementById("kpi-geojson").textContent = `${res.geojson_feature_count} GeoJSON polygons`;

  document.getElementById("provenance-box").innerHTML =
    `<strong>${res.chip_id}</strong> (${res.event} · <code>${res.split}</code>) | Model: <code>${res.model_name}</code> (thr=${res.threshold_used})<br/>` +
    `CRS: <code>${res.provenance.crs}</code> &rarr; <code>${res.provenance.equal_area_crs}</code><br/>` +
    `S1 SHA256: <code>${res.provenance.s1_sha256.slice(0, 20)}...</code>`;
}

function renderQueue(chips) {
  const testFirst = [...chips].sort((a, b) => (a.split === "test" ? -1 : 1) - (b.split === "test" ? -1 : 1));
  document.getElementById("queue-body").innerHTML = testFirst.slice(0, 20).map((c) => `
    <tr>
      <td><strong>${c.chip_id}</strong><div style="font-size:11px;color:var(--muted);">${c.split} · valid ${(c.valid_pixel_ratio * 100).toFixed(0)}%</div></td>
      <td>${c.true_flood_area_km2.toFixed(2)} km^2</td>
      <td><span class="badge b-${c.review_status}">${c.review_status}</span></td>
      <td>
        <button onclick="reviewChip('${c.chip_id}', 'confirmed_flood')">Confirm</button>
        <button onclick="reviewChip('${c.chip_id}', 'perm_water_artifact')">Perm-Water</button>
      </td>
    </tr>
  `).join("");
}

function renderBench(bench) {
  const body = document.getElementById("bench-body");
  if (!bench.available) {
    body.innerHTML = '<tr><td colspan="8">Run scripts/benchmark.py first.</td></tr>';
    return;
  }
  const order = ["s1_threshold", "unet", "deeplab"];
  body.innerHTML = order.filter((k) => bench.models[k]).map((k) => {
    const m = bench.models[k];
    return `
      <tr>
        <td><strong>${m.model_name}</strong></td>
        <td>${m.iou.toFixed(4)}</td>
        <td>${m.dice.toFixed(4)}</td>
        <td>${m.precision.toFixed(4)}</td>
        <td>${m.recall.toFixed(4)}</td>
        <td>${(m.perm_water_fp_rate * 100).toFixed(2)}%</td>
        <td>${m.mean_abs_area_error_km2_per_chip.toFixed(3)} km^2</td>
        <td>${m.p50_latency_ms_per_chip.toFixed(1)} / ${m.p95_latency_ms_per_chip.toFixed(1)} ms</td>
      </tr>
    `;
  }).join("");
}

window.reviewChip = async (chipId, status) => {
  await api(`/api/chips/${chipId}/review`, {
    method: "POST",
    body: JSON.stringify({ status, reviewer: "geo-analyst", note: `Marked ${status} from UI` }),
  });
  await refreshAll(false);
};

document.getElementById("btn-infer").onclick = runInference;
document.getElementById("btn-export-geojson").onclick = () => {
  const chipId = document.getElementById("chip-select").value;
  const modelName = document.getElementById("model-select").value;
  window.open(`/api/chips/${chipId}/geojson?model_name=${modelName}`, "_blank");
};

async function refreshAll(autoInfer = true) {
  const [health, ov, chips, bench] = await Promise.all([
    api("/api/health"), api("/api/overview"), api("/api/chips"), api("/api/benchmark"),
  ]);
  document.getElementById("status-pill").textContent = health.model_bundle_ready ? "Geo-Bundle Ready (CPU)" : "Training Required";
  document.getElementById("kpi-chips").textContent = `${ov.chip_count} chips`;
  document.getElementById("kpi-leak").textContent = `Event overlap=${ov.leakage_checks.event_overlap_count ?? 0} · Spatial overlap=${ov.leakage_checks.spatial_overlap_pairs ?? 0}`;

  const sel = document.getElementById("chip-select");
  if (!sel.options.length && chips.length) {
    const sorted = [...chips].sort((a, b) => (a.split === "test" ? -1 : 1) - (b.split === "test" ? -1 : 1) || b.flood_pixel_ratio - a.flood_pixel_ratio);
    sel.innerHTML = sorted.map((c) => `<option value="${c.chip_id}">${c.chip_id} (${c.split}, flood ${(c.flood_pixel_ratio * 100).toFixed(1)}%)</option>`).join("");
  }
  renderQueue(chips);
  renderBench(bench);
  if (autoInfer && sel.value) {
    await runInference();
  }
}

refreshAll(true).catch((e) => { document.getElementById("status-pill").textContent = "Err: " + e.message; });
