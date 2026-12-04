"""Live terminal & browser dashboard for the running cuad-opt leaderboard and budget.

Automatically switches chart mode:
- Pareto runs: Combined F1 vs. USD/1k scatter plot with Pareto frontier.
- Zero-LLM accuracy runs (`no-llm`): Chronological Combined F1 progression staircase
  with running-best line, per-agent color coding, and Round 1 LLM reference bars.

Usage:
    uv run python scripts/watch.py                    # terminal mode, refreshes every 15s
    uv run python scripts/watch.py --once             # single terminal snapshot
    uv run python scripts/watch.py --web --port 8788  # live local web dashboard
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import tarfile
import time
from pathlib import Path

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scaling.launch import DEFAULT_LOCAL_WORLD_PORT, resolve_local_backend_urls  # noqa: E402
from scripts._common import apply_local_stack_tokens, load_env  # noqa: E402


def _load_world_creds(backend: str = "modal", world_port: int = DEFAULT_LOCAL_WORLD_PORT) -> tuple[str, str]:
    env = load_env(PROJECT_ROOT, include_msgboard=False)
    if backend == "local":
        env = apply_local_stack_tokens(env, PROJECT_ROOT)
        world_url = resolve_local_backend_urls(world_port=world_port)["host_world_url"]
        return world_url, env["LEGION_WORLD_ADMIN_TOKEN"].strip()
    return env["CUAD_WORLD_URL"].strip().rstrip("/"), env["LEGION_WORLD_ADMIN_TOKEN"].strip()


def _fetch_state(world_url: str, admin_token: str) -> dict:
    headers = {"X-World-Token": admin_token}
    with httpx.Client(timeout=60.0, follow_redirects=True) as client:
        r = client.get(f"{world_url}/_admin/state", headers=headers)
        if r.status_code == 200:
            return r.json()
        if r.status_code != 404:
            r.raise_for_status()
        r = client.get(f"{world_url}/_admin/export", headers=headers)
        r.raise_for_status()
        with tarfile.open(fileobj=io.BytesIO(r.content), mode="r:gz") as tar:
            tf = tar.extractfile("export.json")
            assert tf is not None
            return json.loads(tf.read().decode("utf-8"))


def _render_text(state: dict) -> str:
    b = state.get("budget", {})
    lines = [
        f"Run: {state.get('run_id')}   |   "
        f"World Spend: ${b.get('spent_usd', 0):.4f} / ${b.get('budget_cap_usd', 0):.2f} "
        f"(OpenRouter=${b.get('openrouter_usd', 0):.4f}, Jev=${b.get('jev_usd', 0):.4f}, GPU=${b.get('gpu_usd', 0):.4f})",
        "",
        "DEV LEADERBOARD (* = Winner / Pareto)",
        f"  {'Candidate':26s} {'Agent':16s} {'CombF1':>7s} {'PresF1':>7s} {'SpanF1':>7s} {'$/1k':>8s} {'p95s':>6s}  Note",
        "  " + "-" * 104,
    ]
    for row in state.get("dev_leaderboard", []):
        mark = "*" if row.get("is_pareto") else " "
        lines.append(
            f" {mark}{row['candidate_id']:26s} {row['agent']:16s} "
            f"{row['combined_f1']:7.4f} {row['presence_f1']:7.4f} {row['span_f1']:7.4f} "
            f"${row['usd_per_1k_docs']:7.2f} {row['p95_s']:6.1f}  {row['note'][:38]}"
        )
    arts = state.get("artifacts", [])
    if arts:
        lines.append("\nTRAINED ARTIFACTS")
        for a in arts:
            kind = "L4 GPU" if a.get("use_gpu") else "CPU"
            lines.append(
                f"  - {a['artifact_name']} ({kind}, by {a['agent']}, cost=${a['train_cost_usd']:.4f}, {a['elapsed_s']:.1f}s): {a.get('note', '')}"
            )
    smokes = [c for c in state.get("candidates", []) if c.get("split") == "smoke"][-5:]
    if smokes:
        lines.append("\nRECENT SMOKE EVALS (8 PDFs)")
        for c in smokes:
            lines.append(
                f"  - {c['candidate_id']:26s} {c['agent']:16s} comb={c['combined_f1']:.4f} "
                f"$/1k=${c['usd_per_1k_docs']:6.2f} p95={c['p95_s']:5.1f}s  {c['note'][:38]}"
            )
    return "\n".join(lines)


_DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>cuad-opt Live Dashboard</title>
  <style>
    :root { --bg: #0f1117; --card: #171a23; --border: #272c3a; --fg: #e7eaf0; --muted: #8f98ad; --accent: #38bdf8; --green: #22c55e; --amber: #f59e0b; }
    * { box-sizing: border-box; }
    body { margin: 0; padding: 24px; font-family: -apple-system, BlinkMacSystemFont, "Inter", sans-serif; background: var(--bg); color: var(--fg); }
    .wrap { max-width: 1200px; margin: 0 auto; display: grid; gap: 18px; }
    .header { display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 12px; }
    h1 { margin: 0; font-size: 20px; font-weight: 600; }
    .meta { color: var(--muted); font-size: 13px; }
    .cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }
    .label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }
    .val { font-size: 22px; font-weight: 600; margin-top: 4px; font-variant-numeric: tabular-nums; }
    .sub { font-size: 12px; color: var(--muted); margin-top: 2px; }
    .bar { height: 6px; background: #232837; border-radius: 999px; overflow: hidden; margin-top: 8px; }
    .bar-fill { height: 100%; background: var(--accent); transition: width 0.3s; }
    table { width: 100%; border-collapse: collapse; font-size: 13px; font-variant-numeric: tabular-nums; }
    th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); font-weight: 500; font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; }
    tr.pareto td:first-child { color: var(--green); font-weight: 600; }
    .pill { display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px; background: rgba(34,197,94,0.14); color: var(--green); margin-left: 6px; }
    .legend { display: flex; flex-wrap: wrap; gap: 14px; margin-bottom: 10px; font-size: 12px; color: var(--muted); }
    .leg-item { display: inline-flex; align-items: center; gap: 6px; }
    .swatch { width: 10px; height: 10px; border-radius: 999px; display: inline-block; }
    .chart-box { width: 100%; overflow-x: auto; }
    svg text { fill: var(--muted); font-size: 11px; font-family: inherit; }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="header">
      <h1 id="page-title">cuad-opt Live Dashboard</h1>
      <div class="meta" id="status">Loading...</div>
    </div>
    <div class="cards">
      <div class="card">
        <div class="label">World Spend</div>
        <div class="val" id="spend">-</div>
        <div class="sub" id="spend-sub">-</div>
        <div class="bar"><div class="bar-fill" id="spend-bar" style="width:0%"></div></div>
      </div>
      <div class="card">
        <div class="label" id="c2-label">Best Dev Combined F1</div>
        <div class="val" id="best-f1">-</div>
        <div class="sub" id="best-f1-sub">-</div>
      </div>
      <div class="card">
        <div class="label" id="c3-label">Best Breakdown</div>
        <div class="val" id="best-cost">-</div>
        <div class="sub" id="best-cost-sub">-</div>
      </div>
      <div class="card">
        <div class="label">Submissions &amp; Models</div>
        <div class="val" id="counts">-</div>
        <div class="sub" id="counts-sub">-</div>
      </div>
    </div>
    <div class="card">
      <div class="label" id="chart-title" style="margin-bottom:8px;">Progress</div>
      <div class="legend" id="legend"></div>
      <div class="chart-box" id="chart"></div>
    </div>
    <div class="card" id="art-card" style="display:none;">
      <div class="label" style="margin-bottom:8px;">Trained Model Artifacts (Modal L4 / CPU)</div>
      <table>
        <thead><tr><th>Artifact</th><th>Agent</th><th>Compute</th><th>Train Cost</th><th>Time</th><th>Note</th></tr></thead>
        <tbody id="art-body"></tbody>
      </table>
    </div>
    <div class="card">
      <div class="label" style="margin-bottom:8px;">Dev Leaderboard (40 PDFs)</div>
      <table>
        <thead><tr><th>Candidate</th><th>Agent</th><th>Comb F1</th><th>Pres F1</th><th>Span F1</th><th>$/1k docs</th><th>p95 (s)</th><th>Note</th></tr></thead>
        <tbody id="dev-body"></tbody>
      </table>
    </div>
    <div class="card" id="smoke-card" style="display:none;">
      <div class="label" style="margin-bottom:8px;">Recent Smoke Evals (8 PDFs)</div>
      <table>
        <thead><tr><th>Candidate</th><th>Agent</th><th>Comb F1</th><th>Pres F1</th><th>Span F1</th><th>$/1k docs</th><th>p95 (s)</th><th>Note</th></tr></thead>
        <tbody id="smoke-body"></tbody>
      </table>
    </div>
  </div>
<script>
const PALETTE = ['#38bdf8', '#a78bfa', '#f472b6', '#fb923c', '#2dd4bf', '#facc15', '#818cf8'];
function esc(s){ return String(s ?? '').replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m])); }

function agentColorMap(rows){
  const names = [...new Set(rows.map(r => r.agent).filter(a => a && a !== 'baseline'))].sort();
  const map = { baseline: '#f59e0b' };
  names.forEach((n, i) => { map[n] = PALETTE[i % PALETTE.length]; });
  return map;
}

function drawAccuracyTimeline(devRows, allCandidates){
  const chrono = [...devRows].sort((a,b) => String(a.ts||'').localeCompare(String(b.ts||'')));
  const colors = agentColorMap(chrono);
  const leg = document.getElementById('legend');
  leg.innerHTML = [
    '<span class="leg-item"><span class="swatch" style="background:#22c55e;"></span>Running #1 Best</span>',
    '<span class="leg-item"><span class="swatch" style="background:#f59e0b;"></span>Ref: Gemini 2.5 Flash (0.763)</span>',
    '<span class="leg-item"><span class="swatch" style="background:#38bdf8;opacity:0.65;"></span>Ref: Flash-Lite (0.713)</span>',
    ...Object.entries(colors).filter(([k]) => k !== 'baseline').map(([k,c]) =>
      `<span class="leg-item"><span class="swatch" style="background:${c};"></span>${esc(k)}</span>`
    )
  ].join('');

  if(!chrono.length){
    document.getElementById('chart').innerHTML = '<div class="meta">Waiting for first dev evaluation...</div>';
    return;
  }

  const W = 980, H = 310, P = {l:56, r:170, t:22, b:40};
  const n = chrono.length;
  const minF1 = 0.0;
  const maxF1 = Math.min(1.0, Math.ceil(Math.max(0.82, ...chrono.map(r => r.combined_f1 + 0.06)) * 10) / 10);
  const sx = i => P.l + (n === 1 ? (W - P.l - P.r) * 0.15 : (i / (n - 1)) * (W - P.l - P.r));
  const sy = y => H - P.b - ((y - minF1) / Math.max(0.1, maxF1 - minF1)) * (H - P.t - P.b);

  let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">`;
  // Y gridlines
  const steps = 5;
  for(let i=0;i<=steps;i++){
    const fv = minF1 + (i/steps)*(maxF1-minF1), y = sy(fv);
    svg += `<line x1="${P.l}" y1="${y}" x2="${W-P.r}" y2="${y}" stroke="#232837" />`;
    svg += `<text x="${P.l-8}" y="${y+4}" text-anchor="end">${fv.toFixed(2)}</text>`;
  }

  // Round 1 LLM reference bars
  const refs = [
    { y: 0.7625, label: 'R1 Gemini 2.5 Flash (0.763)', col: '#f59e0b' },
    { y: 0.7132, label: 'R1 Flash-Lite (0.713)', col: '#38bdf8' },
  ];
  for(const ref of refs){
    if(ref.y <= maxF1){
      const ry = sy(ref.y);
      svg += `<line x1="${P.l}" y1="${ry}" x2="${W-P.r}" y2="${ry}" stroke="${ref.col}" stroke-opacity="0.55" stroke-width="1.5" stroke-dasharray="5 4" />`;
      svg += `<text x="${W-P.r+8}" y="${ry+4}" fill="${ref.col}" style="fill:${ref.col};font-size:11px;">${ref.label}</text>`;
    }
  }

  // Running best staircase line
  let best = -1;
  let stepPts = [];
  let recordIndices = new Set();
  chrono.forEach((r, i) => {
    const x = sx(i);
    if(r.combined_f1 > best){
      if(best >= 0) stepPts.push(`${x},${sy(best)}`);
      best = r.combined_f1;
      recordIndices.add(i);
    }
    stepPts.push(`${x},${sy(best)}`);
  });
  if(stepPts.length > 1){
    svg += `<polyline fill="none" stroke="#22c55e" stroke-width="2.5" points="${stepPts.join(' ')}" />`;
  }

  // Plot dev points (Presence F1 faint tick + Combined F1 solid dot)
  chrono.forEach((r, i) => {
    const x = sx(i), y = sy(r.combined_f1);
    const yp = sy(r.presence_f1), ys = sy(r.span_f1);
    const col = colors[r.agent] || '#94a3b8';
    const isRec = recordIndices.has(i);
    // Vertical whisker connecting span_f1 to presence_f1
    svg += `<line x1="${x}" y1="${ys}" x2="${x}" y2="${yp}" stroke="${col}" stroke-opacity="0.32" stroke-width="2" />`;
    svg += `<circle cx="${x}" cy="${y}" r="${isRec ? 6.5 : 4.5}" fill="${col}" stroke="${isRec ? '#22c55e' : '#0f1117'}" stroke-width="${isRec ? 2 : 1.5}">
      <title>#${i+1} ${esc(r.candidate_id)} (${esc(r.agent)})&#10;Combined F1: ${r.combined_f1.toFixed(4)} (Pres: ${r.presence_f1.toFixed(4)}, Span: ${r.span_f1.toFixed(4)})&#10;$/1k: $${r.usd_per_1k_docs.toFixed(2)} · p95: ${r.p95_s.toFixed(1)}s&#10;${esc(r.note)}</title>
    </circle>`;
    if(isRec){
      svg += `<text x="${x}" y="${y - 10}" text-anchor="middle" style="fill:#e7eaf0;font-weight:600;">${r.combined_f1.toFixed(3)}</text>`;
    }
    if(n <= 20 || i === 0 || i === n - 1 || i % Math.ceil(n / 12) === 0){
      svg += `<text x="${x}" y="${H-16}" text-anchor="middle">#${i+1}</text>`;
    }
  });

  svg += `<text x="${(P.l + W - P.r)/2}" y="${H-2}" text-anchor="middle">Dev Evaluation # (chronological · whiskers show Span F1 → Presence F1)</text>`;
  svg += '</svg>';
  document.getElementById('chart').innerHTML = svg;
}

function drawPareto(rows){
  document.getElementById('legend').innerHTML = '';
  if(!rows.length){ document.getElementById('chart').innerHTML = '<div class="meta">No dev candidates yet.</div>'; return; }
  const W = 980, H = 280, P = {l:54, r:24, t:18, b:36};
  const maxCost = Math.max(...rows.map(r => r.usd_per_1k_docs), 1) * 1.12;
  const minF1 = Math.max(0, Math.min(...rows.map(r => r.combined_f1)) - 0.05);
  const maxF1 = Math.min(1.0, Math.max(...rows.map(r => r.combined_f1)) + 0.05);
  const sx = x => P.l + (x / maxCost) * (W - P.l - P.r);
  const sy = y => H - P.b - ((y - minF1) / Math.max(0.05, maxF1 - minF1)) * (H - P.t - P.b);
  const pareto = rows.filter(r => r.is_pareto).sort((a,b) => a.usd_per_1k_docs - b.usd_per_1k_docs);
  let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">`;
  for(let i=0;i<=4;i++){
    const fv = minF1 + (i/4)*(maxF1-minF1), y = sy(fv);
    svg += `<line x1="${P.l}" y1="${y}" x2="${W-P.r}" y2="${y}" stroke="#232837" />`;
    svg += `<text x="${P.l-8}" y="${y+4}" text-anchor="end">${fv.toFixed(2)}</text>`;
    const cv = (i/4)*maxCost, x = sx(cv);
    svg += `<line x1="${x}" y1="${P.t}" x2="${x}" y2="${H-P.b}" stroke="#1d2230" />`;
    svg += `<text x="${x}" y="${H-14}" text-anchor="middle">$${cv.toFixed(1)}</text>`;
  }
  svg += `<text x="${W/2}" y="${H-2}" text-anchor="middle">USD per 1,000 contracts (lower is better)</text>`;
  if(pareto.length > 1){
    const pts = pareto.map(r => `${sx(r.usd_per_1k_docs)},${sy(r.combined_f1)}`).join(' ');
    svg += `<polyline fill="none" stroke="#22c55e" stroke-width="2" stroke-dasharray="4 3" points="${pts}" />`;
  }
  for(const r of rows){
    const x = sx(r.usd_per_1k_docs), y = sy(r.combined_f1);
    const col = r.candidate_id.startsWith('baseline') ? '#f59e0b' : (r.is_pareto ? '#22c55e' : '#64748b');
    const rad = r.is_pareto || r.candidate_id.startsWith('baseline') ? 6 : 4;
    svg += `<circle cx="${x}" cy="${y}" r="${rad}" fill="${col}"><title>${esc(r.candidate_id)} (${esc(r.agent)}): F1=${r.combined_f1.toFixed(4)}, $${r.usd_per_1k_docs.toFixed(2)}/1k - ${esc(r.note)}</title></circle>`;
    if(r.is_pareto || r.candidate_id.startsWith('baseline')){
      svg += `<text x="${x+8}" y="${y+3}" style="fill:${col};">${esc(r.candidate_id.startsWith('baseline') ? 'baseline' : r.agent + ' (' + r.combined_f1.toFixed(3) + ')')}</text>`;
    }
  }
  svg += '</svg>';
  document.getElementById('chart').innerHTML = svg;
}

async function refresh(){
  try{
    const res = await fetch('/api/state');
    const s = await res.json();
    const b = s.budget || {};
    const dev = s.dev_leaderboard || [];
    const allCands = s.candidates || [];
    const arts = s.artifacts || [];
    const isAcc = s.mode === 'accuracy' || s.mode === 'no_llm_accuracy' || String(s.run_id || '').includes('no-llm') || String(s.run_id || '').includes('acc-');
    const pct = Math.min(100, ((b.spent_usd || 0) / Math.max(0.01, b.budget_cap_usd || 0)) * 100);

    document.getElementById('page-title').textContent = isAcc ? 'cuad-opt Live Accuracy Dashboard' : 'cuad-opt Live Pareto Dashboard';
    document.getElementById('status').textContent = `Run ${s.run_id} · Updated ${new Date().toLocaleTimeString()} (auto-refreshes every 10s)`;
    document.getElementById('spend').textContent = `$${(b.spent_usd||0).toFixed(3)} / $${(b.budget_cap_usd||0).toFixed(2)}`;
    document.getElementById('spend-sub').textContent = isAcc
      ? `GPU $${(b.gpu_usd||0).toFixed(3)} (${(b.gpu_seconds||0).toFixed(0)}s L4) · Jev $${(b.jev_usd||0).toFixed(3)}`
      : `OpenRouter $${(b.openrouter_usd||0).toFixed(3)} · Jev $${(b.jev_usd||0).toFixed(3)} · GPU $${(b.gpu_usd||0).toFixed(3)}`;
    document.getElementById('spend-bar').style.width = `${pct.toFixed(1)}%`;

    if(dev.length){
      const top = dev[0];
      const base = dev.find(r => r.candidate_id.startsWith('baseline'));
      const delta = base ? top.combined_f1 - base.combined_f1 : 0;
      document.getElementById('best-f1').textContent = top.combined_f1.toFixed(4);
      document.getElementById('best-f1-sub').textContent = isAcc
        ? `${top.agent} · ${delta >= 0 ? '+' : ''}${delta.toFixed(3)} vs base · gap to Flash: ${(top.combined_f1 - 0.7625).toFixed(3)}`
        : `${top.agent} · $${top.usd_per_1k_docs.toFixed(2)}/1k · p95 ${top.p95_s.toFixed(1)}s`;

      if(isAcc){
        document.getElementById('c3-label').textContent = '#1 Presence / Span F1';
        document.getElementById('best-cost').textContent = `${top.presence_f1.toFixed(3)} / ${top.span_f1.toFixed(3)}`;
        document.getElementById('best-cost-sub').textContent = `$${top.usd_per_1k_docs.toFixed(2)}/1k docs · p95 ${top.p95_s.toFixed(1)}s`;
      } else {
        const pareto = dev.filter(r => r.is_pareto);
        document.getElementById('c3-label').textContent = 'Cheapest Pareto ($/1k docs)';
        if(pareto.length){
          const cheap = [...pareto].sort((a,b)=>a.usd_per_1k_docs-b.usd_per_1k_docs)[0];
          document.getElementById('best-cost').textContent = `$${cheap.usd_per_1k_docs.toFixed(2)}`;
          document.getElementById('best-cost-sub').textContent = `${cheap.agent} · F1 ${cheap.combined_f1.toFixed(4)} · p95 ${cheap.p95_s.toFixed(1)}s`;
        } else {
          document.getElementById('best-cost').textContent = '-';
          document.getElementById('best-cost-sub').textContent = '-';
        }
      }
    } else {
      document.getElementById('best-f1').textContent = '-';
      document.getElementById('best-f1-sub').textContent = '-';
      document.getElementById('c3-label').textContent = isAcc ? '#1 Presence / Span F1' : 'Cheapest Pareto ($/1k docs)';
      document.getElementById('best-cost').textContent = '-';
      document.getElementById('best-cost-sub').textContent = '-';
    }

    const smokeCount = allCands.filter(c=>c.split==='smoke').length;
    document.getElementById('counts').textContent = smokeCount > 0 ? `${dev.length} dev · ${smokeCount} smoke` : `${dev.length} dev evals`;
    document.getElementById('counts-sub').textContent = `${arts.length} trained model artifact(s) saved`;

    if(isAcc){
      document.getElementById('chart-title').textContent = 'Dev Accuracy Progression (Combined F1 vs. Round 1 Reference Bars)';
      drawAccuracyTimeline(dev, allCands);
    } else {
      document.getElementById('chart-title').textContent = 'Dev Pareto Frontier (Combined F1 vs. $/1,000 Contracts)';
      drawPareto(dev);
    }

    const badge = isAcc ? '#1 Best' : 'Pareto';
    document.getElementById('dev-body').innerHTML = dev.map(r => `<tr class="${r.is_pareto?'pareto':''}">
      <td>${esc(r.candidate_id)}${r.is_pareto?`<span class="pill">${badge}</span>`:''}</td>
      <td>${esc(r.agent)}</td><td>${r.combined_f1.toFixed(4)}</td><td>${r.presence_f1.toFixed(4)}</td><td>${r.span_f1.toFixed(4)}</td>
      <td>$${r.usd_per_1k_docs.toFixed(2)}</td><td>${r.p95_s.toFixed(1)}</td><td>${esc(r.note)}</td></tr>`).join('');

    const artCard = document.getElementById('art-card');
    if(arts.length){
      artCard.style.display = '';
      document.getElementById('art-body').innerHTML = arts.map(a => `<tr>
        <td>${esc(a.artifact_name)}</td><td>${esc(a.agent)}</td><td>${a.use_gpu?'L4 GPU':'CPU'}</td>
        <td>$${a.train_cost_usd.toFixed(4)}</td><td>${a.elapsed_s.toFixed(1)}s</td><td>${esc(a.note)}</td></tr>`).join('');
    } else {
      artCard.style.display = 'none';
      document.getElementById('art-body').innerHTML = '';
    }
    const smokes = allCands.filter(c=>c.split==='smoke').slice(-8).reverse();
    const smokeCard = document.getElementById('smoke-card');
    if(smokes.length){
      smokeCard.style.display = '';
      document.getElementById('smoke-body').innerHTML = smokes.map(c => `<tr>
        <td>${esc(c.candidate_id)}</td><td>${esc(c.agent)}</td><td>${c.combined_f1.toFixed(4)}</td>
        <td>${c.presence_f1.toFixed(4)}</td><td>${c.span_f1.toFixed(4)}</td>
        <td>$${c.usd_per_1k_docs.toFixed(2)}</td><td>${c.p95_s.toFixed(1)}</td><td>${esc(c.note)}</td></tr>`).join('');
    } else {
      smokeCard.style.display = 'none';
      document.getElementById('smoke-body').innerHTML = '';
    }
  } catch(e){
    document.getElementById('status').textContent = 'Refresh error: ' + e;
  }
}
refresh();
setInterval(refresh, 10000);
</script>
</body>
</html>
"""


def _create_web_app(backend: str = "modal", world_port: int = DEFAULT_LOCAL_WORLD_PORT):
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse, JSONResponse

    app = FastAPI(title="cuad-opt dashboard")

    @app.get("/", response_class=HTMLResponse)
    def index():
        return _DASHBOARD_HTML

    @app.get("/api/state")
    def api_state():
        if backend == "modal" and world_port == DEFAULT_LOCAL_WORLD_PORT:
            world_url, admin_token = _load_world_creds()
        else:
            world_url, admin_token = _load_world_creds(backend=backend, world_port=world_port)
        return JSONResponse(_fetch_state(world_url, admin_token))

    return app


def _serve_web(port: int, backend: str = "modal", world_port: int = DEFAULT_LOCAL_WORLD_PORT) -> int:
    import uvicorn

    app = _create_web_app(backend=backend, world_port=world_port)
    print(f"Serving live cuad-opt dashboard at http://127.0.0.1:{port} (backend={backend})", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Watch live cuad-opt leaderboard.")
    parser.add_argument("--backend", choices=("modal", "local"), default="modal")
    parser.add_argument("--world-port", type=int, default=DEFAULT_LOCAL_WORLD_PORT)
    parser.add_argument("--interval", type=float, default=15.0)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--web", action="store_true", help="Serve live browser dashboard on localhost")
    parser.add_argument("--port", type=int, default=8788)
    args = parser.parse_args(argv)

    if args.web:
        return _serve_web(args.port, backend=args.backend, world_port=args.world_port)

    world_url, admin_token = _load_world_creds(backend=args.backend, world_port=args.world_port)
    while True:
        state = _fetch_state(world_url, admin_token)
        if not args.once:
            print("\033[2J\033[H", end="")
        print(_render_text(state), flush=True)
        if args.once:
            return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
