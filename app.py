r"""Flagship local web UI for Prompt2JSON-LoRA (SmolLM2-135M).

Launch:
  .\.venv\Scripts\python.exe app.py

Opens http://127.0.0.1:7860 — zero extra Python deps, works 100% offline.
Includes:
  - Split IDE Playground with live JSON syntax highlighting, line numbers,
    structured field-by-field cards, schema checklist, history, Copy & Download
  - Benchmarks tab with interactive SVG chart + inline progress bars
  - Interactive 6-Domain Schema Explorer
  - Paper Figures gallery + direct link to paper/paper.pdf
  - Light / Dark theme toggle (persisted in localStorage)
"""

from __future__ import annotations

import json
import mimetypes
import os
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from demo import DEFAULT_ADAPTER, load_hybrid_model, predict
from src.data_gen import SCHEMA, validate_against_schema
from src.metrics import extract_first_json_object

LABELS = {
    "01_zero_shot": "Zero-Shot",
    "02_few_shot_3": "3-Shot In-Context",
    "03_prompt_tuning": "Soft Prompt Tuning",
    "04_lora_r8_all": "LoRA (r=8, Attn+MLP)",
    "05_prompt_plus_lora": "Prompt Tuning + LoRA",
    "08_lora_r8_attn_qv": "LoRA (r=8, q/v only)",
    "10_lora_r8_unmasked": "LoRA (r=8, Unmasked Loss)",
}

EXAMPLE_PROMPTS = [
    {"domain": "Calendar", "tag": "ID", "color": "#3b82f6", "text": "Schedule 'Q1 Budget Review' on 2027-02-14 at 10:30 for 45 minutes in Zoom with Maya Lin and David Patel. Priority: high priority."},
    {"domain": "Travel", "tag": "ID", "color": "#06b6d4", "text": "Book a flight from Austin to Tokyo on 2027-05-10 for 2 travelers in business class, urgent!"},
    {"domain": "IT Support", "tag": "ID", "color": "#8b5cf6", "text": "Elena Park asked to reset access for Okta SSO due to locked MFA token (only affecting me, critical priority)."},
    {"domain": "E-Commerce", "tag": "OOD", "color": "#f59e0b", "text": "Hi store team, I want to send back Studio Microphone x2 (order ORD-2277) because wrong color shipped using regular ground delivery — no hurry."},
    {"domain": "Smart Home", "tag": "ID", "color": "#10b981", "text": "Home automation (low priority): adjust climate via thermostat in living room, state=auto to 70 at 18:45."},
    {"domain": "Data Report", "tag": "ID", "color": "#ec4899", "text": "Generate a report on daily active users for last 30 days as pdf and send to Maya Lin. Priority: standard priority."},
]

FIGURES_META = [
    ("fig0_architecture.png", "Figure 1 · Pipeline Architecture", "Controlled Prompt2JSON-LoRA pipeline on frozen SmolLM2-135M comparing Soft Prompt Tuning, LoRA, and Hybrid."),
    ("fig1_main_comparison.png", "Figure 2 · Main Comparison (95% CIs)", "Test-ID and Test-OOD across JSON Validity, Schema Compliance, Field Micro-F1, and Exact Match."),
    ("fig2_training_curves.png", "Figure 3 · Training & Validation Curves", "Prompt Tuning + LoRA dominates pure LoRA at every single epoch (0.1305 vs. 0.1625 val loss)."),
    ("fig3_ablations.png", "Figure 4 · Target-Module & Loss Ablations", "Attn+MLP beats q/v-only by +51 pp ID F1; completion-only loss masking slashes val loss 2.56×."),
    ("fig4_domain_and_errors.png", "Figure 5 · Domain Heatmap & Error Taxonomy", "Per-domain OOD Field F1 and mutually exclusive error breakdown across all 7 experiments."),
    ("fig5_pareto_efficiency.png", "Figure 6 · Efficiency Pareto Frontier", "Trainable parameters (log scale) vs. Field Micro-F1 for both ID and OOD splits."),
]

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Prompt2JSON-LoRA Studio</title>
<style>
  :root, [data-theme="dark"] {
    --bg: #070b14;
    --bg-elev: rgba(15, 23, 42, 0.72);
    --panel: rgba(15, 23, 42, 0.78);
    --panel-solid: #0f172a;
    --surface: #0b1220;
    --border: rgba(148, 163, 184, 0.16);
    --border-strong: rgba(148, 163, 184, 0.28);
    --text: #f1f5f9;
    --text-soft: #cbd5e1;
    --muted: #94a3b8;
    --accent: #10b981;
    --accent-blue: #3b82f6;
    --accent-indigo: #6366f1;
    --warn: #f59e0b;
    --err: #f43f5e;
    --dot: rgba(148, 163, 184, 0.12);
    --shadow: 0 20px 50px rgba(0, 0, 0, 0.45);
    --code-k: #7dd3fc;
    --code-s: #86efac;
    --code-n: #fcd34d;
    --code-b: #f9a8d4;
    --code-p: #64748b;
    --glow-1: rgba(59, 130, 246, 0.16);
    --glow-2: rgba(16, 185, 129, 0.14);
    --glow-3: rgba(99, 102, 241, 0.12);
    --row-hover: rgba(148, 163, 184, 0.06);
  }
  [data-theme="light"] {
    --bg: #f4f7fb;
    --bg-elev: rgba(255, 255, 255, 0.85);
    --panel: rgba(255, 255, 255, 0.90);
    --panel-solid: #ffffff;
    --surface: #f1f5f9;
    --border: rgba(15, 23, 42, 0.10);
    --border-strong: rgba(15, 23, 42, 0.18);
    --text: #0f172a;
    --text-soft: #334155;
    --muted: #64748b;
    --dot: rgba(15, 23, 42, 0.08);
    --shadow: 0 12px 36px rgba(15, 23, 42, 0.08);
    --code-k: #0369a1;
    --code-s: #15803d;
    --code-n: #b45309;
    --code-b: #be185d;
    --code-p: #94a3b8;
    --glow-1: rgba(59, 130, 246, 0.11);
    --glow-2: rgba(16, 185, 129, 0.10);
    --glow-3: rgba(99, 102, 241, 0.09);
    --row-hover: rgba(15, 23, 42, 0.03);
  }

  * { box-sizing: border-box; }
  html { scroll-behavior: smooth; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Inter", sans-serif;
    background-color: var(--bg);
    background-image:
      radial-gradient(60rem 36rem at 12% -10%, var(--glow-1), transparent 60%),
      radial-gradient(50rem 32rem at 92% 0%, var(--glow-2), transparent 58%),
      radial-gradient(46rem 28rem at 55% 105%, var(--glow-3), transparent 60%),
      radial-gradient(var(--dot) 1px, transparent 1px);
    background-size: auto, auto, auto, 22px 22px;
    color: var(--text);
    min-height: 100vh;
    line-height: 1.5;
  }

  /* Sticky Top Navbar */
  .topbar {
    position: sticky; top: 0; z-index: 40;
    backdrop-filter: blur(18px); -webkit-backdrop-filter: blur(18px);
    background: var(--bg-elev);
    border-bottom: 1px solid var(--border);
  }
  .topbar-inner {
    max-width: 1220px; margin: 0 auto; padding: 12px 22px;
    display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap;
  }
  .brand { display: flex; align-items: center; gap: 11px; text-decoration: none; color: var(--text); }
  .brand-logo {
    width: 34px; height: 34px; border-radius: 10px;
    background: linear-gradient(135deg, #2563eb, #10b981);
    display: grid; place-items: center; box-shadow: 0 6px 18px rgba(37, 99, 235, 0.35);
    flex-shrink: 0;
  }
  .brand-title { font-weight: 700; font-size: 0.98rem; letter-spacing: -0.02em; line-height: 1.1; }
  .brand-sub { font-size: 0.72rem; color: var(--muted); font-weight: 500; }

  .nav-tabs {
    display: flex; gap: 4px; padding: 4px; border-radius: 12px;
    background: var(--surface); border: 1px solid var(--border);
  }
  .nav-tab {
    border: none; background: transparent; color: var(--muted);
    padding: 7px 14px; border-radius: 8px; font-size: 0.83rem; font-weight: 600;
    cursor: pointer; transition: all 0.16s ease;
  }
  .nav-tab:hover { color: var(--text); }
  .nav-tab.active {
    background: linear-gradient(135deg, rgba(59,130,246,0.22), rgba(16,185,129,0.20));
    color: var(--text);
    box-shadow: inset 0 0 0 1px rgba(96,165,250,0.35);
  }

  .top-right { display: flex; align-items: center; gap: 9px; }
  .live-pill {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 5px 11px; border-radius: 999px; font-size: 0.74rem; font-weight: 600;
    background: rgba(16, 185, 129, 0.12); color: #34d399;
    border: 1px solid rgba(16, 185, 129, 0.32);
  }
  [data-theme="light"] .live-pill { color: #047857; }
  .dot-live {
    width: 7px; height: 7px; border-radius: 50%; background: #10b981;
    box-shadow: 0 0 0 0 rgba(16,185,129,0.7); animation: pulse 2s infinite;
  }
  @keyframes pulse { 0% { box-shadow: 0 0 0 0 rgba(16,185,129,0.65); } 70% { box-shadow: 0 0 0 7px rgba(16,185,129,0); } 100% { box-shadow: 0 0 0 0 rgba(16,185,129,0); } }
  .icon-btn {
    width: 34px; height: 34px; border-radius: 9px; border: 1px solid var(--border);
    background: var(--surface); color: var(--text-soft); cursor: pointer;
    display: grid; place-items: center; font-size: 0.95rem; transition: 0.15s;
  }
  .icon-btn:hover { border-color: var(--border-strong); color: var(--text); transform: translateY(-1px); }

  /* Main container */
  .container { max-width: 1220px; margin: 0 auto; padding: 22px 22px 64px; }

  /* KPI Strip */
  .kpi-grid {
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 20px;
  }
  @media (max-width: 860px) { .kpi-grid { grid-template-columns: repeat(2, 1fr); } }
  .kpi {
    background: var(--panel); border: 1px solid var(--border); border-radius: 15px;
    padding: 15px 17px; backdrop-filter: blur(14px); box-shadow: var(--shadow);
    position: relative; overflow: hidden; transition: transform 0.18s ease, border-color 0.18s ease;
  }
  .kpi:hover { transform: translateY(-2px); border-color: var(--border-strong); }
  .kpi::before {
    content: ""; position: absolute; top: 0; left: 0; right: 0; height: 2px;
    background: linear-gradient(90deg, var(--k1, #3b82f6), var(--k2, #10b981));
    opacity: 0.85;
  }
  .kpi-label { font-size: 0.72rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }
  .kpi-val { font-size: 1.58rem; font-weight: 800; letter-spacing: -0.03em; margin: 3px 0 1px; }
  .kpi-sub { font-size: 0.75rem; color: var(--muted); }

  /* Tab Panels */
  .tab-panel { display: none; animation: fadeIn 0.2s ease; }
  .tab-panel.active { display: block; }
  @keyframes fadeIn { from { opacity: 0; transform: translateY(5px); } to { opacity: 1; transform: translateY(0); } }

  /* Glass Card */
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 18px;
    padding: 20px; backdrop-filter: blur(16px); box-shadow: var(--shadow);
  }
  .card-head {
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
    margin-bottom: 14px; flex-wrap: wrap;
  }
  .card-title { font-size: 0.82rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.07em; color: var(--muted); margin: 0; }

  /* Workbench Grid */
  .workbench { display: grid; grid-template-columns: 1.02fr 1.08fr; gap: 18px; align-items: start; }
  @media (max-width: 960px) { .workbench { grid-template-columns: 1fr; } }

  .composer-box {
    position: relative; border-radius: 14px; border: 1px solid var(--border-strong);
    background: var(--surface); transition: border-color 0.16s, box-shadow 0.16s;
  }
  .composer-box:focus-within {
    border-color: var(--accent-blue);
    box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.18);
  }
  textarea {
    width: 100%; min-height: 132px; resize: vertical; border: none; background: transparent;
    color: var(--text); font-family: inherit; font-size: 0.96rem; line-height: 1.55;
    padding: 15px 16px 38px; outline: none;
  }
  .composer-foot {
    position: absolute; bottom: 8px; left: 14px; right: 12px;
    display: flex; justify-content: space-between; align-items: center;
    font-size: 0.72rem; color: var(--muted);
  }
  .kbd {
    font-family: ui-monospace, Menlo, monospace; font-size: 0.68rem;
    padding: 1px 5px; border-radius: 5px; border: 1px solid var(--border-strong);
    background: var(--panel-solid); color: var(--text-soft);
  }

  .action-row { display: flex; align-items: center; gap: 10px; margin-top: 13px; flex-wrap: wrap; }
  .btn-primary {
    background: linear-gradient(135deg, #2563eb 0%, #0ea5e9 45%, #10b981 100%);
    background-size: 160% 160%; background-position: 0% 50%;
    color: #fff; border: none; border-radius: 11px; padding: 11px 22px;
    font-weight: 700; font-size: 0.9rem; cursor: pointer; letter-spacing: -0.01em;
    box-shadow: 0 8px 22px rgba(37, 99, 235, 0.30);
    transition: all 0.2s ease; display: inline-flex; align-items: center; gap: 8px;
  }
  .btn-primary:hover:not(:disabled) { background-position: 100% 50%; transform: translateY(-1px); }
  .btn-primary:disabled { opacity: 0.65; cursor: wait; transform: none; }
  .btn-ghost {
    border: 1px solid var(--border-strong); background: var(--surface); color: var(--text-soft);
    border-radius: 10px; padding: 8px 13px; font-size: 0.8rem; font-weight: 600;
    cursor: pointer; transition: 0.15s; text-decoration: none; display: inline-flex; align-items: center; gap: 6px;
  }
  .btn-ghost:hover { color: var(--text); border-color: var(--accent-blue); }

  /* Example Cards */
  .ex-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 9px; margin-top: 16px; }
  @media (max-width: 560px) { .ex-grid { grid-template-columns: 1fr; } }
  .ex-card {
    text-align: left; border: 1px solid var(--border); background: var(--surface);
    border-radius: 12px; padding: 10px 12px; cursor: pointer; transition: all 0.16s ease;
    color: var(--text-soft);
  }
  .ex-card:hover {
    border-color: var(--c, #3b82f6); transform: translateY(-1px);
    background: var(--row-hover); color: var(--text);
  }
  .ex-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px; }
  .ex-dom { display: inline-flex; align-items: center; gap: 6px; font-size: 0.75rem; font-weight: 700; color: var(--text); }
  .ex-dot { width: 8px; height: 8px; border-radius: 50%; background: var(--c, #3b82f6); }
  .ex-tag {
    font-size: 0.64rem; font-weight: 700; padding: 1px 6px; border-radius: 999px;
    border: 1px solid var(--border-strong); color: var(--muted);
  }
  .ex-tag.ood { color: #fbbf24; border-color: rgba(245,158,11,0.45); background: rgba(245,158,11,0.10); }
  .ex-text { font-size: 0.76rem; color: var(--muted); display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; line-height: 1.38; }

  /* Output Badges & Sub-tabs */
  .badge {
    display: inline-flex; align-items: center; gap: 5px;
    font-size: 0.72rem; font-weight: 700; padding: 4px 10px; border-radius: 999px;
    border: 1px solid var(--border); background: var(--surface); color: var(--muted);
  }
  .badge.ok { color: #34d399; border-color: rgba(16,185,129,0.40); background: rgba(16,185,129,0.12); }
  .badge.warn { color: #fbbf24; border-color: rgba(245,158,11,0.42); background: rgba(245,158,11,0.12); }
  .badge.err { color: #fb7185; border-color: rgba(244,63,94,0.42); background: rgba(244,63,94,0.12); }
  [data-theme="light"] .badge.ok { color: #047857; }
  [data-theme="light"] .badge.warn { color: #b45309; }
  [data-theme="light"] .badge.err { color: #be123c; }

  .sub-tabs { display: inline-flex; gap: 3px; padding: 3px; border-radius: 9px; background: var(--surface); border: 1px solid var(--border); }
  .sub-tab {
    border: none; background: transparent; color: var(--muted); font-size: 0.75rem; font-weight: 600;
    padding: 4px 10px; border-radius: 6px; cursor: pointer;
  }
  .sub-tab.active { background: var(--panel-solid); color: var(--text); box-shadow: 0 1px 4px rgba(0,0,0,0.2); }

  /* IDE Code Window */
  .code-win {
    border-radius: 13px; border: 1px solid var(--border); background: var(--surface); overflow: hidden;
  }
  .code-bar {
    display: flex; align-items: center; justify-content: space-between;
    padding: 8px 12px; border-bottom: 1px solid var(--border); background: rgba(0,0,0,0.14);
  }
  .win-dots { display: flex; gap: 6px; align-items: center; }
  .win-dots span { width: 10px; height: 10px; border-radius: 50%; }
  .win-dots span:nth-child(1) { background: #ef4444; opacity: 0.85; }
  .win-dots span:nth-child(2) { background: #f59e0b; opacity: 0.85; }
  .win-dots span:nth-child(3) { background: #10b981; opacity: 0.85; }
  .win-fname { margin-left: 8px; font-family: ui-monospace, Menlo, monospace; font-size: 0.72rem; color: var(--muted); }
  .code-body {
    display: flex; font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.82rem; line-height: 1.58; min-height: 230px; max-height: 360px; overflow: auto;
  }
  .line-nums {
    padding: 13px 10px 13px 12px; text-align: right; color: var(--code-p);
    user-select: none; border-right: 1px solid var(--border); min-width: 38px;
  }
  pre.json-pre { margin: 0; padding: 13px 14px; flex: 1; white-space: pre-wrap; word-break: break-word; }
  .jk { color: var(--code-k); } .js { color: var(--code-s); } .jn { color: var(--code-n); } .jb { color: var(--code-b); }

  /* Structured Parsed View */
  .field-view { min-height: 230px; }
  .chip-row { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-bottom: 12px; }
  .meta-chip {
    border-radius: 11px; border: 1px solid var(--border); background: var(--surface);
    padding: 9px 11px;
  }
  .meta-chip-l { font-size: 0.66rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); font-weight: 700; }
  .meta-chip-v { font-size: 0.86rem; font-weight: 700; margin-top: 2px; word-break: break-word; }
  .param-tbl { width: 100%; border-collapse: collapse; font-size: 0.82rem; }
  .param-tbl td { padding: 8px 10px; border-bottom: 1px solid var(--border); }
  .param-tbl tr:last-child td { border-bottom: none; }
  .p-key { font-family: ui-monospace, Menlo, monospace; font-size: 0.78rem; color: var(--code-k); font-weight: 600; width: 34%; }
  .p-val { font-family: ui-monospace, Menlo, monospace; font-size: 0.79rem; word-break: break-word; }
  .p-type { font-size: 0.68rem; color: var(--muted); text-align: right; white-space: nowrap; }

  /* Validation Checklist */
  .checklist { display: flex; flex-wrap: wrap; gap: 7px; margin-top: 12px; }
  .chk {
    font-size: 0.73rem; font-weight: 600; padding: 4px 10px; border-radius: 8px;
    border: 1px solid var(--border); background: var(--surface); color: var(--muted);
  }
  .chk.pass { color: #34d399; border-color: rgba(16,185,129,0.32); background: rgba(16,185,129,0.08); }
  .chk.fail { color: #fbbf24; border-color: rgba(245,158,11,0.35); background: rgba(245,158,11,0.08); }
  [data-theme="light"] .chk.pass { color: #047857; }
  [data-theme="light"] .chk.fail { color: #b45309; }

  /* History Strip */
  .history-wrap { margin-top: 16px; }
  .history-list { display: flex; gap: 8px; overflow-x: auto; padding-bottom: 4px; }
  .h-item {
    min-width: 190px; max-width: 240px; flex-shrink: 0; text-align: left;
    border: 1px solid var(--border); background: var(--surface); border-radius: 11px;
    padding: 8px 11px; cursor: pointer; transition: 0.15s;
  }
  .h-item:hover { border-color: var(--accent-blue); }
  .h-top { display: flex; justify-content: space-between; font-size: 0.68rem; color: var(--muted); margin-bottom: 2px; }
  .h-txt { font-size: 0.75rem; color: var(--text-soft); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

  /* Benchmarks Tab */
  .chart-card { margin-bottom: 18px; }
  .metric-pills { display: flex; gap: 6px; flex-wrap: wrap; }
  .m-pill {
    border: 1px solid var(--border); background: var(--surface); color: var(--muted);
    padding: 5px 12px; border-radius: 999px; font-size: 0.76rem; font-weight: 600; cursor: pointer;
  }
  .m-pill.active { background: var(--accent-blue); color: #fff; border-color: var(--accent-blue); }
  table.bench { width: 100%; border-collapse: collapse; font-size: 0.83rem; }
  table.bench th {
    padding: 10px 10px; text-align: right; color: var(--muted); font-size: 0.71rem;
    text-transform: uppercase; letter-spacing: 0.05em; border-bottom: 1px solid var(--border-strong);
    white-space: nowrap;
  }
  table.bench th:first-child, table.bench td:first-child { text-align: left; }
  table.bench td { padding: 11px 10px; text-align: right; border-bottom: 1px solid var(--border); white-space: nowrap; }
  table.bench tbody tr { transition: background 0.12s; }
  table.bench tbody tr:hover { background: var(--row-hover); }
  table.bench tr.winner { background: rgba(16, 185, 129, 0.10); }
  table.bench tr.winner td:first-child { font-weight: 700; color: #34d399; }
  [data-theme="light"] table.bench tr.winner td:first-child { color: #047857; }
  .bar-cell { display: inline-flex; align-items: center; gap: 7px; justify-content: flex-end; }
  .mini-bar { width: 48px; height: 6px; border-radius: 999px; background: var(--border); overflow: hidden; }
  .mini-fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #3b82f6, #10b981); }

  /* Schema Explorer */
  .schema-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 14px; }
  @media (max-width: 820px) { .schema-grid { grid-template-columns: 1fr; } }
  .schema-card { background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 15px; }
  .schema-name { font-family: ui-monospace, Menlo, monospace; font-size: 0.9rem; font-weight: 700; color: var(--code-k); margin-bottom: 8px; }
  .act-row { display: flex; flex-wrap: wrap; gap: 5px; margin-bottom: 10px; }
  .act-pill {
    font-family: ui-monospace, Menlo, monospace; font-size: 0.69rem; padding: 2px 8px;
    border-radius: 6px; background: rgba(99,102,241,0.13); color: #a5b4fc;
    border: 1px solid rgba(99,102,241,0.28);
  }
  [data-theme="light"] .act-pill { color: #4338ca; }

  /* Figures Gallery */
  .fig-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 16px; }
  @media (max-width: 860px) { .fig-grid { grid-template-columns: 1fr; } }
  .fig-card {
    background: var(--surface); border: 1px solid var(--border); border-radius: 15px;
    overflow: hidden; cursor: pointer; transition: transform 0.18s, border-color 0.18s;
  }
  .fig-card:hover { transform: translateY(-2px); border-color: var(--accent-blue); }
  .fig-card img { width: 100%; display: block; background: #fff; padding: 6px; }
  .fig-cap { padding: 12px 14px; }
  .fig-cap-t { font-size: 0.85rem; font-weight: 700; margin-bottom: 3px; }
  .fig-cap-s { font-size: 0.76rem; color: var(--muted); }

  /* Lightbox */
  .lightbox {
    display: none; position: fixed; inset: 0; z-index: 90;
    background: rgba(2, 6, 23, 0.88); backdrop-filter: blur(8px);
    align-items: center; justify-content: center; padding: 24px;
  }
  .lightbox.open { display: flex; }
  .lightbox img { max-width: 96vw; max-height: 88vh; border-radius: 12px; background: #fff; padding: 10px; box-shadow: 0 25px 60px rgba(0,0,0,0.6); }

  /* Toast & Spinner */
  .toast {
    position: fixed; bottom: 22px; right: 22px; z-index: 100;
    background: #10b981; color: #052e16; font-weight: 700; font-size: 0.82rem;
    padding: 9px 16px; border-radius: 10px; box-shadow: 0 12px 28px rgba(0,0,0,0.35);
    opacity: 0; transform: translateY(10px); pointer-events: none; transition: all 0.2s ease;
  }
  .toast.show { opacity: 1; transform: translateY(0); }
  .spinner {
    width: 14px; height: 14px; border: 2px solid rgba(255,255,255,0.35);
    border-top-color: #fff; border-radius: 50%; animation: spin 0.65s linear infinite;
  }
  @keyframes spin { to { transform: rotate(360deg); } }
</style>
</head>
<body>

<nav class="topbar">
  <div class="topbar-inner">
    <a class="brand" href="#" onclick="switchTab('playground');return false;">
      <div class="brand-logo">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
          <path d="M8 3H7a2 2 0 0 0-2 2v5a2 2 0 0 1-2 2 2 2 0 0 1 2 2v5a2 2 0 0 0 2 2h1"/>
          <path d="M16 21h1a2 2 0 0 0 2-2v-5a2 2 0 0 1 2-2 2 2 0 0 1-2-2V5a2 2 0 0 0-2-2h-1"/>
        </svg>
      </div>
      <div>
        <div class="brand-title">Prompt2JSON-LoRA</div>
        <div class="brand-sub">SmolLM2-135M · Soft Prompt + LoRA Studio</div>
      </div>
    </a>

    <div class="nav-tabs" role="tablist">
      <button class="nav-tab active" data-tab="playground" onclick="switchTab('playground')">Playground</button>
      <button class="nav-tab" data-tab="benchmarks" onclick="switchTab('benchmarks')">Benchmarks</button>
      <button class="nav-tab" data-tab="schema" onclick="switchTab('schema')">Schema</button>
      <button class="nav-tab" data-tab="figures" onclick="switchTab('figures')">Paper & Figures</button>
    </div>

    <div class="top-right">
      <span class="live-pill"><span class="dot-live"></span>Ready · CPU Offline</span>
      <button class="icon-btn" id="themeBtn" title="Toggle Dark/Light Theme" onclick="toggleTheme()">☀</button>
    </div>
  </div>
</nav>

<main class="container">
  <!-- KPI Ribbon -->
  <section class="kpi-grid" id="kpiStrip"></section>

  <!-- PLAYGROUND TAB -->
  <section class="tab-panel active" id="tab-playground">
    <div class="workbench">
      <!-- Left: Prompt Input -->
      <div class="card">
        <div class="card-head">
          <h2 class="card-title">Natural Language Prompt</h2>
          <button class="btn-ghost" onclick="clearPrompt()">Clear</button>
        </div>
        <div class="composer-box">
          <textarea id="prompt" placeholder="Type any calendar, IT support, e-commerce, travel, smart home, or data reporting request…" oninput="updateCounts()"></textarea>
          <div class="composer-foot">
            <span id="countText">0 chars · ~0 tokens</span>
            <span>Press <span class="kbd">Ctrl</span> + <span class="kbd">Enter</span> to extract</span>
          </div>
        </div>

        <div class="action-row">
          <button class="btn-primary" id="runBtn" onclick="runExtract()">
            <span>Extract JSON</span>
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12h14"/><path d="m12 5 7 7-7 7"/></svg>
          </button>
          <span id="runStatus" style="font-size:0.82rem;color:var(--muted);"></span>
        </div>

        <div style="margin-top:18px;">
          <div class="card-title" style="margin-bottom:8px;">Try an Example</div>
          <div class="ex-grid" id="exGrid"></div>
        </div>
      </div>

      <!-- Right: Structured Output -->
      <div class="card">
        <div class="card-head">
          <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
            <h2 class="card-title">Model Output</h2>
            <div class="sub-tabs">
              <button class="sub-tab active" data-view="json" onclick="switchOutView('json')">JSON</button>
              <button class="sub-tab" data-view="fields" onclick="switchOutView('fields')">Fields</button>
            </div>
          </div>
          <div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;">
            <span class="badge" id="jvBadge">JSON: —</span>
            <span class="badge" id="scBadge">Schema: —</span>
            <span class="badge" id="latBadge">— s</span>
          </div>
        </div>

        <div id="view-json" class="code-win">
          <div class="code-bar">
            <div class="win-dots"><span></span><span></span><span></span><span class="win-fname">extracted.json</span></div>
            <div style="display:flex;gap:6px;">
              <button class="btn-ghost" style="padding:3px 9px;font-size:0.72rem;" onclick="copyJson()">Copy</button>
              <button class="btn-ghost" style="padding:3px 9px;font-size:0.72rem;" onclick="downloadJson()">Download</button>
            </div>
          </div>
          <div class="code-body">
            <div class="line-nums" id="lineNums">1</div>
            <pre class="json-pre" id="jsonOut">{
  "hint": "Select an example or type a prompt, then click Extract JSON."
}</pre>
          </div>
        </div>

        <div id="view-fields" class="field-view" style="display:none;">
          <div style="color:var(--muted);font-size:0.86rem;padding:24px 8px;text-align:center;">
            Run an extraction to inspect parsed domain, action, priority, and typed parameters.
          </div>
        </div>

        <div class="checklist" id="checklist"></div>
      </div>
    </div>

    <div class="history-wrap" id="historyWrap" style="display:none;">
      <div class="card-title" style="margin-bottom:8px;">Recent Extractions</div>
      <div class="history-list" id="historyList"></div>
    </div>
  </section>

  <!-- BENCHMARKS TAB -->
  <section class="tab-panel" id="tab-benchmarks">
    <div class="card chart-card">
      <div class="card-head">
        <h2 class="card-title">Interactive Experiment Comparison (Test-ID vs. Unseen Test-OOD)</h2>
        <div class="metric-pills">
          <button class="m-pill active" data-m="f1" onclick="renderChart('f1')">Field Micro-F1</button>
          <button class="m-pill" data-m="jv" onclick="renderChart('jv')">JSON Validity</button>
          <button class="m-pill" data-m="sc" onclick="renderChart('sc')">Schema Compliance</button>
          <button class="m-pill" data-m="em" onclick="renderChart('em')">Exact Match</button>
        </div>
      </div>
      <div id="svgChart"></div>
    </div>

    <div class="card">
      <div class="card-head">
        <h2 class="card-title">Complete Controlled Matrix (SmolLM2-135M · CPU float32 · Seed 42)</h2>
        <span class="badge ok">Best: Prompt Tuning + LoRA</span>
      </div>
      <div style="overflow-x:auto;">
        <table class="bench">
          <thead>
            <tr>
              <th>Method</th><th>Params (%)</th><th>MB</th><th>Val Loss</th>
              <th>ID JV%</th><th>ID Sch%</th><th>ID F1%</th><th>ID EM%</th>
              <th>OOD JV%</th><th>OOD F1%</th><th>OOD EM%</th>
            </tr>
          </thead>
          <tbody id="benchBody"></tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- SCHEMA TAB -->
  <section class="tab-panel" id="tab-schema">
    <div class="card" style="margin-bottom:16px;">
      <div class="card-head">
        <h2 class="card-title">Prompt2JSON-6D Formal Schema Specification</h2>
        <span class="badge">6 Domains · 24 Actions · 4 Priorities</span>
      </div>
      <p style="margin:0;font-size:0.86rem;color:var(--muted);">
        Every target JSON contains top-level keys <code>domain</code>, <code>action</code>, <code>priority</code>
        (<code>low | medium | high | urgent</code>), and typed domain-specific <code>params</code>.
        Test-OOD uses 100% held-out sentence templates and entity pools with zero overlap.
      </p>
    </div>
    <div class="schema-grid" id="schemaGrid"></div>
  </section>

  <!-- PAPER & FIGURES TAB -->
  <section class="tab-panel" id="tab-figures">
    <div class="card" style="margin-bottom:18px;display:flex;justify-content:space-between;align-items:center;gap:14px;flex-wrap:wrap;">
      <div>
        <div class="card-title" style="margin-bottom:4px;">Research Manuscript</div>
        <div style="font-size:1.05rem;font-weight:700;">Synergistic Prompt Tuning and LoRA for Structured Prompt-to-JSON Extraction</div>
        <div style="font-size:0.82rem;color:var(--muted);">5-page typeset PDF · Overleaf LaTeX + BibTeX · 11 verified citations · 6 publication figures</div>
      </div>
      <div style="display:flex;gap:8px;flex-wrap:wrap;">
        <a class="btn-primary" href="/paper/paper.pdf" target="_blank" style="text-decoration:none;">Open Paper PDF</a>
        <a class="btn-ghost" href="/paper/paper.tex" download>Download LaTeX</a>
      </div>
    </div>
    <div class="fig-grid" id="figGrid"></div>
  </section>
</main>

<div class="lightbox" id="lightbox" onclick="this.classList.remove('open')">
  <img id="lbImg" src="" alt="Publication figure preview" />
</div>
<div class="toast" id="toast">Copied to clipboard!</div>

<script>
const EXAMPLES = __EXAMPLES__;
const BENCH = __BENCH__;
const SCHEMA_DATA = __SCHEMA__;
const FIGURES = __FIGURES__;

let lastJsonStr = "";
let historyItems = [];

function toast(msg) {
  const t = document.getElementById("toast");
  t.textContent = msg;
  t.classList.add("show");
  setTimeout(() => t.classList.remove("show"), 1900);
}

function toggleTheme() {
  const html = document.documentElement;
  const next = html.getAttribute("data-theme") === "dark" ? "light" : "dark";
  html.setAttribute("data-theme", next);
  localStorage.setItem("p2j_theme", next);
  document.getElementById("themeBtn").textContent = next === "dark" ? "☀" : "☾";
  renderChart(currentMetric);
}

function switchTab(name) {
  document.querySelectorAll(".nav-tab").forEach(b => b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll(".tab-panel").forEach(p => p.classList.toggle("active", p.id === "tab-" + name));
  if (name === "benchmarks") renderChart(currentMetric);
}

function switchOutView(name) {
  document.querySelectorAll(".sub-tab").forEach(b => b.classList.toggle("active", b.dataset.view === name));
  document.getElementById("view-json").style.display = name === "json" ? "block" : "none";
  document.getElementById("view-fields").style.display = name === "fields" ? "block" : "none";
}

function updateCounts() {
  const v = document.getElementById("prompt").value;
  document.getElementById("countText").textContent = `${v.length} chars · ~${Math.max(0, Math.round(v.length / 4))} tokens`;
}

function clearPrompt() {
  document.getElementById("prompt").value = "";
  updateCounts();
  document.getElementById("prompt").focus();
}

function escapeHtml(s) {
  return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}

function highlightJson(str) {
  const esc = escapeHtml(str);
  return esc.replace(/("(\\u[a-zA-Z0-9]{4}|\\[^u]|[^\\"])*"(\s*:)?|\b(true|false|null)\b|-?\d+(?:\.\d*)?(?:[eE][+\-]?\d+)?)/g, m => {
    let cls = "jn";
    if (/^"/.test(m)) cls = /:$/.test(m) ? "jk" : "js";
    else if (/true|false|null/.test(m)) cls = "jb";
    return `<span class="${cls}">${m}</span>`;
  });
}

function setCodeOutput(text, isJson) {
  const out = document.getElementById("jsonOut");
  const lines = text.split("\n");
  document.getElementById("lineNums").innerHTML = lines.map((_, i) => i + 1).join("<br>");
  out.innerHTML = isJson ? highlightJson(text) : escapeHtml(text);
}

function renderFields(obj) {
  const box = document.getElementById("view-fields");
  if (!obj || typeof obj !== "object") {
    box.innerHTML = `<div style="color:var(--muted);padding:24px;text-align:center;">No valid JSON object parsed.</div>`;
    return;
  }
  const params = (obj.params && typeof obj.params === "object") ? obj.params : {};
  const rows = Object.entries(params).map(([k, v]) => {
    const t = v === null ? "null" : (Array.isArray(v) ? "list" : typeof v);
    const disp = v === null ? `<span class="jb">null</span>` : escapeHtml(JSON.stringify(v));
    return `<tr><td class="p-key">${escapeHtml(k)}</td><td class="p-val">${disp}</td><td class="p-type">${t}</td></tr>`;
  }).join("");
  box.innerHTML = `
    <div class="chip-row">
      <div class="meta-chip"><div class="meta-chip-l">Domain</div><div class="meta-chip-v">${escapeHtml(obj.domain ?? "—")}</div></div>
      <div class="meta-chip"><div class="meta-chip-l">Action</div><div class="meta-chip-v">${escapeHtml(obj.action ?? "—")}</div></div>
      <div class="meta-chip"><div class="meta-chip-l">Priority</div><div class="meta-chip-v">${escapeHtml(obj.priority ?? "—")}</div></div>
    </div>
    <div style="border:1px solid var(--border);border-radius:12px;overflow:hidden;background:var(--surface);">
      <table class="param-tbl">${rows || '<tr><td colspan="3" style="color:var(--muted);padding:14px;">No params emitted.</td></tr>'}</table>
    </div>`;
}

function renderChecklist(data) {
  const el = document.getElementById("checklist");
  const obj = data.parsed_obj;
  const topOk = obj && ["domain","action","priority","params"].every(k => k in obj) && Object.keys(obj).length === 4;
  const domOk = obj && obj.domain && (obj.domain in SCHEMA_DATA.domains);
  const actOk = domOk && SCHEMA_DATA.domains[obj.domain].actions.includes(obj.action);
  const priOk = obj && SCHEMA_DATA.priorities.includes(obj.priority);
  const items = [
    [data.json_valid, "JSON Syntax"],
    [!!topOk, "Top-Level Keys"],
    [!!domOk, "Valid Domain"],
    [!!actOk, "Closed Action Enum"],
    [!!priOk, "Valid Priority"],
    [data.schema_compliant, "Full Schema Pass"],
  ];
  el.innerHTML = items.map(([ok, lbl]) => `<span class="chk ${ok ? 'pass' : 'fail'}">${ok ? '✓' : '⚠'} ${lbl}</span>`).join("");
  if (!data.schema_compliant && data.schema_error) {
    el.innerHTML += `<span class="chk fail" style="font-family:ui-monospace,monospace;">${escapeHtml(data.schema_error)}</span>`;
  }
}

function renderHistory() {
  const wrap = document.getElementById("historyWrap");
  const list = document.getElementById("historyList");
  if (!historyItems.length) { wrap.style.display = "none"; return; }
  wrap.style.display = "block";
  list.innerHTML = historyItems.map((h, i) => `
    <button class="h-item" onclick="loadHist(${i})">
      <div class="h-top"><span>${h.json_valid ? '✓ Valid' : '✗ Invalid'} · ${h.latency_sec.toFixed(1)}s</span><span>${escapeHtml(h.domain)}</span></div>
      <div class="h-txt">${escapeHtml(h.prompt)}</div>
    </button>`).join("");
}

function loadHist(idx) {
  const h = historyItems[idx];
  document.getElementById("prompt").value = h.prompt;
  updateCounts();
  applyOutput(h.data);
}

function applyOutput(data) {
  document.getElementById("latBadge").textContent = data.latency_sec.toFixed(2) + " s";
  const jv = document.getElementById("jvBadge");
  jv.textContent = data.json_valid ? "JSON: Valid" : "JSON: Invalid";
  jv.className = "badge " + (data.json_valid ? "ok" : "err");
  const sc = document.getElementById("scBadge");
  sc.textContent = data.schema_compliant ? "Schema: Pass" : "Schema: Partial";
  sc.className = "badge " + (data.schema_compliant ? "ok" : "warn");
  if (data.parsed_obj !== null) {
    lastJsonStr = JSON.stringify(data.parsed_obj, null, 2);
    setCodeOutput(lastJsonStr, true);
  } else {
    lastJsonStr = data.raw_output;
    setCodeOutput(data.raw_output, false);
  }
  renderFields(data.parsed_obj);
  renderChecklist(data);
}

async function runExtract() {
  const prompt = document.getElementById("prompt").value.trim();
  if (!prompt) return;
  const btn = document.getElementById("runBtn");
  const status = document.getElementById("runStatus");
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span>Extracting on CPU…';
  status.textContent = "Running Prompt+LoRA (~5–10s on CPU)…";

  try {
    const res = await fetch("/api/extract", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt }),
    });
    const data = await res.json();
    applyOutput(data);
    historyItems.unshift({
      prompt, data, json_valid: data.json_valid, latency_sec: data.latency_sec,
      domain: data.parsed_obj?.domain || "unknown",
    });
    historyItems = historyItems.slice(0, 6);
    renderHistory();
    status.textContent = "";
  } catch (e) {
    status.textContent = "Error: " + e.message;
  } finally {
    btn.disabled = false;
    btn.innerHTML = '<span>Extract JSON</span><svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12h14"/><path d="m12 5 7 7-7 7"/></svg>';
  }
}

function copyJson() {
  if (!lastJsonStr) return;
  navigator.clipboard.writeText(lastJsonStr);
  toast("JSON copied to clipboard!");
}

function downloadJson() {
  if (!lastJsonStr) return;
  const blob = new Blob([lastJsonStr], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "extracted.json";
  a.click();
  URL.revokeObjectURL(a.href);
  toast("Downloaded extracted.json");
}

let currentMetric = "f1";
function renderChart(m) {
  currentMetric = m;
  document.querySelectorAll(".m-pill").forEach(b => b.classList.toggle("active", b.dataset.m === m));
  const isLight = document.documentElement.getAttribute("data-theme") === "light";
  const fg = isLight ? "#334155" : "#cbd5e1";
  const grid = isLight ? "rgba(15,23,42,0.09)" : "rgba(148,163,184,0.14)";
  const keyId = "id_" + m + "_num";
  const keyOod = "ood_" + m + "_num";
  const W = 960, H = 290, padL = 44, padR = 18, padT = 22, padB = 64;
  const innerW = W - padL - padR, innerH = H - padT - padB;
  const step = innerW / BENCH.length;
  const bw = Math.min(34, step * 0.30);

  let s = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">`;
  for (let t = 0; t <= 100; t += 25) {
    const y = padT + innerH * (1 - t / 100);
    s += `<line x1="${padL}" y1="${y}" x2="${W-padR}" y2="${y}" stroke="${grid}" stroke-width="1"/>`;
    s += `<text x="${padL-8}" y="${y+4}" text-anchor="end" font-size="11" fill="${fg}">${t}%</text>`;
  }
  BENCH.forEach((r, i) => {
    const cx = padL + i * step + step / 2;
    const vi = r[keyId], vo = r[keyOod];
    const hi = innerH * (vi / 100), ho = innerH * (vo / 100);
    const yi = padT + innerH - hi, yo = padT + innerH - ho;
    s += `<rect x="${cx - bw - 2}" y="${yi}" width="${bw}" height="${hi}" rx="5" fill="#3b82f6"/>`;
    s += `<rect x="${cx + 2}" y="${yo}" width="${bw}" height="${ho}" rx="5" fill="#10b981"/>`;
    if (vi >= 2) s += `<text x="${cx - bw/2 - 2}" y="${yi - 5}" text-anchor="middle" font-size="10" font-weight="700" fill="${fg}">${vi.toFixed(0)}</text>`;
    if (vo >= 2) s += `<text x="${cx + bw/2 + 2}" y="${yo - 5}" text-anchor="middle" font-size="10" font-weight="700" fill="${fg}">${vo.toFixed(0)}</text>`;
    const shortLbl = r.label.replace("In-Context","").replace("Soft ","").replace(" (r=8, "," (").replace("Attn+MLP","All");
    s += `<text x="${cx}" y="${H - 36}" text-anchor="middle" font-size="10.5" fill="${fg}">${escapeHtml(shortLbl)}</text>`;
  });
  s += `<rect x="${W-215}" y="4" width="10" height="10" rx="2" fill="#3b82f6"/><text x="${W-200}" y="13" font-size="11" fill="${fg}">Test-ID (n=96)</text>`;
  s += `<rect x="${W-110}" y="4" width="10" height="10" rx="2" fill="#10b981"/><text x="${W-95}" y="13" font-size="11" fill="${fg}">Test-OOD (n=96)</text>`;
  s += `</svg>`;
  document.getElementById("svgChart").innerHTML = s;
}

(function init() {
  const saved = localStorage.getItem("p2j_theme");
  if (saved) {
    document.documentElement.setAttribute("data-theme", saved);
    document.getElementById("themeBtn").textContent = saved === "dark" ? "☀" : "☾";
  }

  // KPI strip from real benchmark data
  const best = BENCH.find(r => r.exp_name === "05_prompt_plus_lora") || BENCH[BENCH.length - 1];
  const kpis = [
    ["ID JSON Validity", best.id_jv + "%", "vs. 6.2% Zero-Shot", "#3b82f6", "#06b6d4"],
    ["OOD JSON Validity", best.ood_jv + "%", "Unseen noisy phrasing", "#10b981", "#34d399"],
    ["ID Field Micro-F1", best.id_f1 + "%", "2.3× higher schema compliance", "#6366f1", "#3b82f6"],
    ["Adapter Footprint", best.mb + " MB", best.params + " trainable", "#f59e0b", "#10b981"],
  ];
  document.getElementById("kpiStrip").innerHTML = kpis.map(([l,v,sub,c1,c2]) => `
    <div class="kpi" style="--k1:${c1};--k2:${c2};">
      <div class="kpi-label">${l}</div>
      <div class="kpi-val">${v}</div>
      <div class="kpi-sub">${sub}</div>
    </div>`).join("");

  // Example cards
  const exGrid = document.getElementById("exGrid");
  EXAMPLES.forEach((ex, i) => {
    const b = document.createElement("button");
    b.className = "ex-card";
    b.style.setProperty("--c", ex.color);
    b.innerHTML = `<div class="ex-top"><span class="ex-dom"><span class="ex-dot"></span>${ex.domain}</span><span class="ex-tag ${ex.tag==='OOD'?'ood':''}">${ex.tag}</span></div><div class="ex-text">${escapeHtml(ex.text)}</div>`;
    b.onclick = () => { document.getElementById("prompt").value = ex.text; updateCounts(); };
    exGrid.appendChild(b);
    if (i === 0) { document.getElementById("prompt").value = ex.text; updateCounts(); }
  });

  // Ctrl+Enter shortcut
  document.getElementById("prompt").addEventListener("keydown", e => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") { e.preventDefault(); runExtract(); }
  });

  // Benchmark table
  const tb = document.getElementById("benchBody");
  BENCH.forEach(r => {
    const tr = document.createElement("tr");
    if (r.exp_name === "05_prompt_plus_lora") tr.className = "winner";
    tr.innerHTML =
      `<td>${r.label}${r.exp_name === "05_prompt_plus_lora" ? " ★" : ""}</td>` +
      `<td>${r.params}</td><td>${r.mb}</td><td>${r.val_loss}</td>` +
      `<td>${r.id_jv}</td><td>${r.id_sc}</td>` +
      `<td><span class="bar-cell">${r.id_f1}<span class="mini-bar"><span class="mini-fill" style="width:${r.id_f1_num}%"></span></span></span></td>` +
      `<td>${r.id_em}</td><td>${r.ood_jv}</td>` +
      `<td><span class="bar-cell">${r.ood_f1}<span class="mini-bar"><span class="mini-fill" style="width:${r.ood_f1_num}%"></span></span></span></td>` +
      `<td>${r.ood_em}</td>`;
    tb.appendChild(tr);
  });

  // Schema cards
  const sg = document.getElementById("schemaGrid");
  Object.entries(SCHEMA_DATA.domains).forEach(([dom, spec]) => {
    const acts = spec.actions.map(a => `<span class="act-pill">${a}</span>`).join("");
    const prows = Object.entries(spec.params).map(([pk, ps]) => {
      const t = ps.type === "enum" ? `enum(${ps.values.join("|")})` : ps.type;
      return `<tr><td class="p-key">${pk}</td><td class="p-type" style="text-align:left;">${t}${ps.nullable ? " · nullable" : " · required"}</td></tr>`;
    }).join("");
    sg.innerHTML += `<div class="schema-card"><div class="schema-name">${dom}</div><div class="act-row">${acts}</div><table class="param-tbl">${prows}</table></div>`;
  });

  // Paper figures gallery
  const fg = document.getElementById("figGrid");
  FIGURES.forEach(([file, title, sub]) => {
    const card = document.createElement("div");
    card.className = "fig-card";
    card.innerHTML = `<img src="/figures/${file}" alt="${escapeHtml(title)}" loading="lazy"/><div class="fig-cap"><div class="fig-cap-t">${escapeHtml(title)}</div><div class="fig-cap-s">${escapeHtml(sub)}</div></div>`;
    card.onclick = () => {
      document.getElementById("lbImg").src = `/figures/${file}`;
      document.getElementById("lightbox").classList.add("open");
    };
    fg.appendChild(card);
  });

  renderChart("f1");
})();
</script>
</body>
</html>
"""


def load_benchmark_rows() -> list[dict[str, Any]]:
    p = ROOT / "outputs" / "summary_results.json"
    if not p.exists():
        return []
    raw = json.loads(p.read_text(encoding="utf-8"))
    order = ["01_zero_shot", "02_few_shot_3", "03_prompt_tuning", "08_lora_r8_attn_qv", "10_lora_r8_unmasked", "04_lora_r8_all", "05_prompt_plus_lora"]
    by_name = {r["exp_name"]: r for r in raw}
    rows = []
    for k in order:
        if k not in by_name:
            continue
        r = by_name[k]
        eff = r["efficiency"]
        tp = eff["trainable_params"]
        p_str = "0 (0.00%)" if tp == 0 else (f"{tp/1e6:.2f}M ({eff['trainable_pct']:.2f}%)" if tp >= 1e6 else f"{tp/1e3:.1f}K ({eff['trainable_pct']:.3f}%)")
        ti, to = r["test_id"], r["test_ood"]
        rows.append({
            "exp_name": k,
            "label": LABELS.get(k, k),
            "params": p_str,
            "mb": f"{eff['adapter_size_mb']:.2f}",
            "val_loss": f"{r['best_val_loss']:.4f}" if r["best_val_loss"] is not None else "—",
            "id_jv": f"{ti['json_valid_pct']:.1f}",
            "id_sc": f"{ti['schema_compliant_pct']:.1f}",
            "id_f1": f"{ti['field_f1_pct']:.1f}",
            "id_em": f"{ti['exact_match_pct']:.1f}",
            "ood_jv": f"{to['json_valid_pct']:.1f}",
            "ood_f1": f"{to['field_f1_pct']:.1f}",
            "ood_em": f"{to['exact_match_pct']:.1f}",
            "id_jv_num": ti["json_valid_pct"],
            "id_sc_num": ti["schema_compliant_pct"],
            "id_f1_num": ti["field_f1_pct"],
            "id_em_num": ti["exact_match_pct"],
            "ood_jv_num": to["json_valid_pct"],
            "ood_sc_num": to["schema_compliant_pct"],
            "ood_f1_num": to["field_f1_pct"],
            "ood_em_num": to["exact_match_pct"],
        })
    return rows


def main() -> None:
    port = int(os.environ.get("PORT", "7860"))
    no_open = os.environ.get("NO_OPEN", "0") == "1"
    model, tokenizer = load_hybrid_model(DEFAULT_ADAPTER)
    lock = threading.Lock()
    allowed_figs = {f[0] for f in FIGURES_META}

    page_bytes = (
        HTML_PAGE
        .replace("__EXAMPLES__", json.dumps(EXAMPLE_PROMPTS))
        .replace("__BENCH__", json.dumps(load_benchmark_rows()))
        .replace("__SCHEMA__", json.dumps(SCHEMA))
        .replace("__FIGURES__", json.dumps(FIGURES_META))
        .encode("utf-8")
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_file(self, path: Path, content_type: str | None = None) -> None:
            if not path.is_file():
                self.send_response(404)
                self.end_headers()
                return
            data = path.read_bytes()
            ctype = content_type or mimetypes.guess_type(str(path))[0] or "application/octet-stream"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page_bytes)))
                self.end_headers()
                self.wfile.write(page_bytes)
            elif path.startswith("/figures/"):
                fname = path.removeprefix("/figures/")
                if fname in allowed_figs:
                    self._send_file(ROOT / "paper" / "figures" / fname, "image/png")
                else:
                    self.send_response(404)
                    self.end_headers()
            elif path in ("/paper/paper.pdf", "/paper/paper.tex"):
                fname = path.removeprefix("/paper/")
                ctype = "application/pdf" if fname.endswith(".pdf") else "text/plain; charset=utf-8"
                self._send_file(ROOT / "paper" / fname, ctype)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:
            if self.path != "/api/extract":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            prompt = str(body.get("prompt", "")).strip()
            with lock:
                raw_text, dt = predict(model, tokenizer, prompt, max_new_tokens=130)
            obj, raw_valid, ext_valid = extract_first_json_object(raw_text)
            sc_ok, sc_err = validate_against_schema(obj, SCHEMA) if obj is not None else (False, "invalid_json")
            payload = json.dumps({
                "raw_output": raw_text,
                "parsed_obj": obj,
                "raw_json_valid": raw_valid,
                "json_valid": ext_valid,
                "schema_compliant": sc_ok,
                "schema_error": sc_err,
                "latency_sec": round(dt, 3),
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    url = f"http://127.0.0.1:{port}"
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"\nPrompt2JSON-LoRA Studio running at {url}  (Press Ctrl+C to stop)")
    if not no_open:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
        server.server_close()


if __name__ == "__main__":
    main()
