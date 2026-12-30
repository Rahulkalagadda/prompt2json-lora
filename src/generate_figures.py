"""Publication-grade figure generator (300 DPI PNG + vector PDF) for Prompt2JSON-LoRA."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs"
FIG_DIR = ROOT / "paper" / "figures"

# Cohesive, colorblind-safe publication palette
PALETTE = {
    "01_zero_shot": "#7F8C8D",        # neutral slate gray
    "02_few_shot_3": "#95A5A6",       # lighter gray
    "03_prompt_tuning": "#E69F00",    # Okabe-Ito orange
    "04_lora_r8_all": "#0072B2",      # Okabe-Ito blue (primary)
    "05_prompt_plus_lora": "#009E73", # Okabe-Ito bluish green
    "06_lora_r4_all": "#56B4E9",      # sky blue
    "07_lora_r16_all": "#08306B",     # deep navy
    "08_lora_r8_attn_qv": "#CC79A7",  # reddish purple
    "09_lora_r8_attn_qkvo": "#882255",# wine
    "10_lora_r8_unmasked": "#D55E00", # vermilion
}

LABELS = {
    "01_zero_shot": "Zero-Shot",
    "02_few_shot_3": "3-Shot",
    "03_prompt_tuning": "Prompt Tuning",
    "04_lora_r8_all": "LoRA (r=8, All)",
    "05_prompt_plus_lora": "Prompt + LoRA",
    "06_lora_r4_all": "LoRA (r=4, All)",
    "07_lora_r16_all": "LoRA (r=16, All)",
    "08_lora_r8_attn_qv": "LoRA (q,v)",
    "09_lora_r8_attn_qkvo": "LoRA (q,k,v,o)",
    "10_lora_r8_unmasked": "LoRA (Unmasked)",
}

DOMAIN_LABELS = {
    "calendar_scheduling": "Calendar",
    "data_reporting": "Reporting",
    "ecommerce_order": "E-Commerce",
    "it_support": "IT Support",
    "smart_home": "Smart Home",
    "travel_booking": "Travel",
}

ERR_ORDER = [
    "CORRECT",
    "VALUE_MISMATCH",
    "WRONG_ACTION",
    "WRONG_DOMAIN",
    "TYPE_OR_ENUM_ERROR",
    "WRONG_SCHEMA_KEYS",
    "INVALID_JSON",
]
ERR_COLORS = {
    "CORRECT": "#009E73",
    "VALUE_MISMATCH": "#E69F00",
    "WRONG_ACTION": "#56B4E9",
    "WRONG_DOMAIN": "#0072B2",
    "TYPE_OR_ENUM_ERROR": "#CC79A7",
    "WRONG_SCHEMA_KEYS": "#882255",
    "INVALID_JSON": "#D55E00",
}
ERR_LABELS = {
    "CORRECT": "Correct (EM)",
    "VALUE_MISMATCH": "Value Mismatch",
    "WRONG_ACTION": "Wrong Action",
    "WRONG_DOMAIN": "Wrong Domain",
    "TYPE_OR_ENUM_ERROR": "Type/Enum Error",
    "WRONG_SCHEMA_KEYS": "Wrong Schema Keys",
    "INVALID_JSON": "Invalid JSON",
}


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.8,
        "grid.color": "#E0E0E0",
        "grid.linewidth": 0.6,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#CCCCCC",
        "legend.fontsize": 8,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
    })


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    plt.close(fig)


def draw_box(ax, x, y, w, h, text, fc="#F5F7FA", ec="#2C3E50", lw=1.0, fontsize=8, bold=False, tc="#1A252F"):
    box = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor=fc, edgecolor=ec, linewidth=lw,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, fontweight="bold" if bold else "normal", color=tc)


def draw_arrow(ax, x1, y1, x2, y2, color="#2C3E50", lw=1.1, ls="-"):
    arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11,
                          linewidth=lw, color=color, linestyle=ls)
    ax.add_patch(arr)


def make_fig0_architecture() -> None:
    fig, ax = plt.subplots(figsize=(10.2, 3.6))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 3.8)
    ax.axis("off")

    # Background bands
    draw_box(ax, 0.2, 0.3, 10.2, 3.25, "", fc="#FAFBFD", ec="#DCE3EC", lw=0.9)
    ax.text(5.3, 3.32, "Prompt2JSON-LoRA: Controlled Parameter-Efficient Adaptation Pipeline (SmolLM2-135M)",
            ha="center", va="center", fontsize=10.5, fontweight="bold", color="#1B2A4A")

    # Step 1: Input prompt
    draw_box(ax, 0.45, 1.35, 1.75, 1.15, "User Prompt\n(6 Domains)\n+ Formal Schema\nInstruction", fc="#EEF4FB", ec="#0072B2", lw=1.2, fontsize=7.6)

    # Step 2: Virtual Prompt (Prompt Tuning / Hybrid)
    draw_box(ax, 2.55, 2.15, 1.9, 0.72, "Soft Prompt P\n(V=20 tokens, d=576)\n[PT & Hybrid only]", fc="#FFF4E0", ec="#E69F00", lw=1.2, fontsize=7.2, bold=True)
    draw_box(ax, 2.55, 1.05, 1.9, 0.78, "Token Embeddings\n[Prompt | Target+EOS]", fc="#EEF4FB", ec="#4A6572", lw=1.0, fontsize=7.4)

    # Step 3: Frozen backbone + LoRA
    draw_box(ax, 4.85, 0.85, 2.45, 2.02, "", fc="#F0F4F8", ec="#1B2A4A", lw=1.3)
    ax.text(6.075, 2.66, "SmolLM2-135M (Frozen W₀)", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#1B2A4A")
    ax.text(6.075, 2.38, "30 Layers | GQA (9Q / 3KV) | d=576", ha="center", va="center", fontsize=6.9, color="#4A5568")
    draw_box(ax, 5.1, 1.66, 1.95, 0.54, "Attention (Q, K, V, O)\n+ LoRA: (α/r) B·A", fc="#DCEEFF", ec="#0072B2", lw=1.1, fontsize=7.0, bold=True)
    draw_box(ax, 5.1, 1.00, 1.95, 0.52, "SwiGLU MLP (Gate, Up, Down)\n+ LoRA: (α/r) B·A", fc="#DFF5EC", ec="#009E73", lw=1.1, fontsize=6.1, bold=True)

    # Step 4: Completion-only loss mask
    draw_box(ax, 7.65, 1.85, 1.35, 1.02, "Loss Mask\nPrompt: −100\nJSON+EOS:\nActive CE", fc="#FDEEE8", ec="#D55E00", lw=1.1, fontsize=7.1, bold=True)

    # Step 5: JSON Output & Strict Eval
    draw_box(ax, 7.65, 0.72, 1.35, 0.85, "Greedy Decode\n(do_sample=False)\n→ json.loads", fc="#EEF4FB", ec="#4A6572", lw=1.0, fontsize=7.0)
    draw_box(ax, 9.25, 1.25, 1.0, 1.15, "Strict Eval\nSchema\nEM & F1\nID + OOD", fc="#E8F6F1", ec="#009E73", lw=1.2, fontsize=7.2, bold=True)

    # Arrows
    draw_arrow(ax, 2.20, 1.65, 2.55, 1.44, "#4A6572")
    draw_arrow(ax, 4.45, 2.50, 4.85, 2.25, "#E69F00", ls="--")
    draw_arrow(ax, 4.45, 1.44, 4.85, 1.44, "#4A6572")
    draw_arrow(ax, 7.30, 2.15, 7.65, 2.30, "#D55E00")
    draw_arrow(ax, 7.30, 1.32, 7.65, 1.15, "#0072B2")
    draw_arrow(ax, 9.00, 1.15, 9.25, 1.55, "#009E73")
    ax.text(5.3, 0.50, "Legend: Dashed orange = soft prompt prepending (PT / Hybrid); LoRA merges losslessly into W₀ (W = W₀ + (α/r)BA).",
            ha="center", va="center", fontsize=6.7, color="#4A5568", style="italic")

    save_fig(fig, "fig0_architecture")


def make_fig1_main_comparison(by_name: dict, stats: dict) -> None:
    methods = [m for m in ["01_zero_shot", "02_few_shot_3", "03_prompt_tuning", "04_lora_r8_all", "05_prompt_plus_lora"] if m in by_name]
    metrics = [
        ("json_valid_pct", "json_valid", "JSON Validity (%)"),
        ("schema_compliant_pct", "schema_compliant", "Schema Compliance (%)"),
        ("field_f1_pct", None, "Field Micro-F1 (%)"),
        ("exact_match_pct", "exact_match", "Exact Match (%)"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(12.8, 3.55), sharey=True)
    x = np.arange(len(methods))
    w = 0.36

    for ax, (mkey, ci_key, title) in zip(axes, metrics):
        id_vals = [by_name[m]["test_id"][mkey] for m in methods]
        ood_vals = [by_name[m]["test_ood"][mkey] for m in methods]

        if ci_key is not None:
            id_err = [
                [by_name[m]["test_id"][mkey] - stats["confidence_intervals"][m]["test_id"][ci_key]["lo"] for m in methods],
                [stats["confidence_intervals"][m]["test_id"][ci_key]["hi"] - by_name[m]["test_id"][mkey] for m in methods],
            ]
            ood_err = [
                [by_name[m]["test_ood"][mkey] - stats["confidence_intervals"][m]["test_ood"][ci_key]["lo"] for m in methods],
                [stats["confidence_intervals"][m]["test_ood"][ci_key]["hi"] - by_name[m]["test_ood"][mkey] for m in methods],
            ]
        else:
            id_err, ood_err = None, None

        b1 = ax.bar(x - w / 2, id_vals, w, label=f"Test-ID (n={by_name[methods[0]]['test_id']['n']})", color="#0072B2", edgecolor="white", linewidth=0.5,
                    yerr=id_err, capsize=2.5, error_kw={"elinewidth": 0.9, "ecolor": "#222222"})
        b2 = ax.bar(x + w / 2, ood_vals, w, label=f"Test-OOD (n={by_name[methods[0]]['test_ood']['n']})", color="#009E73", edgecolor="white", linewidth=0.5,
                    yerr=ood_err, capsize=2.5, error_kw={"elinewidth": 0.9, "ecolor": "#222222"})

        for bi, (bars, errs) in enumerate([(b1, id_err), (b2, ood_err)]):
            for idx_b, rect in enumerate(bars):
                h = rect.get_height()
                if h >= 3.0:
                    top_y = h + (errs[1][idx_b] if errs is not None else 0.0) + 1.8
                    ax.text(rect.get_x() + rect.get_width() / 2, min(top_y, 106.0), f"{h:.0f}",
                            ha="center", va="bottom", fontsize=6.4, color="#222222", fontweight="bold")

        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS[m] for m in methods], rotation=24, ha="right", fontsize=7.8)
        ax.set_ylim(0, 112)
        ax.grid(axis="y", alpha=0.7)
        ax.set_axisbelow(True)

    axes[0].set_ylabel("Score (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save_fig(fig, "fig1_main_comparison")


def make_fig2_training_curves(by_name: dict) -> None:
    learned = [m for m in ["03_prompt_tuning", "04_lora_r8_all", "05_prompt_plus_lora", "06_lora_r4_all", "07_lora_r16_all", "08_lora_r8_attn_qv", "09_lora_r8_attn_qkvo", "10_lora_r8_unmasked"] if m in by_name]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.6))

    for m in learned:
        hist = by_name[m]["history"]
        eps = [h["epoch"] for h in hist]
        vloss = [h["val_loss"] for h in hist]
        ls = "--" if m in ("06_lora_r4_all", "07_lora_r16_all", "08_lora_r8_attn_qv", "09_lora_r8_attn_qkvo") else "-"
        lw = 2.1 if m in ("04_lora_r8_all", "05_prompt_plus_lora", "03_prompt_tuning", "10_lora_r8_unmasked") else 1.25
        ax1.plot(eps, vloss, marker="o", markersize=4, linestyle=ls, linewidth=lw, color=PALETTE[m], label=LABELS[m])

    ax1.set_title("(a) Validation Cross-Entropy Loss (Completion-Only)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Validation Loss (nats/token)")
    ax1.set_xticks(sorted({h["epoch"] for m in learned for h in by_name[m]["history"]}))
    ax1.grid(True, alpha=0.6)
    ax1.legend(fontsize=7.0, ncol=1, loc="upper right")

    for m in [k for k in ["03_prompt_tuning", "04_lora_r8_all", "05_prompt_plus_lora", "10_lora_r8_unmasked"] if k in by_name]:
        sh = by_name[m]["step_history"]
        if not sh:
            continue
        steps = [s["step"] for s in sh]
        losses = [s["loss"] for s in sh]
        ax2.plot(steps, losses, linewidth=1.5, alpha=0.92, color=PALETTE[m], label=LABELS[m])

    ax2.set_title("(b) Step-Level Training Loss (Primary Methods)")
    ax2.set_xlabel("Optimizer Step")
    ax2.set_ylabel("Training Loss (nats/token)")
    ax2.grid(True, alpha=0.6)
    ax2.legend(fontsize=7.4, loc="upper right")

    fig.tight_layout()
    save_fig(fig, "fig2_training_curves")


def make_fig3_ablations(by_name: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.5), sharey=True)

    def _bar_pair(ax, keys, short_labels, title):
        keys = [k for k in keys if k in by_name]
        x = np.arange(len(keys))
        w = 0.34
        f1_id = [by_name[k]["test_id"]["field_f1_pct"] for k in keys]
        f1_ood = [by_name[k]["test_ood"]["field_f1_pct"] for k in keys]
        jv_id = [by_name[k]["test_id"]["json_valid_pct"] for k in keys]
        b1 = ax.bar(x - w / 2, f1_id, w, color="#0072B2", label="Test-ID Field F1 (%)")
        b2 = ax.bar(x + w / 2, f1_ood, w, color="#009E73", label="Test-OOD Field F1 (%)")
        ax.scatter(x - w / 2, jv_id, color="#D55E00", marker="D", s=34, zorder=5, label="Test-ID JSON Valid (%)")
        for bars in (b1, b2):
            for rect in bars:
                h = rect.get_height()
                ax.text(rect.get_x() + rect.get_width() / 2, h + 1.8, f"{h:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(short_labels[:len(keys)], fontsize=8.5)
        ax.set_title(title)
        ax.set_ylim(0, 112)
        ax.grid(axis="y", alpha=0.7)
        ax.set_axisbelow(True)

    _bar_pair(axes[0], ["08_lora_r8_attn_qv", "04_lora_r8_all"], ["Attn Only\n(q, v | 461K)", "Attn + SwiGLU MLP\n(7 Proj | 2.44M)"], "(a) Target Module Coverage Ablation (r = 8)")
    _bar_pair(axes[1], ["10_lora_r8_unmasked", "04_lora_r8_all"], ["Full-Sequence Loss\n(Naive Unmasked)", "Completion-Only Loss\n(Prompt Masked = −100)"], "(b) Loss Formulation Ablation (r = 8, Attn+MLP)")

    axes[0].set_ylabel("Percentage (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_fig(fig, "fig3_ablations")


def make_fig4_domain_and_errors(by_name: dict) -> None:
    methods = [m for m in ["01_zero_shot", "02_few_shot_3", "03_prompt_tuning", "04_lora_r8_all", "05_prompt_plus_lora"] if m in by_name]
    domains = sorted(DOMAIN_LABELS.keys())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.85), gridspec_kw={"width_ratios": [1.15, 1.0]})

    mat = np.zeros((len(methods), len(domains)))
    for i, m in enumerate(methods):
        pd = by_name[m]["test_ood"].get("per_domain", {})
        for j, d in enumerate(domains):
            mat[i, j] = pd.get(d, {}).get("field_f1_pct", 0.0)

    im = ax1.imshow(mat, cmap="YlGnBu", vmin=0, vmax=80, aspect="auto")
    ax1.set_xticks(np.arange(len(domains)))
    ax1.set_xticklabels([DOMAIN_LABELS[d] for d in domains], rotation=22, ha="right", fontsize=8.0)
    ax1.set_yticks(np.arange(len(methods)))
    ax1.set_yticklabels([LABELS[m] for m in methods], fontsize=8.2)
    ax1.set_title("(a) Per-Domain Field Micro-F1 (%) on Test-OOD")
    for i in range(len(methods)):
        for j in range(len(domains)):
            val = mat[i, j]
            tc = "white" if val >= 42 else "#111111"
            ax1.text(j, i, f"{val:.1f}", ha="center", va="center", color=tc, fontsize=7.6, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.04, pad=0.03)
    cbar.set_label("Field Micro-F1 (%)", fontsize=8)

    # Error taxonomy stacked horizontal bars
    all_methods = [m for m in ["01_zero_shot", "02_few_shot_3", "03_prompt_tuning", "10_lora_r8_unmasked", "08_lora_r8_attn_qv", "09_lora_r8_attn_qkvo", "06_lora_r4_all", "04_lora_r8_all", "07_lora_r16_all", "05_prompt_plus_lora"] if m in by_name]
    y = np.arange(len(all_methods))
    left = np.zeros(len(all_methods))
    for et in ERR_ORDER:
        vals = np.array([
            100.0 * by_name[m]["test_ood"]["error_taxonomy"].get(et, 0) / by_name[m]["test_ood"]["n"]
            for m in all_methods
        ])
        if vals.sum() > 0:
            ax2.barh(y, vals, left=left, color=ERR_COLORS[et], label=ERR_LABELS[et], edgecolor="white", linewidth=0.4)
            left += vals

    ax2.set_yticks(y)
    ax2.set_yticklabels([LABELS[m] for m in all_methods], fontsize=7.6)
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Share of Test-OOD Examples (%)")
    ax2.set_title("(b) Error Taxonomy Breakdown (Test-OOD)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.45, -0.18), ncol=3, fontsize=7.0)

    fig.tight_layout()
    save_fig(fig, "fig4_domain_and_errors")


def make_fig5_pareto(by_name: dict) -> None:
    learned = [m for m in by_name if by_name[m]["efficiency"]["trainable_params"] > 0]
    fig, ax = plt.subplots(figsize=(7.2, 4.1))

    for m in learned:
        tp = by_name[m]["efficiency"]["trainable_params"]
        mb = by_name[m]["efficiency"]["adapter_size_mb"]
        f1_id = by_name[m]["test_id"]["field_f1_pct"]
        f1_ood = by_name[m]["test_ood"]["field_f1_pct"]
        size = max(65, 50 + mb * 22)
        ax.scatter(tp, f1_id, s=size, color=PALETTE[m], edgecolor="black", linewidth=0.7, alpha=0.92, zorder=4, marker="o")
        ax.scatter(tp, f1_ood, s=size * 0.78, color=PALETTE[m], edgecolor="#111111", linewidth=0.7, alpha=0.75, zorder=4, marker="s")
        ax.plot([tp, tp], [f1_ood, f1_id], color=PALETTE[m], linestyle=":", linewidth=0.9, alpha=0.6, zorder=3)
        # Smart label offset per method to guarantee zero overlap
        offsets = {
            "03_prompt_tuning": (56, 12),
            "08_lora_r8_attn_qv": (4, 18),
            "10_lora_r8_unmasked": (-14, 20),
            "04_lora_r8_all": (-54, -8),
            "05_prompt_plus_lora": (-58, 12),
        }
        dx, dy = offsets.get(m, (0, 14))
        ax.annotate(
            f"{LABELS[m]}\n({tp/1e3:.0f}K | {mb:.2f} MB)",
            (tp, f1_id), xytext=(dx, dy), textcoords="offset points",
            ha="center", va="center", fontsize=6.8, color="#1A252F",
            arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.6} if abs(dx) > 30 else None,
        )

    # Zero-shot & few-shot horizontal reference lines
    if "01_zero_shot" in by_name:
        ax.axhline(by_name["01_zero_shot"]["test_id"]["field_f1_pct"], color="#7F8C8D", linestyle=":", linewidth=1.1, label=f"Zero-Shot ID F1 ({by_name['01_zero_shot']['test_id']['field_f1_pct']:.1f}%)")
    if "02_few_shot_3" in by_name:
        ax.axhline(by_name["02_few_shot_3"]["test_id"]["field_f1_pct"], color="#95A5A6", linestyle="--", linewidth=1.1, label=f"3-Shot ID F1 ({by_name['02_few_shot_3']['test_id']['field_f1_pct']:.1f}%)")

    # Marker legend entries
    m_id = plt.Line2D([], [], marker="o", color="gray", linestyle="None", markersize=6.5, label="Test-ID F1 (circle)")
    m_ood = plt.Line2D([], [], marker="s", color="gray", linestyle="None", markersize=5.8, label="Test-OOD F1 (square)")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles + [m_id, m_ood], labels + ["Test-ID F1 (circle)", "Test-OOD F1 (square)"], loc="upper left", fontsize=7.2)

    ax.set_xscale("log")
    ax.set_xlabel("Trainable Parameters (log scale)")
    ax.set_ylabel("Field Micro-F1 (%)")
    ax.set_title("Parameter Efficiency vs. Field Micro-F1 (ID → OOD Drop; Bubble Size ∝ Adapter MB)")
    ax.set_ylim(-4, 86)
    ax.grid(True, which="both", alpha=0.55)

    fig.tight_layout()
    save_fig(fig, "fig5_pareto_efficiency")


def main() -> None:
    apply_style()
    summary = json.loads((OUT_DIR / "summary_results.json").read_text(encoding="utf-8"))
    stats = json.loads((OUT_DIR / "statistical_analysis.json").read_text(encoding="utf-8"))
    by_name = {r["exp_name"]: r for r in summary}

    make_fig0_architecture()
    make_fig1_main_comparison(by_name, stats)
    make_fig2_training_curves(by_name)
    make_fig3_ablations(by_name)
    make_fig4_domain_and_errors(by_name)
    make_fig5_pareto(by_name)
    print(f"Generated 6 publication figures (PNG + PDF) -> {FIG_DIR}")


if __name__ == "__main__":
    main()

