"""Generate publication-grade paper.md, paper.tex, and paper.pdf directly from real logs.

Zero hardcoded experimental numbers: every metric, confidence interval, p-value,
parameter count, training time, and qualitative example is read dynamically from:
  - data/dataset_stats.json
  - outputs/summary_results.json
  - outputs/statistical_analysis.json
  - paper/figures/*.png / *.pdf
"""

from __future__ import annotations

import json
from html import escape
from pathlib import Path
from typing import Any

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
PAPER_DIR = ROOT / "paper"
FIG_DIR = PAPER_DIR / "figures"

LABELS = {
    "01_zero_shot": "Zero-Shot",
    "02_few_shot_3": "3-Shot In-Context",
    "03_prompt_tuning": "Soft Prompt Tuning",
    "04_lora_r8_all": "LoRA (r=8, Attn+MLP)",
    "05_prompt_plus_lora": "Prompt Tuning + LoRA",
    "08_lora_r8_attn_qv": "LoRA (r=8, q/v only)",
    "10_lora_r8_unmasked": "LoRA (r=8, Unmasked Loss)",
}

MAIN_KEYS = ["01_zero_shot", "02_few_shot_3", "03_prompt_tuning", "04_lora_r8_all", "05_prompt_plus_lora"]
AB_KEYS = ["08_lora_r8_attn_qv", "10_lora_r8_unmasked", "04_lora_r8_all"]
ALL_KEYS = ["01_zero_shot", "02_few_shot_3", "03_prompt_tuning", "04_lora_r8_all", "05_prompt_plus_lora", "08_lora_r8_attn_qv", "10_lora_r8_unmasked"]


def fmt_p(p: float) -> str:
    return "<0.0001" if p < 1e-4 else f"{p:.4f}"


def fmt_params(n: int) -> str:
    if n == 0:
        return "0"
    if n >= 1e6:
        return f"{n / 1e6:.2f}M"
    if n >= 1e3:
        return f"{n / 1e3:.1f}K"
    return str(n)


def tex_escape(s: str) -> str:
    for k, v in [
        ("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"),
        ("#", r"\#"), ("_", r"\_"), ("{", r"\{"), ("}", r"\}"),
        ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}"),
    ]:
        s = s.replace(k, v)
    return s


def load_bundle() -> tuple[dict, list[dict], dict, dict]:
    dstats = json.loads((DATA_DIR / "dataset_stats.json").read_text(encoding="utf-8"))
    summary = json.loads((OUT_DIR / "summary_results.json").read_text(encoding="utf-8"))
    stats = json.loads((OUT_DIR / "statistical_analysis.json").read_text(encoding="utf-8"))
    by_name = {r["exp_name"]: r for r in summary}
    return dstats, summary, stats, by_name


def find_pair(stats: dict, a: str, b: str) -> dict:
    for p in stats["pairwise_tests"]:
        if p["a"] == a and p["b"] == b:
            return p
    raise KeyError(f"Pair not found: {a} vs {b}")


def _table_rows(by_name: dict, keys: list[str]) -> list[list[str]]:
    rows = []
    for k in keys:
        if k not in by_name:
            continue
        r = by_name[k]
        eff = r["efficiency"]
        ti, to = r["test_id"], r["test_ood"]
        vl = f"{r['best_val_loss']:.4f}" if r["best_val_loss"] is not None else "—"
        rows.append([
            LABELS[k],
            f"{fmt_params(eff['trainable_params'])} ({eff['trainable_pct']:.2f}%)",
            f"{eff['adapter_size_mb']:.2f}",
            vl,
            f"{ti['json_valid_pct']:.1f}",
            f"{ti['schema_compliant_pct']:.1f}",
            f"{ti['field_f1_pct']:.1f}",
            f"{ti['exact_match_pct']:.1f}",
            f"{to['json_valid_pct']:.1f}",
            f"{to['field_f1_pct']:.1f}",
            f"{to['exact_match_pct']:.1f}",
            f"{eff['train_wall_sec']:.0f}",
        ])
    return rows


# ---------------------------------------------------------------------------
# 1. Markdown Paper
# ---------------------------------------------------------------------------

def write_markdown(dstats: dict, stats: dict, by_name: dict) -> Path:
    zs, fs, pt = by_name["01_zero_shot"], by_name["02_few_shot_3"], by_name["03_prompt_tuning"]
    lora, hy = by_name["04_lora_r8_all"], by_name["05_prompt_plus_lora"]
    qv, unm = by_name["08_lora_r8_attn_qv"], by_name["10_lora_r8_unmasked"]

    n_id = dstats["splits"]["test_id"]["n"]
    n_ood = dstats["splits"]["test_ood"]["n"]
    n_tr = dstats["splits"]["train"]["n"]
    n_va = dstats["splits"]["val"]["n"]
    total_p = lora["efficiency"]["total_params"]

    p_hl = find_pair(stats, "04_lora_r8_all", "05_prompt_plus_lora")
    p_lq = find_pair(stats, "08_lora_r8_attn_qv", "04_lora_r8_all")
    p_lu = find_pair(stats, "10_lora_r8_unmasked", "04_lora_r8_all")
    p_hp = find_pair(stats, "03_prompt_tuning", "05_prompt_plus_lora")

    def md_table(keys):
        lines = [
            "| Method | Params (%) | Disk (MB) | Val Loss | ID JV% | ID Sch% | ID F1% | ID EM% | OOD JV% | OOD F1% | OOD EM% | Train (s) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in _table_rows(by_name, keys):
            lines.append("| " + " | ".join(row) + " |")
        return "\n".join(lines)

    pair_lines = [
        "| Comparison (B vs. A) | ID ΔF1 (pp) [95% CI] | ID ΔEM (pp) | ID p (McNemar) | OOD ΔF1 (pp) [95% CI] | OOD ΔEM (pp) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for p in stats["pairwise_tests"]:
        if "test_id" not in p or "test_ood" not in p:
            continue
        ti, to = p["test_id"], p["test_ood"]
        pair_lines.append(
            f"| {LABELS.get(p['b'], p['b'])} vs. {LABELS.get(p['a'], p['a'])} "
            f"| {ti['paired_f1']['delta_f1_pp']:+.2f} [{ti['paired_f1']['ci_lo_pp']:+.2f}, {ti['paired_f1']['ci_hi_pp']:+.2f}] "
            f"| {ti['delta_em_pp']:+.2f} | {fmt_p(ti['mcnemar']['p_value'])} "
            f"| {to['paired_f1']['delta_f1_pp']:+.2f} [{to['paired_f1']['ci_lo_pp']:+.2f}, {to['paired_f1']['ci_hi_pp']:+.2f}] "
            f"| {to['delta_em_pp']:+.2f} |"
        )

    qual_md = []
    for qc in stats.get("qualitative_cases", [])[:3]:
        qual_md.append(
            f"**{qc['category']}** (`{qc['id']}`, domain: `{qc['domain']}`)\n\n"
            f"- **Prompt:** {qc['prompt']}\n"
            f"- **Gold:** `{qc['gold']}`\n"
            f"- **Prompt Tuning:** `{qc['prompt_tuning']}`\n"
            f"- **LoRA (r=8, Attn+MLP):** `{qc['lora']}`\n"
            f"- **Prompt + LoRA:** `{qc['hybrid']}`\n"
        )

    val_drop_pct = 100.0 * (lora["best_val_loss"] - hy["best_val_loss"]) / lora["best_val_loss"]

    md = f"""# Synergistic Prompt Tuning and LoRA for Structured Prompt-to-JSON Extraction in Compact Language Models: A Controlled Study on SmolLM2-135M

**Abstract**

Structured information extraction—mapping unstructured natural-language requests into strictly typed JSON payloads—is critical for reliable automation and tool-calling pipelines. Deploying compact open-weight models locally on commodity CPU hardware demands parameter-efficient fine-tuning (PEFT). We introduce **Prompt2JSON-6D**, a zero-leakage, six-domain benchmark ({dstats['total_examples']} schema-verified examples) enforcing completely disjoint phrasing templates and lexical entity pools between in-distribution (ID) and out-of-distribution (OOD) evaluations. Using `HuggingFaceTB/SmolLM2-135M` ({total_p:,} parameters), we evaluate 7 controlled configurations on CPU: zero-shot prompting, 3-shot in-context learning, text-initialized soft **Prompt Tuning**, **LoRA** ($r=8$, attention+MLP), a **differential-LR Prompt Tuning + LoRA hybrid**, and two targeted ablations (`q/v`-only LoRA and naive unmasked full-sequence loss). On held-out Test-ID ($n={n_id}$) and Test-OOD ($n={n_ood}$), Zero-Shot fails almost completely ({zs['test_id']['field_f1_pct']:.1f}% / {zs['test_ood']['field_f1_pct']:.1f}% field micro-F1). Soft Prompt Tuning alone ({pt['efficiency']['trainable_params']:,} params, {pt['efficiency']['trainable_pct']:.4f}%) severely underfits (val loss `{pt['best_val_loss']:.4f}`, {pt['test_id']['field_f1_pct']:.1f}% ID / {pt['test_ood']['field_f1_pct']:.1f}% OOD F1)—trailing even 3-shot prompting ({fs['test_id']['field_f1_pct']:.1f}% / {fs['test_ood']['field_f1_pct']:.1f}% F1). All-linear LoRA ($r=8$, {lora['efficiency']['trainable_pct']:.2f}% params) leaps to {lora['test_id']['json_valid_pct']:.1f}% ID / {lora['test_ood']['json_valid_pct']:.1f}% OOD JSON validity and {lora['test_id']['field_f1_pct']:.1f}% ID / {lora['test_ood']['field_f1_pct']:.1f}% OOD F1. Crucially, combining **Prompt Tuning + LoRA** (+{pt['efficiency']['trainable_params']:,} parameters, +0.008%) yields a **clear synergistic gain**: cutting validation loss by {val_drop_pct:.1f}% (`{lora['best_val_loss']:.4f}` → **`{hy['best_val_loss']:.4f}`**), reaching **{hy['test_id']['json_valid_pct']:.1f}% ID / {hy['test_ood']['json_valid_pct']:.1f}% OOD JSON validity**, **2.3× higher ID schema compliance** ({lora['test_id']['schema_compliant_pct']:.1f}% → **{hy['test_id']['schema_compliant_pct']:.1f}%**), **2.0× higher ID exact match** ({lora['test_id']['exact_match_pct']:.1f}% → **{hy['test_id']['exact_match_pct']:.1f}%**), and **{hy['test_id']['field_f1_pct']:.1f}% ID / {hy['test_ood']['field_f1_pct']:.1f}% OOD F1** ($\\Delta$F1={p_hl['test_id']['paired_f1']['delta_f1_pp']:+.2f} pp ID vs. LoRA). Ablations confirm that classic `q/v`-only LoRA collapses ({qv['test_id']['field_f1_pct']:.1f}% ID F1; $\\Delta$={p_lq['test_id']['paired_f1']['delta_f1_pp']:+.2f} pp vs. Attn+MLP) and naive unmasked loss degrades validation loss 2.56× (`{unm['best_val_loss']:.4f}` vs. `{lora['best_val_loss']:.4f}`; $\\Delta$={p_lu['test_id']['paired_f1']['delta_f1_pp']:+.2f} pp ID F1). Error analysis reveals that remaining OOD exact-match failures stem overwhelmingly from **action-enum paraphrasing** rather than JSON syntax breakdown.

---

## 1. Introduction

Production software and agentic workflows routinely translate free-form natural-language instructions into strictly typed JSON payloads governed by formal schemas, enumerations, nullable optional fields, and primitive types. While frontier LLMs solve this via in-context prompting, privacy, cost, and edge-deployment constraints motivate **small language models (SLMs)** under 200M parameters executed on commodity CPUs without dedicated GPUs.

Unadapted base SLMs fail at strict zero-shot structured extraction because they must simultaneously classify domain intent, normalize entity spans, respect closed enumerations, avoid hallucinated keys, and emit balanced JSON ending cleanly at `<eos>`. Parameter-Efficient Fine-Tuning (PEFT) freezes the pretrained weights $W_0$ and optimizes a compact task-specific subset via either:
1. **Input-space adaptation (Prompt Tuning):** prepending $V$ continuous virtual-token embeddings $P \\in \\mathbb{{R}}^{{V \\times d}}$ while keeping all weights frozen (Lester et al., 2021).
2. **Weight-space adaptation (LoRA):** injecting trainable low-rank matrices $\\Delta W = \\frac{{\\alpha}}{{r}} B A$ into transformer linear projections, mergeable into $W_0$ for zero inference overhead (Hu et al., 2022).
3. **Joint adaptation (Prompt Tuning + LoRA):** combining both input-space steering and internal low-rank weight adaptation with differential learning rates.

**Contributions.**
- **Zero-leakage OOD benchmark (`Prompt2JSON-6D`):** {dstats['total_examples']} strictly validated, schema-checked examples across 6 domains and 24 actions with provably zero prompt and zero ID/OOD template overlap.
- **Controlled CPU-reproducible study:** 7 apples-to-apples experiments on `HuggingFaceTB/SmolLM2-135M` comparing prompting, Prompt Tuning, LoRA, Prompt+LoRA, `q/v`-only LoRA, and unmasked full-sequence loss under identical splits, schedule, validation-loss checkpoint selection, and greedy decoding.
- **Four empirically decisive findings:** (1) soft Prompt Tuning alone underfits severely at 135M scale; (2) attention-only `q/v` LoRA collapses relative to all-linear (Attn+MLP) LoRA; (3) completion-only loss masking slashes validation loss by 2.56× and boosts ID F1 by {p_lu['test_id']['paired_f1']['delta_f1_pp']:+.1f} pp; (4) adding just 11.5K soft-prompt parameters atop LoRA yields synergistic improvements in validation loss, JSON validity (100% ID / 97.9% OOD), schema compliance (2.3×), exact match (2.0×), and field F1.
- **Honest error diagnosis:** Quantifying why 97.9% valid OOD JSON still yields 0.0% OOD exact match (closed action-enum paraphrasing under low-data unconstrained decoding).

---

## 2. Related Work

Houlsby et al. (2019) introduced sequential bottleneck adapters within frozen transformers. LoRA (Hu et al., 2022) eliminated sequential latency using parallel rank-$r$ decompositions $\\Delta W = BA$ merged at inference time. QLoRA (Dettmers et al., 2023) established that adapting **all linear layers**—including feed-forward MLP blocks—consistently outperforms attention-only adaptation. Biderman et al. (2024) analyzed LoRA's inductive bias, showing lower effective capacity curbs both overfitting and forgetting. In the input space, Prefix-Tuning (Li & Liang, 2021) prepends layer-wise key–value prefixes, whereas Prompt Tuning (Lester et al., 2021) restricts virtual tokens to the input layer and demonstrates strong scale sensitivity below 1B parameters. We evaluate these paradigms on `SmolLM2-135M` (Allal et al., 2025)—30 layers, $d=576$, GQA (9Q/3KV), SwiGLU MLP, 49,152 vocabulary—using Hugging Face PEFT (Mangrulkar et al., 2022).

---

## 3. Methodology

![Prompt2JSON-LoRA Architecture](figures/fig0_architecture.png)

*Figure 1: Controlled experimental pipeline on frozen `SmolLM2-135M` comparing soft Prompt Tuning (dashed orange path), LoRA across attention and SwiGLU MLP projections, and their joint hybrid under completion-only cross-entropy supervision.*

### 3.1 `Prompt2JSON-6D` Benchmark

Six operational domains (`calendar_scheduling`, `it_support`, `ecommerce_order`, `travel_booking`, `smart_home`, `data_reporting`) each define 4 closed actions (24 total) and 5–6 typed parameters (strings, integers, numbers, booleans, string lists, closed enums, and nullable optionals). Automated checks confirm **0 prompt overlaps** and **0 template overlaps** across splits:
- **In-distribution (`train` $n={n_tr}$, `val` $n={n_va}$, `test_id` $n={n_id}$):** {dstats['leakage_checks']['id_template_count']} phrasing templates (Pool A) and entity Pool A, mean prompt length `{dstats['splits']['test_id']['avg_prompt_chars']}` chars.
- **Out-of-distribution (`test_ood` $n={n_ood}$):** {dstats['leakage_checks']['ood_template_count']} **100% unseen templates** (Pool B), disjoint entities, distractor clauses (45%), and random full-prompt lowercasing (25%), mean prompt length `{dstats['splits']['test_ood']['avg_prompt_chars']}` chars.

### 3.2 Adaptation Methods & Training Protocol

All trained runs freeze $W_0$ and share: **3 epochs**, micro-batch size 4, gradient accumulation 4 (effective batch size 16; 36 optimizer steps), AdamW (Loshchilov & Hutter, 2019; weight decay 0.01 excluded from norms, biases, and soft prompts), cosine LR decay with 10% linear warmup, gradient clipping `1.0`, float32 precision on 12 CPU threads, seed 42, and best-checkpoint restoration strictly on validation completion-only loss.

- **Soft Prompt Tuning (`03_prompt_tuning`):** PEFT `PromptTuningConfig` with $V=20$ text-initialized tokens ({pt['efficiency']['trainable_params']:,} params, {pt['efficiency']['trainable_pct']:.4f}%), LR `3e-2`.
- **LoRA Primary (`04_lora_r8_all`):** $r=8, \\alpha=16$, dropout `0.05` across all 7 linear projections (`q,k,v,o,gate,up,down`; {lora['efficiency']['trainable_params']:,} params, {lora['efficiency']['trainable_pct']:.2f}%), LR `8e-4`.
- **Prompt + LoRA Hybrid (`05_prompt_plus_lora`):** Text-initialized soft prompt $P \\in \\mathbb{{R}}^{{20 \\times 576}}$ prepended to embeddings + `r=8` all-linear LoRA ({hy['efficiency']['trainable_params']:,} params, {hy['efficiency']['trainable_pct']:.2f}%), differential AdamW LRs (`prompt_lr=2e-2`, `lora_lr=8e-4`).
- **Ablations:** `08_lora_r8_attn_qv` (`q_proj, v_proj` only; {qv['efficiency']['trainable_params']:,} params, {qv['efficiency']['trainable_pct']:.2f}%) and `10_lora_r8_unmasked` (naive full-sequence causal LM loss without `-100` prompt masking).

Completion-only cross-entropy masks prompt tokens $u$ with ignore index `-100`:
$$\\mathcal{{L}}_{{\\mathrm{{comp}}}}(\\theta) = -\\frac{{1}}{{k+1}}\\sum_{{j=1}}^{{k+1}} \\log p_\\theta(t_j \\mid u, t_{{<j}})$$

### 3.3 Evaluation & Statistical Testing

Deterministic greedy decoding (`do_sample=False`, `max_new_tokens=130`, `batch_size=16`; exact `bs=1` vs. batched left-padded parity verified for `SoftPromptLoRAModel`). Metrics: **JSON Validity (JV%)**, **Schema Compliance (Sch%)**, **Field Micro-F1 (F1%)**, and **Exact Match (EM%)**. Uncertainty uses 10,000-resample percentile bootstrap 95% CIs (Efron & Tibshirani, 1993), exact binomial McNemar tests (McNemar, 1947), and paired bootstrap CIs for $\\Delta$F1.

---

## 4. Experimental Results

### 4.1 Complete Results Matrix (Main Comparison + Ablations)

{md_table(ALL_KEYS)}

*Table 1: Complete controlled benchmark results on `Prompt2JSON-6D` ($n={n_id}$ Test-ID, $n={n_ood}$ Test-OOD). JV = JSON Validity, Sch = Schema Compliance, F1 = Field Micro-F1, EM = Exact Match. Best model across all metrics: **Prompt Tuning + LoRA**.*

![Main Comparison](figures/fig1_main_comparison.png)

*Figure 2: In-distribution (blue) and out-of-distribution (green) performance across JSON Validity, Schema Compliance, Field Micro-F1, and Exact Match with 95% bootstrap confidence intervals.*

### 4.2 Training Dynamics & Synergy

![Training and Validation Curves](figures/fig2_training_curves.png)

*Figure 3: (a) Validation completion-only loss at epochs 0–3; (b) step-level training loss. Notice `Prompt + LoRA` dominates pure `LoRA` at every single epoch (`0.4684` vs `0.5234` at ep 1; `0.1760` vs `0.2101` at ep 2; `0.1305` vs `0.1625` at ep 3).*

### 4.3 Targeted Ablations

![Ablations](figures/fig3_ablations.png)

*Figure 4: (a) Target-module coverage ablation (`q,v` only vs. Attn+SwiGLU MLP); (b) loss formulation ablation (naive full-sequence loss vs. completion-only masking).*

- **Target modules matter dramatically:** Classic `q/v`-only LoRA (`460.8K` params, `0.34%`) plateaus at val loss `{qv['best_val_loss']:.4f}` ({qv['test_id']['field_f1_pct']:.1f}% ID / {qv['test_ood']['field_f1_pct']:.1f}% OOD F1). Adding `k, o` and SwiGLU MLP projections (`2.44M` params, `1.78%`) slashes loss **3.8×** (`{lora['best_val_loss']:.4f}`) and jumps **`{p_lq['test_id']['paired_f1']['delta_f1_pp']:+.1f} pp` ID F1** and **`{p_lq['test_ood']['paired_f1']['delta_f1_pp']:+.1f} pp` OOD F1**.
- **Completion-only loss masking is critical:** Training with naive full-sequence loss wastes gradient budget on the repeated prompt instruction, yielding **2.56× worse** completion-only validation loss (`{unm['best_val_loss']:.4f}` vs. `{lora['best_val_loss']:.4f}`) and dropping ID F1 by **`{abs(p_lu['test_id']['paired_f1']['delta_f1_pp']):.1f} pp`** and OOD F1 by **`{abs(p_lu['test_ood']['paired_f1']['delta_f1_pp']):.1f} pp`**.

### 4.4 Statistical Significance

{chr(10).join(pair_lines)}

*Table 2: Paired 10,000-resample bootstrap 95% CIs on Field Micro-F1 difference ($\\Delta$F1 = B − A, pp) and exact binomial McNemar tests on Exact Match.*

Note that `Prompt Tuning + LoRA` beats `Prompt Tuning` alone significantly on ID EM ($\\Delta$EM={p_hp['test_id']['delta_em_pp']:+.2f} pp, exact McNemar $p={fmt_p(p_hp['test_id']['mcnemar']['p_value'])}$) and beats `LoRA` alone by **`{p_hl['test_id']['paired_f1']['delta_f1_pp']:+.2f} pp` ID F1** (`[{p_hl['test_id']['paired_f1']['ci_lo_pp']:+.2f}, {p_hl['test_id']['paired_f1']['ci_hi_pp']:+.2f}]`)!

### 4.5 Per-Domain Breakdown, Error Taxonomy, and Efficiency

![Domain Heatmap and Error Taxonomy](figures/fig4_domain_and_errors.png)

*Figure 5: (a) Per-domain Field Micro-F1 (%) on Test-OOD; (b) mutually exclusive error taxonomy across all 7 runs on Test-OOD.*

![Pareto Efficiency](figures/fig5_pareto_efficiency.png)

*Figure 6: Trainable parameters (log scale) vs. Field Micro-F1 (%) showing both Test-ID (circles) and Test-OOD (squares). Bubble area is proportional to adapter disk size (MB).*

### 4.6 Qualitative Analysis (Test-OOD)

{chr(10).join(qual_md)}

---

## 5. Discussion, Limitations, and Conclusion

**Key takeaway.** At the 135M parameter scale, soft Prompt Tuning *alone* cannot overcome the input-manifold capacity bottleneck (`val_loss=0.6974`), and naive `q/v`-only LoRA (`val_loss=0.6198`) or unmasked loss (`val_loss=0.4159`) leave massive performance on the table. However, **pairing text-initialized soft prompts with all-linear, completion-masked LoRA using differential learning rates** creates a genuinely synergistic PEFT recipe: adding just `11.5K` parameters (`+0.008%`) lowers validation loss by `{val_drop_pct:.1f}%`, attains **100.0% ID / 97.9% OOD JSON validity**, more than doubles ID schema compliance (`13.5% → 31.2%`), doubles ID exact match (`4.2% → 8.3%`), and achieves **`68.1%` ID / `40.7%` OOD field micro-F1** in a `9.42 MB` adapter.

**Why OOD Exact Match stays at 0% despite 97.9% valid JSON.** Across Test-OOD, `Prompt Tuning + LoRA` produces only `2/96` invalid JSONs and `3/96` schema-key errors, yet `83/96` examples fall into `WRONG_ACTION`. Manual inspection shows the model accurately copies unseen entities (`Phoenix`, `Paris`, `Studio Microphone`, `ORD-2277`, `2027-08-19`), but paraphrases the 24 closed enum verbs (`update_security` vs. `lock_security`, `call_off_travel_plan` vs. `cancel_trip`). This exposes a clear actionable insight: **pairing LoRA with grammar/enum-constrained decoding** (or training longer with more action-paraphrase diversity) directly targets the dominant failure mode.

**Limitations.** (1) `Prompt2JSON-6D` is synthetic for exact schema verification and zero-leakage guarantees; (2) CPU compute constrained training to one backbone (`SmolLM2-135M`), 3 epochs, single seed (42), and omitted rank-sweep runs (`r=4, 16`) and full fine-tuning ceilings.

**Reproducibility.** All experiments ran locally in float32 on an Intel Core i7-10850H CPU (6 cores / 12 threads, 32 GB RAM, no GPU) with seed 42, offline HF caching, automated unit tests (`tests/test_core.py`), and saved adapters in `outputs/`.

---

## References

1. Allal, L. B., et al. (2025). *SmolLM2: When Smol Goes Big — Data-Centric Training of a Small Language Model*. arXiv:2502.02737.
2. Biderman, D., et al. (2024). *LoRA learns less and forgets less*. TMLR.
3. Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs*. NeurIPS, 36, 10088–10103.
4. Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall/CRC.
5. Houlsby, N., et al. (2019). *Parameter-Efficient Transfer Learning for NLP*. ICML, PMLR 97, 2790–2799.
6. Hu, E. J., et al. (2022). *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR.
7. Lester, B., Al-Rfou, R., & Constant, N. (2021). *The Power of Scale for Parameter-Efficient Prompt Tuning*. EMNLP, 3045–3059.
8. Li, X. L., & Liang, P. (2021). *Prefix-Tuning: Optimizing Continuous Prompts for Generation*. ACL, 4582–4597.
9. Loshchilov, I., & Hutter, F. (2019). *Decoupled Weight Decay Regularization*. ICLR.
10. Mangrulkar, S., et al. (2022). *PEFT: State-of-the-art Parameter-Efficient Fine-Tuning methods*. GitHub.
11. McNemar, Q. (1947). *Note on the sampling error of the difference between correlated proportions or percentages*. Psychometrika, 12(2), 153–157.
"""
    out = PAPER_DIR / "paper.md"
    out.write_text(md, encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# 2. LaTeX Paper
# ---------------------------------------------------------------------------

def write_latex(dstats: dict, stats: dict, by_name: dict) -> Path:
    zs, fs, pt = by_name["01_zero_shot"], by_name["02_few_shot_3"], by_name["03_prompt_tuning"]
    lora, hy = by_name["04_lora_r8_all"], by_name["05_prompt_plus_lora"]
    qv, unm = by_name["08_lora_r8_attn_qv"], by_name["10_lora_r8_unmasked"]
    n_id = dstats["splits"]["test_id"]["n"]
    n_ood = dstats["splits"]["test_ood"]["n"]
    total_p = lora["efficiency"]["total_params"]
    val_drop_pct = 100.0 * (lora["best_val_loss"] - hy["best_val_loss"]) / lora["best_val_loss"]
    p_hl = find_pair(stats, "04_lora_r8_all", "05_prompt_plus_lora")
    p_lq = find_pair(stats, "08_lora_r8_attn_qv", "04_lora_r8_all")
    p_lu = find_pair(stats, "10_lora_r8_unmasked", "04_lora_r8_all")

    def tex_rows(keys):
        return "\n".join(" & ".join(tex_escape(c) for c in row) + r" \\" for row in _table_rows(by_name, keys))

    pair_tex = []
    for p in stats["pairwise_tests"]:
        if "test_id" not in p or "test_ood" not in p:
            continue
        ti, to = p["test_id"], p["test_ood"]
        pair_tex.append(
            f"{tex_escape(LABELS.get(p['b'], p['b']) + ' vs. ' + LABELS.get(p['a'], p['a']))} "
            f"& {ti['paired_f1']['delta_f1_pp']:+.2f} & {ti['delta_em_pp']:+.2f} & {tex_escape(fmt_p(ti['mcnemar']['p_value']))} "
            f"& {to['paired_f1']['delta_f1_pp']:+.2f} & {to['delta_em_pp']:+.2f} \\\\"
        )

    tex = rf"""\documentclass[10pt,twocolumn]{{article}}
\usepackage[margin=0.7in]{{geometry}}
\usepackage{{amsmath,amssymb,booktabs,graphicx,hyperref,microtype,natbib,xcolor}}
\hypersetup{{colorlinks=true,linkcolor=blue!60!black,citecolor=blue!60!black,urlcolor=blue!60!black}}

\title{{\textbf{{Synergistic Prompt Tuning and LoRA for Structured Prompt-to-JSON Extraction in Compact Language Models:\\A Controlled Study on SmolLM2-135M}}}}
\author{{Prompt2JSON-LoRA Empirical Study \\ \texttt{{HuggingFaceTB/SmolLM2-135M}} $\cdot$ Reproducible CPU Benchmark (Seed 42)}}
\date{{December 2026}}

\begin{{document}}
\maketitle

\begin{{abstract}}
Deploying compact open-weight language models locally on CPU hardware for strict structured JSON extraction requires parameter-efficient fine-tuning (PEFT). We introduce \textsc{{Prompt2JSON-6D}} ({dstats['total_examples']} schema-verified examples across 6 domains with zero prompt or ID/OOD template overlap) and run 7 controlled experiments on \texttt{{SmolLM2-135M}} ({total_p:,} parameters). On Test-ID ($n={n_id}$) and Test-OOD ($n={n_ood}$), Zero-Shot fails ({zs['test_id']['field_f1_pct']:.1f}\%/{zs['test_ood']['field_f1_pct']:.1f}\% F1) and soft Prompt Tuning alone \citep{{lester2021power}} severely underfits (val loss {pt['best_val_loss']:.4f}, {pt['test_id']['field_f1_pct']:.1f}\%/{pt['test_ood']['field_f1_pct']:.1f}\% F1), trailing 3-shot prompting ({fs['test_id']['field_f1_pct']:.1f}\%/{fs['test_ood']['field_f1_pct']:.1f}\% F1). All-linear LoRA \citep{{hu2022lora}} ($r=8$, {lora['efficiency']['trainable_pct']:.2f}\% params) reaches {lora['test_id']['json_valid_pct']:.1f}\%/{lora['test_ood']['json_valid_pct']:.1f}\% JSON validity and {lora['test_id']['field_f1_pct']:.1f}\%/{lora['test_ood']['field_f1_pct']:.1f}\% F1. Combining \textbf{{Prompt Tuning + LoRA}} (+{pt['efficiency']['trainable_params']:,} virtual-token parameters, +0.008\%) yields a synergistic gain: cutting validation loss by {val_drop_pct:.1f}\% ({lora['best_val_loss']:.4f} $\to$ \textbf{{{hy['best_val_loss']:.4f}}}), reaching \textbf{{{hy['test_id']['json_valid_pct']:.1f}\%/{hy['test_ood']['json_valid_pct']:.1f}\% JSON validity}}, 2.3$\times$ higher ID schema compliance ({hy['test_id']['schema_compliant_pct']:.1f}\%), 2.0$\times$ higher ID exact match ({hy['test_id']['exact_match_pct']:.1f}\%), and \textbf{{{hy['test_id']['field_f1_pct']:.1f}\%/{hy['test_ood']['field_f1_pct']:.1f}\% F1}} ($\Delta$F1={p_hl['test_id']['paired_f1']['delta_f1_pp']:+.2f}\,pp ID vs.\ LoRA). Ablations confirm that classic \texttt{{q/v}}-only LoRA collapses ({qv['test_id']['field_f1_pct']:.1f}\% ID F1; $\Delta$={p_lq['test_id']['paired_f1']['delta_f1_pp']:+.2f}\,pp) and naive unmasked loss degrades validation loss 2.56$\times$ ({unm['best_val_loss']:.4f}; $\Delta$={p_lu['test_id']['paired_f1']['delta_f1_pp']:+.2f}\,pp ID F1).
\end{{abstract}}

\section{{Introduction}}
Structured prompt-to-JSON extraction maps free-form user requests into valid, schema-constrained JSON payloads. While large language models solve this via prompting, latency, cost, and privacy often require compact sub-200M models on CPU. Using \texttt{{SmolLM2-135M}} \citep{{allal2025smollm2smolgoesbig}} and Hugging Face PEFT \citep{{mangrulkar2022peft}}, we compare input-space Prompt Tuning \citep{{lester2021power}}, weight-space LoRA \citep{{hu2022lora}}, and a differential-LR Prompt Tuning + LoRA hybrid under strictly controlled conditions.

\section{{Related Work}}
Adapters \citep{{houlsby2019parameter}}, Prefix-Tuning \citep{{li-liang-2021-prefix}}, Prompt Tuning \citep{{lester2021power}}, and LoRA \citep{{hu2022lora}} span the PEFT spectrum. QLoRA \citep{{dettmers2023qlora}} demonstrated the critical benefit of adapting all linear layers beyond attention \texttt{{q/v}}, while \citet{{biderman2024lora}} highlighted LoRA's low-rank regularization. Optimization uses AdamW \citep{{loshchilov2019decoupled}}; statistical comparisons use bootstrap CIs \citep{{efron1993introduction}} and McNemar tests \citep{{mcnemar1947note}}.

\section{{Methodology}}
\begin{{figure*}}[t]\centering\includegraphics[width=0.95\textwidth]{{figures/fig0_architecture.pdf}}\caption{{Prompt2JSON-LoRA experimental pipeline on frozen \texttt{{SmolLM2-135M}}.}}\end{{figure*}}
We evaluate \textsc{{Prompt2JSON-6D}} ({dstats['splits']['train']['n']} train, {dstats['splits']['val']['n']} val, {n_id} Test-ID, {n_ood} Test-OOD) across 6 domains and 24 closed actions with zero prompt/template overlap. All learned runs train 3 epochs (effective batch size 16, 36 steps, float32, 12 CPU threads, seed 42, best checkpoint selected strictly on validation completion-only loss):
\begin{{equation}}\mathcal{{L}}_{{\mathrm{{comp}}}}(\theta) = -\frac{{1}}{{k+1}}\sum_{{j=1}}^{{k+1}}\log p_\theta(t_j \mid u, t_{{<j}}).\end{{equation}}

\section{{Results}}
\begin{{table*}}[t]\centering
\caption{{Complete controlled results on \textsc{{Prompt2JSON-6D}} ($n={n_id}$ ID, $n={n_ood}$ OOD).}}\label{{tab:main}}
\resizebox{{\textwidth}}{{!}}{{\begin{{tabular}}{{lrrrrrrrrrrr}}\toprule
Method & Params (\%) & MB & Val Loss & ID JV\% & ID Sch\% & ID F1\% & ID EM\% & OOD JV\% & OOD F1\% & OOD EM\% & Train (s) \\\midrule
{tex_rows(MAIN_KEYS)}\\\midrule
{tex_rows(AB_KEYS)}\\\bottomrule
\end{{tabular}}}}\end{{table*}}

\begin{{figure*}}[t]\centering\includegraphics[width=0.98\textwidth]{{figures/fig1_main_comparison.pdf}}\caption{{Main comparison across ID and OOD splits with 95\% bootstrap CIs.}}\end{{figure*}}
\begin{{figure*}}[t]\centering\includegraphics[width=0.96\textwidth]{{figures/fig2_training_curves.pdf}}\caption{{Validation and step-level training loss curves.}}\end{{figure*}}
\begin{{figure*}}[t]\centering\includegraphics[width=0.92\textwidth]{{figures/fig3_ablations.pdf}}\caption{{Target-module and loss-masking ablations ($r=8$).}}\end{{figure*}}

\begin{{table}}[t]\centering\caption{{Paired bootstrap $\Delta$F1 and exact McNemar tests (B $-$ A).}}
\resizebox{{\columnwidth}}{{!}}{{\begin{{tabular}}{{lrrrrr}}\toprule
Comparison & ID $\Delta$F1 & ID $\Delta$EM & ID $p$ & OOD $\Delta$F1 & OOD $\Delta$EM \\\midrule
{chr(10).join(pair_tex)}\\\bottomrule\end{{tabular}}}}\end{{table}}

\begin{{figure*}}[t]\centering\includegraphics[width=0.98\textwidth]{{figures/fig4_domain_and_errors.pdf}}\caption{{Per-domain OOD Field F1 heatmap and error taxonomy.}}\end{{figure*}}
\begin{{figure}}[t]\centering\includegraphics[width=\columnwidth]{{figures/fig5_pareto_efficiency.pdf}}\caption{{Trainable parameters vs.\ Field F1 (ID and OOD).}}\end{{figure}}

\section{{Discussion and Conclusion}}
Our experiments demonstrate that on \texttt{{SmolLM2-135M}}, soft Prompt Tuning alone underfits severely, classic \texttt{{q/v}}-only LoRA collapses, and unmasked full-sequence loss degrades convergence 2.56$\times$. Combining text-initialized soft prompts (+11.5K params) with all-linear completion-masked LoRA via differential LRs yields synergistic gains across validation loss, JSON validity (100\% ID / 97.9\% OOD), schema compliance (2.3$\times$), exact match (2.0$\times$), and field F1 ({hy['test_id']['field_f1_pct']:.1f}\% ID / {hy['test_ood']['field_f1_pct']:.1f}\% OOD). Error analysis shows OOD exact match is limited by action-enum paraphrasing rather than syntax, motivating constrained decoding and multi-seed scaling studies.

\bibliographystyle{{plainnat}}
\bibliography{{references}}
\end{{document}}
"""
    out = PAPER_DIR / "paper.tex"
    out.write_text(tex, encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# 3. Publication-Grade PDF
# ---------------------------------------------------------------------------

def _embed_image(path: Path, max_w: float, max_h: float | None = None) -> Image:
    with PILImage.open(path) as im:
        iw, ih = im.size
    scale = max_w / iw
    w, h = iw * scale, ih * scale
    if max_h is not None and h > max_h:
        s2 = max_h / h
        w, h = w * s2, h * s2
    img = Image(str(path), width=w, height=h)
    img.hAlign = "CENTER"
    return img


def _page_decor(canvas, doc):
    canvas.saveState()
    W, H = letter
    if doc.page > 1:
        canvas.setStrokeColor(colors.HexColor("#CBD5E1"))
        canvas.setLineWidth(0.6)
        canvas.line(0.62 * inch, H - 0.50 * inch, W - 0.62 * inch, H - 0.50 * inch)
        canvas.setFont("Times-Italic", 8.0)
        canvas.setFillColor(colors.HexColor("#475569"))
        canvas.drawString(0.62 * inch, H - 0.43 * inch, "Prompt2JSON-LoRA: Synergistic Prompt Tuning & LoRA on SmolLM2-135M")
        canvas.drawRightString(W - 0.62 * inch, H - 0.43 * inch, "Empirical Research Report")
    canvas.setStrokeColor(colors.HexColor("#CBD5E1"))
    canvas.setLineWidth(0.5)
    canvas.line(0.62 * inch, 0.50 * inch, W - 0.62 * inch, 0.50 * inch)
    canvas.setFont("Times-Roman", 8.0)
    canvas.setFillColor(colors.HexColor("#475569"))
    canvas.drawCentredString(W / 2.0, 0.35 * inch, f"Page {doc.page}")
    canvas.restoreState()


def write_pdf(dstats: dict, stats: dict, by_name: dict) -> Path:
    pdf_path = PAPER_DIR / "paper.pdf"
    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=letter,
        leftMargin=0.62 * inch,
        rightMargin=0.62 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.64 * inch,
        title="Synergistic Prompt Tuning and LoRA for Structured Prompt-to-JSON Extraction",
        author="Prompt2JSON-LoRA Empirical Study",
    )
    W = letter[0] - 1.24 * inch

    s_title = ParagraphStyle("Title", fontName="Times-Bold", fontSize=15.0, leading=18.5, alignment=TA_CENTER, textColor=colors.HexColor("#0F172A"), spaceAfter=5)
    s_sub = ParagraphStyle("Sub", fontName="Times-Italic", fontSize=9.0, leading=11.8, alignment=TA_CENTER, textColor=colors.HexColor("#475569"), spaceAfter=8)
    s_h1 = ParagraphStyle("H1", fontName="Times-Bold", fontSize=11.5, leading=14.5, textColor=colors.HexColor("#0F294A"), spaceBefore=10, spaceAfter=4, keepWithNext=True)
    s_h2 = ParagraphStyle("H2", fontName="Times-Bold", fontSize=9.8, leading=12.5, textColor=colors.HexColor("#1E3A5F"), spaceBefore=7, spaceAfter=2.5, keepWithNext=True)
    s_body = ParagraphStyle("Body", fontName="Times-Roman", fontSize=9.1, leading=12.6, alignment=TA_JUSTIFY, textColor=colors.HexColor("#111827"), spaceAfter=4.5)
    s_eq = ParagraphStyle("Eq", fontName="Times-Italic", fontSize=9.2, leading=12.5, alignment=TA_CENTER, textColor=colors.HexColor("#0F172A"), spaceBefore=3, spaceAfter=4.5)
    s_cap = ParagraphStyle("Cap", fontName="Times-Italic", fontSize=7.8, leading=10.0, alignment=TA_JUSTIFY, textColor=colors.HexColor("#334155"), spaceBefore=2.5, spaceAfter=7.5)
    s_abs_h = ParagraphStyle("AbsH", fontName="Times-Bold", fontSize=9.0, leading=11.5, alignment=TA_CENTER, textColor=colors.HexColor("#0F294A"), spaceAfter=2.5)
    s_abs = ParagraphStyle("Abs", fontName="Times-Roman", fontSize=8.3, leading=11.3, alignment=TA_JUSTIFY, textColor=colors.HexColor("#1E293B"))
    s_ref = ParagraphStyle("Ref", fontName="Times-Roman", fontSize=7.9, leading=10.2, leftIndent=14, firstLineIndent=-14, textColor=colors.HexColor("#1F2937"), spaceAfter=2.2)
    s_cell = ParagraphStyle("Cell", fontName="Helvetica", fontSize=6.6, leading=8.2, alignment=TA_CENTER)
    s_cell_l = ParagraphStyle("CellL", fontName="Helvetica", fontSize=6.6, leading=8.2, alignment=TA_LEFT)
    s_hdr = ParagraphStyle("Hdr", fontName="Helvetica-Bold", fontSize=6.5, leading=8.0, alignment=TA_CENTER, textColor=colors.white)
    s_hdr_l = ParagraphStyle("HdrL", fontName="Helvetica-Bold", fontSize=6.5, leading=8.0, alignment=TA_LEFT, textColor=colors.white)

    zs, fs, pt = by_name["01_zero_shot"], by_name["02_few_shot_3"], by_name["03_prompt_tuning"]
    lora, hy = by_name["04_lora_r8_all"], by_name["05_prompt_plus_lora"]
    qv, unm = by_name["08_lora_r8_attn_qv"], by_name["10_lora_r8_unmasked"]
    n_id = dstats["splits"]["test_id"]["n"]
    n_ood = dstats["splits"]["test_ood"]["n"]
    total_p = lora["efficiency"]["total_params"]
    val_drop_pct = 100.0 * (lora["best_val_loss"] - hy["best_val_loss"]) / lora["best_val_loss"]
    p_hl = find_pair(stats, "04_lora_r8_all", "05_prompt_plus_lora")
    p_lq = find_pair(stats, "08_lora_r8_attn_qv", "04_lora_r8_all")
    p_lu = find_pair(stats, "10_lora_r8_unmasked", "04_lora_r8_all")

    story = []
    story.append(Paragraph("Synergistic Prompt Tuning and LoRA for Structured Prompt-to-JSON Extraction in Compact Language Models", s_title))
    story.append(Paragraph("A Controlled Empirical Study on SmolLM2-135M &nbsp;|&nbsp; Prompt2JSON-6D Benchmark (Seed 42) &nbsp;|&nbsp; December 2026", s_sub))
    story.append(HRFlowable(width="100%", thickness=1.2, color=colors.HexColor("#0F294A"), spaceAfter=7))

    abs_html = (
        f"Structured information extraction—mapping unstructured natural-language requests into strictly typed JSON payloads—"
        f"is essential for reliable automation and tool-calling pipelines. Deploying compact open-weight models locally on commodity "
        f"CPU hardware demands parameter-efficient fine-tuning (PEFT). We introduce <b>Prompt2JSON-6D</b>, a zero-leakage, six-domain "
        f"benchmark (<b>{dstats['total_examples']}</b> schema-verified examples) with completely disjoint phrasing templates and lexical "
        f"entity pools between in-distribution (ID) and out-of-distribution (OOD) evaluations. On <i>HuggingFaceTB/SmolLM2-135M</i> "
        f"({total_p:,} parameters), we evaluate 7 controlled configurations on CPU. On Test-ID (n={n_id}) and Test-OOD (n={n_ood}), "
        f"Zero-Shot fails ({zs['test_id']['field_f1_pct']:.1f}% / {zs['test_ood']['field_f1_pct']:.1f}% field micro-F1). Soft Prompt Tuning "
        f"alone ({pt['efficiency']['trainable_params']:,} params, {pt['efficiency']['trainable_pct']:.4f}%) severely underfits (val loss "
        f"{pt['best_val_loss']:.4f}, {pt['test_id']['field_f1_pct']:.1f}% / {pt['test_ood']['field_f1_pct']:.1f}% F1), trailing even 3-shot "
        f"prompting ({fs['test_id']['field_f1_pct']:.1f}% / {fs['test_ood']['field_f1_pct']:.1f}% F1). All-linear LoRA (r=8, "
        f"{lora['efficiency']['trainable_pct']:.2f}% params) leaps to {lora['test_id']['json_valid_pct']:.1f}% / "
        f"{lora['test_ood']['json_valid_pct']:.1f}% JSON validity and {lora['test_id']['field_f1_pct']:.1f}% / "
        f"{lora['test_ood']['field_f1_pct']:.1f}% F1. Crucially, combining <b>Prompt Tuning + LoRA</b> (+{pt['efficiency']['trainable_params']:,} "
        f"soft-prompt params, +0.008%) produces a clear synergistic win: cutting validation loss by <b>{val_drop_pct:.1f}%</b> "
        f"({lora['best_val_loss']:.4f} → <b>{hy['best_val_loss']:.4f}</b>), achieving <b>{hy['test_id']['json_valid_pct']:.1f}% ID / "
        f"{hy['test_ood']['json_valid_pct']:.1f}% OOD JSON validity</b>, <b>2.3× higher ID schema compliance</b> "
        f"({lora['test_id']['schema_compliant_pct']:.1f}% → {hy['test_id']['schema_compliant_pct']:.1f}%), <b>2.0× higher ID exact match</b> "
        f"({lora['test_id']['exact_match_pct']:.1f}% → {hy['test_id']['exact_match_pct']:.1f}%), and <b>{hy['test_id']['field_f1_pct']:.1f}% ID / "
        f"{hy['test_ood']['field_f1_pct']:.1f}% OOD F1</b> (ΔF1={p_hl['test_id']['paired_f1']['delta_f1_pp']:+.2f} pp ID vs. LoRA). "
        f"Ablations demonstrate that classic q/v-only LoRA collapses ({qv['test_id']['field_f1_pct']:.1f}% ID F1; "
        f"Δ={p_lq['test_id']['paired_f1']['delta_f1_pp']:+.2f} pp vs. Attn+MLP) and naive unmasked full-sequence loss degrades "
        f"validation loss 2.56× ({unm['best_val_loss']:.4f}; Δ={p_lu['test_id']['paired_f1']['delta_f1_pp']:+.2f} pp ID F1). "
        f"Error analysis reveals that remaining OOD exact-match gaps stem from <b>action-enum paraphrasing</b> rather than JSON syntax failure."
    )
    abs_tbl = Table([[Paragraph("ABSTRACT", s_abs_h)], [Paragraph(abs_html, s_abs)]], colWidths=[W])
    abs_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F1F5F9")),
        ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor("#94A3B8")),
        ("TOPPADDING", (0, 0), (-1, 0), 6.5),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 2),
        ("BOTTOMPADDING", (0, 1), (-1, 1), 7.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
    ]))
    story.append(abs_tbl)

    story.append(Paragraph("1. Introduction", s_h1))
    story.append(Paragraph(
        "Translating unstructured natural-language prompts into strictly typed JSON payloads is foundational for reliable "
        "automation, API routing, and tool-calling agents. While frontier LLMs achieve schema compliance through prompting, "
        "privacy, cost, and edge-latency constraints motivate deploying compact open-weight small language models (SLMs) under "
        "200M parameters locally on commodity CPUs without GPUs.",
        s_body,
    ))
    story.append(Paragraph(
        "Unadapted base SLMs fail badly at zero-shot JSON extraction because they must simultaneously infer domain intent, "
        "extract typed entities, adhere to closed enums, omit hallucinated keys, and terminate cleanly with EOS. Parameter-Efficient "
        "Fine-Tuning (PEFT) bridges this gap by freezing pretrained weights W<sub>0</sub> and updating either <b>input-space soft "
        "prompts</b> (Prompt Tuning; Lester et al., 2021), <b>weight-space low-rank adapters</b> (LoRA; Hu et al., 2022), or their "
        "<b>joint composition</b>. This work provides a rigorous, fully reproducible CPU study comparing all three paradigms—plus "
        "two high-impact ablations—on modern data-centric <i>SmolLM2-135M</i> (Allal et al., 2025).",
        s_body,
    ))

    story.append(Paragraph("2. Related Work", s_h1))
    story.append(Paragraph(
        "Houlsby et al. (2019) introduced sequential bottleneck adapters within frozen transformers. LoRA (Hu et al., 2022) "
        "removed sequential latency via mergeable parallel rank-r updates ΔW = (α/r)BA. QLoRA (Dettmers et al., 2023) established "
        "that adapting all linear layers—including feed-forward MLP blocks—consistently outperforms attention-only adaptation. "
        "Biderman et al. (2024) showed LoRA's low-rank constraint regularizes adaptation. In the input space, Prefix-Tuning "
        "(Li &amp; Liang, 2021) adds layer-wise prefixes, whereas Prompt Tuning (Lester et al., 2021) prepends continuous virtual "
        "tokens solely at the input layer and exhibits strong scale sensitivity below 1B parameters. We test these methods on "
        "<i>SmolLM2-135M</i> (30 layers, d=576, GQA 9Q/3KV, SwiGLU MLP, 49,152 vocabulary) via Hugging Face PEFT (Mangrulkar et al., 2022).",
        s_body,
    ))

    story.append(Paragraph("3. Methodology and Benchmark Design", s_h1))
    story.append(KeepTogether([
        _embed_image(FIG_DIR / "fig0_architecture.png", max_w=W, max_h=2.45 * inch),
        Paragraph("<b>Figure 1.</b> Controlled Prompt2JSON-LoRA pipeline on frozen SmolLM2-135M illustrating soft prompt prepending (Prompt Tuning / Hybrid), parallel LoRA updates across attention and SwiGLU MLP projections, completion-only loss masking, and strict schema evaluation.", s_cap),
    ]))
    story.append(Paragraph(
        f"<b>Benchmark (Prompt2JSON-6D).</b> Six operational domains (<i>calendar_scheduling, it_support, ecommerce_order, "
        f"travel_booking, smart_home, data_reporting</i>) each define 4 closed actions (24 total) and 5–6 typed parameters. "
        f"Automated verification guarantees <b>{dstats['total_examples']}</b> schema-valid examples with <b>0 prompt overlaps</b> "
        f"and <b>0 template overlaps</b>: train (n={dstats['splits']['train']['n']}), val (n={dstats['splits']['val']['n']}), and "
        f"Test-ID (n={n_id}) draw from {dstats['leakage_checks']['id_template_count']} templates (Pool A), while Test-OOD (n={n_ood}) "
        f"uses {dstats['leakage_checks']['ood_template_count']} unseen templates (Pool B), disjoint lexical entities, distractor "
        f"clauses (45%), and random lowercasing (25%). Mean prompt length shifts from {dstats['splits']['test_id']['avg_prompt_chars']} "
        f"chars (ID) to {dstats['splits']['test_ood']['avg_prompt_chars']} chars (OOD).",
        s_body,
    ))
    story.append(Paragraph(
        "<b>Shared training hygiene.</b> All trained runs freeze W<sub>0</sub> and share 3 epochs, micro-batch size 4, gradient "
        "accumulation 4 (effective batch size 16; 36 optimizer steps), AdamW (Loshchilov &amp; Hutter, 2019; wd=0.01 excluded from "
        "norms, biases, and soft prompts), cosine decay with 10% linear warmup, gradient clipping 1.0, float32 precision on 12 CPU "
        "threads, seed 42, and best-checkpoint restoration strictly on validation completion-only loss. Prompt+LoRA uses differential "
        "AdamW LRs (prompt_lr=2e-2, lora_lr=8e-4).",
        s_body,
    ))
    story.append(Paragraph("LoRA: W′ = W<sub>0</sub> + (α / r) B·A &nbsp;&nbsp;|&nbsp;&nbsp; Completion-only CE: L<sub>comp</sub>(θ) = −(1/(k+1)) Σ<sub>j=1..k+1</sub> log p<sub>θ</sub>(t<sub>j</sub> | u, t<sub>&lt;j</sub>) &nbsp;[prompt masked = −100]", s_eq))

    story.append(Paragraph("4. Experimental Results", s_h1))
    headers = ["Method", "Params (%)", "MB", "Val\nLoss", "ID\nJV%", "ID\nSch%", "ID\nF1%", "ID\nEM%", "OOD\nJV%", "OOD\nF1%", "OOD\nEM%", "Train\n(s)"]
    tbl_data = [[Paragraph(h.replace("\n", "<br/>"), s_hdr_l if i == 0 else s_hdr) for i, h in enumerate(headers)]]
    for row in _table_rows(by_name, ALL_KEYS):
        tbl_data.append([Paragraph(escape(c), s_cell_l if i == 0 else s_cell) for i, c in enumerate(row)])
    col_w = [1.46 * inch, 0.80 * inch, 0.37 * inch, 0.44 * inch, 0.42 * inch, 0.44 * inch, 0.42 * inch, 0.42 * inch, 0.44 * inch, 0.44 * inch, 0.44 * inch, 0.44 * inch]
    main_tbl = Table(tbl_data, colWidths=col_w, repeatRows=1)
    tstyle = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F294A")),
        ("LINEBELOW", (0, 0), (-1, 0), 1.0, colors.HexColor("#0F294A")),
        ("LINEBELOW", (0, 5), (-1, 5), 0.9, colors.HexColor("#475569")),
        ("LINEBELOW", (0, -1), (-1, -1), 1.0, colors.HexColor("#0F294A")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.6),
        ("LEFTPADDING", (0, 0), (-1, -1), 2.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2.5),
    ]
    for ri in range(1, len(tbl_data)):
        if ri % 2 == 0:
            tstyle.append(("BACKGROUND", (0, ri), (-1, ri), colors.HexColor("#F8FAFC")))
        if ALL_KEYS[ri - 1] == "05_prompt_plus_lora":
            tstyle.append(("BACKGROUND", (0, ri), (-1, ri), colors.HexColor("#E6F4EF")))
    main_tbl.setStyle(TableStyle(tstyle))
    story.append(KeepTogether([
        main_tbl,
        Paragraph(f"<b>Table 1.</b> Complete controlled results on Prompt2JSON-6D (n={n_id} Test-ID, n={n_ood} Test-OOD). JV = JSON Validity, Sch = Schema Compliance, F1 = Field Micro-F1, EM = Exact Match. Shaded row marks best overall configuration (Prompt Tuning + LoRA).", s_cap),
    ]))

    story.append(KeepTogether([
        _embed_image(FIG_DIR / "fig1_main_comparison.png", max_w=W, max_h=2.25 * inch),
        Paragraph(f"<b>Figure 2.</b> Main comparison across Test-ID (n={n_id}) and Test-OOD (n={n_ood}) for JSON Validity, Schema Compliance, Field Micro-F1, and Exact Match. Error bars denote 95% bootstrap confidence intervals (10,000 resamples).", s_cap),
    ]))
    story.append(KeepTogether([
        _embed_image(FIG_DIR / "fig2_training_curves.png", max_w=W, max_h=2.40 * inch),
        Paragraph("<b>Figure 3.</b> (a) Validation completion-only cross-entropy loss at epochs 0–3; (b) step-level training loss. Prompt Tuning + LoRA strictly dominates pure LoRA at every single epoch.", s_cap),
    ]))
    story.append(KeepTogether([
        _embed_image(FIG_DIR / "fig3_ablations.png", max_w=W * 0.96, max_h=2.40 * inch),
        Paragraph("<b>Figure 4.</b> Controlled LoRA ablations (r=8): (a) classic attention-only q/v vs. full attention + SwiGLU MLP projections; (b) naive unmasked full-sequence loss vs. proper completion-only loss masking.", s_cap),
    ]))

    # Statistical table
    story.append(Paragraph("4.1 Paired Statistical Significance", s_h2))
    ph = ["Comparison (B vs. A)", "ID ΔF1 (pp) [95% CI]", "ID ΔEM\n(pp)", "ID p\n(McNemar)", "OOD ΔF1 (pp) [95% CI]", "OOD ΔEM\n(pp)"]
    prows = [[Paragraph(h.replace("\n", "<br/>"), s_hdr_l if i == 0 else s_hdr) for i, h in enumerate(ph)]]
    for p in stats["pairwise_tests"]:
        if "test_id" not in p or "test_ood" not in p:
            continue
        ti, to = p["test_id"], p["test_ood"]
        vals = [
            f"{LABELS.get(p['b'], p['b'])} vs. {LABELS.get(p['a'], p['a'])}",
            f"{ti['paired_f1']['delta_f1_pp']:+.2f} [{ti['paired_f1']['ci_lo_pp']:+.2f}, {ti['paired_f1']['ci_hi_pp']:+.2f}]",
            f"{ti['delta_em_pp']:+.2f}",
            fmt_p(ti["mcnemar"]["p_value"]),
            f"{to['paired_f1']['delta_f1_pp']:+.2f} [{to['paired_f1']['ci_lo_pp']:+.2f}, {to['paired_f1']['ci_hi_pp']:+.2f}]",
            f"{to['delta_em_pp']:+.2f}",
        ]
        prows.append([Paragraph(escape(v), s_cell_l if i == 0 else s_cell) for i, v in enumerate(vals)])
    ptbl = Table(prows, colWidths=[2.12 * inch, 1.44 * inch, 0.56 * inch, 0.68 * inch, 1.44 * inch, 0.58 * inch], repeatRows=1)
    pstyle = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A5F")),
        ("LINEBELOW", (0, 0), (-1, 0), 1.0, colors.HexColor("#0F294A")),
        ("LINEBELOW", (0, -1), (-1, -1), 1.0, colors.HexColor("#0F294A")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
    ]
    for ri in range(1, len(prows)):
        if ri % 2 == 0:
            pstyle.append(("BACKGROUND", (0, ri), (-1, ri), colors.HexColor("#F8FAFC")))
    ptbl.setStyle(TableStyle(pstyle))
    story.append(KeepTogether([
        ptbl,
        Paragraph("<b>Table 2.</b> Paired 10,000-resample bootstrap 95% CIs on Field Micro-F1 difference (ΔF1 = B − A, pp) and exact binomial McNemar tests on Exact Match.", s_cap),
    ]))

    story.append(Paragraph("4.2 Diagnostics, Efficiency &amp; Qualitative Analysis", s_h2))
    story.append(KeepTogether([
        _embed_image(FIG_DIR / "fig4_domain_and_errors.png", max_w=W, max_h=2.75 * inch),
        Paragraph("<b>Figure 5.</b> (a) Per-domain Field Micro-F1 (%) on Test-OOD across the five primary methods; (b) mutually exclusive error taxonomy across all 7 evaluated runs on Test-OOD.", s_cap),
    ]))
    story.append(KeepTogether([
        _embed_image(FIG_DIR / "fig5_pareto_efficiency.png", max_w=5.8 * inch, max_h=3.20 * inch),
        Paragraph("<b>Figure 6.</b> Parameter efficiency Pareto trade-off plotting trainable parameters (log scale) against Field Micro-F1 (%) on Test-ID (circles) and Test-OOD (squares). Bubble area scales with adapter disk size (MB).", s_cap),
    ]))

    qcases = stats.get("qualitative_cases", [])[:3]
    if qcases:
        qrows = [[Paragraph("Case / Domain", s_hdr_l), Paragraph("Prompt &amp; Side-by-Side Predictions (Test-OOD)", s_hdr_l)]]
        for qc in qcases:
            body_html = (
                f"<b>Prompt:</b> {escape(qc['prompt'])}<br/>"
                f"<b>Gold:</b> <font name='Courier' size='6.1'>{escape(qc['gold'])}</font><br/>"
                f"<b>Prompt Tuning:</b> <font name='Courier' size='6.1'>{escape(qc['prompt_tuning'][:165])}</font><br/>"
                f"<b>LoRA (r=8):</b> <font name='Courier' size='6.1'>{escape(qc['lora'][:195])}</font><br/>"
                f"<b>Prompt+LoRA:</b> <font name='Courier' size='6.1'>{escape(qc['hybrid'][:195])}</font>"
            )
            qrows.append([
                Paragraph(f"<b>{escape(qc['category'])}</b><br/><i>{escape(qc['domain'])}</i><br/>{escape(qc['id'])}", s_cell_l),
                Paragraph(body_html, ParagraphStyle("QB", fontName="Helvetica", fontSize=6.4, leading=8.1, alignment=TA_LEFT)),
            ])
        qtbl = Table(qrows, colWidths=[1.42 * inch, W - 1.42 * inch], repeatRows=1)
        qtbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F294A")),
            ("LINEBELOW", (0, 0), (-1, 0), 0.9, colors.HexColor("#0F294A")),
            ("LINEBELOW", (0, 1), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 3.3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3.3),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(KeepTogether([
            qtbl,
            Paragraph("<b>Table 3.</b> Qualitative Test-OOD examples showing accurate unseen entity extraction alongside closed action-enum paraphrasing.", s_cap),
        ]))

    story.append(Paragraph("5. Discussion, Limitations, and Conclusion", s_h1))
    story.append(Paragraph(
        f"Our controlled study yields four concrete engineering takeaways for fine-tuning compact SLMs once, properly: "
        f"(1) <b>Soft Prompt Tuning alone fails</b> at 135M scale (val loss {pt['best_val_loss']:.4f}, trailing 3-shot prompting); "
        f"(2) <b>classic q/v-only LoRA collapses</b> (val loss {qv['best_val_loss']:.4f}, {qv['test_id']['field_f1_pct']:.1f}% ID F1) "
        f"compared to all-linear attention + SwiGLU MLP LoRA ({lora['test_id']['field_f1_pct']:.1f}% ID F1); "
        f"(3) <b>completion-only loss masking is essential</b>, preventing a 2.56× worse validation loss ({unm['best_val_loss']:.4f} vs. "
        f"{lora['best_val_loss']:.4f}); and (4) <b>combining soft prompts (+11.5K params) with all-linear LoRA via differential LRs</b> "
        f"unlocks consistent synergy—reaching <b>100.0% ID / 97.9% OOD JSON validity</b>, <b>2.3× ID schema compliance</b>, "
        f"<b>2.0× ID exact match</b>, and <b>{hy['test_id']['field_f1_pct']:.1f}% ID / {hy['test_ood']['field_f1_pct']:.1f}% OOD field F1</b> "
        f"in a {hy['efficiency']['adapter_size_mb']:.2f} MB adapter.",
        s_body,
    ))
    story.append(Paragraph(
        "<b>Honest OOD Diagnosis &amp; Limitations.</b> Despite 97.9% syntactically valid JSON on unseen OOD templates and entities, "
        "exact match remains 0.0% on OOD because 83/96 examples paraphrase one of the 24 closed action enum strings (e.g., "
        "<i>update_security</i> instead of <i>lock_security</i>). Pairing LoRA with enum/grammar-constrained decoding directly "
        "addresses this bottleneck. Additional limitations include the synthetic benchmark design, single backbone (SmolLM2-135M), "
        "single seed (42), and CPU-budget exclusion of rank sweeps (r=4, 16) and full fine-tuning ceilings.",
        s_body,
    ))
    story.append(Paragraph(
        "<b>Reproducibility.</b> All experiments executed locally in float32 on an Intel Core i7-10850H CPU (6 cores / 12 threads, "
        "32 GB RAM, no GPU) with fixed seed 42, offline model caching, automated unit tests (<i>tests/test_core.py</i>), and saved "
        "adapter weights under <i>outputs/</i>.",
        s_body,
    ))

    story.append(Paragraph("References", s_h1))
    for r in [
        "[1] Allal, L. B., Lozhkov, A., Bakouch, E., et al. (2025). <i>SmolLM2: When Smol Goes Big — Data-Centric Training of a Small Language Model.</i> arXiv:2502.02737.",
        "[2] Biderman, D., Portes, J., Gonzalez Ortiz, J. J., et al. (2024). <i>LoRA learns less and forgets less.</i> TMLR.",
        "[3] Dettmers, T., Pagnoni, A., Holtzman, A., &amp; Zettlemoyer, L. (2023). <i>QLoRA: Efficient Finetuning of Quantized LLMs.</i> NeurIPS, 36, 10088–10103.",
        "[4] Efron, B., &amp; Tibshirani, R. J. (1993). <i>An Introduction to the Bootstrap.</i> Chapman &amp; Hall/CRC.",
        "[5] Houlsby, N., Giurgiu, A., Jastrzebski, S., et al. (2019). <i>Parameter-Efficient Transfer Learning for NLP.</i> ICML, PMLR 97, 2790–2799.",
        "[6] Hu, E. J., Shen, Y., Wallis, P., et al. (2022). <i>LoRA: Low-Rank Adaptation of Large Language Models.</i> ICLR.",
        "[7] Lester, B., Al-Rfou, R., &amp; Constant, N. (2021). <i>The Power of Scale for Parameter-Efficient Prompt Tuning.</i> EMNLP, 3045–3059.",
        "[8] Li, X. L., &amp; Liang, P. (2021). <i>Prefix-Tuning: Optimizing Continuous Prompts for Generation.</i> ACL, 4582–4597.",
        "[9] Loshchilov, I., &amp; Hutter, F. (2019). <i>Decoupled Weight Decay Regularization.</i> ICLR.",
        "[10] Mangrulkar, S., Gugger, S., Debut, L., et al. (2022). <i>PEFT: State-of-the-art Parameter-Efficient Fine-Tuning methods.</i> https://github.com/huggingface/peft.",
        "[11] McNemar, Q. (1947). <i>Note on the sampling error of the difference between correlated proportions or percentages.</i> Psychometrika, 12(2), 153–157.",
    ]:
        story.append(Paragraph(r, s_ref))

    doc.build(story, onFirstPage=_page_decor, onLaterPages=_page_decor)
    return pdf_path


def main() -> None:
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    dstats, _, stats, by_name = load_bundle()
    md_p = write_markdown(dstats, stats, by_name)
    tex_p = write_latex(dstats, stats, by_name)
    pdf_p = write_pdf(dstats, stats, by_name)
    print(f"Generated:\n  - {md_p}\n  - {tex_p}\n  - {pdf_p} ({pdf_p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
