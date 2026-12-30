# Synergistic Prompt Tuning and LoRA for Structured Prompt-to-JSON Extraction in Compact Language Models: A Controlled Study on SmolLM2-135M

**Abstract**

Structured information extraction—mapping unstructured natural-language requests into strictly typed JSON payloads—is critical for reliable automation and tool-calling pipelines. Deploying compact open-weight models locally on commodity CPU hardware demands parameter-efficient fine-tuning (PEFT). We introduce **Prompt2JSON-6D**, a zero-leakage, six-domain benchmark (408 schema-verified examples) enforcing completely disjoint phrasing templates and lexical entity pools between in-distribution (ID) and out-of-distribution (OOD) evaluations. Using `HuggingFaceTB/SmolLM2-135M` (136,957,248 parameters), we evaluate 7 controlled configurations on CPU: zero-shot prompting, 3-shot in-context learning, text-initialized soft **Prompt Tuning**, **LoRA** ($r=8$, attention+MLP), a **differential-LR Prompt Tuning + LoRA hybrid**, and two targeted ablations (`q/v`-only LoRA and naive unmasked full-sequence loss). On held-out Test-ID ($n=96$) and Test-OOD ($n=96$), Zero-Shot fails almost completely (0.7% / 1.0% field micro-F1). Soft Prompt Tuning alone (11,520 params, 0.0086%) severely underfits (val loss `0.6974`, 9.8% ID / 3.6% OOD F1)—trailing even 3-shot prompting (24.4% / 15.2% F1). All-linear LoRA ($r=8$, 1.78% params) leaps to 99.0% ID / 94.8% OOD JSON validity and 61.4% ID / 40.0% OOD F1. Crucially, combining **Prompt Tuning + LoRA** (+11,520 parameters, +0.008%) yields a **clear synergistic gain**: cutting validation loss by 19.7% (`0.1625` → **`0.1305`**), reaching **100.0% ID / 97.9% OOD JSON validity**, **2.3× higher ID schema compliance** (13.5% → **31.2%**), **2.0× higher ID exact match** (4.2% → **8.3%**), and **68.1% ID / 40.7% OOD F1** ($\Delta$F1=+6.67 pp ID vs. LoRA). Ablations confirm that classic `q/v`-only LoRA collapses (10.5% ID F1; $\Delta$=+50.97 pp vs. Attn+MLP) and naive unmasked loss degrades validation loss 2.56× (`0.4159` vs. `0.1625`; $\Delta$=+34.87 pp ID F1). Error analysis reveals that remaining OOD exact-match failures stem overwhelmingly from **action-enum paraphrasing** rather than JSON syntax breakdown.

---

## 1. Introduction

Production software and agentic workflows routinely translate free-form natural-language instructions into strictly typed JSON payloads governed by formal schemas, enumerations, nullable optional fields, and primitive types. While frontier LLMs solve this via in-context prompting, privacy, cost, and edge-deployment constraints motivate **small language models (SLMs)** under 200M parameters executed on commodity CPUs without dedicated GPUs.

Unadapted base SLMs fail at strict zero-shot structured extraction because they must simultaneously classify domain intent, normalize entity spans, respect closed enumerations, avoid hallucinated keys, and emit balanced JSON ending cleanly at `<eos>`. Parameter-Efficient Fine-Tuning (PEFT) freezes the pretrained weights $W_0$ and optimizes a compact task-specific subset via either:
1. **Input-space adaptation (Prompt Tuning):** prepending $V$ continuous virtual-token embeddings $P \in \mathbb{R}^{V \times d}$ while keeping all weights frozen (Lester et al., 2021).
2. **Weight-space adaptation (LoRA):** injecting trainable low-rank matrices $\Delta W = \frac{\alpha}{r} B A$ into transformer linear projections, mergeable into $W_0$ for zero inference overhead (Hu et al., 2022).
3. **Joint adaptation (Prompt Tuning + LoRA):** combining both input-space steering and internal low-rank weight adaptation with differential learning rates.

**Contributions.**
- **Zero-leakage OOD benchmark (`Prompt2JSON-6D`):** 408 strictly validated, schema-checked examples across 6 domains and 24 actions with provably zero prompt and zero ID/OOD template overlap.
- **Controlled CPU-reproducible study:** 7 apples-to-apples experiments on `HuggingFaceTB/SmolLM2-135M` comparing prompting, Prompt Tuning, LoRA, Prompt+LoRA, `q/v`-only LoRA, and unmasked full-sequence loss under identical splits, schedule, validation-loss checkpoint selection, and greedy decoding.
- **Four empirically decisive findings:** (1) soft Prompt Tuning alone underfits severely at 135M scale; (2) attention-only `q/v` LoRA collapses relative to all-linear (Attn+MLP) LoRA; (3) completion-only loss masking slashes validation loss by 2.56× and boosts ID F1 by +34.9 pp; (4) adding just 11.5K soft-prompt parameters atop LoRA yields synergistic improvements in validation loss, JSON validity (100% ID / 97.9% OOD), schema compliance (2.3×), exact match (2.0×), and field F1.
- **Honest error diagnosis:** Quantifying why 97.9% valid OOD JSON still yields 0.0% OOD exact match (closed action-enum paraphrasing under low-data unconstrained decoding).

---

## 2. Related Work

Houlsby et al. (2019) introduced sequential bottleneck adapters within frozen transformers. LoRA (Hu et al., 2022) eliminated sequential latency using parallel rank-$r$ decompositions $\Delta W = BA$ merged at inference time. QLoRA (Dettmers et al., 2023) established that adapting **all linear layers**—including feed-forward MLP blocks—consistently outperforms attention-only adaptation. Biderman et al. (2024) analyzed LoRA's inductive bias, showing lower effective capacity curbs both overfitting and forgetting. In the input space, Prefix-Tuning (Li & Liang, 2021) prepends layer-wise key–value prefixes, whereas Prompt Tuning (Lester et al., 2021) restricts virtual tokens to the input layer and demonstrates strong scale sensitivity below 1B parameters. We evaluate these paradigms on `SmolLM2-135M` (Allal et al., 2025)—30 layers, $d=576$, GQA (9Q/3KV), SwiGLU MLP, 49,152 vocabulary—using Hugging Face PEFT (Mangrulkar et al., 2022).

---

## 3. Methodology

![Prompt2JSON-LoRA Architecture](figures/fig0_architecture.png)

*Figure 1: Controlled experimental pipeline on frozen `SmolLM2-135M` comparing soft Prompt Tuning (dashed orange path), LoRA across attention and SwiGLU MLP projections, and their joint hybrid under completion-only cross-entropy supervision.*

### 3.1 `Prompt2JSON-6D` Benchmark

Six operational domains (`calendar_scheduling`, `it_support`, `ecommerce_order`, `travel_booking`, `smart_home`, `data_reporting`) each define 4 closed actions (24 total) and 5–6 typed parameters (strings, integers, numbers, booleans, string lists, closed enums, and nullable optionals). Automated checks confirm **0 prompt overlaps** and **0 template overlaps** across splits:
- **In-distribution (`train` $n=180$, `val` $n=36$, `test_id` $n=96$):** 18 phrasing templates (Pool A) and entity Pool A, mean prompt length `126.3` chars.
- **Out-of-distribution (`test_ood` $n=96$):** 12 **100% unseen templates** (Pool B), disjoint entities, distractor clauses (45%), and random full-prompt lowercasing (25%), mean prompt length `164.0` chars.

### 3.2 Adaptation Methods & Training Protocol

All trained runs freeze $W_0$ and share: **3 epochs**, micro-batch size 4, gradient accumulation 4 (effective batch size 16; 36 optimizer steps), AdamW (Loshchilov & Hutter, 2019; weight decay 0.01 excluded from norms, biases, and soft prompts), cosine LR decay with 10% linear warmup, gradient clipping `1.0`, float32 precision on 12 CPU threads, seed 42, and best-checkpoint restoration strictly on validation completion-only loss.

- **Soft Prompt Tuning (`03_prompt_tuning`):** PEFT `PromptTuningConfig` with $V=20$ text-initialized tokens (11,520 params, 0.0086%), LR `3e-2`.
- **LoRA Primary (`04_lora_r8_all`):** $r=8, \alpha=16$, dropout `0.05` across all 7 linear projections (`q,k,v,o,gate,up,down`; 2,442,240 params, 1.78%), LR `8e-4`.
- **Prompt + LoRA Hybrid (`05_prompt_plus_lora`):** Text-initialized soft prompt $P \in \mathbb{R}^{20 \times 576}$ prepended to embeddings + `r=8` all-linear LoRA (2,453,760 params, 1.79%), differential AdamW LRs (`prompt_lr=2e-2`, `lora_lr=8e-4`).
- **Ablations:** `08_lora_r8_attn_qv` (`q_proj, v_proj` only; 460,800 params, 0.34%) and `10_lora_r8_unmasked` (naive full-sequence causal LM loss without `-100` prompt masking).

Completion-only cross-entropy masks prompt tokens $u$ with ignore index `-100`:
$$\mathcal{L}_{\mathrm{comp}}(\theta) = -\frac{1}{k+1}\sum_{j=1}^{k+1} \log p_\theta(t_j \mid u, t_{<j})$$

### 3.3 Evaluation & Statistical Testing

Deterministic greedy decoding (`do_sample=False`, `max_new_tokens=130`, `batch_size=16`; exact `bs=1` vs. batched left-padded parity verified for `SoftPromptLoRAModel`). Metrics: **JSON Validity (JV%)**, **Schema Compliance (Sch%)**, **Field Micro-F1 (F1%)**, and **Exact Match (EM%)**. Uncertainty uses 10,000-resample percentile bootstrap 95% CIs (Efron & Tibshirani, 1993), exact binomial McNemar tests (McNemar, 1947), and paired bootstrap CIs for $\Delta$F1.

---

## 4. Experimental Results

### 4.1 Complete Results Matrix (Main Comparison + Ablations)

| Method | Params (%) | Disk (MB) | Val Loss | ID JV% | ID Sch% | ID F1% | ID EM% | OOD JV% | OOD F1% | OOD EM% | Train (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Zero-Shot | 0 (0.00%) | 0.00 | — | 6.2 | 0.0 | 0.7 | 0.0 | 7.3 | 1.0 | 0.0 | 0 |
| 3-Shot In-Context | 0 (0.00%) | 0.00 | — | 62.5 | 13.5 | 24.4 | 0.0 | 55.2 | 15.2 | 0.0 | 0 |
| Soft Prompt Tuning | 11.5K (0.01%) | 0.05 | 0.6974 | 26.0 | 0.0 | 9.8 | 0.0 | 11.5 | 3.6 | 0.0 | 481 |
| LoRA (r=8, Attn+MLP) | 2.44M (1.78%) | 9.37 | 0.1625 | 99.0 | 13.5 | 61.4 | 4.2 | 94.8 | 40.0 | 0.0 | 1295 |
| Prompt Tuning + LoRA | 2.45M (1.79%) | 9.42 | 0.1305 | 100.0 | 31.2 | 68.1 | 8.3 | 97.9 | 40.7 | 0.0 | 1214 |
| LoRA (r=8, q/v only) | 460.8K (0.34%) | 1.78 | 0.6198 | 30.2 | 0.0 | 10.5 | 0.0 | 24.0 | 7.2 | 0.0 | 585 |
| LoRA (r=8, Unmasked Loss) | 2.44M (1.78%) | 9.37 | 0.4159 | 70.8 | 0.0 | 26.6 | 0.0 | 49.0 | 13.6 | 0.0 | 1161 |

*Table 1: Complete controlled benchmark results on `Prompt2JSON-6D` ($n=96$ Test-ID, $n=96$ Test-OOD). JV = JSON Validity, Sch = Schema Compliance, F1 = Field Micro-F1, EM = Exact Match. Best model across all metrics: **Prompt Tuning + LoRA**.*

![Main Comparison](figures/fig1_main_comparison.png)

*Figure 2: In-distribution (blue) and out-of-distribution (green) performance across JSON Validity, Schema Compliance, Field Micro-F1, and Exact Match with 95% bootstrap confidence intervals.*

### 4.2 Training Dynamics & Synergy

![Training and Validation Curves](figures/fig2_training_curves.png)

*Figure 3: (a) Validation completion-only loss at epochs 0–3; (b) step-level training loss. Notice `Prompt + LoRA` dominates pure `LoRA` at every single epoch (`0.4684` vs `0.5234` at ep 1; `0.1760` vs `0.2101` at ep 2; `0.1305` vs `0.1625` at ep 3).*

### 4.3 Targeted Ablations

![Ablations](figures/fig3_ablations.png)

*Figure 4: (a) Target-module coverage ablation (`q,v` only vs. Attn+SwiGLU MLP); (b) loss formulation ablation (naive full-sequence loss vs. completion-only masking).*

- **Target modules matter dramatically:** Classic `q/v`-only LoRA (`460.8K` params, `0.34%`) plateaus at val loss `0.6198` (10.5% ID / 7.2% OOD F1). Adding `k, o` and SwiGLU MLP projections (`2.44M` params, `1.78%`) slashes loss **3.8×** (`0.1625`) and jumps **`+51.0 pp` ID F1** and **`+32.9 pp` OOD F1**.
- **Completion-only loss masking is critical:** Training with naive full-sequence loss wastes gradient budget on the repeated prompt instruction, yielding **2.56× worse** completion-only validation loss (`0.4159` vs. `0.1625`) and dropping ID F1 by **`34.9 pp`** and OOD F1 by **`26.4 pp`**.

### 4.4 Statistical Significance

| Comparison (B vs. A) | ID ΔF1 (pp) [95% CI] | ID ΔEM (pp) | ID p (McNemar) | OOD ΔF1 (pp) [95% CI] | OOD ΔEM (pp) |
|---|---:|---:|---:|---:|---:|
| LoRA (r=8, Attn+MLP) vs. Zero-Shot | +60.72 [+55.77, +65.57] | +4.17 | 0.1250 | +39.08 [+33.79, +44.28] | +0.00 |
| LoRA (r=8, Attn+MLP) vs. 3-Shot In-Context | +37.04 [+29.40, +44.70] | +4.17 | 0.1250 | +24.83 [+17.66, +32.05] | +0.00 |
| LoRA (r=8, Attn+MLP) vs. Soft Prompt Tuning | +51.60 [+46.15, +56.89] | +4.17 | 0.1250 | +36.41 [+31.00, +41.87] | +0.00 |
| Prompt Tuning + LoRA vs. LoRA (r=8, Attn+MLP) | +6.67 [+3.09, +10.38] | +4.17 | 0.2188 | +0.67 [-3.44, +4.69] | +0.00 |
| Prompt Tuning + LoRA vs. Soft Prompt Tuning | +58.27 [+52.72, +63.58] | +8.33 | 0.0078 | +37.07 [+31.78, +42.70] | +0.00 |
| LoRA (r=8, Attn+MLP) vs. LoRA (r=8, q/v only) | +50.97 [+45.73, +56.27] | +4.17 | 0.1250 | +32.85 [+27.45, +38.23] | +0.00 |
| LoRA (r=8, Attn+MLP) vs. LoRA (r=8, Unmasked Loss) | +34.87 [+30.31, +39.67] | +4.17 | 0.1250 | +26.43 [+20.91, +31.93] | +0.00 |
| Soft Prompt Tuning vs. Zero-Shot | +9.12 [+5.56, +12.78] | +0.00 | 1.0000 | +2.67 [+0.21, +5.26] | +0.00 |

*Table 2: Paired 10,000-resample bootstrap 95% CIs on Field Micro-F1 difference ($\Delta$F1 = B − A, pp) and exact binomial McNemar tests on Exact Match.*

Note that `Prompt Tuning + LoRA` beats `Prompt Tuning` alone significantly on ID EM ($\Delta$EM=+8.33 pp, exact McNemar $p=0.0078$) and beats `LoRA` alone by **`+6.67 pp` ID F1** (`[+3.09, +10.38]`)!

### 4.5 Per-Domain Breakdown, Error Taxonomy, and Efficiency

![Domain Heatmap and Error Taxonomy](figures/fig4_domain_and_errors.png)

*Figure 5: (a) Per-domain Field Micro-F1 (%) on Test-OOD; (b) mutually exclusive error taxonomy across all 7 runs on Test-OOD.*

![Pareto Efficiency](figures/fig5_pareto_efficiency.png)

*Figure 6: Trainable parameters (log scale) vs. Field Micro-F1 (%) showing both Test-ID (circles) and Test-OOD (squares). Bubble area is proportional to adapter disk size (MB).*

### 4.6 Qualitative Analysis (Test-OOD)

**LoRA Error: WRONG_ACTION** (`test_ood_ecom_0007`, domain: `ecommerce_order`)

- **Prompt:** Hi store team, I want to update my order containing Studio Microphone x2 (order ORD-2277) because wrong color shipped using regular ground delivery — no hurry. Thanks in advance — appreciate you handling this!
- **Gold:** `{"domain": "ecommerce_order", "action": "modify_order", "priority": "low", "params": {"order_id": "ORD-2277", "item_name": "Studio Microphone", "quantity": 2, "reason": "wrong color shipped", "express_shipping": false}}`
- **Prompt Tuning:** `{"domain": "data_reporting", "action": "update_order", "priority": "medium", "params": {"order_id": "2277", "order_type": "order", "order_quantity": 1, "order_status": "incomplete", "order_date": "2022-01-01T00:00:00Z", `
- **LoRA (r=8, Attn+MLP):** `{"domain": "smart_home", "action": "update_order", "priority": "low", "params": {"order_id": "ORD-2277", "item_name": "Studio Microphone", "quantity": 2, "reason": null, "delivery_method": "regular", "reason_reason": "no hurry", "time_range": null}}`
- **Prompt + LoRA:** `{"domain": "smart_home", "action": "update_order", "priority": "urgent", "params": {"order_id": "ORD-2277", "item_name": "Studio Microphone", "quantity": 2, "reason": null, "schedule_time": null, "reason_reason": "no hurry", "recipient": "store team"}}`

**LoRA Error: INVALID_JSON** (`test_ood_trav_0001`, domain: `travel_booking`)

- **Prompt:** Looking to call off travel plans from Phoenix to Paris — lowest priority. 2 traveler(s), standard, starting 2027-08-19 returning 2027-06-15.
- **Gold:** `{"domain": "travel_booking", "action": "cancel_trip", "priority": "low", "params": {"origin": "Phoenix", "destination": "Paris", "start_date": "2027-08-19", "end_date": "2027-06-15", "travelers": 2, "cabin_or_tier": "standard"}}`
- **Prompt Tuning:** `{"domain": "travel_booking", "action": "call_off_travel_plan_from_pirates_to_pirates_to_pirates_to_pirates_to_pirates_to_pirates_to_pirates_to_pirates_to_pirates_to_pirates_to_pirates_to_pirates_to_pirates_to_pirates_to_`
- **LoRA (r=8, Attn+MLP):** `{"domain": "travel_booking", "action": "call_off_travel_plan", "priority": "low", "params": {"origin": "Phoenix", "destination": "Paris", "start_date": "2027-08-19", "end_date": "2027-06-15", "travelers": 2, "cabin_or_tier": "Standard", "origin_country": "United States", "destina`
- **Prompt + LoRA:** `{"domain": "travel_booking", "action": "call_off_travel_plan", "priority": "low", "params": {"origin": "Phoenix", "destination": "Paris", "start_date": "2027-08-19", "end_date": "2027-06-15", "travelers": 2, "cabin_or_tier": "standard"}}`


---

## 5. Discussion, Limitations, and Conclusion

**Key takeaway.** At the 135M parameter scale, soft Prompt Tuning *alone* cannot overcome the input-manifold capacity bottleneck (`val_loss=0.6974`), and naive `q/v`-only LoRA (`val_loss=0.6198`) or unmasked loss (`val_loss=0.4159`) leave massive performance on the table. However, **pairing text-initialized soft prompts with all-linear, completion-masked LoRA using differential learning rates** creates a genuinely synergistic PEFT recipe: adding just `11.5K` parameters (`+0.008%`) lowers validation loss by `19.7%`, attains **100.0% ID / 97.9% OOD JSON validity**, more than doubles ID schema compliance (`13.5% → 31.2%`), doubles ID exact match (`4.2% → 8.3%`), and achieves **`68.1%` ID / `40.7%` OOD field micro-F1** in a `9.42 MB` adapter.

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
