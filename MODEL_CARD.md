---
language: en
license: mit
base_model: HuggingFaceTB/SmolLM2-135M
tags:
  - lora
  - prompt-tuning
  - peft
  - structured-output
  - json-extraction
  - smollm2
  - cpu-inference
pipeline_tag: text-generation
---

# Model Card: Prompt2JSON-LoRA (`SmolLM2-135M` + Soft Prompt + LoRA)

## Summary
`Prompt2JSON-LoRA` is a parameter-efficient fine-tuning (PEFT) research adapter built on [`HuggingFaceTB/SmolLM2-135M`](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) (134.5M parameters) for converting unstructured natural-language requests into structured JSON objects across six operational domains: `calendar_scheduling`, `it_support`, `ecommerce_order`, `travel_booking`, `smart_home`, and `data_reporting`.

The flagship adapter (`outputs/05_prompt_plus_lora/adapter`) combines:
- **20 text-initialized soft prompt vectors** ($P \in \mathbb{R}^{20 \times 576}$, **11,520 params**, `0.0086%`)
- **All-linear LoRA** (`r=8, alpha=16, dropout=0.05` across `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`, **2,442,240 params**, `1.78%`)
- **Total trainable:** `2,453,760` parameters (`1.79%` of model weights) | **Adapter disk size:** `9.42 MB`

## Intended Use & Out-of-Scope Uses
- **Intended for:** Academic research, PEFT benchmarking, educational demonstrations, and portfolio evaluation of hybrid Prompt Tuning + LoRA on compact CPU-deployed models.
- **Not intended for (Out of Scope):** Unsupervised production automation, safety-critical decisioning, or backend pipelines requiring strict schema guarantees without downstream validation or constrained decoding.

## Training Data & Procedure
- **Benchmark:** `Prompt2JSON-6D` (`data/`) — 408 deterministically generated, schema-verified examples (180 train, 36 val, 96 Test-ID, 96 Test-OOD) with **0 prompt overlaps** and **0 ID/OOD template overlaps**.
- **Loss masking:** Completion-only cross-entropy (prompt tokens masked with `-100`).
- **Optimizer & Schedule:** AdamW (`wd=0.01` excluded from norms, biases, and soft prompts), differential learning rates (`prompt_lr=2e-2`, `lora_lr=8e-4`), cosine decay with 10% linear warmup, gradient clipping `1.0`, effective batch size `16` (`4×4` accumulation), `3` epochs (`36` optimizer steps), seed `42`.
- **Hardware:** Local Intel Core i7-10850H CPU (6 cores / 12 threads, 32 GB RAM, no GPU, `float32`).

## Evaluation Results (`do_sample=False`, `max_new_tokens=130`)

| Configuration | Params (%) | Adapter (MB) | Best Val Loss | ID JSON% | ID Schema% | ID F1% | ID EM% | OOD JSON% | OOD F1% | OOD EM% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Zero-Shot | 0 (0.00%) | 0.00 | — | 6.2 | 0.0 | 0.7 | 0.0 | 7.3 | 1.0 | 0.0 |
| 3-Shot In-Context | 0 (0.00%) | 0.00 | — | 62.5 | 13.5 | 24.4 | 0.0 | 55.2 | 15.2 | 0.0 |
| Soft Prompt Tuning | 11.5K (0.0086%) | 0.05 | 0.6974 | 26.0 | 0.0 | 9.8 | 0.0 | 11.5 | 3.6 | 0.0 |
| LoRA (`r=8`, `q/v` only) | 460.8K (0.34%) | 1.78 | 0.6198 | 30.2 | 0.0 | 10.5 | 0.0 | 24.0 | 7.2 | 0.0 |
| LoRA (`r=8`, Unmasked) | 2.44M (1.78%) | 9.37 | 0.4159 | 70.8 | 0.0 | 26.6 | 0.0 | 49.0 | 13.6 | 0.0 |
| LoRA (`r=8`, Attn+MLP) | 2.44M (1.78%) | 9.37 | 0.1625 | 99.0 | 13.5 | 61.4 | 4.2 | 94.8 | 40.0 | 0.0 |
| **Prompt Tuning + LoRA** | **2.45M (1.79%)** | **9.42** | **0.1305** | **100.0** | **31.2** | **68.1** | **8.3** | **97.9** | **40.7** | **0.0** |

## Limitations & Failure Modes
1. **Closed action-enum paraphrasing:** Even though `97.9%` of OOD outputs parse cleanly as valid JSON, `83/96` examples fall into `WRONG_ACTION` because the 135M model emits plausible paraphrases (e.g., `update_security` vs. `lock_security`, `schedule_event` vs. `create_event`).
2. **Occasional extra keys / omitted null defaults:** On free-form prompts outside the training distribution, the model can copy extra phrases into invented keys or mirror a start date into an optional `end_date`.
3. **Synthetic single-seed evaluation:** `Prompt2JSON-6D` uses controlled templates for zero-leakage verification; results reflect one backbone (`SmolLM2-135M`), 3 epochs, and seed `42`.

## Quickstart
```powershell
# Interactive web playground (http://127.0.0.1:7860)
.\.venv\Scripts\python.exe app.py

# Interactive CLI demo
.\.venv\Scripts\python.exe demo.py
```

## Citation
See [`paper/paper.pdf`](paper/paper.pdf), [`paper/paper.tex`](paper/paper.tex), and [`paper/references.bib`](paper/references.bib).
