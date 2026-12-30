"""Core training, adapter construction, and greedy evaluation engine for Prompt2JSON-LoRA."""

from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
import torch.nn as nn
from peft import LoraConfig, PromptTuningConfig, PromptTuningInit, TaskType, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from src.metrics import aggregate_scores, format_prompt_for_model, score_prediction


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_rss_mb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)


def count_params(model: nn.Module) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def dir_size_mb(path: Path) -> float:
    if path.is_file():
        return round(path.stat().st_size / (1024 * 1024), 4)
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024 * 1024), 4)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class ExtractionDataset(Dataset):
    """Tokenized prompt-to-JSON dataset with optional completion-only loss masking."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        tokenizer: AutoTokenizer,
        system_instruction: str,
        max_seq_len: int = 384,
        completion_only: bool = True,
    ) -> None:
        self.items: list[dict[str, list[int]]] = []
        eos_id = tokenizer.eos_token_id
        assert eos_id is not None, "Tokenizer must define eos_token_id"

        for rec in records:
            prompt_text = format_prompt_for_model(rec["user_prompt"], system_instruction)
            target_text = rec["target_json"]
            prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
            target_ids = tokenizer.encode(target_text, add_special_tokens=False) + [eos_id]

            if len(prompt_ids) + len(target_ids) > max_seq_len:
                raise ValueError(
                    f"Sequence exceeds max_seq_len={max_seq_len}: "
                    f"prompt={len(prompt_ids)} target={len(target_ids)} id={rec['id']}"
                )

            input_ids = prompt_ids + target_ids
            if completion_only:
                labels = [-100] * len(prompt_ids) + target_ids
                # Explicit scientific sanity assertion
                assert all(x == -100 for x in labels[: len(prompt_ids)])
                assert sum(1 for x in labels if x != -100) == len(target_ids)
            else:
                labels = list(input_ids)

            self.items.append(
                {
                    "input_ids": input_ids,
                    "attention_mask": [1] * len(input_ids),
                    "labels": labels,
                }
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.items[idx]


def make_collate_fn(pad_token_id: int):
    def collate(batch: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        bsz = len(batch)
        input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
        attn_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        labels = torch.full((bsz, max_len), -100, dtype=torch.long)
        for i, x in enumerate(batch):
            L = len(x["input_ids"])
            input_ids[i, :L] = torch.tensor(x["input_ids"], dtype=torch.long)
            attn_mask[i, :L] = torch.tensor(x["attention_mask"], dtype=torch.long)
            labels[i, :L] = torch.tensor(x["labels"], dtype=torch.long)
        return {"input_ids": input_ids, "attention_mask": attn_mask, "labels": labels}

    return collate


class SoftPromptLoRAModel(nn.Module):
    """Exact hybrid Soft Prompt Tuning + LoRA wrapper with text-initialized virtual tokens."""

    def __init__(
        self,
        peft_lora_model: nn.Module,
        tokenizer: AutoTokenizer,
        num_virtual_tokens: int,
        init_text: str,
    ) -> None:
        super().__init__()
        self.backbone = peft_lora_model
        self.num_virtual_tokens = num_virtual_tokens

        emb_layer = self.backbone.get_input_embeddings()
        hidden_size = emb_layer.embedding_dim
        init_ids = tokenizer.encode(init_text, add_special_tokens=False)
        if not init_ids:
            init_ids = [tokenizer.bos_token_id or tokenizer.eos_token_id]
        tiled = (init_ids * math.ceil(num_virtual_tokens / len(init_ids)))[:num_virtual_tokens]
        with torch.no_grad():
            init_embs = emb_layer(torch.tensor(tiled, dtype=torch.long)).detach().clone()
        self.soft_prompt = nn.Parameter(init_embs)  # (V, H)
        assert self.soft_prompt.shape == (num_virtual_tokens, hidden_size)

    def _prepend_prompt(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        bsz = input_ids.size(0)
        tok_embs = self.backbone.get_input_embeddings()(input_ids)
        sp = self.soft_prompt.unsqueeze(0).expand(bsz, -1, -1).to(tok_embs.dtype)
        inputs_embeds = torch.cat([sp, tok_embs], dim=1)
        prefix_mask = torch.ones((bsz, self.num_virtual_tokens), dtype=attention_mask.dtype, device=attention_mask.device)
        full_mask = torch.cat([prefix_mask, attention_mask], dim=1)
        full_labels = None
        if labels is not None:
            prefix_labels = torch.full((bsz, self.num_virtual_tokens), -100, dtype=labels.dtype, device=labels.device)
            full_labels = torch.cat([prefix_labels, labels], dim=1)
        return inputs_embeds, full_mask, full_labels

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
    ):
        inputs_embeds, full_mask, full_labels = self._prepend_prompt(input_ids, attention_mask, labels)
        return self.backbone(inputs_embeds=inputs_embeds, attention_mask=full_mask, labels=full_labels)

    def _prepend_prompt_left_padded(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Insert soft prompt right after left-padding tokens so each example sees [PAD*, P, x]."""
        bsz, seq_len = input_ids.shape
        tok_embs = self.backbone.get_input_embeddings()(input_ids)
        h = tok_embs.size(-1)
        v = self.num_virtual_tokens
        out_embeds = torch.zeros((bsz, seq_len + v, h), dtype=tok_embs.dtype, device=tok_embs.device)
        out_mask = torch.zeros((bsz, seq_len + v), dtype=attention_mask.dtype, device=attention_mask.device)
        sp = self.soft_prompt.to(tok_embs.dtype)
        for i in range(bsz):
            real_len = int(attention_mask[i].sum().item())
            pad_len = seq_len - real_len
            out_embeds[i, pad_len : pad_len + v] = sp
            out_embeds[i, pad_len + v :] = tok_embs[i, pad_len:]
            out_mask[i, pad_len:] = 1
        pos_ids = (out_mask.cumsum(dim=-1) - 1).clamp(min=0)
        return out_embeds, out_mask, pos_ids

    @torch.no_grad()
    def generate_from_ids(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        max_new_tokens: int,
        eos_token_id: int,
        pad_token_id: int,
    ) -> torch.Tensor:
        inputs_embeds, full_mask, pos_ids = self._prepend_prompt_left_padded(input_ids, attention_mask)
        return self.backbone.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=full_mask,
            position_ids=pos_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
        )


def load_base_model_and_tokenizer(model_name: str, num_threads: int = 8):
    torch.set_num_threads(num_threads)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)
    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id
    return model, tokenizer


@torch.no_grad()
def evaluate_loss(model: nn.Module, loader: DataLoader) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for batch in loader:
        labels = batch["labels"]
        n_tok = int((labels[:, 1:] != -100).sum().item())
        out = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=labels,
        )
        total_loss += float(out.loss.item()) * max(n_tok, 1)
        total_tokens += max(n_tok, 1)
    return total_loss / max(total_tokens, 1)


def _select_few_shot_examples(train_records: list[dict[str, Any]], k: int, seed: int = 42) -> list[dict[str, Any]]:
    """Select k diverse examples from distinct domains strictly from the training split."""
    rng = random.Random(seed)
    by_dom: dict[str, list[dict[str, Any]]] = {}
    for r in train_records:
        by_dom.setdefault(r["domain"], []).append(r)
    doms = sorted(by_dom.keys())
    rng.shuffle(doms)
    chosen = [rng.choice(by_dom[d]) for d in doms[:k]]
    return chosen


@torch.no_grad()
def evaluate_generation(
    model: nn.Module,
    tokenizer: AutoTokenizer,
    records: list[dict[str, Any]],
    system_instruction: str,
    max_new_tokens: int = 180,
    few_shot_examples: list[dict[str, Any]] | None = None,
    batch_size: int = 8,
    is_prompt_tuning: bool = False,
    is_hybrid: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run greedy decoding and score strictly against schema + exact match."""
    model.eval()
    if hasattr(model, "backbone"):
        model.backbone.config.use_cache = True
    elif hasattr(model, "config"):
        model.config.use_cache = True

    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id

    # Sort indices by prompt length for minimal padding during batched greedy generation, then restore order
    prompts = [format_prompt_for_model(r["user_prompt"], system_instruction, few_shot_examples) for r in records]
    order = sorted(range(len(records)), key=lambda i: len(prompts[i]))
    raw_preds: list[str] = [""] * len(records)

    t0 = time.perf_counter()
    for start in range(0, len(order), batch_size):
        idxs = order[start : start + batch_size]
        batch_prompts = [prompts[i] for i in idxs]
        enc = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        )
        input_ids = enc["input_ids"]
        attention_mask = enc["attention_mask"]
        in_len = input_ids.shape[1]

        if is_hybrid:
            gen_ids = model.generate_from_ids(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                eos_token_id=eos_id,
                pad_token_id=pad_id,
            )
            new_tokens = gen_ids
        elif is_prompt_tuning:
            bsz, seq_len = input_ids.shape
            tok_embs = model.base_model.get_input_embeddings()(input_ids)
            pe = model.prompt_encoder["default"]
            v = model.peft_config["default"].num_virtual_tokens
            sp = pe(torch.arange(v, device=input_ids.device)).to(tok_embs.dtype)
            out_embeds = torch.zeros((bsz, seq_len + v, tok_embs.size(-1)), dtype=tok_embs.dtype, device=tok_embs.device)
            out_mask = torch.zeros((bsz, seq_len + v), dtype=attention_mask.dtype, device=attention_mask.device)
            for bi in range(bsz):
                real_len = int(attention_mask[bi].sum().item())
                pad_len = seq_len - real_len
                out_embeds[bi, pad_len : pad_len + v] = sp
                out_embeds[bi, pad_len + v :] = tok_embs[bi, pad_len:]
                out_mask[bi, pad_len:] = 1
            pos_ids = (out_mask.cumsum(dim=-1) - 1).clamp(min=0)
            gen_ids = model.base_model.generate(
                inputs_embeds=out_embeds,
                attention_mask=out_mask,
                position_ids=pos_ids,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=eos_id,
                pad_token_id=pad_id,
            )
            new_tokens = gen_ids
        else:
            gen_ids = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=eos_id,
                pad_token_id=pad_id,
            )
            new_tokens = gen_ids[:, in_len:]

        decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        for i, pred_text in zip(idxs, decoded):
            raw_preds[i] = pred_text.strip()

    elapsed = time.perf_counter() - t0
    tokenizer.padding_side = orig_padding_side
    if hasattr(model, "backbone"):
        model.backbone.config.use_cache = False
    elif hasattr(model, "config"):
        model.config.use_cache = False

    predictions_rows: list[dict[str, Any]] = []
    scored_list: list[dict[str, Any]] = []
    domains_list: list[str] = []
    for rec, clean_pred in zip(records, raw_preds):
        s = score_prediction(clean_pred, rec["target_obj"])
        scored_list.append(s)
        domains_list.append(rec["domain"])
        predictions_rows.append(
            {
                "id": rec["id"],
                "domain": rec["domain"],
                "template_id": rec["template_id"],
                "user_prompt": rec["user_prompt"],
                "target_json": rec["target_json"],
                "raw_prediction": clean_pred,
                "metrics": {k: v for k, v in s.items() if k != "parsed_obj"},
            }
        )

    summary = aggregate_scores(scored_list, domains=domains_list)
    summary["eval_wall_sec"] = round(elapsed, 2)
    summary["latency_ms_per_example"] = round(1000.0 * elapsed / max(len(records), 1), 1)
    summary["throughput_ex_per_sec"] = round(len(records) / max(elapsed, 1e-9), 2)
    return summary, predictions_rows


def _snapshot_trainable_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.named_parameters() if v.requires_grad}


def _restore_trainable_state(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for k, v in model.named_parameters():
            if k in state:
                v.copy_(state[k].to(v.device, v.dtype))


def build_optimizer(
    model: nn.Module,
    method: str,
    lr: float,
    weight_decay: float,
    prompt_lr: float | None = None,
) -> torch.optim.Optimizer:
    if method == "prompt_plus_lora":
        prompt_params = []
        lora_decay = []
        lora_nodecay = []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if n == "soft_prompt":
                prompt_params.append(p)
            elif p.ndim < 2 or "bias" in n or "norm" in n.lower():
                lora_nodecay.append(p)
            else:
                lora_decay.append(p)
        groups = [
            {"params": prompt_params, "lr": prompt_lr or lr, "weight_decay": 0.0},
            {"params": lora_decay, "lr": lr, "weight_decay": weight_decay},
            {"params": lora_nodecay, "lr": lr, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW([g for g in groups if g["params"]])

    decay = []
    nodecay = []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "bias" in n or "norm" in n.lower() or "prompt_encoder" in n:
            nodecay.append(p)
        else:
            decay.append(p)
    groups = [
        {"params": decay, "lr": lr, "weight_decay": weight_decay},
        {"params": nodecay, "lr": lr, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW([g for g in groups if g["params"]])


def train_one_experiment(
    exp_name: str,
    method: str,
    base_model_name: str,
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    test_id_records: list[dict[str, Any]],
    test_ood_records: list[dict[str, Any]],
    system_instruction: str,
    output_dir: Path,
    *,
    seed: int = 42,
    epochs: int = 3,
    micro_batch_size: int = 4,
    grad_accum_steps: int = 4,
    learning_rate: float = 5e-4,
    prompt_lr: float | None = None,
    warmup_ratio: float = 0.08,
    weight_decay: float = 0.01,
    max_grad_norm: float = 1.0,
    max_seq_len: int = 384,
    max_new_tokens: int = 180,
    num_threads: int = 8,
    completion_only: bool = True,
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    target_modules: list[str] | None = None,
    num_virtual_tokens: int = 20,
    init_text: str = "Extract the domain, action, priority, and params as a valid JSON object:",
    eval_gen_batch_size: int = 8,
) -> dict[str, Any]:
    """Train one controlled PEFT experiment, restore best val-loss checkpoint, evaluate ID + OOD."""
    set_seed(seed)
    exp_dir = output_dir / exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = exp_dir / "adapter"

    base_model, tokenizer = load_base_model_and_tokenizer(base_model_name, num_threads=num_threads)

    is_prompt_tuning = method == "prompt_tuning"
    is_hybrid = method == "prompt_plus_lora"

    if method == "prompt_tuning":
        peft_cfg = PromptTuningConfig(
            task_type=TaskType.CAUSAL_LM,
            prompt_tuning_init=PromptTuningInit.TEXT,
            num_virtual_tokens=num_virtual_tokens,
            prompt_tuning_init_text=init_text,
            tokenizer_name_or_path=base_model_name,
        )
        model: nn.Module = get_peft_model(base_model, peft_cfg)
    elif method == "lora":
        assert target_modules is not None
        peft_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            target_modules=target_modules,
        )
        model = get_peft_model(base_model, peft_cfg)
    elif method == "prompt_plus_lora":
        assert target_modules is not None
        peft_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            target_modules=target_modules,
        )
        lora_model = get_peft_model(base_model, peft_cfg)
        model = SoftPromptLoRAModel(lora_model, tokenizer, num_virtual_tokens, init_text)
    else:
        raise ValueError(f"Unknown method: {method}")

    trainable_p, total_p = count_params(model)
    trainable_pct = round(100.0 * trainable_p / total_p, 4)

    train_ds = ExtractionDataset(train_records, tokenizer, system_instruction, max_seq_len=max_seq_len, completion_only=completion_only)
    val_ds = ExtractionDataset(val_records, tokenizer, system_instruction, max_seq_len=max_seq_len, completion_only=True)
    collate = make_collate_fn(tokenizer.pad_token_id)

    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=micro_batch_size, shuffle=True, collate_fn=collate, generator=g)
    val_loader = DataLoader(val_ds, batch_size=micro_batch_size, shuffle=False, collate_fn=collate)

    steps_per_epoch = math.ceil(len(train_loader) / grad_accum_steps)
    total_opt_steps = steps_per_epoch * epochs
    warmup_steps = max(1, int(total_opt_steps * warmup_ratio))

    optimizer = build_optimizer(model, method, lr=learning_rate, weight_decay=weight_decay, prompt_lr=prompt_lr)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_opt_steps)

    # Evaluate Epoch 0 (before training) validation loss
    val_loss_0 = evaluate_loss(model, val_loader)
    history: list[dict[str, Any]] = [
        {"epoch": 0, "train_loss": None, "val_loss": round(val_loss_0, 5), "elapsed_sec": 0.0, "lr": learning_rate}
    ]
    step_history: list[dict[str, Any]] = []

    best_val_loss = val_loss_0
    best_epoch = 0
    best_state = _snapshot_trainable_state(model)
    peak_rss_mb = get_rss_mb()
    t_train_start = time.perf_counter()
    global_step = 0

    print(f"\n[{exp_name}] trainable={trainable_p:,} / {total_p:,} ({trainable_pct}%) | val_loss@0={val_loss_0:.4f} | opt_steps={total_opt_steps}")

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_batches = 0
        accum_loss = 0.0
        accum_count = 0

        for step_idx, batch in enumerate(train_loader, start=1):
            out = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
            )
            loss_val = float(out.loss.item())
            scaled_loss = out.loss / grad_accum_steps
            scaled_loss.backward()

            running_loss += loss_val
            n_batches += 1
            accum_loss += loss_val
            accum_count += 1

            is_step = (step_idx % grad_accum_steps == 0) or (step_idx == len(train_loader))
            if is_step:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], max_grad_norm
                ).item())
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                curr_lr = scheduler.get_last_lr()[0]
                step_history.append(
                    {
                        "step": global_step,
                        "epoch": epoch,
                        "loss": round(accum_loss / max(accum_count, 1), 5),
                        "grad_norm": round(grad_norm, 4),
                        "lr": float(f"{curr_lr:.8f}"),
                    }
                )
                if global_step == 1 or global_step % 4 == 0 or global_step == total_opt_steps:
                    print(
                        f"    step {global_step:2d}/{total_opt_steps} (ep {epoch}) "
                        f"| loss={accum_loss / max(accum_count, 1):.4f} | gnorm={grad_norm:.3f} "
                        f"| lr={curr_lr:.2e} | t={time.perf_counter()-t_train_start:.1f}s",
                        flush=True,
                    )
                accum_loss = 0.0
                accum_count = 0
                peak_rss_mb = max(peak_rss_mb, get_rss_mb())

        avg_train_loss = running_loss / max(n_batches, 1)
        val_loss = evaluate_loss(model, val_loader)
        elapsed = time.perf_counter() - t_train_start

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = _snapshot_trainable_state(model)

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_train_loss, 5),
                "val_loss": round(val_loss, 5),
                "elapsed_sec": round(elapsed, 2),
                "lr": float(f"{scheduler.get_last_lr()[0]:.8f}"),
            }
        )
        print(
            f"  [{exp_name}] epoch {epoch}/{epochs} | train_loss={avg_train_loss:.4f} "
            f"| val_loss={val_loss:.4f} | best={best_val_loss:.4f}@ep{best_epoch} "
            f"| t={elapsed:.1f}s | rss={peak_rss_mb:.0f}MB"
        )

    train_wall_sec = round(time.perf_counter() - t_train_start, 2)
    _restore_trainable_state(model, best_state)

    # Save adapter artifact
    adapter_dir.mkdir(parents=True, exist_ok=True)
    if is_hybrid:
        model.backbone.save_pretrained(adapter_dir / "lora")
        torch.save(model.soft_prompt.detach().cpu(), adapter_dir / "soft_prompt.pt")
    else:
        model.save_pretrained(adapter_dir)
    adapter_size_mb = dir_size_mb(adapter_dir)

    # Evaluate strictly on held-out test_id and test_ood (val already used for best-val-loss selection)
    id_metrics, id_preds = evaluate_generation(
        model, tokenizer, test_id_records, system_instruction,
        max_new_tokens=max_new_tokens, batch_size=eval_gen_batch_size,
        is_prompt_tuning=is_prompt_tuning, is_hybrid=is_hybrid,
    )
    ood_metrics, ood_preds = evaluate_generation(
        model, tokenizer, test_ood_records, system_instruction,
        max_new_tokens=max_new_tokens, batch_size=eval_gen_batch_size,
        is_prompt_tuning=is_prompt_tuning, is_hybrid=is_hybrid,
    )

    # Save prediction logs
    for split_label, rows in [("test_id", id_preds), ("test_ood", ood_preds)]:
        with (exp_dir / f"preds_{split_label}.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    result = {
        "exp_name": exp_name,
        "method": method,
        "config": {
            "base_model": base_model_name,
            "seed": seed,
            "epochs": epochs,
            "effective_batch_size": micro_batch_size * grad_accum_steps,
            "learning_rate": learning_rate,
            "prompt_lr": prompt_lr,
            "completion_only": completion_only,
            "lora_r": lora_r if method in ("lora", "prompt_plus_lora") else None,
            "lora_alpha": lora_alpha if method in ("lora", "prompt_plus_lora") else None,
            "lora_dropout": lora_dropout if method in ("lora", "prompt_plus_lora") else None,
            "target_modules": target_modules if method in ("lora", "prompt_plus_lora") else None,
            "num_virtual_tokens": num_virtual_tokens if method in ("prompt_tuning", "prompt_plus_lora") else None,
        },
        "efficiency": {
            "trainable_params": trainable_p,
            "total_params": total_p,
            "trainable_pct": trainable_pct,
            "adapter_size_mb": adapter_size_mb,
            "train_wall_sec": train_wall_sec,
            "peak_rss_mb": peak_rss_mb,
        },
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 5),
        "history": history,
        "step_history": step_history,
        "test_id": id_metrics,
        "test_ood": ood_metrics,
    }
    with (exp_dir / "result.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(
        f"  => [{exp_name}] TEST-ID: EM={id_metrics['exact_match_pct']}% Schema={id_metrics['schema_compliant_pct']}% F1={id_metrics['field_f1_pct']}% "
        f"| TEST-OOD: EM={ood_metrics['exact_match_pct']}% Schema={ood_metrics['schema_compliant_pct']}% F1={ood_metrics['field_f1_pct']}%"
    )
    return result


def run_prompting_baseline(
    exp_name: str,
    base_model_name: str,
    train_records: list[dict[str, Any]],
    test_id_records: list[dict[str, Any]],
    test_ood_records: list[dict[str, Any]],
    system_instruction: str,
    output_dir: Path,
    *,
    few_shot_k: int = 0,
    seed: int = 42,
    max_new_tokens: int = 180,
    num_threads: int = 8,
    eval_gen_batch_size: int = 8,
) -> dict[str, Any]:
    set_seed(seed)
    exp_dir = output_dir / exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    model, tokenizer = load_base_model_and_tokenizer(base_model_name, num_threads=num_threads)
    _, total_p = count_params(model)
    few_shot = _select_few_shot_examples(train_records, few_shot_k, seed=seed) if few_shot_k > 0 else None

    print(f"\n[{exp_name}] Evaluating prompting baseline (k={few_shot_k})...")
    id_metrics, id_preds = evaluate_generation(
        model, tokenizer, test_id_records, system_instruction,
        max_new_tokens=max_new_tokens, few_shot_examples=few_shot, batch_size=eval_gen_batch_size,
    )
    ood_metrics, ood_preds = evaluate_generation(
        model, tokenizer, test_ood_records, system_instruction,
        max_new_tokens=max_new_tokens, few_shot_examples=few_shot, batch_size=eval_gen_batch_size,
    )
    for split_label, rows in [("test_id", id_preds), ("test_ood", ood_preds)]:
        with (exp_dir / f"preds_{split_label}.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    result = {
        "exp_name": exp_name,
        "method": "zero_shot" if few_shot_k == 0 else f"few_shot_{few_shot_k}",
        "config": {"base_model": base_model_name, "few_shot_k": few_shot_k, "seed": seed},
        "efficiency": {
            "trainable_params": 0,
            "total_params": total_p,
            "trainable_pct": 0.0,
            "adapter_size_mb": 0.0,
            "train_wall_sec": 0.0,
            "peak_rss_mb": get_rss_mb(),
        },
        "best_epoch": None,
        "best_val_loss": None,
        "history": [],
        "step_history": [],
        "test_id": id_metrics,
        "test_ood": ood_metrics,
    }
    with (exp_dir / "result.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(
        f"  => [{exp_name}] TEST-ID: EM={id_metrics['exact_match_pct']}% Schema={id_metrics['schema_compliant_pct']}% F1={id_metrics['field_f1_pct']}% "
        f"| TEST-OOD: EM={ood_metrics['exact_match_pct']}% Schema={ood_metrics['schema_compliant_pct']}% F1={ood_metrics['field_f1_pct']}%"
    )
    return result

