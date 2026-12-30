r"""Interactive CLI demo for the trained Prompt Tuning + LoRA adapter (SmolLM2-135M).

Usage:
  Interactive mode:
    .\.venv\Scripts\python.exe demo.py

  Single-prompt mode:
    .\.venv\Scripts\python.exe demo.py --prompt "Book a flight from Seattle to Tokyo on 2027-05-10 for 2 travelers in business class, urgent!"
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from peft import PeftModel

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.data_gen import SCHEMA, SYSTEM_INSTRUCTION, validate_against_schema
from src.engine import SoftPromptLoRAModel, load_base_model_and_tokenizer
from src.metrics import extract_first_json_object, format_prompt_for_model

DEFAULT_ADAPTER = ROOT / "outputs" / "05_prompt_plus_lora" / "adapter"
MODEL_NAME = "HuggingFaceTB/SmolLM2-135M"


def load_hybrid_model(adapter_dir: Path = DEFAULT_ADAPTER, num_threads: int = 12):
    t0 = time.perf_counter()
    base, tokenizer = load_base_model_and_tokenizer(MODEL_NAME, num_threads=num_threads)
    lora_model = PeftModel.from_pretrained(base, str(adapter_dir / "lora"))
    soft_prompt = torch.load(adapter_dir / "soft_prompt.pt", map_location="cpu", weights_only=True)
    num_virtual_tokens = int(soft_prompt.shape[0])

    hybrid = SoftPromptLoRAModel(lora_model, tokenizer, num_virtual_tokens=num_virtual_tokens, init_text="init")
    with torch.no_grad():
        hybrid.soft_prompt.copy_(soft_prompt.to(hybrid.soft_prompt.dtype))
    hybrid.eval()
    hybrid.backbone.config.use_cache = True
    print(f"Loaded Prompt+LoRA ({num_virtual_tokens} soft tokens + r=8 LoRA) in {time.perf_counter() - t0:.1f}s")
    return hybrid, tokenizer


@torch.no_grad()
def predict(model: SoftPromptLoRAModel, tokenizer, user_prompt: str, max_new_tokens: int = 130) -> tuple[str, float]:
    formatted = format_prompt_for_model(user_prompt, SYSTEM_INSTRUCTION)
    enc = tokenizer(formatted, return_tensors="pt", add_special_tokens=False)
    t0 = time.perf_counter()
    gen_ids = model.generate_from_ids(
        input_ids=enc["input_ids"],
        attention_mask=enc["attention_mask"],
        max_new_tokens=max_new_tokens,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    elapsed = time.perf_counter() - t0
    return tokenizer.decode(gen_ids[0], skip_special_tokens=True).strip(), elapsed


def display_result(raw_text: str, elapsed: float) -> None:
    obj, raw_valid, ext_valid = extract_first_json_object(raw_text)
    print(f"\nLatency: {elapsed:.2f}s | Valid JSON: {'YES' if ext_valid else 'NO'} (raw={raw_valid})")
    if obj is not None:
        ok, err = validate_against_schema(obj, SCHEMA)
        print(f"Schema compliant: {'YES' if ok else f'NO ({err})'}")
        print(json.dumps(obj, indent=2, ensure_ascii=False))
    else:
        print("Raw output:", raw_text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Try your fine-tuned Prompt+LoRA SmolLM2-135M model!")
    parser.add_argument("--prompt", type=str, default=None, help="Run once on this prompt and exit.")
    parser.add_argument("--adapter", type=str, default=str(DEFAULT_ADAPTER))
    parser.add_argument("--max-new-tokens", type=int, default=130)
    args = parser.parse_args()

    model, tokenizer = load_hybrid_model(Path(args.adapter))

    if args.prompt is not None:
        print(f"\nPrompt: {args.prompt}")
        raw, dt = predict(model, tokenizer, args.prompt, max_new_tokens=args.max_new_tokens)
        display_result(raw, dt)
        return

    print("\nType any request (calendar, IT support, e-commerce, travel, smart home, data reporting).")
    print("Type 'quit' or 'exit' to stop.\n")
    while True:
        try:
            text = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not text:
            continue
        if text.lower() in {"quit", "exit", "q"}:
            print("Bye!")
            break
        raw, dt = predict(model, tokenizer, text, max_new_tokens=args.max_new_tokens)
        display_result(raw, dt)
        print()


if __name__ == "__main__":
    main()
