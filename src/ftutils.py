"""Small shared helpers for the learn-fine-tuning notebooks.

Kept deliberately tiny: every notebook should still be readable on its own.
"""
import os
import random
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent

# One place to change models / paths / sizes for the whole series.
CONFIG = {
    "small_model": "Qwen/Qwen2.5-0.5B-Instruct",   # fast experiments (notebooks 01-03)
    "main_model": "Qwen/Qwen2.5-1.5B-Instruct",    # the model we fine-tune (05-08)
    "dataset": "HuggingFaceH4/no_robots",
    "max_length": 1024,        # tokens per training example
    "n_train": 2500,           # subset size keeps a run around 30 min on an RTX 3050 6GB
    "n_eval": 200,
    "seed": 42,
    "data_dir": ROOT / "outputs" / "data",
    "adapter_dir": ROOT / "outputs" / "qwen-sft-lora",
    "merged_dir": ROOT / "outputs" / "qwen-sft-merged",
    "gguf_dir": ROOT / "outputs" / "gguf",
    "unsloth_dir": ROOT / "outputs" / "qwen-sft-lora-unsloth",
}

# Set FT_SMOKE=1 to run every notebook in a tiny "does it work?" mode.
SMOKE = os.environ.get("FT_SMOKE", "0") == "1"


def seed_everything(seed: int = CONFIG["seed"]) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_dtype() -> torch.dtype:
    """bf16 if the GPU really supports it (Ampere+ does), otherwise fp16."""
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def print_vram(tag: str = "") -> dict:
    """Print and return current / peak / reserved GPU memory in GB."""
    if not torch.cuda.is_available():
        print(f"[{tag}] no CUDA device")
        return {}
    gb = 1024**3
    stats = {
        "allocated_gb": torch.cuda.memory_allocated() / gb,
        "peak_gb": torch.cuda.max_memory_allocated() / gb,
        "reserved_gb": torch.cuda.memory_reserved() / gb,
        "total_gb": torch.cuda.get_device_properties(0).total_memory / gb,
    }
    print(
        f"[{tag}] allocated {stats['allocated_gb']:.2f} GB | peak {stats['peak_gb']:.2f} GB"
        f" | reserved {stats['reserved_gb']:.2f} GB | total {stats['total_gb']:.2f} GB"
    )
    return stats


def free_gpu() -> None:
    """Release GPU memory after you `del` your model/optimizer variables.

    Usage:  del model, trainer;  free_gpu()
    (A function can't delete *your* variables, so the `del` must happen in the notebook.)
    """
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def count_trainable(model) -> tuple[int, int]:
    """Return (trainable, total) parameter counts and print the ratio."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable: {trainable:,} / total: {total:,} ({100 * trainable / total:.3f}%)")
    return trainable, total


@torch.no_grad()
def chat(model, tokenizer, messages, max_new_tokens: int = 200, **gen_kwargs) -> str:
    """Generate one assistant reply for a list of {role, content} messages."""
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(model.device)
    gen_kwargs.setdefault("do_sample", False)
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        **gen_kwargs,
    )
    return tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
