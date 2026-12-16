# learn-fine-tuning

A hands-on Jupyter notebook series that fine-tunes a small chat LLM (**Qwen2.5-1.5B-Instruct**) with **QLoRA** on a
**6 GB laptop GPU** (RTX 3050). It explains each idea before you use it. At the end you export the model to GGUF and chat with it in Ollama or LM Studio.

## Learning path

| # | Notebook | What you learn | Time |
|---|----------|----------------|------|
| 00 | `00_setup_and_gpu_check` | GPU check, matmul speed, **VRAM budget math** | 5 min |
| 01 | `01_tokens_and_chat_templates` | tokens, chat templates, **loss masking** | 15 min |
| 02 | `02_lora_from_scratch` | write **LoRA by hand**, check it against `peft` | 20 min |
| 03 | `03_quantization_and_memory` | **4-bit NF4**, gradient checkpointing, paged optimizers | 15 min |
| 04 | `04_dataset_prep` | inspect, filter, format `no_robots` → prompt/completion | 10 min |
| 05 | `05_qlora_sft_trl` | **the training run** (transformers + peft + trl) | ~40 min |
| 06 | `06_evaluate_and_compare` | perplexity, base vs fine-tuned side by side | 10 min |
| 07 | `07_merge_and_export_gguf` | merge adapter, llama.cpp → **GGUF Q4_K_M**, Ollama / LM Studio | 15 min |
| 08 | `08_unsloth_rerun` | the same run with **Unsloth**; compare speed and VRAM | ~25 min |

Run them in order: 05 needs the data from 04, and 06–07 need the adapter from 05.

## Setup

```bash
uv sync                                   # Python 3.12 venv with torch, transformers, peft, trl, bitsandbytes, jupyter
uv run python -m ipykernel install --user --name learn-ft --display-name "Python (learn-ft)"
uv run jupyter lab                        # open notebooks/ and pick the "Python (learn-ft)" kernel
```

Only needed for notebook 08: `uv sync --extra unsloth`. To build the GGUF in notebook 07 you need `git` and `cmake`.

### Quick "does everything work?" run

Each notebook reads `FT_SMOKE=1` and switches to tiny sizes (a few training steps, a few examples):

```bash
for nb in notebooks/0*.ipynb; do
  FT_SMOKE=1 uv run jupyter nbconvert --to notebook --execute "$nb" --output-dir /tmp/smoke || break
done
```

Smoke-mode outputs (adapter, data) overwrite the real ones in `outputs/`, so re-run 04 → 05 without `FT_SMOKE` afterwards.

## Project layout

```
src/ftutils.py   shared helpers + CONFIG (model names, paths, sizes); change models here
notebooks/       the series
outputs/         data, adapters, merged model, GGUF files (git-ignored)
llama.cpp/       cloned by notebook 07 (git-ignored)
```

## VRAM cheat sheet (P = number of parameters)

| Method | Rough memory | 1.5B model |
|--------|--------------|-----------|
| Full fine-tune, fp16 + Adam | ~16 bytes × P + activations | ~24 GB ❌ |
| LoRA, 16-bit base | ~2 bytes × P + activations | ~4.5 GB ⚠️ |
| **QLoRA, 4-bit base** | ~0.6 bytes × P + activations | **~2.5–4 GB ✅** |

If you run out of memory, try these in order: lower `max_length`, keep batch size 1 and raise gradient accumulation, turn on
gradient checkpointing, use a smaller `r`, use a smaller model.

## Glossary

- **SFT**: supervised fine-tuning. Train on (prompt → ideal response) pairs.
- **LoRA**: freeze `W` and learn a low-rank update `(α/r)·B·A`. Only A and B train.
- **QLoRA**: LoRA on top of a base model stored in 4-bit NF4.
- **NF4**: 4-bit "normal float" quantization, with blockwise scales.
- **Gradient accumulation**: add up gradients over several small batches, then take one optimizer step.
- **Gradient checkpointing**: recompute activations during the backward pass instead of storing them.
- **Completion-only loss**: prompt tokens get label -100, so the model learns only from replies.
- **Perplexity**: `exp(loss)`. Lower is better.
- **GGUF**: llama.cpp's single-file model format. **Q4_K_M** is a popular 4-bit GGUF quantization.
