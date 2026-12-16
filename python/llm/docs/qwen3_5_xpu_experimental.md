# Experimental Qwen3.5 support on Intel XPU

> **Experimental compatibility path — not a supported release.** This setup
> isolates the newer Hugging Face Transformers dependency from the existing
> IPEX-LLM dependency sets. It does not claim that Qwen3.5 generation or
> IPEX-LLM low-bit conversion has passed end-to-end validation.

## Why a separate environment is required

The standard IPEX-LLM Python installation pins Transformers 4.37.0 and
Tokenizers 0.15.2. Those versions predate Qwen3.5. The experimental
`xpu-2-6-qwen3-5` extra retains the repository's existing PyTorch 2.6 XPU
runtime while selecting Transformers 5.27.1, Tokenizers 0.23.x, and a newer
Accelerate.

Do not install `xpu-2-6-qwen3-5` together with `xpu-2-6`: each extra defines
a different Transformers/Tokenizers/Accelerate set. The legacy `xpu`,
`xpu-2-1`, `xpu-2-6`, and `xpu-2-6-arl` extras are otherwise unchanged.

## Install in a clean Python 3.11 environment

From the repository root:

```bash
python3.11 -m venv .venv-qwen35
source .venv-qwen35/bin/activate
python -m pip install --upgrade pip setuptools wheel

cd python/llm
python -m pip install -e ".[xpu-2-6-qwen3-5]" \
  --extra-index-url https://pytorch-extension.intel.com/release-whl/stable/xpu/us/
```

Use the same Intel GPU driver and oneAPI/runtime prerequisites required by the
existing IPEX-LLM PyTorch 2.6 XPU installation guide. Do not replace the XPU
PyTorch wheel with a CPU or CUDA build.

## Verify the environment

```bash
python - <<'PY'
import torch
import transformers
import tokenizers
import accelerate

print("torch:", torch.__version__)
print("transformers:", transformers.__version__)
print("tokenizers:", tokenizers.__version__)
print("accelerate:", accelerate.__version__)
print("xpu available:", hasattr(torch, "xpu") and torch.xpu.is_available())
if hasattr(torch, "xpu") and torch.xpu.is_available():
    print("xpu device:", torch.xpu.get_device_name(0))
PY
```

Confirm that Transformers reports 5.27.1 and that PyTorch detects the Intel
XPU before attempting model loading.

## Initial model-loading smoke test

Start with a small dense checkpoint such as `Qwen/Qwen3.5-2B`. Keep this
first test in the Hugging Face model implementation; do not enable custom
IPEX-LLM attention, DeltaNet, or cache replacements.

```bash
python - <<'PY'
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "Qwen/Qwen3.5-2B"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
    trust_remote_code=False,
)
print("loaded:", type(model).__name__)
print("model type:", model.config.model_type)
print("xpu available:", torch.xpu.is_available())
PY
```

This smoke test intentionally validates Hugging Face model loading only. It
does not establish that IPEX-LLM low-bit conversion or XPU generation works.

## Validation still required before calling this supported

1. Load a dense Qwen3.5 text model and generate tokens on XPU.
2. Run the same prompt without IPEX-LLM conversion as a reference.
3. Apply IPEX-LLM generic low-bit Linear conversion and repeat generation.
4. Compare output shape, finite values, and greedy token output against the
   unconverted reference within an explicitly documented tolerance.
5. Repeat with a Qwen3.5-MoE checkpoint and verify routed/shared expert
   modules are not incorrectly rewritten.
6. Exercise prefill, single-token decode, multi-turn cache reuse, and a
   context longer than the initial prompt.
7. Only after those tests pass, consider Intel-specific DeltaNet and hybrid
   cache optimizations.

Qwen3.5 uses a hybrid stack of Gated DeltaNet and full attention. Its composite
configs use model types `qwen3_5` and `qwen3_5_moe`; text-only causal-LM configs
use `qwen3_5_text` and `qwen3_5_moe_text`. Its recurrent convolution state and
attention cache must remain intact. The current IPEX-LLM compatibility guard
skips the legacy Qwen3 QKV merge for all four types and does not patch Qwen3.5
attention, DeltaNet, cache, or MoE forwards.

## Current status

The dependency extra and compatibility guard are scaffolding for validation.
No end-to-end Qwen3.5/XPU inference test is claimed to have passed yet.
