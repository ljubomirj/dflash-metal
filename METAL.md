# DFlash On Apple Silicon

This fork targets a narrow first milestone:

- use the existing Transformers backend
- run on Apple Silicon through PyTorch MPS
- validate a dense 8B model before attempting broader serving integration

What this fork does not try to solve yet:

- `vllm` integration for `method=dflash`
- `sglang` integration
- MLX-native execution

Those paths need upstream runtime work. The local proof-of-concept focuses on the part that is already mostly ordinary PyTorch code: the draft model and `spec_generate` loop.

## Stable Environment

Use the clean Metal-backed environment:

```bash
source ~/python3-venv/torch313-metal/bin/activate
```

Install the fork:

```bash
uv pip install -e .
```

## Run The 8B MPS Demo

```bash
python -m dflash.mps_demo \
  --model Qwen/Qwen3-8B \
  --draft-model z-lab/Qwen3-8B-DFlash-b16 \
  --max-new-tokens 64
```

Notes:

- The demo forces an MPS-friendly path with `dtype=float16`.
- `--attn-implementation eager` is the default because it is the safest starting point on MPS.
- `PYTORCH_ENABLE_MPS_FALLBACK=1` is enabled automatically to tolerate unsupported ops.

## Terminal Chat

```bash
python -m dflash.chat \
  --model Qwen/Qwen3-8B \
  --draft-model z-lab/Qwen3-8B-DFlash-b16 \
  --mode compare
```

Useful commands inside the chat loop:

- `/mode ar`
- `/mode dflash`
- `/mode compare`
- `/reset`
- `/quit`

## Local Web UI

```bash
python -m dflash.web \
  --model Qwen/Qwen3-8B \
  --draft-model z-lab/Qwen3-8B-DFlash-b16 \
  --port 8001
```

Open `http://127.0.0.1:8001`.

The web UI exposes the same three modes and reports timing stats so you can compare plain autoregressive decoding against DFlash on the same prompt.
