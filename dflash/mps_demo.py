import argparse
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .model import DFlashDraftModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a DFlash Transformers proof-of-concept on Apple Silicon via MPS."
    )
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--draft-model", default="z-lab/Qwen3-8B-DFlash-b16")
    parser.add_argument(
        "--prompt",
        default="How many positive whole-number divisors does 196 have?",
    )
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--attn-implementation",
        default="eager",
        choices=["eager", "sdpa"],
        help="MPS-safe default is eager. Try sdpa later if eager works.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is not available in the current PyTorch environment.")

    device = torch.device("mps")
    dtype = torch.float16

    print(f"device={device} dtype={dtype}")
    print(f"target={args.model}")
    print(f"draft={args.draft_model}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    target = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=dtype,
        attn_implementation=args.attn_implementation,
        low_cpu_mem_usage=True,
    ).to(device).eval()
    draft = DFlashDraftModel.from_pretrained(
        args.draft_model,
        dtype=dtype,
        attn_implementation=args.attn_implementation,
        low_cpu_mem_usage=True,
    ).to(device).eval()

    messages = [{"role": "user", "content": args.prompt}]
    input_ids = tokenizer.apply_chat_template(
        messages,
        return_tensors="pt",
        add_generation_prompt=True,
        enable_thinking=False,
    ).to(device)

    stop_token_ids = []
    if tokenizer.eos_token_id is not None:
        stop_token_ids.append(tokenizer.eos_token_id)

    with torch.inference_mode():
        output = draft.spec_generate(
            target=target,
            input_ids=input_ids,
            max_new_tokens=args.max_new_tokens,
            stop_token_ids=stop_token_ids or None,
            temperature=args.temperature,
        )

    print(tokenizer.decode(output[0], skip_special_tokens=False))


if __name__ == "__main__":
    main()
