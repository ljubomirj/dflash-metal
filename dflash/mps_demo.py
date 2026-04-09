import argparse

from .runtime import ChatRuntime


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
    runtime = ChatRuntime(
        args.model,
        args.draft_model,
        attn_implementation=args.attn_implementation,
    )
    result = runtime.generate(
        [{"role": "user", "content": args.prompt}],
        mode="dflash",
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
    )
    print(f"device={runtime.device} dtype={runtime.dtype}")
    print(f"target={args.model}")
    print(f"draft={args.draft_model}")
    print(result.text)


if __name__ == "__main__":
    main()
