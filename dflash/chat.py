from __future__ import annotations

import argparse

from .runtime import ChatRuntime


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Terminal chat for DFlash on Apple Silicon.")
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--draft-model", default="z-lab/Qwen3-8B-DFlash-b16")
    parser.add_argument("--mode", choices=["ar", "dflash", "compare"], default="dflash")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    parser.add_argument("--attn-implementation", choices=["eager", "sdpa"], default="eager")
    return parser.parse_args()


def print_stats(prefix: str, stats) -> None:
    print(
        f"{prefix}: prompt={stats.prompt_tokens} completion={stats.completion_tokens} "
        f"latency={stats.total_latency_s:.2f}s ttft={stats.ttft_s:.2f}s "
        f"tok/s={stats.tokens_per_s:.2f}"
    )
    if stats.acceptance_mean is not None:
        print(f"{prefix}: acceptance_mean={stats.acceptance_mean:.2f}")


def main() -> None:
    args = parse_args()
    runtime = ChatRuntime(
        args.model,
        args.draft_model,
        device_name=args.device,
        dtype_name=args.dtype,
        attn_implementation=args.attn_implementation,
    )

    messages: list[dict[str, str]] = []
    mode = args.mode

    print("Commands: /quit, /reset, /mode ar, /mode dflash, /mode compare")
    while True:
        try:
            user_text = input("\nuser> ").strip()
        except EOFError:
            print()
            break

        if not user_text:
            continue
        if user_text == "/quit":
            break
        if user_text == "/reset":
            messages = []
            print("conversation reset")
            continue
        if user_text.startswith("/mode "):
            mode = user_text.split(maxsplit=1)[1].strip()
            if mode not in {"ar", "dflash", "compare"}:
                print(f"unsupported mode: {mode}")
                mode = args.mode
            else:
                print(f"mode={mode}")
            continue

        messages.append({"role": "user", "content": user_text})

        if mode == "compare":
            results = runtime.compare(
                messages,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
            )
            answer = results["dflash"].text
            print(f"\nassistant> {answer}")
            print_stats("ar", results["ar"].stats)
            print_stats("dflash", results["dflash"].stats)
        else:
            result = runtime.generate(
                messages,
                mode=mode,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
            )
            answer = result.text
            print(f"\nassistant> {answer}")
            print_stats(mode, result.stats)

        messages.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
