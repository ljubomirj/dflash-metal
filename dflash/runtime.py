from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from .model import DFlashDraftModel, extract_context_feature, sample


@dataclass
class GenerationStats:
    mode: str
    prompt_tokens: int
    completion_tokens: int
    total_latency_s: float
    ttft_s: float
    tokens_per_s: float
    acceptance_mean: float | None = None
    acceptance_lengths: list[int] | None = None


@dataclass
class GenerationResult:
    text: str
    stats: GenerationStats


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _resolve_dtype(dtype_name: str) -> torch.dtype:
    if dtype_name == "float16":
        return torch.float16
    if dtype_name == "bfloat16":
        return torch.bfloat16
    raise ValueError(f"Unsupported dtype '{dtype_name}'")


class ChatRuntime:
    def __init__(
        self,
        model_name: str,
        draft_model_name: str | None,
        *,
        device_name: str = "mps",
        dtype_name: str = "float16",
        attn_implementation: str = "eager",
        trust_remote_code: bool = True,
    ) -> None:
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

        if device_name == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS is not available in the current PyTorch environment.")

        self.model_name = model_name
        self.draft_model_name = draft_model_name
        self.device = torch.device(device_name)
        self.dtype = _resolve_dtype(dtype_name)
        self.attn_implementation = attn_implementation
        self.trust_remote_code = trust_remote_code

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=trust_remote_code,
        )
        self.target = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=self.dtype,
            attn_implementation=attn_implementation,
            low_cpu_mem_usage=True,
            trust_remote_code=trust_remote_code,
        ).to(self.device).eval()
        self.draft = None
        if draft_model_name is not None:
            self.draft = DFlashDraftModel.from_pretrained(
                draft_model_name,
                dtype=self.dtype,
                attn_implementation=attn_implementation,
                low_cpu_mem_usage=True,
            ).to(self.device).eval()

    def build_input_ids(self, messages: list[dict[str, str]]) -> torch.Tensor:
        return self.tokenizer.apply_chat_template(
            messages,
            return_tensors="pt",
            add_generation_prompt=True,
            enable_thinking=False,
        ).to(self.device)

    def stop_token_ids(self) -> list[int] | None:
        if self.tokenizer.eos_token_id is None:
            return None
        return [self.tokenizer.eos_token_id]

    def decode_completion(self, output_ids: torch.Tensor, prompt_tokens: int) -> str:
        generated_ids = output_ids[0, prompt_tokens:]
        return self.tokenizer.decode(generated_ids, skip_special_tokens=True)

    @torch.inference_mode()
    def generate_ar(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int,
        temperature: float,
    ) -> GenerationResult:
        input_ids = self.build_input_ids(messages)
        stop_token_ids = self.stop_token_ids()
        prompt_tokens = int(input_ids.shape[1])
        output_ids = input_ids.clone()

        past_key_values = DynamicCache()

        _sync_device(self.device)
        total_start = time.perf_counter()
        prefill = self.target(
            input_ids,
            past_key_values=past_key_values,
            use_cache=True,
            logits_to_keep=1,
        )
        next_token = sample(prefill.logits, temperature)
        output_ids = torch.cat([output_ids, next_token], dim=1)
        _sync_device(self.device)
        ttft_s = time.perf_counter() - total_start

        while output_ids.shape[1] < prompt_tokens + max_new_tokens:
            token_value = int(next_token[0, 0].item())
            if stop_token_ids is not None and token_value in stop_token_ids:
                break

            step = self.target(
                next_token,
                past_key_values=past_key_values,
                use_cache=True,
                logits_to_keep=1,
            )
            next_token = sample(step.logits, temperature)
            output_ids = torch.cat([output_ids, next_token], dim=1)

        _sync_device(self.device)
        total_latency_s = time.perf_counter() - total_start
        completion_tokens = int(output_ids.shape[1] - prompt_tokens)
        tokens_per_s = completion_tokens / max(total_latency_s, 1e-6)

        return GenerationResult(
            text=self.decode_completion(output_ids, prompt_tokens),
            stats=GenerationStats(
                mode="ar",
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_latency_s=total_latency_s,
                ttft_s=ttft_s,
                tokens_per_s=tokens_per_s,
            ),
        )

    @torch.inference_mode()
    def generate_dflash(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int,
        temperature: float,
    ) -> GenerationResult:
        if self.draft is None:
            raise RuntimeError("DFlash generation requested without a draft model.")

        input_ids = self.build_input_ids(messages)
        stop_token_ids = self.stop_token_ids()
        prompt_tokens = int(input_ids.shape[1])
        max_length = prompt_tokens + max_new_tokens
        block_size = self.draft.block_size

        output_ids = torch.full(
            (1, max_length + block_size),
            self.draft.mask_token_id,
            dtype=torch.long,
            device=self.device,
        )
        position_ids = torch.arange(output_ids.shape[1], device=self.device).unsqueeze(0)
        past_key_values_target = DynamicCache()
        past_key_values_draft = DynamicCache()

        _sync_device(self.device)
        total_start = time.perf_counter()
        prefill = self.target(
            input_ids,
            position_ids=position_ids[:, :prompt_tokens],
            past_key_values=past_key_values_target,
            use_cache=True,
            logits_to_keep=1,
            output_hidden_states=True,
        )
        output_ids[:, :prompt_tokens] = input_ids
        output_ids[:, prompt_tokens : prompt_tokens + 1] = sample(prefill.logits, temperature)
        target_hidden = extract_context_feature(prefill.hidden_states, self.draft.target_layer_ids)
        _sync_device(self.device)
        ttft_s = time.perf_counter() - total_start

        start = prompt_tokens
        acceptance_lengths: list[int] = []

        while start < max_length:
            block_output_ids = output_ids[:, start : start + block_size].clone()
            block_position_ids = position_ids[:, start : start + block_size]
            noise_embedding = self.target.model.embed_tokens(block_output_ids)
            draft_logits = self.target.lm_head(
                self.draft(
                    target_hidden=target_hidden,
                    noise_embedding=noise_embedding,
                    position_ids=position_ids[:, past_key_values_draft.get_seq_length() : start + block_size],
                    past_key_values=past_key_values_draft,
                    use_cache=True,
                    is_causal=False,
                )[:, -block_size + 1 :, :]
            )
            past_key_values_draft.crop(start)
            block_output_ids[:, 1:] = sample(draft_logits, temperature)

            verified = self.target(
                block_output_ids,
                position_ids=block_position_ids,
                past_key_values=past_key_values_target,
                use_cache=True,
                output_hidden_states=True,
            )

            posterior = sample(verified.logits, temperature)
            acceptance_length = (
                (block_output_ids[:, 1:] == posterior[:, :-1]).cumprod(dim=1).sum(dim=1)[0].item()
            )
            output_ids[:, start : start + acceptance_length + 1] = block_output_ids[:, : acceptance_length + 1]
            output_ids[:, start + acceptance_length + 1] = posterior[:, acceptance_length]

            accepted = acceptance_length + 1
            acceptance_lengths.append(accepted)
            start += accepted
            past_key_values_target.crop(start)
            target_hidden = extract_context_feature(
                verified.hidden_states,
                self.draft.target_layer_ids,
            )[:, :accepted, :]

            if stop_token_ids is not None and any(
                stop_token_id in output_ids[:, prompt_tokens:] for stop_token_id in stop_token_ids
            ):
                break

        output_ids = output_ids[:, :max_length]
        output_ids = output_ids[:, output_ids[0] != self.draft.mask_token_id]
        if stop_token_ids is not None:
            stop_tokens = torch.tensor(stop_token_ids, device=output_ids.device)
            stop_indices = torch.isin(output_ids[0][prompt_tokens:], stop_tokens).nonzero(as_tuple=True)[0]
            if stop_indices.numel() > 0:
                output_ids = output_ids[:, : prompt_tokens + stop_indices[0] + 1]

        _sync_device(self.device)
        total_latency_s = time.perf_counter() - total_start
        completion_tokens = int(output_ids.shape[1] - prompt_tokens)
        tokens_per_s = completion_tokens / max(total_latency_s, 1e-6)
        acceptance_mean = None
        if acceptance_lengths:
            acceptance_mean = sum(acceptance_lengths) / len(acceptance_lengths)

        return GenerationResult(
            text=self.decode_completion(output_ids, prompt_tokens),
            stats=GenerationStats(
                mode="dflash",
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_latency_s=total_latency_s,
                ttft_s=ttft_s,
                tokens_per_s=tokens_per_s,
                acceptance_mean=acceptance_mean,
                acceptance_lengths=acceptance_lengths,
            ),
        )

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        mode: str,
        max_new_tokens: int,
        temperature: float,
    ) -> GenerationResult:
        if mode == "ar":
            return self.generate_ar(messages, max_new_tokens=max_new_tokens, temperature=temperature)
        if mode == "dflash":
            return self.generate_dflash(messages, max_new_tokens=max_new_tokens, temperature=temperature)
        raise ValueError(f"Unsupported mode '{mode}'")

    def compare(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int,
        temperature: float,
    ) -> dict[str, GenerationResult]:
        return {
            "ar": self.generate_ar(messages, max_new_tokens=max_new_tokens, temperature=temperature),
            "dflash": self.generate_dflash(messages, max_new_tokens=max_new_tokens, temperature=temperature),
        }


def stats_to_dict(stats: GenerationStats) -> dict[str, Any]:
    return {
        "mode": stats.mode,
        "prompt_tokens": stats.prompt_tokens,
        "completion_tokens": stats.completion_tokens,
        "total_latency_s": stats.total_latency_s,
        "ttft_s": stats.ttft_s,
        "tokens_per_s": stats.tokens_per_s,
        "acceptance_mean": stats.acceptance_mean,
        "acceptance_lengths": stats.acceptance_lengths,
    }
