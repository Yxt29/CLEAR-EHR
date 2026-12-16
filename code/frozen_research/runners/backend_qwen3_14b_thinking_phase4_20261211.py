#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Qwen3-14B-AWQ backend with thinking mode enabled (Phase 4 post-hoc).

Differences from the frozen backend ``backend_qwen3_14b_v4_20261105.py``:

* ``enable_thinking=True`` in the chat template;
* ``max_new_tokens=16384``;
* the `` thinking...`` block is stripped before the frozen balanced
  JSON extractor is applied, and the stripped answer is what downstream frozen
  helpers (planner loop, gate/fallback, evaluator) see as ``raw``.

Everything else is identical: greedy decoding, no retry, no repair,
``torch.manual_seed(0)``, first-balanced-object extraction, and the same model
ID/weights.  The full thinking text is not stored; only hashes and lengths are
kept in the per-call statistics.

Post-hoc diagnostic only.  No clinical claim.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import torch

from prompt_schema_v4_20261105 import PROMPT_VERSION, extract_json

MODEL_ID = "Qwen/Qwen3-14B-AWQ"
MODEL_DIR = "/dev/shm/qwen3_14b_awq_phase4_20261211"
MAX_NEW_TOKENS = 16384
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"


def split_thinking(text: str) -> tuple[str, str, bool, bool]:
    """Return ``(thinking, answer, thinking_present, thinking_closed)``.

    Qwen3 emits ``thinking...`` before the answer.  If the model hits the
    output cap inside the thinking block, there is no answer and we must not
    hand braces from the thinking text to the JSON extractor.
    """
    if not isinstance(text, str):
        return "", "", False, False
    close = text.rfind(THINK_CLOSE)
    if close >= 0:
        thinking = text[:close]
        answer = text[close + len(THINK_CLOSE):]
        return thinking, answer, True, True
    if THINK_OPEN in text:
        return text, "", True, False
    return "", text, False, False


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


class QwenThinkingBackend:
    def __init__(self, model_dir=MODEL_DIR, max_new_tokens=MAX_NEW_TOKENS):
        self.model_dir = model_dir
        self.max_new_tokens = int(max_new_tokens)
        self.tokenizer = None
        self.model = None
        self.load_seconds = None
        self.calls: list[dict] = []

    # -- lifecycle ---------------------------------------------------------
    def load(self):
        if self.model is not None:
            return self
        from transformers import AutoModelForCausalLM, AutoTokenizer

        started = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_dir, trust_remote_code=False)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_dir, dtype=torch.float16, device_map="auto",
            trust_remote_code=False, low_cpu_mem_usage=True)
        self.model.eval()
        self.load_seconds = time.perf_counter() - started
        return self

    def describe(self):
        import transformers

        return {
            "model_id": MODEL_ID,
            "model_dir": self.model_dir,
            "prompt_version": PROMPT_VERSION,
            "thinking_mode": True,
            "dtype": "float16",
            "quantization": "AWQ 4-bit",
            "decoding": "greedy",
            "max_new_tokens": self.max_new_tokens,
            "transformers": transformers.__version__,
            "torch": torch.__version__,
            "cuda_device": (torch.cuda.get_device_name(0)
                            if torch.cuda.is_available() else None),
            "load_seconds": self.load_seconds,
        }

    # -- generation --------------------------------------------------------
    def _encode(self, messages):
        encoded = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            enable_thinking=True, return_tensors="pt", return_dict=True,
        )
        return {key: value.to("cuda:0") for key, value in encoded.items()
                if key in ("input_ids", "attention_mask")}

    def reset_calls(self):
        self.calls = []

    def episode_summary(self):
        calls = list(self.calls)
        return {
            "n_model_calls": len(calls),
            "generated_tokens_total": sum(c["generated_tokens"] for c in calls),
            "prompt_tokens_total": sum(c["prompt_tokens"] for c in calls),
            "generation_seconds_total": round(
                sum(c["latency_seconds"] for c in calls), 3),
            "output_cap_hits": sum(1 for c in calls if c["hit_output_cap"]),
            "thinking_present_calls": sum(
                1 for c in calls if c["thinking_present"]),
            "thinking_unclosed_calls": sum(
                1 for c in calls
                if c["thinking_present"] and not c["thinking_closed"]),
            "calls": calls,
        }

    def generate(self, messages):
        self.load()
        started = time.perf_counter()
        inputs = self._encode(messages)
        prompt_tokens = int(inputs["input_ids"].shape[1])
        torch.manual_seed(0)
        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                num_beams=1,
                repetition_penalty=1.0,
                use_cache=True,
                pad_token_id=(self.tokenizer.pad_token_id
                              or self.tokenizer.eos_token_id),
            )
        generated = output[0, inputs["input_ids"].shape[1]:]
        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        generated_tokens = int(generated.shape[0])
        hit_cap = generated_tokens >= self.max_new_tokens
        thinking, answer, thinking_present, thinking_closed = split_thinking(text)
        obj = extract_json(answer)
        error = None
        if obj is None:
            error = "hit_output_cap" if hit_cap else "parse_failure"
        latency = time.perf_counter() - started
        stat = {
            "call_index": len(self.calls) + 1,
            "prompt_tokens": prompt_tokens,
            "generated_tokens": generated_tokens,
            "hit_output_cap": hit_cap,
            "thinking_present": thinking_present,
            "thinking_closed": thinking_closed,
            "thinking_chars": len(thinking),
            "thinking_sha256": _sha256_text(thinking) if thinking else None,
            "answer_chars": len(answer),
            "answer_sha256": _sha256_text(answer),
            "parse_ok": obj is not None,
            "latency_seconds": round(latency, 3),
        }
        self.calls.append(stat)
        return {
            "obj": obj,
            "raw": answer,
            "error": error,
            "prompt_tokens": prompt_tokens,
            "generated_tokens": generated_tokens,
            "hit_output_cap": hit_cap,
            "latency_seconds": latency,
            "thinking_present": thinking_present,
            "thinking_closed": thinking_closed,
        }

    def warmup(self):
        """One short synthetic generation; no patient data, excluded from case stats."""
        self.load()
        messages = [
            {"role": "system", "content": "You are a test harness. Reply with {}."},
            {"role": "user", "content": "Return an empty JSON object. TASK_SENTINEL_WARMUP"},
        ]
        started = time.perf_counter()
        inputs = self._encode(messages)
        with torch.inference_mode():
            _ = self.model.generate(
                **inputs, max_new_tokens=8, do_sample=False,
                pad_token_id=(self.tokenizer.pad_token_id
                              or self.tokenizer.eos_token_id),
                use_cache=True,
            )
        torch.cuda.empty_cache()
        return {"warmup_seconds": time.perf_counter() - started,
                "prompt_tokens": int(inputs["input_ids"].shape[1])}