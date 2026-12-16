#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Local Qwen3-14B-AWQ backend for the v4 development calibration.

v4 keeps a 4096-token output budget.  Greedy decoding, no retry, no repair.  The
only post-processing is extraction of the first balanced JSON object, applied
identically to D and E.  A truncated call is recorded as `hit_output_cap`; it is
not silently retried with a larger budget.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import torch

from prompt_schema_v4_20261105 import PROMPT_VERSION, extract_json

MODEL_DIR = "/root/autodl-tmp/models/Qwen3-14B-AWQ"
MODEL_ID = "Qwen/Qwen3-14B-AWQ"
MAX_NEW_TOKENS = 4096


def model_dir_digest(path=MODEL_DIR):
    root = Path(path)
    lines = []
    for item in sorted(root.rglob("*")):
        if not item.is_file():
            continue
        digest = hashlib.sha256()
        with item.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
        lines.append(f"{item.relative_to(root).as_posix()}\0{item.stat().st_size}\0"
                     f"{digest.hexdigest()}\n")
    return hashlib.sha256("".join(lines).encode()).hexdigest()


class QwenBackend:
    def __init__(self, model_dir=MODEL_DIR, max_new_tokens=MAX_NEW_TOKENS):
        self.model_dir = model_dir
        self.max_new_tokens = int(max_new_tokens)
        self.tokenizer = None
        self.model = None
        self.load_seconds = None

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
        return {
            "model_id": MODEL_ID,
            "model_dir_name": Path(self.model_dir).name,
            "model_dir_digest": model_dir_digest(self.model_dir),
            "prompt_version": PROMPT_VERSION,
            "dtype": "float16",
            "quantization": "AWQ 4-bit",
            "decoding": "greedy",
            "max_new_tokens": self.max_new_tokens,
            "torch": torch.__version__,
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "load_seconds": self.load_seconds,
        }

    def _encode(self, messages):
        encoded = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            enable_thinking=False, return_tensors="pt", return_dict=True,
        )
        return {key: value.to("cuda:0") for key, value in encoded.items()
                if key in ("input_ids", "attention_mask")}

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
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )
        generated = output[0, inputs["input_ids"].shape[1]:]
        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        generated_tokens = int(generated.shape[0])
        hit_cap = generated_tokens >= self.max_new_tokens
        obj = extract_json(text)
        error = None
        if obj is None:
            error = "hit_output_cap" if hit_cap else "parse_failure"
        return {
            "obj": obj,
            "raw": text,
            "error": error,
            "prompt_tokens": prompt_tokens,
            "generated_tokens": generated_tokens,
            "hit_output_cap": hit_cap,
            "latency_seconds": time.perf_counter() - started,
        }

    def warmup(self):
        """One short synthetic generation; no patient data, excluded from case timing."""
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
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                use_cache=True,
            )
        torch.cuda.empty_cache()
        return {"warmup_seconds": time.perf_counter() - started,
                "prompt_tokens": int(inputs["input_ids"].shape[1])}