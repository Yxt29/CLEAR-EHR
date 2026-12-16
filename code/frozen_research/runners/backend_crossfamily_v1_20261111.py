#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Local cross-family backends for the exploratory DeepSeek/Qwen3-8B run.

This file is new.  It imports the frozen 14B backend unchanged and only
overrides model identity, precision, and manifest fields.  Prompt formatting,
JSON extraction, greedy decoding, and the 4096-token budget are inherited.

Models:
  deepseek  -> deepseek-ai/DeepSeek-R1-Distill-Llama-8B (Llama backbone)
  qwen3_8b  -> Qwen/Qwen3-8B

Model files live on /dev/shm and are not part of the repository.  The manifest
records per-file SHA256 and the resolved revision so the exact weights can be
audited locally.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import torch

from backend_qwen3_14b_v4_20261105 import MAX_NEW_TOKENS, QwenBackend
from prompt_schema_v4_20261105 import PROMPT_VERSION

MODEL_CONFIGS = {
    "deepseek": {
        "model_id": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
        "model_dir": "/dev/shm/models/DeepSeek-R1-Distill-Llama-8B",
        "model_short": "DS8B",
        "model_family": "DeepSeek-R1 distill (Llama backbone)",
    },
    "qwen3_8b": {
        "model_id": "Qwen/Qwen3-8B",
        "model_dir": "/dev/shm/models/Qwen3-8B",
        "model_short": "Q8B",
        "model_family": "Qwen3",
    },
}


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def model_file_manifest(path):
    """Per-file hashes, excluding the Hugging Face download cache."""
    root = Path(path)
    entries = []
    for item in sorted(root.rglob("*")):
        if not item.is_file():
            continue
        rel = item.relative_to(root).as_posix()
        if rel.startswith(".") or rel.split("/", 1)[0] == ".cache":
            continue
        entries.append({
            "path": rel,
            "size": item.stat().st_size,
            "sha256": file_sha256(item),
        })
    combined = hashlib.sha256()
    for entry in entries:
        combined.update(f"{entry['path']}\0{entry['size']}\0"
                        f"{entry['sha256']}\n".encode())
    return entries, combined.hexdigest()


def model_revision(path):
    sidecar = Path(str(path) + ".revision.txt")
    if sidecar.exists():
        return sidecar.read_text(encoding="utf-8").strip() or None
    return None


class CrossFamilyBackend(QwenBackend):
    """One 8B model with BF16 weights, greedy decoding, and a 4096 cap."""

    def __init__(self, model_key, max_new_tokens=MAX_NEW_TOKENS):
        if model_key not in MODEL_CONFIGS:
            raise ValueError(f"unknown_model_key:{model_key}")
        self.model_key = model_key
        config = MODEL_CONFIGS[model_key]
        self.model_id = config["model_id"]
        self.model_short = config["model_short"]
        self.model_family = config["model_family"]
        self.model_dir = config["model_dir"]
        self.max_new_tokens = int(max_new_tokens)
        self.tokenizer = None
        self.model = None
        self.load_seconds = None
        self.thinking_disabled = None
        self.parameter_devices = None

    def _load_tokenizer(self):
        """Load the tokenizer without the transformers 5.17 space-loss path.

        `AutoTokenizer` (and `LlamaTokenizerFast`) from transformers 5.17
        silently drops inter-word spaces for this DeepSeek tokenizer:
        `"You are a test harness."` becomes tokens
        `['You', 'are', 'atest', 'h', 'arness', '.']` instead of
        `['You', 'Ġare', 'Ġa', 'Ġtest', 'Ġharness', '.']`.  The Rust
        tokenizer itself and `PreTrainedTokenizerFast` are correct.  Loading
        the tokenizer file directly keeps the official vocabulary/template and
        is the only pre-execution compatibility fix; prompt content, decoding,
        and the model are unchanged.
        """
        if self.model_key == "deepseek":
            from transformers import PreTrainedTokenizerFast
            tokenizer_file = Path(self.model_dir, "tokenizer.json")
            tokenizer = PreTrainedTokenizerFast(
                tokenizer_file=str(tokenizer_file))
            config = json.loads(
                Path(self.model_dir, "tokenizer_config.json").read_text())
            tokenizer.chat_template = config.get("chat_template")
            for name in ("bos_token", "eos_token", "pad_token", "unk_token"):
                value = config.get(name)
                if isinstance(value, dict):
                    value = value.get("content")
                if value:
                    setattr(tokenizer, name, value)
            tokenizer.model_max_length = int(
                config.get("model_max_length") or 16384)
            return tokenizer
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(
            self.model_dir, trust_remote_code=False)

    def load(self):
        if self.model is not None:
            return self
        from transformers import AutoModelForCausalLM
        started = time.perf_counter()
        self.tokenizer = self._load_tokenizer()
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_dir, dtype=torch.bfloat16, device_map="auto",
            trust_remote_code=False, low_cpu_mem_usage=True)
        self.model.eval()
        self.load_seconds = time.perf_counter() - started
        self.parameter_devices = sorted(
            {str(parameter.device) for parameter in self.model.parameters()})
        if not all(device.startswith("cuda")
                   for device in self.parameter_devices):
            raise RuntimeError(
                "cpu_offload_detected:" + ",".join(self.parameter_devices))
        template = self.tokenizer.chat_template or ""
        self.thinking_disabled = "enable_thinking" in template
        return self

    def _encode(self, messages):
        kwargs = {
            "tokenize": True,
            "add_generation_prompt": True,
            "return_tensors": "pt",
            "return_dict": True,
        }
        # Qwen3 exposes an explicit thinking switch; the Llama-backbone
        # DeepSeek distill does not.  Passing the keyword only when the
        # template declares it keeps the frozen prompt content unchanged and
        # records the difference in the manifest.
        if self.thinking_disabled:
            kwargs["enable_thinking"] = False
        encoded = self.tokenizer.apply_chat_template(messages, **kwargs)
        return {key: value.to("cuda:0") for key, value in encoded.items()
                if key in ("input_ids", "attention_mask")}

    def describe(self):
        config = json.loads(Path(self.model_dir, "config.json").read_text())
        entries, digest = model_file_manifest(self.model_dir)
        template = self.tokenizer.chat_template or "" if self.tokenizer else ""
        tokenizer_config = Path(self.model_dir, "tokenizer_config.json")
        return {
            "model_id": self.model_id,
            "model_short": self.model_short,
            "model_family": self.model_family,
            "model_dir_name": Path(self.model_dir).name,
            "model_dir_digest": digest,
            "model_dir_digest_scope": "model_files_excluding_dot_entries",
            "model_files": entries,
            "model_bytes_total": sum(entry["size"] for entry in entries),
            "model_revision": model_revision(self.model_dir),
            "architecture": config.get("architectures"),
            "num_hidden_layers": config.get("num_hidden_layers"),
            "num_key_value_heads": config.get("num_key_value_heads"),
            "head_dim": config.get("head_dim"),
            "quantization": "none (BF16)",
            "dtype": "bfloat16",
            "tokenizer_backend": (
                "PreTrainedTokenizerFast(tokenizer_file) "
                "[transformers-5.17 space-loss workaround]"
                if self.model_key == "deepseek" else "AutoTokenizer"),
            "parameter_devices": self.parameter_devices,
            "device_map": {
                str(key): str(value) for key, value in
                (getattr(self.model, "hf_device_map", None) or {}).items()},
            "prompt_version": PROMPT_VERSION,
            "decoding": "greedy",
            "max_new_tokens": self.max_new_tokens,
            "thinking_disabled": bool(self.thinking_disabled),
            "chat_template_sha256": hashlib.sha256(
                template.encode("utf-8")).hexdigest(),
            "tokenizer_config_sha256": (
                file_sha256(tokenizer_config)
                if tokenizer_config.exists() else None),
            "torch": torch.__version__,
            "cuda_device": (
                torch.cuda.get_device_name(0)
                if torch.cuda.is_available() else None),
            "load_seconds": self.load_seconds,
        }