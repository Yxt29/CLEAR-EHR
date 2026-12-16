#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Local Qwen3-32B-AWQ backend for the exploratory model-scale run.

This is a new file.  It imports the frozen 14B backend unchanged and only
overrides model identity and manifest fields.  Decoding, prompt formatting,
JSON extraction, and the 4096-token budget are inherited byte-for-byte.

Model files live on /dev/shm and are not part of the repository.  The manifest
records per-file SHA256 so the exact weights can be audited locally.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from backend_qwen3_14b_v4_20261105 import MAX_NEW_TOKENS, QwenBackend
from prompt_schema_v4_20261105 import PROMPT_VERSION

MODEL_DIR = "/dev/shm/models/Qwen3-32B-AWQ"
MODEL_ID = "Qwen/Qwen3-32B-AWQ"
PREFLIGHT = Path("/root/resp_evidence_agent_20261103_01/08_query_env_20261105_01/"
                 "qwen32b_preflight_20261106_02.json")


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def model_file_manifest(path=MODEL_DIR):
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


class Qwen32BBackend(QwenBackend):
    def __init__(self, model_dir=MODEL_DIR, max_new_tokens=MAX_NEW_TOKENS):
        super().__init__(model_dir=model_dir, max_new_tokens=max_new_tokens)

    def describe(self):
        config = json.loads(Path(self.model_dir, "config.json").read_text())
        entries, digest = model_file_manifest(self.model_dir)
        preflight = json.loads(PREFLIGHT.read_text()) if PREFLIGHT.exists() else None
        return {
            "model_id": MODEL_ID,
            "model_dir_name": Path(self.model_dir).name,
            "model_dir_digest": digest,
            "model_dir_digest_scope": "model_files_excluding_dot_entries",
            "model_files": entries,
            "model_bytes_total": sum(entry["size"] for entry in entries),
            "architecture": config.get("architectures"),
            "num_hidden_layers": config.get("num_hidden_layers"),
            "num_key_value_heads": config.get("num_key_value_heads"),
            "head_dim": config.get("head_dim"),
            "quantization": "AWQ 4-bit",
            "prompt_version": PROMPT_VERSION,
            "dtype": "float16",
            "decoding": "greedy",
            "max_new_tokens": self.max_new_tokens,
            "torch": torch.__version__,
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "load_seconds": self.load_seconds,
            "preflight": preflight,
            "preflight_sha256": file_sha256(PREFLIGHT) if PREFLIGHT.exists() else None,
        }
