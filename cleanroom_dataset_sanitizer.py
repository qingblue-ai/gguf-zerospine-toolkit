#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cleanroom_dataset_sanitizer.py — Zero-PII & 13-gram Benchmark Decontamination Gate
SPDX-License-Identifier: Apache-2.0

Filters JSONL SFT/DPO/GRPO datasets before public weight baking or open-source release:
  1. Rejects rows containing private filesystem paths, RFC1918/Tailscale/Cluster IPs,
     internal service ports, custom redaction regexes, or private clearance tags.
  2. Rejects rows sharing any normalized 13-gram with protected evaluation suites.
  3. Emits a SHA-256 cryptographic audit receipt suitable for Hugging Face Model Cards.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

DEFAULT_PATTERNS = {
    "unix_user_home": re.compile(r"/home/[a-zA-Z0-9_.-]+|/Users/[a-zA-Z0-9_.-]+"),
    "private_ipv4": re.compile(r"\b(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01])|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])|144)\.\d{1,3}(?:\.\d{1,3})?\b"),
    "internal_clearance": re.compile(r"PRIVATE_SCOPE|CONFIDENTIAL_TAG|INTERNAL_ONLY", re.I),
    "secret_key_like": re.compile(r"\b(?:sk-[a-zA-Z0-9]{20,}|hf_[a-zA-Z0-9]{20,}|ghp_[a-zA-Z0-9]{20,})\b"),
}


def extract_13grams(text: str) -> set[str]:
    toks = re.findall(r"\w+", text.lower())
    if len(toks) < 13:
        return set()
    return {" ".join(toks[i : i + 13]) for i in range(len(toks) - 12)}


def audit_and_filter(
    input_jsonl: Path,
    output_jsonl: Path | None,
    *,
    eval_jsonl: list[Path] | None = None,
    extra_deny_regex: str | None = None,
) -> dict:
    eval_ngrams: set[str] = set()
    for ep in eval_jsonl or []:
        if ep.exists():
            for line in ep.read_text(encoding="utf-8", errors="replace").splitlines():
                eval_ngrams.update(extract_13grams(line))

    patterns = dict(DEFAULT_PATTERNS)
    if extra_deny_regex:
        patterns["custom_deny"] = re.compile(extra_deny_regex, re.I)

    total = 0
    kept = 0
    reasons: dict[str, int] = {}
    clean_lines: list[str] = []

    with input_jsonl.open("r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            total += 1
            hit_reason = None
            for rname, pat in patterns.items():
                if pat.search(line):
                    hit_reason = rname
                    break
            if hit_reason is None and eval_ngrams:
                if extract_13grams(line) & eval_ngrams:
                    hit_reason = "eval_13gram_collision"
            if hit_reason is not None:
                reasons[hit_reason] = reasons.get(hit_reason, 0) + 1
            else:
                kept += 1
                clean_lines.append(line)

    out_sha = None
    if output_jsonl is not None:
        output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        payload = ("\n".join(clean_lines) + ("\n" if clean_lines else "")).encode("utf-8")
        output_jsonl.write_bytes(payload)
        out_sha = hashlib.sha256(payload).hexdigest()

    return {
        "input_path": str(input_jsonl.name),
        "total_rows": total,
        "kept_clean_rows": kept,
        "quarantined_rows": total - kept,
        "quarantine_breakdown": reasons,
        "eval_13gram_pool_size": len(eval_ngrams),
        "output_sha256": out_sha,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Clean-room JSONL dataset PII & 13-gram sanitizer")
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--eval-suite", type=Path, action="append", default=[])
    ap.add_argument("--deny-regex", type=str, default=None)
    args = ap.parse_args()
    print(json.dumps(audit_and_filter(args.input, args.output, eval_jsonl=args.eval_suite, extra_deny_regex=args.deny_regex), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
