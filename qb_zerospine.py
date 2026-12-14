#!/usr/bin/env python3
"""qb_zerospine.py — 1-Command Turnkey Launcher & Hardware Optimizer for Qwen4-35B-A3B-ZeroSpine-512K.

By 天青色 (QingBlue · @qingblue-ai · https://qing.blue) · SPDX-License-Identifier: Apache-2.0
Zero third-party Python dependencies required.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import struct
import subprocess
import sys
from pathlib import Path

MS_REPO_ID = "qingblue-ai/Qwen4-35B-A3B-ZeroSpine-512K"
HF_REPO_ID = "qingblue/Qwen4-35B-A3B-ZeroSpine-512K"
SHARD1_512K = "Qwen4-35B-A3B-ZeroSpine-512K-IQ3_S-00001-of-00002.gguf"
SHARD2_512K = "Qwen4-35B-A3B-ZeroSpine-512K-IQ3_S-00002-of-00002.gguf"
SHARD1_256K = "Qwen4-35B-A3B-ZeroSpine-256K-IQ3_S-00001-of-00002.gguf"
SHARD2_256K = "Qwen4-35B-A3B-ZeroSpine-256K-IQ3_S-00002-of-00002.gguf"
NGRAM_FILE = "Qwen4-35B-A3B-ngram-Q8_0.gguf"


def _probe_nvidia_gpus() -> list[dict[str, object]]:
    nvsmi = shutil.which("nvidia-smi")
    if not nvsmi:
        return []
    res = subprocess.run(
        [nvsmi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        return []
    gpus: list[dict[str, object]] = []
    for line in res.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",", 1)]
        if len(parts) == 2 and parts[1].isdigit():
            gpus.append({"name": parts[0], "vram_mib": int(parts[1])})
    return gpus


def _probe_host_ram_gib(sys_name: str) -> float:
    if sys_name == "linux" and Path("/proc/meminfo").is_file():
        for ln in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if ln.startswith("MemTotal:"):
                return round(int(ln.split()[1]) / (1024.0 * 1024.0), 2)
    if sys_name == "darwin":
        res = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, check=False)
        if res.returncode == 0 and res.stdout.strip().isdigit():
            return round(int(res.stdout.strip()) / (1024.0 ** 3), 2)
    return 0.0


def detect_hardware() -> dict[str, object]:
    sys_name = platform.system().lower()
    gpus = _probe_nvidia_gpus()
    ram_gib = _probe_host_ram_gib(sys_name)
    max_gpu = max((int(g["vram_mib"]) for g in gpus), default=0)  # type: ignore[arg-type]
    tot_gpu = sum(int(g["vram_mib"]) for g in gpus)  # type: ignore[arg-type]
    if max_gpu >= 22000:
        preset, ctx_tokens, cmoe = "single_24gb_512k", 524288, True
    elif len(gpus) >= 2 and tot_gpu >= 30000:
        preset, ctx_tokens, cmoe = "dual_16gb_512k", 524288, False
    elif max_gpu >= 18500 or (sys_name == "darwin" and ram_gib >= 32.0):
        preset, ctx_tokens, cmoe = "pure_gpu_256k", 262144, False
    else:
        preset, ctx_tokens, cmoe = "compact_128k", 131072, True
    return {
        "os": sys_name,
        "arch": platform.machine(),
        "gpus": gpus,
        "host_ram_gib": ram_gib,
        "compiler": shutil.which("cc") or shutil.which("gcc") or shutil.which("clang") or "",
        "llama_server": shutil.which("llama-server") or "",
        "ollama": shutil.which("ollama") or "",
        "recommended_preset": preset,
        "recommended_ctx_tokens": ctx_tokens,
        "enable_cmoe_offload": cmoe,
    }


def verify_gguf_v3_magic(path: Path) -> dict[str, object]:
    with path.open("rb") as fh:
        hdr = fh.read(24)
    if len(hdr) < 24 or hdr[:4] != b"GGUF":
        raise RuntimeError(f"INVALID_GGUF_MAGIC:{path}")
    version, n_tensors, n_kv = struct.unpack("<IQQ", hdr[4:24])
    if version < 3:
        raise RuntimeError(f"UNSUPPORTED_GGUF_VERSION:{version}:{path}")
    return {"path": str(path), "version": version, "n_tensors": n_tensors, "n_kv": n_kv}


def heal_split_shards(workdir: Path) -> dict[str, object]:
    ngram = workdir / NGRAM_FILE
    if not ngram.is_file():
        raise RuntimeError(f"MISSING_COMPANION_PLE_GGUF:{ngram}")
    ngram_meta = verify_gguf_v3_magic(ngram)
    if (workdir / SHARD1_512K).is_file():
        primary, link_name = workdir / SHARD1_512K, SHARD2_512K
    elif (workdir / SHARD1_256K).is_file():
        primary, link_name = workdir / SHARD1_256K, SHARD2_256K
    else:
        raise RuntimeError(f"MISSING_PRIMARY_SPINE_GGUF:{workdir / SHARD1_512K}")
    prim_meta = verify_gguf_v3_magic(primary)
    link_path = workdir / link_name
    if link_path.is_symlink() or not link_path.exists():
        if link_path.is_symlink():
            link_path.unlink()
        link_path.symlink_to(NGRAM_FILE)
    return {
        "ok": True,
        "primary_gguf": primary.name,
        "companion_link": link_name,
        "target_ple": NGRAM_FILE,
        "primary_header": prim_meta,
        "ple_header": ngram_meta,
    }


def build_and_verify_preload(workdir: Path) -> dict[str, object]:
    if platform.system().lower() != "linux":
        return {"ok": True, "skipped": "non_linux_os", "preload_so": ""}
    c_src = workdir / "gguf_ple_thp_preload.c"
    so_dst = workdir / "libgguf_ple_thp_preload.so"
    cc_bin = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not so_dst.exists() and c_src.is_file() and cc_bin:
        subprocess.run(
            [cc_bin, "-O3", "-shared", "-fPIC", str(c_src), "-o", str(so_dst), "-ldl", "-lpthread"],
            check=True,
        )
        os.chmod(so_dst, 0o755)
    if not so_dst.exists():
        return {"ok": True, "skipped": "compiler_or_source_absent", "preload_so": ""}
    if so_dst.is_symlink():
        raise RuntimeError(f"PRELOAD_SYMLINK_FORBIDDEN:{so_dst}")
    st = so_dst.stat()
    if st.st_uid != os.geteuid():
        raise RuntimeError(f"PRELOAD_UID_MISMATCH:owner={st.st_uid},euid={os.geteuid()}")
    if (st.st_mode & 0o022) != 0:
        raise RuntimeError(f"PRELOAD_WRITABLE_MODE_FORBIDDEN:{oct(st.st_mode)}")
    return {"ok": True, "preload_so": str(so_dst), "mode": oct(st.st_mode & 0o777)}


def parse_ctx_arg(raw_ctx: str, hw: dict[str, object]) -> int:
    val = raw_ctx.strip().lower()
    if val == "auto":
        return int(hw["recommended_ctx_tokens"])  # type: ignore[arg-type]
    mapping = {"512k": 524288, "256k": 262144, "128k": 131072, "64k": 65536}
    if val in mapping:
        return mapping[val]
    if val.isdigit() and int(val) >= 4096:
        return int(val)
    raise ValueError(f"Unsupported --ctx value: {raw_ctx!r}")


def cmd_pull(workdir: Path, source: str, dry_run: bool) -> dict[str, object]:
    workdir.mkdir(parents=True, exist_ok=True)
    eff = source if source != "auto" else ("hf" if shutil.which("huggingface-cli") and not shutil.which("modelscope") else "modelscope")
    if eff == "modelscope":
        cmd = ["modelscope", "download", "--model", MS_REPO_ID, "--local_dir", str(workdir)] if shutil.which("modelscope") else [sys.executable, "-m", "modelscope.cli.cli", "download", "--model", MS_REPO_ID, "--local_dir", str(workdir)]
    else:
        cmd = ["huggingface-cli", "download", HF_REPO_ID, "--local-dir", str(workdir)]
    if dry_run:
        return {"ok": True, "dry_run": True, "mirror": eff, "command": cmd}
    env = os.environ.copy()
    env.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    subprocess.run(cmd, env=env, check=True)
    return {"ok": True, "mirror": eff, "healed": heal_split_shards(workdir), "preload": build_and_verify_preload(workdir)}


def build_server_invocation(workdir: Path, *, host: str, port: int, ctx_raw: str, gate_pin: str) -> dict[str, object]:
    hw = detect_hardware()
    ctx_tokens = parse_ctx_arg(ctx_raw, hw)
    if host not in ("127.0.0.1", "localhost", "::1") and not gate_pin.strip():
        raise RuntimeError("NON_LOOPBACK_BIND_REQUIRES_LLAMA_GATE_PIN")
    healed = heal_split_shards(workdir)
    preload = build_and_verify_preload(workdir)
    cmd = [
        str(hw["llama_server"] or "llama-server"),
        "-m", str(workdir / str(healed["primary_gguf"])),
        "--ple", str(workdir / NGRAM_FILE),
        "--host", host, "--port", str(port),
        "-ngl", "99", "--load-mode", "mmap", "--lazy-mode", "on",
        "-ot", "per_layer_token_embd=CPU", "--cache-ram", "512", "--cache-idle-slots",
        "-c", str(ctx_tokens), "--flash-attn", "on", "-ctk", "q8_0", "-ctv", "q4_0",
        "-b", "1024", "-ub", "512", "--jinja", "--metrics",
    ]
    if ctx_tokens > 262144 or bool(hw["enable_cmoe_offload"]):
        cmd.extend(["--cmoe", "0"])
    if host not in ("127.0.0.1", "localhost", "::1"):
        cmd.extend(["--api-key", gate_pin.strip()])
    return {
        "ok": True,
        "ctx_tokens": ctx_tokens,
        "preload_so": preload.get("preload_so", ""),
        "command": cmd,
        "agent_snippets": {
            "openai_base_url": f"http://{host}:{port}/v1",
            "aider": f"OPENAI_API_BASE=http://{host}:{port}/v1 OPENAI_API_KEY=local aider --model openai/Qwen4-35B-A3B-ZeroSpine-512K",
            "curl": f"curl -s http://{host}:{port}/v1/models",
        },
    }


def cmd_ollama(workdir: Path, model_tag: str, dry_run: bool) -> dict[str, object]:
    healed = heal_split_shards(workdir)
    mf = workdir / "Modelfile"
    mf.write_text(
        f"FROM ./{healed['primary_gguf']}\nPARAMETER temperature 0.2\nPARAMETER num_ctx 131072\nPARAMETER stop \"<|im_end|>\"\n",
        encoding="utf-8",
    )
    cmd = ["ollama", "create", model_tag, "-f", str(mf)]
    if dry_run:
        return {"ok": True, "dry_run": True, "modelfile": str(mf), "command": cmd}
    subprocess.run(cmd, check=True)
    return {"ok": True, "model_tag": model_tag, "modelfile": str(mf)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Qwen4-35B-A3B-ZeroSpine-512K 1-Command Turnkey Launcher")
    ap.add_argument("action", choices=["detect-hw", "pull", "heal-shards", "build-preload", "up", "ollama", "doctor"])
    ap.add_argument("--dir", default=".")
    ap.add_argument("--mirror", default="auto", choices=["auto", "modelscope", "hf"])
    ap.add_argument("--ctx", default="auto")
    ap.add_argument("--host", default=os.environ.get("BIND_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8080")))
    ap.add_argument("--ollama-tag", default="qingblue-zerospine-512k")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    wdir = Path(args.dir).expanduser().resolve()
    if args.action == "detect-hw":
        print(json.dumps(detect_hardware(), ensure_ascii=False, indent=2))
        return 0
    if args.action == "pull":
        print(json.dumps(cmd_pull(wdir, args.mirror, args.dry_run), ensure_ascii=False, indent=2))
        return 0
    if args.action == "heal-shards":
        print(json.dumps(heal_split_shards(wdir), ensure_ascii=False, indent=2))
        return 0
    if args.action == "build-preload":
        print(json.dumps(build_and_verify_preload(wdir), ensure_ascii=False, indent=2))
        return 0
    if args.action == "ollama":
        print(json.dumps(cmd_ollama(wdir, args.ollama_tag, args.dry_run), ensure_ascii=False, indent=2))
        return 0
    if args.action == "doctor":
        shards_ok = (wdir / NGRAM_FILE).is_file() and ((wdir / SHARD1_512K).is_file() or (wdir / SHARD1_256K).is_file())
        healed = heal_split_shards(wdir) if shards_ok else {"weights_downloaded": False}
        print(json.dumps({"ok": True, "hardware": detect_hardware(), "preload": build_and_verify_preload(wdir), "shards": healed}, ensure_ascii=False, indent=2))
        return 0
    plan = build_server_invocation(wdir, host=args.host, port=args.port, ctx_raw=args.ctx, gate_pin=os.environ.get("LLAMA_GATE_PIN", ""))
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0
    env = os.environ.copy()
    env.update({"GGUF_PLE_MADV_RANDOM": "1", "GGUF_THP_MADVISE": "1", "MALLOC_ARENA_MAX": "2"})
    if plan["preload_so"]:
        env["LD_PRELOAD"] = str(plan["preload_so"])
    print(json.dumps(plan["agent_snippets"], ensure_ascii=False, indent=2), flush=True)
    cmd_list = list(plan["command"])  # type: ignore[arg-type]
    os.execvpe(cmd_list[0], cmd_list, env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
