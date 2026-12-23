#!/usr/bin/env python3
"""qb_zerospine.py — 1-Command Turnkey Launcher & Hardware Optimizer for Qwen4-35B-A3B-ZeroSpine-512K.

By QingBlue (@qingblue-ai · https://qing.blue) · SPDX-License-Identifier: Apache-2.0
Zero third-party Python dependencies required.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import http.client
import platform
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path

MS_REPO_ID = "qingblue-ai/Qwen4-35B-A3B-ZeroSpine-512K"
HF_REPO_ID = "qingblue-ai/Qwen4-35B-A3B-ZeroSpine-512K"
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


_SAFE_PIN_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_-]{0,127}$")
_WEAK_PIN_WORDS = ("password", "secret", "qwerty", "admin", "apikey", "letmein", "welcome", "qingblue_pin")


def _is_weak_cortex_pin(pin: str) -> bool:
    if len(pin) < 20 or len(set(pin)) < 10:
        return True
    total = float(len(pin))
    counts = {ch: pin.count(ch) for ch in set(pin)}
    entropy_bits = -total * sum((cnt / total) * math.log2(cnt / total) for cnt in counts.values())
    if entropy_bits < 72.0 or any(w in pin.lower() for w in _WEAK_PIN_WORDS):
        return True
    for idx in range(len(pin) - 3):
        diffs = [ord(pin[idx + j + 1]) - ord(pin[idx + j]) for j in range(3)]
        if diffs in ([0, 0, 0], [1, 1, 1], [-1, -1, -1]):
            return True
    return False


def _is_port_bindable(bind_host: str, port_num: int) -> bool:
    fam = socket.AF_INET6 if ":" in bind_host else socket.AF_INET
    with socket.socket(fam, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((bind_host, port_num))
            return True
        except OSError:
            return False


def _pick_free_upstream_port(bind_host: str, proxy_port: int, excluded: set[int] | None = None) -> int:
    # Probe hint only: _spawn_upstream_with_toctou_retry re-picks across 6 excluded-port attempts if stolen before bind.
    skip = set(excluded or ()) | {proxy_port}
    candidates = list(range(proxy_port + 1, min(65536, proxy_port + 48))) + list(range(max(1024, proxy_port - 48), proxy_port))
    for cand in candidates:
        if cand not in skip and _is_port_bindable(bind_host, cand):
            return cand
    raise RuntimeError(f"NO_FREE_UPSTREAM_PORT_NEAR:{proxy_port}")


def _spawn_upstream_with_toctou_retry(
    base_up_cmd: list[str],
    up_host: str,
    proxy_port: int,
    initial_up_port: int,
    llama_env: dict[str, str],
    pin: str,
    max_attempts: int = 6,
) -> tuple[subprocess.Popen[bytes] | None, int]:
    excluded: set[int] = {proxy_port}
    cur_port = initial_up_port
    last_proc: subprocess.Popen[bytes] | None = None
    for attempt in range(max_attempts):
        if attempt > 0:
            excluded.add(cur_port)
            cur_port = _pick_free_upstream_port(up_host, proxy_port, excluded)
        up_cmd = _rewrite_port_arg(base_up_cmd, "--port", cur_port)
        proc = subprocess.Popen(up_cmd, env=llama_env)
        last_proc = proc
        if _wait_upstream_http_ready(up_host, cur_port, proc, pin):
            time.sleep(0.05)
            if proc.poll() is None:
                return proc, cur_port
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=5.0)
    return last_proc, cur_port


def build_server_invocation(
    workdir: Path,
    *,
    host: str,
    port: int,
    ctx_raw: str,
    gate_pin: str,
    with_cortex: bool = False,
    cortex_slots: int = 4,
    upstream_port: int = 0,
    verify_one_hop: bool = False,
) -> dict[str, object]:
    hw = detect_hardware()
    ctx_tokens = parse_ctx_arg(ctx_raw, hw)
    is_loop = host in ("127.0.0.1", "localhost", "::1")
    if gate_pin and (len(gate_pin) > 128 or not _SAFE_PIN_RE.fullmatch(gate_pin)):
        raise RuntimeError("INVALID_GATE_PIN_CHARSET")
    if not is_loop and not gate_pin:
        raise RuntimeError("NON_LOOPBACK_BIND_REQUIRES_LLAMA_GATE_PIN")
    if with_cortex and not is_loop and _is_weak_cortex_pin(gate_pin):
        raise RuntimeError("NON_LOOPBACK_CORTEX_REQUIRES_HIGH_ENTROPY_LLAMA_GATE_PIN")
    if int(port) < 1024 or int(port) > 65535:
        raise RuntimeError(f"PORT_OUT_OF_UNPRIVILEGED_RANGE:{port}")
    if int(cortex_slots) < 1 or int(cortex_slots) > 64 or int(cortex_slots) * 512 > ctx_tokens:
        raise RuntimeError(f"INVALID_CORTEX_SLOTS_RANGE:{cortex_slots}")
    if int(upstream_port) != 0 and (int(upstream_port) < 1024 or int(upstream_port) > 65535 or int(upstream_port) == int(port)):
        raise RuntimeError(f"INVALID_OR_COLLIDING_UPSTREAM_PORT:{upstream_port}")
    healed = heal_split_shards(workdir)
    preload = build_and_verify_preload(workdir)
    eff_slots = int(cortex_slots) if with_cortex else 1
    up_loop_host = "::1" if host == "::1" else "127.0.0.1"
    if int(upstream_port) > 0:
        if with_cortex and (int(upstream_port) == int(port) or not _is_port_bindable(up_loop_host, int(upstream_port))):
            raise RuntimeError(f"INVALID_OR_COLLIDING_UPSTREAM_PORT:{upstream_port}")
        eff_up_port = int(upstream_port)
    else:
        eff_up_port = _pick_free_upstream_port(up_loop_host, int(port)) if with_cortex else int(port)
    llama_host = up_loop_host if with_cortex else host
    llama_port = eff_up_port if with_cortex else port
    llama_cmd = [
        str(hw["llama_server"] or "llama-server"),
        "-m", str(workdir / str(healed["primary_gguf"])),
        "--ple", str(workdir / NGRAM_FILE),
        "--host", llama_host, "--port", str(llama_port),
        "-ngl", "99", "--load-mode", "mmap", "--lazy-mode", "on",
        "-ot", "per_layer_token_embd=CPU", "--cache-ram", "512", "--cache-idle-slots",
        "-c", str(ctx_tokens), "--flash-attn", "on", "-ctk", "q8_0", "-ctv", "q4_0",
        "-b", "1024", "-ub", "512", "--jinja", "--metrics",
    ]
    if with_cortex:
        llama_cmd.extend(["-np", str(eff_slots)])
    if ctx_tokens > 262144 or bool(hw["enable_cmoe_offload"]):
        llama_cmd.extend(["--cmoe", "0"])
    if gate_pin and not is_loop and not with_cortex:
        llama_cmd.extend(["--api-key", gate_pin])
    snippets = {
        "openai_base_url": f"http://{host}:{port}/v1",
        "aider": f"OPENAI_API_BASE=http://{host}:{port}/v1 OPENAI_API_KEY=local aider --model openai/Qwen4-35B-A3B-ZeroSpine-512K",
        "curl": f"curl -s http://{host}:{port}/v1/models",
    }
    if not with_cortex:
        return {
            "ok": True,
            "ctx_tokens": ctx_tokens,
            "cortex_enabled": False,
            "preload_so": preload.get("preload_so", ""),
            "command": llama_cmd,
            "agent_snippets": snippets,
        }
    cortex_py = workdir / "qb_cortex_lite.py"
    if not cortex_py.is_file():
        raise RuntimeError(f"MISSING_CORTEX_LITE_SIDECAR:{cortex_py}")
    cortex_cmd = [
        sys.executable,
        str(cortex_py),
        "serve",
        "--host", host,
        "--port", str(port),
        "--upstream-host", up_loop_host,
        "--upstream-port", str(eff_up_port),
        "--slots", str(eff_slots),
        "--ctx", str(ctx_tokens),
    ]
    if verify_one_hop:
        cortex_cmd.append("--verify-one-hop")
    return {
        "ok": True,
        "ctx_tokens": ctx_tokens,
        "cortex_enabled": True,
        "cortex_slots": eff_slots,
        "upstream_host": up_loop_host,
        "upstream_port": eff_up_port,
        "preload_so": preload.get("preload_so", ""),
        "upstream_command": llama_cmd,
        "cortex_command": cortex_cmd,
        "command": cortex_cmd,
        "agent_snippets": snippets,
    }


def _wait_upstream_http_ready(host: str, port: int, proc: subprocess.Popen[bytes], gate_pin: str, timeout_sec: float = 180.0) -> bool:
    deadline = time.monotonic() + timeout_sec
    hdrs = {"Authorization": f"Bearer {gate_pin}"} if gate_pin else {}
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False
        conn = http.client.HTTPConnection(host, port, timeout=0.5)
        try:
            conn.request("GET", "/health", headers=hdrs)
            resp = conn.getresponse()
            resp.read()
            if resp.status in (200, 503) and proc.poll() is None:
                return True
        except OSError:
            time.sleep(0.1)
        finally:
            conn.close()
    return False


def _rewrite_port_arg(cmd: list[str], flag: str, new_port: int) -> list[str]:
    out = list(cmd)
    if flag in out:
        idx = out.index(flag)
        if idx + 1 < len(out):
            out[idx + 1] = str(new_port)
    return out


def run_with_cortex_supervisor(plan: dict[str, object], llama_env: dict[str, str], cortex_env: dict[str, str]) -> int:
    up_host = str(plan.get("upstream_host", "127.0.0.1"))
    proxy_port = int(list(plan["cortex_command"])[list(plan["cortex_command"]).index("--port") + 1])  # type: ignore[arg-type]
    cur_up_port = int(plan["upstream_port"])  # type: ignore[arg-type]
    pin = cortex_env.get("LLAMA_GATE_PIN", "")
    if pin:
        llama_env = {**llama_env, "LLAMA_API_KEY": pin}
    up_proc: subprocess.Popen[bytes] | None = None
    cx_proc: subprocess.Popen[bytes] | None = None
    def _terminate_all(*_sig: object) -> None:
        for child in (cx_proc, up_proc):
            if child is not None and child.poll() is None:
                child.terminate()
    signal.signal(signal.SIGINT, _terminate_all)
    signal.signal(signal.SIGTERM, _terminate_all)
    try:
        up_proc, cur_up_port = _spawn_upstream_with_toctou_retry(
            list(plan["upstream_command"]),  # type: ignore[arg-type]
            up_host,
            proxy_port,
            cur_up_port,
            llama_env,
            pin,
        )
        if up_proc is None or up_proc.poll() is not None:
            return int(up_proc.wait() or 1) if up_proc is not None else 1
        cx_cmd = _rewrite_port_arg(list(plan["cortex_command"]), "--upstream-port", cur_up_port)  # type: ignore[arg-type]
        cx_proc = subprocess.Popen(cx_cmd, env=cortex_env)
        while True:
            up_rc = up_proc.poll()
            cx_rc = cx_proc.poll()
            if up_rc is not None or cx_rc is not None:
                _terminate_all()
                return int(cx_rc if cx_rc is not None else (up_rc or 0))
            time.sleep(0.2)
    finally:
        _terminate_all()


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
    ap.add_argument("--with-cortex", action="store_true", help="Enable zero-dependency Cortex-Lite KV splice & answer_room sidecar")
    ap.add_argument("--cortex-slots", type=int, default=4)
    ap.add_argument("--upstream-port", type=int, default=0)
    ap.add_argument("--verify-one-hop", action="store_true")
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
        cortex_ok = (wdir / "qb_cortex_lite.py").is_file()
        print(json.dumps({"ok": True, "hardware": detect_hardware(), "preload": build_and_verify_preload(wdir), "shards": healed, "cortex_lite_ready": cortex_ok}, ensure_ascii=False, indent=2))
        return 0
    plan = build_server_invocation(
        wdir,
        host=args.host,
        port=args.port,
        ctx_raw=args.ctx,
        gate_pin=os.environ.get("LLAMA_GATE_PIN", ""),
        with_cortex=bool(args.with_cortex),
        cortex_slots=int(args.cortex_slots),
        upstream_port=int(args.upstream_port),
        verify_one_hop=bool(args.verify_one_hop),
    )
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0
    base_env = os.environ.copy()
    llama_env = base_env.copy()
    llama_env.update({"GGUF_PLE_MADV_RANDOM": "1", "GGUF_THP_MADVISE": "1", "MALLOC_ARENA_MAX": "2"})
    if plan["preload_so"]:
        llama_env["LD_PRELOAD"] = str(plan["preload_so"])
    print(json.dumps(plan["agent_snippets"], ensure_ascii=False, indent=2), flush=True)
    if plan.get("cortex_enabled"):
        return run_with_cortex_supervisor(plan, llama_env, base_env)
    cmd_list = list(plan["command"])  # type: ignore[arg-type]
    os.execvpe(cmd_list[0], cmd_list, llama_env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
