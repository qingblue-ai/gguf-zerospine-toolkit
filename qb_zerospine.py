#!/usr/bin/env python3
"""qb_zerospine.py — 1-Command Turnkey Launcher & Hardware Optimizer for Qwen4-35B-A3B-ZeroSpine-512K.

By QingBlue (@qingblue-ai · https://qing.blue) · SPDX-License-Identifier: Apache-2.0
Zero third-party Python dependencies required.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import ipaddress
import importlib.util
import json
import urllib.error
import urllib.parse
import urllib.request
import math
import os
import http.client
import platform
import posixpath
import ssl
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
DEFAULT_SHARD_SHA256 = {
    SHARD1_512K: "d08c0f03ed49d6a7c28e31f3c3bbcbc6a45d2d94917d2d0987da93ca45f11b5f",
    NGRAM_FILE: "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e",
}


_PULL_ASSET_FILES = ("qb_cortex_lite.py", "gguf_ple_thp_preload.c", "Modelfile", SHARD1_512K, NGRAM_FILE)
_PULL_ORIGIN_POLICIES: dict[str, tuple[str, ...]] = {
    "huggingface.co": ("/qingblue-ai/", "/api/models/qingblue-ai/"),
    "hf.co": ("/qingblue-ai/",),
    "modelscope.cn": ("/models/qingblue-ai/", "/api/v1/models/qingblue-ai/"),
    "qing.blue": ("/assets/",),
    "www.qing.blue": ("/assets/",),
    "github.com": ("/qingblue-ai/",),
    "raw.githubusercontent.com": ("/qingblue-ai/",),
}
_SIGNED_LFS_REDIRECT_HOSTS = (
    "cas-bridge.xethub.hf.co",
    "cdn-lfs.hf.co",
    "cdn-lfs-us-1.hf.co",
    "cdn-lfs-eu-1.hf.co",
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
    "modelscope-open.oss-cn-hangzhou.aliyuncs.com",
    "modelscope-open.oss-accelerate.aliyuncs.com",
)
_IANA_SPECIAL_V6_NETS = tuple(ipaddress.ip_network(n) for n in ("3fff::/20", "2001:2::/48", "2001:10::/28", "2001:20::/28", "100::/64"))
_BLOCKED_V4_NETS = tuple(ipaddress.ip_network(n) for n in ("100.64.0.0/10", "198.18.0.0/15", "0.0.0.0/8", "169.254.0.0/16"))


def _is_clean_v4(v4: ipaddress.IPv4Address) -> bool:
    return (
        v4.is_global
        and not (v4.is_loopback or v4.is_private or v4.is_link_local or v4.is_multicast or v4.is_reserved or v4.is_unspecified)
        and not any(v4 in net for net in _BLOCKED_V4_NETS)
    )


def _is_global_public_ip(raw_ip: str) -> bool:
    clean = raw_ip.split("%", 1)[0].strip()
    ip_obj = ipaddress.ip_address(clean)
    if isinstance(ip_obj, ipaddress.IPv4Address):
        return _is_clean_v4(ip_obj)
    ip_int = int(ip_obj)
    if (not ip_obj.is_global) or any(ip_obj in net for net in _IANA_SPECIAL_V6_NETS):
        return False
    emb_v4: list[ipaddress.IPv4Address] = []
    if (ip_int >> 32) in (0, 0xFFFF, 0xFFFF0000) or (ip_int >> 96) == 0x0064FF9B:
        emb_v4.append(ipaddress.IPv4Address(int(ip_obj) & 0xFFFFFFFF))
    for attr in ("ipv4_mapped", "sixtofour"):
        val = getattr(ip_obj, attr, None)
        if isinstance(val, ipaddress.IPv4Address):
            emb_v4.append(val)
    for t_ip in getattr(ip_obj, "teredo", None) or ():
        if isinstance(t_ip, ipaddress.IPv4Address):
            emb_v4.append(t_ip)
    if emb_v4:
        return all(_is_clean_v4(v4) for v4 in emb_v4)
    return ip_obj.is_global and not (
        ip_obj.is_loopback or ip_obj.is_private or ip_obj.is_link_local or ip_obj.is_multicast or ip_obj.is_reserved or ip_obj.is_unspecified
    )


def _is_ip_or_numeric_host(host: str) -> bool:
    clean = host.strip("[]")
    if not clean or "%" in clean or clean.replace(".", "").isdigit():
        return True
    for parser in (ipaddress.ip_address, socket.inet_aton):
        try:
            parser(clean)
            return True
        except (OSError, ValueError):
            pass
    return False


def _assert_safe_pull_url(url: str, *, resolve_dns: bool = True, is_redirect: bool = False) -> tuple[str, ...]:
    if any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in url):
        raise RuntimeError("UNSAFE_PULL_URL_CONTROL_CHAR")
    parsed = urllib.parse.urlsplit(url)
    host = (parsed.hostname or "").lower().rstrip(".")
    if parsed.scheme != "https":
        raise RuntimeError(f"UNSAFE_PULL_URL_SCHEME:{url}")
    if parsed.username or parsed.password or not host:
        raise RuntimeError(f"UNSAFE_PULL_URL_AUTH_OR_HOST:{url}")
    if _is_ip_or_numeric_host(host):
        raise RuntimeError(f"UNTRUSTED_PULL_REDIRECT_HOST:{host}")
    raw_p = parsed.path or "/"
    unq_path = urllib.parse.unquote(raw_p)
    norm_path = posixpath.normpath(unq_path)
    if ("//" in raw_p) or ("%" in unq_path) or (chr(92) in unq_path) or (".." in unq_path.split("/")):
        raise RuntimeError(f"UNTRUSTED_PULL_ORIGIN_PATH:{host}:{parsed.path}")
    if host in _PULL_ORIGIN_POLICIES:
        if not any((norm_path + "/").startswith(pfx) for pfx in _PULL_ORIGIN_POLICIES[host]):
            raise RuntimeError(f"UNTRUSTED_PULL_ORIGIN_PATH:{host}:{parsed.path}")
    elif is_redirect and host in _SIGNED_LFS_REDIRECT_HOSTS:
        if norm_path in ("", "/") or not parsed.query:
            raise RuntimeError(f"UNSIGNED_LFS_REDIRECT_FORBIDDEN:{host}:{parsed.path}")
    else:
        raise RuntimeError(f"UNTRUSTED_PULL_REDIRECT_HOST:{host}")
    if not resolve_dns:
        return ()
    infos = socket.getaddrinfo(host, parsed.port or 443, type=socket.SOCK_STREAM)
    if not infos:
        raise RuntimeError(f"PULL_DNS_EMPTY:{host}")
    pinned: list[str] = []
    for info in infos:
        addr_s = str(info[4][0])
        if not _is_global_public_ip(addr_s):
            raise RuntimeError(f"DNS_REBIND_PRIVATE_IP_BLOCKED:{host}->{addr_s}")
        if addr_s not in pinned:
            pinned.append(addr_s)
    return tuple(pinned)


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, host: str, port: int | None = None, *, pinned_ip: str = "", timeout: float = 60.0) -> None:
        super().__init__(host, port=port, timeout=timeout, context=ssl.create_default_context())
        self._pinned_ip = pinned_ip

    def connect(self) -> None:
        target_ip = self._pinned_ip
        if not target_ip:
            target_ip = _assert_safe_pull_url(f"https://{self.host}/qingblue-ai/probe", resolve_dns=True, is_redirect=True)[0]
        raw_sock = socket.create_connection((target_ip, self.port or 443), self.timeout)
        self.sock = self._context.wrap_socket(raw_sock, server_hostname=self.host)


class _PinnedHTTPSHandler(urllib.request.HTTPSHandler):
    def __init__(self, *, resolve_dns: bool = True) -> None:
        super().__init__()
        self._resolve_dns = resolve_dns

    def https_open(self, req: urllib.request.Request):  # type: ignore[override]
        is_redir = bool(getattr(req, "_qb_is_redirect", False))
        pins = _assert_safe_pull_url(req.full_url, resolve_dns=self._resolve_dns, is_redirect=is_redir)
        pin_ip = pins[0] if pins else ""
        return self.do_open(lambda h, **kw: _PinnedHTTPSConnection(h, pinned_ip=pin_ip, timeout=kw.get("timeout", 60.0)), req)


class _SafePullRedirectHandler(urllib.request.HTTPRedirectHandler):
    def __init__(self, *, resolve_dns: bool = True, max_hops: int = 3) -> None:
        super().__init__()
        self._resolve_dns = resolve_dns
        self._max_hops = max_hops
        self.hops = 0

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        self.hops += 1
        if self.hops > self._max_hops:
            raise RuntimeError(f"TOO_MANY_PULL_REDIRECTS:{self.hops}")
        resolved_u = urllib.parse.urljoin(req.full_url, str(newurl))
        _assert_safe_pull_url(resolved_u, resolve_dns=self._resolve_dns, is_redirect=True)
        nxt = super().redirect_request(req, fp, code, msg, headers, resolved_u)
        if nxt is not None:
            setattr(nxt, "_qb_is_redirect", True)
        return nxt


def _build_pull_opener(*, resolve_dns: bool = True) -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(_PinnedHTTPSHandler(resolve_dns=resolve_dns), _SafePullRedirectHandler(resolve_dns=resolve_dns))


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


def _probe_hf_reachable(timeout_sec: float = 2.5) -> bool:
    req = urllib.request.Request(
        f"https://huggingface.co/{HF_REPO_ID}/resolve/main/README.md",
        method="HEAD",
        headers={"User-Agent": "QingBlue-ZeroSpine/1.3.0"},
    )
    try:
        with _build_pull_opener(resolve_dns=True).open(req, timeout=timeout_sec) as resp:
            return int(getattr(resp, "status", 200)) < 400
    except Exception:
        return False


def _select_pull_mirror(source: str) -> str:
    if source != "auto":
        return source
    if shutil.which("modelscope") or importlib.util.find_spec("modelscope") is not None:
        return "modelscope"
    if shutil.which("hf") or shutil.which("huggingface-cli") or importlib.util.find_spec("huggingface_hub") is not None:
        return "hf"
    return "hf" if _probe_hf_reachable() else "modelscope"


def _resolve_pull_command(workdir: Path, eff: str) -> tuple[list[str], str]:
    if eff == "modelscope":
        if shutil.which("modelscope"):
            return ["modelscope", "download", "--model", MS_REPO_ID, "--local_dir", str(workdir)], "cli"
        if importlib.util.find_spec("modelscope") is not None:
            return [sys.executable, "-m", "modelscope.cli.cli", "download", "--model", MS_REPO_ID, "--local_dir", str(workdir)], "module"
        return ["python3-urllib-range", f"https://modelscope.cn/models/{MS_REPO_ID}/resolve/master", str(workdir)], "stdlib_http_range"
    hf_cli = shutil.which("hf") or shutil.which("huggingface-cli")
    if hf_cli:
        return [hf_cli, "download", HF_REPO_ID, "--local-dir", str(workdir)], "cli"
    if importlib.util.find_spec("huggingface_hub") is not None:
        snippet = "import huggingface_hub as h,sys; h.snapshot_download(sys.argv[1], local_dir=sys.argv[2])"
        return [sys.executable, "-c", snippet, HF_REPO_ID, str(workdir)], "module"
    return ["python3-urllib-range", f"https://huggingface.co/{HF_REPO_ID}/resolve/main", str(workdir)], "stdlib_http_range"


def _verify_downloaded_part(part: Path, target_name: str, expected_sha256: str) -> None:
    if target_name.endswith(".gguf") and not expected_sha256:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"MISSING_EXPECTED_GGUF_SHA256:{target_name}")
    h = hashlib.sha256()
    head8 = b""
    with part.open("rb") as fh:
        while True:
            blk = fh.read(8 * 1024 * 1024)
            if not blk:
                break
            if len(head8) < 8:
                head8 += blk[: 8 - len(head8)]
            h.update(blk)
    if target_name.endswith(".gguf") and (len(head8) < 8 or head8[:4] != b"GGUF" or struct.unpack("<I", head8[4:8])[0] != 3):
        part.unlink(missing_ok=True)
        raise RuntimeError(f"INVALID_GGUF_V3_HEADER:{target_name}")
    if expected_sha256 and h.hexdigest().lower() != expected_sha256.lower():
        part.unlink(missing_ok=True)
        raise RuntimeError(f"PULL_SHA256_MISMATCH:{target_name}:{h.hexdigest()[:12]}!={expected_sha256[:12]}")


def _stream_http_range_file(url: str, dst: Path, *, expected_sha256: str = "") -> int:
    _assert_safe_pull_url(url, resolve_dns=True, is_redirect=False)
    if dst.is_file() and dst.stat().st_size > 0:
        _verify_downloaded_part(dst, dst.name, expected_sha256)
        return dst.stat().st_size
    part = dst.with_name(dst.name + ".part")
    etag_fp = dst.with_name(dst.name + ".part.etag")
    lock_fp = dst.with_name(dst.name + ".part.lock")
    with lock_fp.open("a+b") as lock_fh:
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"CONCURRENT_PART_DOWNLOAD_LOCKED:{dst.name}") from exc
        offset = part.stat().st_size if part.is_file() else 0
        saved_etag = etag_fp.read_text(encoding="utf-8").strip() if (offset > 0 and etag_fp.is_file()) else ""
        hdrs = {"User-Agent": "QingBlue-ZeroSpine/1.3.0", "Accept-Encoding": "identity"}
        if offset > 0:
            hdrs["Range"] = f"bytes={offset}-"
            if saved_etag:
                hdrs["If-Range"] = saved_etag
        opener = _build_pull_opener(resolve_dns=True)
        exp_total = -1
        try:
            with opener.open(urllib.request.Request(url, headers=hdrs), timeout=60) as resp:
                status = int(getattr(resp, "status", 200))
                ce = str(resp.headers.get("Content-Encoding") or "").strip().lower()
                if ce not in ("", "identity"):
                    raise RuntimeError(f"UNSUPPORTED_RANGE_CONTENT_ENCODING:{dst.name}:{ce}")
                resp_etag = str(resp.headers.get("ETag") or "").strip()
                raw_cl = str(resp.headers.get("Content-Length") or "").strip()
                if not raw_cl.isdigit():
                    raise RuntimeError(f"MISSING_HTTP_CONTENT_LENGTH:{dst.name}")
                exp_len = int(raw_cl)
                if offset > 0 and status == 206:
                    if saved_etag and resp_etag and resp_etag != saved_etag:
                        raise RuntimeError(f"ETAG_MISMATCH_ON_RANGE_RESUME:{dst.name}")
                    cr_m = re.fullmatch(r"bytes\s+(\d+)-(\d+)/(\d+)", str(resp.headers.get("Content-Range") or "").strip())
                    if cr_m is None or int(cr_m.group(1)) != offset or int(cr_m.group(2)) < offset:
                        raise RuntimeError(f"INVALID_HTTP_CONTENT_RANGE:{dst.name}")
                    exp_slice = int(cr_m.group(2)) - offset + 1
                    exp_total = int(cr_m.group(3))
                    if exp_len != exp_slice or exp_total != offset + exp_slice:
                        raise RuntimeError(f"CONTENT_RANGE_LENGTH_MISMATCH:{dst.name}")
                    mode = "ab"
                elif status == 200:
                    exp_total = exp_len
                    mode = "wb"
                    if resp_etag:
                        etag_fp.write_text(resp_etag, encoding="utf-8")
                else:
                    raise RuntimeError(f"UNEXPECTED_HTTP_STATUS:{dst.name}:{status}")
                written = 0
                with part.open(mode) as fh:
                    while True:
                        chunk = resp.read(8 * 1024 * 1024)
                        if not chunk:
                            break
                        fh.write(chunk)
                        written += len(chunk)
                if written != exp_len or part.stat().st_size != exp_total:
                    raise RuntimeError(f"TRUNCATED_HTTP_STREAM:{dst.name}:{written}!={exp_len}")
        except urllib.error.HTTPError as exc:
            if exc.code != 416 or not part.is_file():
                raise
        _verify_downloaded_part(part, dst.name, expected_sha256)
        os.replace(part, dst)
        etag_fp.unlink(missing_ok=True)
    lock_fp.unlink(missing_ok=True)
    return dst.stat().st_size


def _stdlib_pull_bundle(
    workdir: Path,
    base_url: str,
    files: tuple[str, ...] = _PULL_ASSET_FILES,
    expected_sha256_map: dict[str, str] | None = None,
) -> dict[str, int]:
    root_u = base_url.rstrip("/")
    sha_map = DEFAULT_SHARD_SHA256 if expected_sha256_map is None else expected_sha256_map
    pulled = {
        fn: _stream_http_range_file(f"{root_u}/{fn}", workdir / fn, expected_sha256=sha_map.get(fn, ""))
        for fn in files
    }
    if (workdir / "qb_cortex_lite.py").is_file():
        os.chmod(workdir / "qb_cortex_lite.py", 0o755)
    return pulled


def cmd_pull(
    workdir: Path,
    source: str,
    dry_run: bool,
    *,
    base_url_override: str = "",
    expected_sha256_map: dict[str, str] | None = None,
) -> dict[str, object]:
    workdir.mkdir(parents=True, exist_ok=True)
    eff = _select_pull_mirror(source)
    cmd, mode = _resolve_pull_command(workdir, eff)
    if base_url_override:
        cmd, mode = ["python3-urllib-range", base_url_override, str(workdir)], "stdlib_http_range"
    if dry_run:
        return {"ok": True, "dry_run": True, "mirror": eff, "mode": mode, "command": cmd}
    pulled: dict[str, int] = {}
    if mode == "stdlib_http_range":
        eff_sha = DEFAULT_SHARD_SHA256 if expected_sha256_map is None else expected_sha256_map
        pulled = _stdlib_pull_bundle(workdir, cmd[1], expected_sha256_map=eff_sha)
    else:
        env = {**os.environ, "HF_HUB_ENABLE_HF_TRANSFER": os.environ.get("HF_HUB_ENABLE_HF_TRANSFER", "1")}
        subprocess.run(cmd, env=env, check=True)
    return {"ok": True, "mirror": eff, "mode": mode, "pulled": pulled, "healed": heal_split_shards(workdir), "preload": build_and_verify_preload(workdir)}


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
