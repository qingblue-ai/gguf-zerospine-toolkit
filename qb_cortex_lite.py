#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 QingBlue (@qingblue-ai | https://qing.blue)
# sota-leaf-ok: standalone zero-dependency stdlib inference sidecar
"""Zero-dependency inference exoskeleton for Qwen4-35B-A3B-ZeroSpine-512K.

Provides four deterministic capabilities on top of upstream llama-server:
1. Pinned-slot lease pool preventing concurrent KV / Gated-DeltaNet clobbering.
2. Token-198 monotonic same-slot KV hot splicing with read-only bwrap AST math.
3. Decoupled dark-room thinking_budget and guaranteed bright-room answer_room.
4. Optional 1-hop bwrap Python syntax/assertion check and SEARCH/REPLACE repair.
"""

from __future__ import annotations

import ast
import json
import math
import operator
import os
from pathlib import Path
import re
import sys
from typing import Any

CORTEX_LITE_VERSION = "1.3.1"
DEFAULT_PROXY_HOST = "127.0.0.1"
DEFAULT_PROXY_PORT = 8080
DEFAULT_UPSTREAM_HOST = "127.0.0.1"
DEFAULT_UPSTREAM_PORT = 8081
DEFAULT_SLOTS = 4
DEFAULT_ANSWER_ROOM = 4096
DEFAULT_MAX_CTX = 524288
MAX_MATH_EXPR_CHARS = 240
MAX_MATH_AST_NODES = 96
MAX_EXPONENT_ABS = 512
MAX_FACTORIAL_N = 170
MAX_LOG10_MAGNITUDE = 307.0
MAX_RESULT_BITS = 1024

_LATEX_FRAC_RE = re.compile(r"\\frac\s*\{([^{}]{1,120})\}\s*\{([^{}]{1,120})\}")
_LATEX_SQRT_RE = re.compile(r"\\sqrt\s*\{([^{}]{1,120})\}")
_LATEX_BINOM_RE = re.compile(r"\\binom\s*\{([^{}]{1,80})\}\s*\{([^{}]{1,80})\}")


class CortexLiteError(RuntimeError):
    """Fail-closed error raised on Cortex-Lite security or protocol violations."""


def _exact_finite_int(val: float, err_code: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise CortexLiteError(err_code)
    iv = int(val)
    if iv != val:
        raise CortexLiteError(err_code)
    return iv


def _bounded_factorial(x: float) -> int:
    n = _exact_finite_int(x, "FACTORIAL_DOMAIN_OUT_OF_RANGE")
    if n < 0 or n > MAX_FACTORIAL_N:
        raise CortexLiteError("FACTORIAL_DOMAIN_OUT_OF_RANGE")
    return math.factorial(n)


def _bounded_comb(n_raw: float, k_raw: float) -> int:
    n = _exact_finite_int(n_raw, "COMB_DOMAIN_OUT_OF_RANGE")
    k = _exact_finite_int(k_raw, "COMB_DOMAIN_OUT_OF_RANGE")
    if n < 0 or k < 0 or k > n or n > 512:
        raise CortexLiteError("COMB_DOMAIN_OUT_OF_RANGE")
    return math.comb(n, k)


def _bounded_perm(n_raw: float, k_raw: float | None = None) -> int:
    n = _exact_finite_int(n_raw, "PERM_DOMAIN_OUT_OF_RANGE")
    k = n if k_raw is None else _exact_finite_int(k_raw, "PERM_DOMAIN_OUT_OF_RANGE")
    if n < 0 or k < 0 or k > n or n > MAX_FACTORIAL_N:
        raise CortexLiteError("PERM_DOMAIN_OUT_OF_RANGE")
    return math.perm(n, k)


def _bounded_gcd(a_raw: float, b_raw: float) -> int:
    return math.gcd(_exact_finite_int(a_raw, "GCD_REQUIRES_INTEGERS"), _exact_finite_int(b_raw, "GCD_REQUIRES_INTEGERS"))


def _bounded_lcm(a_raw: float, b_raw: float) -> int:
    return math.lcm(_exact_finite_int(a_raw, "LCM_REQUIRES_INTEGERS"), _exact_finite_int(b_raw, "LCM_REQUIRES_INTEGERS"))


def _bounded_isqrt(x_raw: float) -> int:
    n = _exact_finite_int(x_raw, "ISQRT_DOMAIN_OUT_OF_RANGE")
    if n < 0:
        raise CortexLiteError("ISQRT_DOMAIN_OUT_OF_RANGE")
    return math.isqrt(n)


_SAFE_MATH_CONSTS: dict[str, float] = {"pi": math.pi, "e": math.e, "tau": math.tau}
_SAFE_MATH_FUNCS: dict[str, Any] = {
    "abs": abs,
    "acos": math.acos,
    "asin": math.asin,
    "atan": math.atan,
    "atan2": math.atan2,
    "ceil": math.ceil,
    "comb": _bounded_comb,
    "cos": math.cos,
    "cosh": math.cosh,
    "degrees": math.degrees,
    "exp": math.exp,
    "fabs": math.fabs,
    "factorial": _bounded_factorial,
    "floor": math.floor,
    "gcd": _bounded_gcd,
    "hypot": math.hypot,
    "isqrt": _bounded_isqrt,
    "lcm": _bounded_lcm,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "max": max,
    "min": min,
    "perm": _bounded_perm,
    "pow": math.pow,
    "radians": math.radians,
    "round": round,
    "sin": math.sin,
    "sinh": math.sinh,
    "sqrt": math.sqrt,
    "tan": math.tan,
    "tanh": math.tanh,
}
_BIN_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
_PASSTHROUGH_MATH_NODES = (
    ast.Expression,
    ast.Load,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.UAdd,
    ast.USub,
)


def normalize_math_expr(raw: str) -> str:
    if len(raw) > MAX_MATH_EXPR_CHARS * 2:
        raise CortexLiteError("INVALID_OR_OVERSIZED_MATH_EXPR")
    if raw.count("\\frac") > 4 or raw.count("\\sqrt") > 4 or raw.count("\\binom") > 4:
        raise CortexLiteError("LATEX_NESTING_CAP_EXCEEDED")
    text = raw.strip().strip("$").strip()
    for _ in range(3):
        text = _LATEX_FRAC_RE.sub(r"((\1)/(\2))", text)
        text = _LATEX_SQRT_RE.sub(r"sqrt(\1)", text)
        text = _LATEX_BINOM_RE.sub(r"comb(\1,\2)", text)
    replacements = (
        ("\\cdot", "*"),
        ("\\times", "*"),
        ("\\div", "/"),
        ("\\pi", "pi"),
        ("\\left(", "("),
        ("\\right)", ")"),
        ("^", "**"),
    )
    for src, dst in replacements:
        text = text.replace(src, dst)
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    return re.sub(r"\s+", " ", text).strip()


def _extract_const_num(node: ast.AST) -> float | None:
    if isinstance(node, ast.Constant) and not isinstance(node.value, bool) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        inner = _extract_const_num(node.operand)
        if inner is not None:
            return inner if isinstance(node.op, ast.UAdd) else -inner
    return None


def _check_power_bounds(base_val: float, exp_val: float) -> None:
    if abs(exp_val) > MAX_EXPONENT_ABS:
        raise CortexLiteError("EXPONENT_CAP_EXCEEDED")
    if base_val != 0.0 and abs(exp_val) * math.log10(max(1e-300, abs(base_val))) > MAX_LOG10_MAGNITUDE:
        raise CortexLiteError("POWER_MAGNITUDE_OVERFLOW_BLOCKED")


def _validate_pow_node(node: ast.BinOp) -> None:
    if any(isinstance(n, ast.Pow) for n in ast.walk(node.left)) or any(isinstance(n, ast.Pow) for n in ast.walk(node.right)):
        raise CortexLiteError("NESTED_POWER_TOWER_BLOCKED")
    exp_c = _extract_const_num(node.right)
    if exp_c is not None:
        base_c = _extract_const_num(node.left)
        _check_power_bounds(1.0 if base_c is None else base_c, exp_c)


def _check_math_leaf(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise CortexLiteError("NON_NUMERIC_CONSTANT_BLOCKED")
        if not math.isfinite(float(node.value)):
            raise CortexLiteError("NON_FINITE_CONSTANT_BLOCKED")
        return True
    if isinstance(node, ast.Name):
        if node.id not in _SAFE_MATH_CONSTS and node.id not in _SAFE_MATH_FUNCS:
            raise CortexLiteError(f"DISALLOWED_IDENTIFIER:{node.id}")
        return True
    return False


def _check_math_ast_node(node: ast.AST) -> None:
    if isinstance(node, _PASSTHROUGH_MATH_NODES) or _check_math_leaf(node):
        return
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return
    if isinstance(node, ast.BinOp) and isinstance(node.op, (*_BIN_OPS.keys(), ast.Pow)):
        if isinstance(node.op, ast.Pow):
            _validate_pow_node(node)
        return
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        if node.func.id in _SAFE_MATH_FUNCS and 1 <= len(node.args) <= 4:
            return
    raise CortexLiteError(f"DISALLOWED_AST_NODE:{type(node).__name__}")


def validate_pure_math_ast(expr: str) -> tuple[str, ast.Expression]:
    clean = normalize_math_expr(expr)
    if not clean or len(clean) > MAX_MATH_EXPR_CHARS:
        raise CortexLiteError("INVALID_OR_OVERSIZED_MATH_EXPR")
    try:
        tree = ast.parse(clean, mode="eval")
    except SyntaxError as exc:
        raise CortexLiteError("MATH_SYNTAX_INVALID") from exc
    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_MATH_AST_NODES:
        raise CortexLiteError("MATH_AST_NODE_BUDGET_EXCEEDED")
    for node in nodes:
        _check_math_ast_node(node)
    return clean, tree


def _ensure_finite_number(val: int | float) -> int | float:
    if isinstance(val, int) and val.bit_length() > MAX_RESULT_BITS:
        raise CortexLiteError("INTEGER_BITWIDTH_CAP_EXCEEDED")
    try:
        fval = float(val)
    except OverflowError as exc:
        raise CortexLiteError("NUMERIC_OVERFLOW_BLOCKED") from exc
    if not math.isfinite(fval):
        raise CortexLiteError("NON_FINITE_RESULT")
    return val


def _eval_pow(lhs: int | float, rhs: int | float) -> int | float:
    _check_power_bounds(float(lhs), float(rhs))
    return _ensure_finite_number(lhs**rhs)


def _eval_binop_or_call(node: ast.AST) -> int | float:
    if isinstance(node, ast.BinOp):
        lhs, rhs = _eval_validated_node(node.left), _eval_validated_node(node.right)
        raw = _eval_pow(lhs, rhs) if isinstance(node.op, ast.Pow) else _BIN_OPS[type(node.op)](lhs, rhs)
        return _ensure_finite_number(raw)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = _SAFE_MATH_FUNCS[node.func.id]
        args = [_eval_validated_node(arg) for arg in node.args]
        return _ensure_finite_number(fn(*args))
    raise CortexLiteError("UNREACHABLE_AST_STATE")


def _eval_validated_node(node: ast.AST) -> int | float:
    if isinstance(node, ast.Expression):
        return _eval_validated_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.Name):
        if node.id not in _SAFE_MATH_CONSTS:
            raise CortexLiteError(f"INVALID_VALUE_NAME:{node.id}")
        return _SAFE_MATH_CONSTS[node.id]
    if isinstance(node, ast.UnaryOp):
        operand = _eval_validated_node(node.operand)
        return +operand if isinstance(node.op, ast.UAdd) else -operand
    return _eval_binop_or_call(node)


def format_math_value(value: int | float) -> str:
    if isinstance(value, int):
        return str(value)
    fval = float(_ensure_finite_number(value))
    nearest = round(fval)
    if abs(fval) < 1e15 and abs(fval - nearest) <= 1e-12:
        return str(int(nearest))
    return f"{fval:.12g}"


def _eval_single_math_expr(raw: str) -> tuple[str, str]:
    clean, tree = validate_pure_math_ast(raw)
    try:
        return clean, format_math_value(_eval_validated_node(tree))
    except (ArithmeticError, ValueError, OverflowError) as exc:
        raise CortexLiteError(f"MATH_DOMAIN_OR_OVERFLOW_ERROR:{type(exc).__name__}") from exc


def _evaluate_math_in_process(expressions: list[str], *, strict: bool = False) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in expressions:
        try:
            clean, val = _eval_single_math_expr(raw)
            out[clean] = val
        except CortexLiteError:
            if strict:
                raise
    return out


def _run_sandbox_worker_fast(mode: str) -> int:
    if mode != "math":
        return 2
    raw = sys.stdin.buffer.read(1024 * 1024)
    req = json.loads(raw.decode("utf-8", errors="strict") or "{}")
    exprs = req.get("expressions")
    seq = [str(x) for x in exprs] if isinstance(exprs, list) else []
    res = _evaluate_math_in_process(seq, strict=bool(req.get("strict", False)))
    sys.stdout.write(json.dumps({"ok": True, "results": res}))
    return 0


if __name__ == "__main__" and len(sys.argv) == 3 and sys.argv[1] == "--sandbox-worker":
    raise SystemExit(_run_sandbox_worker_fast(sys.argv[2]))

import argparse  # noqa: E402
from collections.abc import Iterator, Mapping, Sequence  # noqa: E402
from contextlib import contextmanager, suppress  # noqa: E402
from dataclasses import dataclass  # noqa: E402
import hmac  # noqa: E402
import http.client  # noqa: E402
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # noqa: E402
import ipaddress  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402

_COMPLEX_TASK_RE = re.compile(
    r"(?:```|\bdef\s+\w+|\bclass\s+\w+|\bSELECT\b|\bimport\s+\w+|\\frac|\bprove\b|[=^*/]{2,}|\d+\s*[*^/+-]\s*\d+)",
    re.IGNORECASE,
)
_EXPLICIT_CALC_RE = re.compile(
    r"(?:<CortexCalc>\s*([^<]{1,240}?)\s*</CortexCalc>|\[CORTEX_CALC:\s*([^\]]{1,240}?)\s*\])",
    re.IGNORECASE,
)
_ARITH_EQ_RE = re.compile(
    r"((?:\(\s*)*-?\d+(?:\.\d+)?(?:\s*[-+*/^]\s*(?:\(\s*)*-?\d+(?:\.\d+)?(?:\s*\))*){1,8})\s*=\s*(-?\d+(?:\.\d+)?)"
)
_PIVOT_RE = re.compile(
    r"\b(?:wait|recalculate|re-evaluate|let\s+me\s+check\s+again|let\s+me\s+recompute|no,\s+that|actually,\s+let)\b",
    re.IGNORECASE,
)
_CODE_LINE_RE = re.compile(
    r"^\s*(?:def\s+|class\s+|return\b|for\s+|while\s+|if\s+|elif\s+|import\s+|from\s+|SELECT\b|INSERT\b|UPDATE\b|[{}()])"
)
_FENCED_PY_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_OPEN_FENCED_PY_RE = re.compile(r"```(?:python|py)[ \t]*\n", re.IGNORECASE)
_CLOSE_FENCED_LINE_RE = re.compile(r"(?:^|\n)[ \t]*```[ \t]*(?:\n|$)")
_BPE_TOKEN_ATOM_RE = re.compile(r"\d| (?=\d)|[A-Za-z]{1,9}|[^\x00-\x7F]|[^A-Za-z0-9\s]|\n| {2,4}")
_SEARCH_REPLACE_RE = re.compile(
    r"<<<<<<<\s*SEARCH\s*\n(.*?)\n=======\s*\n(.*?)\n>>>>>>>\s*REPLACE",
    re.DOTALL,
)
_UNSAFE_PYCHECK_IMPORTS: frozenset[str] = frozenset(
    {
        "_io",
        "builtins",
        "codecs",
        "ctypes",
        "fcntl",
        "fileinput",
        "http",
        "importlib",
        "multiprocessing",
        "os",
        "pathlib",
        "pty",
        "resource",
        "shutil",
        "signal",
        "socket",
        "subprocess",
        "tarfile",
        "tempfile",
        "threading",
        "zipfile",
        "urllib",
        "webbrowser",
    }
)


@dataclass(frozen=True)
class BudgetPlan:
    thinking_budget: int
    answer_room: int
    upstream_max_tokens: int
    enable_thinking: bool


@dataclass(frozen=True)
class SpliceDecision:
    action: str
    expressions: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class CortexProxyConfig:
    host: str = DEFAULT_PROXY_HOST
    port: int = DEFAULT_PROXY_PORT
    upstream_host: str = DEFAULT_UPSTREAM_HOST
    upstream_port: int = DEFAULT_UPSTREAM_PORT
    slots: int = DEFAULT_SLOTS
    slot_offset: int = 0
    default_answer_room: int = DEFAULT_ANSWER_ROOM
    max_ctx: int = DEFAULT_MAX_CTX
    verify_one_hop: bool = False
    require_bwrap: bool = True
    bwrap_timeout_ms: float = 500.0
    upstream_timeout_sec: float = 600.0
    gate_pin: str = ""
    verbose_http: bool = False


def is_loopback_host(host: str) -> bool:
    clean = host.strip().lower()
    if clean == "localhost":
        return True
    with suppress(ValueError):
        return ipaddress.ip_address(clean).is_loopback
    return False


_PRINTABLE_TOKEN_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_-]{0,127}$")
_WEAK_PIN_WORDS = ("password", "secret", "qwerty", "admin", "apikey", "letmein", "welcome", "qingblue_pin")
MIN_NON_LOOPBACK_PIN_CHARS = 20
MIN_NON_LOOPBACK_PIN_UNIQUE = 10
MIN_NON_LOOPBACK_PIN_ENTROPY_BITS = 72.0


def compute_pin_entropy_bits(raw_pin: str) -> float:
    if not raw_pin:
        return 0.0
    total = float(len(raw_pin))
    counts: dict[str, int] = {}
    for ch in raw_pin:
        counts[ch] = counts.get(ch, 0) + 1
    per_char = -sum((cnt / total) * math.log2(cnt / total) for cnt in counts.values())
    return total * per_char


def _has_monotonic_or_repeated_run(raw_pin: str, run_len: int = 4) -> bool:
    limit = len(raw_pin) - run_len + 1
    for idx in range(max(0, limit)):
        seg = raw_pin[idx : idx + run_len]
        diffs = [ord(seg[j + 1]) - ord(seg[j]) for j in range(run_len - 1)]
        if diffs in ([0, 0, 0], [1, 1, 1], [-1, -1, -1]):
            return True
    return False


def _is_weak_non_loopback_pin(raw_pin: str) -> bool:
    if len(raw_pin) < MIN_NON_LOOPBACK_PIN_CHARS or len(set(raw_pin)) < MIN_NON_LOOPBACK_PIN_UNIQUE:
        return True
    if compute_pin_entropy_bits(raw_pin) < MIN_NON_LOOPBACK_PIN_ENTROPY_BITS:
        return True
    low = raw_pin.lower()
    if any(word in low for word in _WEAK_PIN_WORDS):
        return True
    return _has_monotonic_or_repeated_run(raw_pin)


def redact_secret_text(text: str, secret: str) -> str:
    if not text or not secret:
        return text
    return text.replace(secret, "[REDACTED_GATE_PIN]")


def validate_gate_pin_format(raw_pin: str, *, require_min_len: bool = False) -> str:
    if not raw_pin:
        if require_min_len:
            raise CortexLiteError("NON_LOOPBACK_REQUIRES_LLAMA_GATE_PIN_MIN_16_CHARS")
        return ""
    if len(raw_pin) > 128 or not _PRINTABLE_TOKEN_RE.fullmatch(raw_pin):
        raise CortexLiteError("INVALID_GATE_PIN_CHARSET")
    if require_min_len and _is_weak_non_loopback_pin(raw_pin):
        raise CortexLiteError("NON_LOOPBACK_REQUIRES_HIGH_ENTROPY_LLAMA_GATE_PIN")
    return raw_pin


def verify_bearer_pin(auth_header: str, expected_pin: str) -> bool:
    if not expected_pin or not _PRINTABLE_TOKEN_RE.fullmatch(expected_pin):
        return False
    prefix = "bearer "
    raw = auth_header.strip()
    if len(raw) <= len(prefix) or raw[: len(prefix)].lower() != prefix:
        return False
    token = raw[len(prefix) :].strip()
    return hmac.compare_digest(token.encode("utf-8"), expected_pin.encode("utf-8"))


def extract_last_user_text(messages: Sequence[Mapping[str, Any]]) -> str:
    for msg in reversed(messages):
        if str(msg.get("role", "")) != "user":
            continue
        content = msg.get("content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, Sequence):
            return "\n".join(str(p.get("text", "")) for p in content if isinstance(p, Mapping))
    return ""


def estimate_token_count(text: str) -> int:
    if not text:
        return 0
    # shortcut(metric="bpe_token_ratio", limit=1.26, upgrade="gguf_vocab_bpe_table"): zero-dep single-digit BPE upper bound
    byte_floor = (len(text.encode("utf-8")) + 4) // 5
    atom_est = len(_BPE_TOKEN_ATOM_RE.findall(text))
    return max(1, byte_floor, atom_est)


def _read_positive_int(mapping: Mapping[str, Any], key: str) -> int:
    val = mapping.get(key)
    if isinstance(val, bool) or val is None:
        return 0
    with suppress(ValueError, TypeError):
        parsed = int(val)
        return parsed if parsed > 0 else 0
    return 0


def _is_thinking_enabled(payload: Mapping[str, Any]) -> bool:
    for key in ("chat_template_kwargs", "cortex_options"):
        sub = payload.get(key)
        if isinstance(sub, Mapping) and sub.get("enable_thinking") is False:
            return False
    return True


def _select_thinking_budget(user_text: str, opt_think: int, answer_room: int, avail: int) -> int:
    if opt_think > 0:
        raw = opt_think
    elif len(user_text) < 64 and not _COMPLEX_TASK_RE.search(user_text):
        raw = 384
    else:
        raw = min(4096, max(1536, answer_room // 2))
    return max(128, min(raw, max(128, avail - answer_room)))


def _compute_available_ctx_budget(msg_list: Sequence[Any], max_ctx: int) -> int:
    if int(max_ctx) < 1024:
        raise CortexLiteError("INVALID_MAX_CTX_BELOW_1024")
    prompt_text = "\n".join(str(m.get("content", "")) for m in msg_list if isinstance(m, Mapping))
    avail = int(max_ctx) - estimate_token_count(prompt_text) - 64
    if avail < 384:
        raise CortexLiteError("PROMPT_EXCEEDS_MAX_CTX_BUDGET")
    return avail


def resolve_decoupled_budgets(
    payload: Mapping[str, Any],
    *,
    default_answer_room: int = DEFAULT_ANSWER_ROOM,
    max_ctx: int = DEFAULT_MAX_CTX,
) -> BudgetPlan:
    raw_msgs = payload.get("messages")
    msg_list = raw_msgs if isinstance(raw_msgs, Sequence) else ()
    avail = _compute_available_ctx_budget(msg_list, max_ctx)
    caller_max = _read_positive_int(payload, "max_tokens") or _read_positive_int(payload, "max_completion_tokens")
    if not _is_thinking_enabled(payload):
        ans = min(avail, max(256, caller_max or default_answer_room))
        return BudgetPlan(thinking_budget=0, answer_room=ans, upstream_max_tokens=ans, enable_thinking=False)
    opts = payload.get("cortex_options")
    opt_map = opts if isinstance(opts, Mapping) else {}
    opt_ans = _read_positive_int(opt_map, "answer_room") or _read_positive_int(payload, "answer_room")
    answer_room = max(256, min(avail - 128, opt_ans or max(default_answer_room, caller_max)))
    opt_think = _read_positive_int(opt_map, "thinking_budget") or _read_positive_int(payload, "thinking_budget")
    think_budget = _select_thinking_budget(extract_last_user_text(msg_list).strip(), opt_think, answer_room, avail)
    return BudgetPlan(
        thinking_budget=think_budget,
        answer_room=answer_room,
        upstream_max_tokens=think_budget + answer_room,
        enable_thinking=True,
    )


def resolve_bwrap_binary() -> str:
    for candidate in ("/usr/bin/bwrap", shutil.which("bwrap") or ""):
        if candidate and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return ""


def _build_bwrap_worker_cmd(bwrap_bin: str, worker_mode: str) -> list[str]:
    self_path = str(Path(__file__).resolve())
    py_bin = "/usr/bin/python3" if os.path.isfile("/usr/bin/python3") else sys.executable
    return [
        bwrap_bin,
        "--ro-bind",
        "/usr",
        "/usr",
        "--ro-bind-try",
        "/bin",
        "/bin",
        "--ro-bind-try",
        "/lib",
        "/lib",
        "--ro-bind-try",
        "/lib64",
        "/lib64",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--ro-bind",
        self_path,
        "/tmp/qb_cortex_lite.py",
        "--unshare-all",
        "--die-with-parent",
        py_bin,
        "-I",
        "-S",
        "/tmp/qb_cortex_lite.py",
        "--sandbox-worker",
        worker_mode,
    ]


def _collect_validated_exprs(expressions: Sequence[str], *, strict: bool) -> list[str]:
    validated: list[str] = []
    for raw in expressions:
        try:
            clean, _ = validate_pure_math_ast(raw)
            if clean not in validated:
                validated.append(clean)
        except CortexLiteError:
            if strict:
                raise
    return validated


def _run_bwrap_math_subprocess(
    bwrap_bin: str,
    validated: list[str],
    *,
    timeout_ms: float,
    strict: bool,
) -> dict[str, str]:
    cmd = _build_bwrap_worker_cmd(bwrap_bin, "math")
    payload = json.dumps({"expressions": validated, "strict": strict}).encode("utf-8")
    try:
        proc = subprocess.run(
            cmd,
            input=payload,
            capture_output=True,
            timeout=max(0.05, float(timeout_ms) / 1000.0),
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise CortexLiteError("BWRAP_MATH_TIMEOUT") from exc
    if proc.returncode != 0:
        if strict:
            raise CortexLiteError(f"BWRAP_MATH_FAILED:{proc.returncode}")
        return {}
    parsed = json.loads(proc.stdout.decode("utf-8", errors="strict") or "{}")
    results = parsed.get("results")
    return {str(k): str(v) for k, v in results.items()} if isinstance(results, Mapping) else {}


def evaluate_bwrap_math(
    expressions: Sequence[str],
    *,
    timeout_ms: float = 500.0,
    require_bwrap: bool = True,
    strict: bool = False,
) -> dict[str, str]:
    validated = _collect_validated_exprs(expressions, strict=strict)
    if not validated:
        return {}
    bwrap_bin = resolve_bwrap_binary()
    if not bwrap_bin:
        if require_bwrap:
            raise CortexLiteError("BWRAP_BINARY_REQUIRED_BUT_MISSING")
        return _evaluate_math_in_process(validated, strict=strict)
    return _run_bwrap_math_subprocess(bwrap_bin, validated, timeout_ms=timeout_ms, strict=strict)


def preserve_gdn_token198_dark_prefix(dark_text: str) -> str:
    """Preserve leading newline (Token 198) right after <think> (Token 248068) for Gated-DeltaNet KV reuse."""
    body = dark_text
    if body.startswith("<think>"):
        body = body[len("<think>") :]
    if body.endswith("</think>"):
        body = body[: -len("</think>")]
    body = body.rstrip()
    if not body:
        return "\n"
    return body if body.startswith("\n") else "\n" + body


def _active_unverified_tail(dark_text: str) -> str:
    idx = dark_text.rfind("<CortexVerified ")
    if idx < 0:
        return dark_text
    nl = dark_text.find("\n", idx)
    return dark_text[nl + 1 :] if nl >= 0 else ""


def extract_explicit_calc_tags(dark_text: str) -> list[str]:
    tail = _active_unverified_tail(dark_text)
    out: list[str] = []
    for match in _EXPLICIT_CALC_RE.finditer(tail):
        expr = (match.group(1) or match.group(2) or "").strip()
        if expr and expr not in out:
            out.append(expr)
    return out


def _is_code_heavy_tail(tail: str) -> bool:
    lines = [ln for ln in tail.splitlines() if ln.strip()]
    if not lines:
        return False
    code_hits = sum(1 for ln in lines if _CODE_LINE_RE.search(ln))
    return (code_hits / float(len(lines))) >= 0.55


def detect_mental_math_loop(dark_text: str) -> tuple[bool, list[str]]:
    tail = _active_unverified_tail(dark_text)
    if _is_code_heavy_tail(tail):
        return False, []
    eq_matches = [m.group(1).strip() for m in _ARITH_EQ_RE.finditer(tail)]
    pivots = len(_PIVOT_RE.findall(tail))
    if len(eq_matches) < 5 and not (len(eq_matches) >= 3 and pivots >= 2):
        return False, []
    dedup_rev = list(dict.fromkeys(reversed(eq_matches)))[:3]
    dedup_rev.reverse()
    return True, dedup_rev


def evaluate_dark_stream_progress(
    dark_text: str,
    budget: BudgetPlan,
    *,
    splices_done: int,
    max_splices: int = 2,
) -> SpliceDecision:
    if budget.enable_thinking and budget.thinking_budget > 0:
        if estimate_token_count(dark_text) >= budget.thinking_budget:
            return SpliceDecision("budget_land", (), "thinking_budget_reached")
    if splices_done >= max_splices:
        return SpliceDecision("none", (), "")
    explicit = extract_explicit_calc_tags(dark_text)
    if explicit:
        return SpliceDecision("math_splice", tuple(explicit[:3]), "explicit_calc_tag")
    looped, candidates = detect_mental_math_loop(dark_text)
    if looped and candidates:
        return SpliceDecision("math_splice", tuple(candidates[:3]), "mental_math_loop")
    return SpliceDecision("none", (), "")


def format_cortex_verified_tags(verified: Mapping[str, str]) -> str:
    lines: list[str] = []
    for expr, val in verified.items():
        esc_expr = expr.replace("\\", "\\\\").replace('"', "'")
        esc_val = val.replace("\\", "\\\\").replace('"', "'")
        lines.append(f'<CortexVerified expr="{esc_expr}" value="{esc_val}"/>')
    return ("\n".join(lines) + "\n") if lines else ""


def build_same_slot_continuation_payload(
    base_payload: Mapping[str, Any],
    *,
    slot_id: int,
    dark_prefix: str,
    bridge_suffix: str,
    close_think: bool,
    remaining_tokens: int,
    stream: bool,
) -> dict[str, Any]:
    raw_dark = preserve_gdn_token198_dark_prefix(dark_prefix)
    clean_bridge = bridge_suffix.strip("\n")
    mid = f"{raw_dark}\n{clean_bridge}\n" if clean_bridge else f"{raw_dark}\n"
    prefill = f"<think>{mid}</think>\n" if close_think else f"<think>{mid}"
    raw_msgs = base_payload.get("messages")
    msgs = [dict(m) for m in raw_msgs if isinstance(m, Mapping)] if isinstance(raw_msgs, Sequence) else []
    if msgs and str(msgs[-1].get("role", "")) == "assistant":
        msgs[-1]["content"] = prefill
    else:
        msgs.append({"role": "assistant", "content": prefill})
    out = {k: v for k, v in base_payload.items() if k not in ("cortex_options", "thinking_budget", "answer_room")}
    orig_kw = out.get("chat_template_kwargs")
    kw = dict(orig_kw) if isinstance(orig_kw, Mapping) else {}
    kw["enable_thinking"] = True
    kw["continue_final_message"] = True
    out.update(
        {
            "messages": msgs,
            "id_slot": int(slot_id),
            "cache_prompt": True,
            "continue_final_message": True,
            "add_generation_prompt": False,
            "chat_template_kwargs": kw,
            "max_tokens": max(128, int(remaining_tokens)),
            "stream": bool(stream),
        }
    )
    return out


def extract_fenced_python_block(text: str) -> str:
    matches = _FENCED_PY_RE.findall(text or "")
    return matches[-1].strip() if matches else ""


def _extract_repair_target_code(text: str) -> tuple[str, bool]:
    opens = list(_OPEN_FENCED_PY_RE.finditer(text or ""))
    if not opens:
        return "", False
    tail = (text or "")[opens[-1].end() :]
    close_m = _CLOSE_FENCED_LINE_RE.search(tail)
    if close_m is not None:
        return tail[: close_m.start()].strip(), False
    return tail.strip(), True


def apply_search_replace_blocks(original_code: str, patch_text: str) -> str:
    blocks = _SEARCH_REPLACE_RE.findall(patch_text or "")
    if not blocks:
        candidate = extract_fenced_python_block(patch_text)
        return candidate if candidate else original_code
    updated = original_code
    applied = 0
    for search_part, replace_part in blocks:
        if search_part in updated:
            updated = updated.replace(search_part, replace_part, 1)
            applied += 1
    return updated if applied > 0 else original_code


def _imported_roots_from_node(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Import):
        return [alias.name.split(".")[0] for alias in node.names]
    if isinstance(node, ast.ImportFrom) and node.module:
        return [node.module.split(".")[0]]
    return []


_SAFE_SYS_ATTRS = frozenset(
    {
        "stdin",
        "stdout",
        "stderr",
        "setrecursionlimit",
        "getrecursionlimit",
        "set_int_max_str_digits",
        "get_int_max_str_digits",
        "maxsize",
        "float_info",
        "int_info",
        "exit",
        "byteorder",
        "version_info",
    }
)
_UNSAFE_PYCHECK_BUILTINS = frozenset(
    {
        "__import__",
        "eval",
        "exec",
        "compile",
        "breakpoint",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "__builtins__",
        "__loader__",
        "__spec__",
    }
)
_UNSAFE_FILE_ATTRS = frozenset({"open", "FileIO", "fdopen"})
_UNSAFE_FROM_NAMES = frozenset({"*", "open", "FileIO", "fdopen"})
_SAMPLE_HEADER_RE = re.compile(
    r"(?im)^[ \t]*(?:#{1,4}[ \t]*|\*\*[ \t]*)?"
    r"(Sample[ \t]+Input|Sample[ \t]+Output|\u6837\u4f8b\u8f93\u5165|\u6837\u4f8b\u8f93\u51fa)"
    r"[ \t]*(\d+)?[ \t]*(?:\*\*)?[ \t]*(?::[ \t]*([^\n]*))?$"
)
_FENCED_HEAD_RE = re.compile(r"\A[ \t]*```[^\n]*\n(.*?)^[ \t]*```", re.DOTALL | re.MULTILINE)
_BLANK_OR_STOP_RE = re.compile(
    r"(?im)(?:\n[ \t]*\n|^[ \t]*(?:#{1,4}[ \t]+\S|---+\s*$|\*\*(?:Explanation|Note|Constraints|Output|Sample)\b))"
)
_BWRAP_SMOKE_DRIVER_PY = """
import ast
import importlib.util
import json
import math
import resource
import subprocess
import sys

def _apply_rlimits():
    mem_cap = 768 * 1024 * 1024
    fsize_cap = 4 * 1024 * 1024
    for lim, cap in ((resource.RLIMIT_AS, mem_cap), (resource.RLIMIT_FSIZE, fsize_cap)):
        try:
            resource.setrlimit(lim, (cap, cap))
        except (OSError, ValueError):
            pass

def _val_eq(g, e):
    if (type(g) is bool) != (type(e) is bool):
        return False
    if isinstance(g, float) or isinstance(e, float):
        if isinstance(g, (int, float)) and isinstance(e, (int, float)):
            return math.isfinite(g) and math.isfinite(e) and abs(float(g) - float(e)) <= 1e-6 * max(1.0, abs(float(e)))
        return False
    return g == e

def _tok_eq(g, e):
    if g == e:
        return True
    if "." not in e and "e" not in e and "E" not in e:
        return False
    try:
        gf, ef = float(g), float(e)
    except ValueError:
        return False
    return math.isfinite(gf) and math.isfinite(ef) and abs(gf - ef) <= 1e-6 * max(1.0, abs(ef))

def _icpc_eq(gs, es):
    gt, et = gs.split(), es.split()
    return len(gt) == len(et) and all(_tok_eq(a, b) for a, b in zip(gt, et))

def _extract_doctests(prompt_text, entry_fn):
    lines = prompt_text.splitlines()
    cases = []
    idx = 0
    while idx < len(lines) and len(cases) < 4:
        st = lines[idx].strip()
        lhs_src, rhs_src, step = "", "", 1
        if st.startswith(">>>") and idx + 1 < len(lines):
            nxt = lines[idx + 1].strip()
            if nxt and not nxt.startswith((">>>", "...")):
                lhs_src, rhs_src, step = st[3:].strip(), nxt, 2
        elif "==" in st and entry_fn in st:
            parts = st.removeprefix("assert ").split("==", 1)
            lhs_src, rhs_src = parts[0].strip(), parts[1].strip().rstrip(",")
        if lhs_src:
            try:
                call = ast.parse(lhs_src, mode="eval").body
                if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == entry_fn:
                    if not any(isinstance(a, ast.Starred) for a in call.args) and not any(k.arg is None for k in call.keywords):
                        pos = tuple(ast.literal_eval(a) for a in call.args)
                        kws = {str(k.arg): ast.literal_eval(k.value) for k in call.keywords}
                        exp = ast.literal_eval(ast.parse(rhs_src, mode="eval").body)
                        cases.append((pos, kws, exp))
            except (SyntaxError, ValueError):
                pass
        idx += step
    return cases

def _run_stdin(cand, samples, t_sec):
    for idx, pair in enumerate(samples, 1):
        try:
            p = subprocess.run([sys.executable, "-I", "-S", cand], input=pair[0].encode("utf-8"), capture_output=True, timeout=t_sec, check=False)
        except subprocess.TimeoutExpired:
            sys.stderr.write(f"TLE_0: sample {idx} exceeded {t_sec:.2f}s")
            sys.exit(1)
        if p.returncode != 0:
            err = (p.stderr or p.stdout).decode("utf-8", errors="replace").strip()[-260:]
            sys.stderr.write(f"RE_0: sample {idx} exited {p.returncode}: {err}")
            sys.exit(1)
        got, exp = p.stdout.decode("utf-8", errors="replace").strip(), pair[1].strip()
        if not _icpc_eq(got, exp):
            sys.stderr.write(f"WA_0: sample {idx} mismatch: got {got[:80]!r} != expected {exp[:80]!r}")
            sys.exit(1)

def _main():
    req = json.loads(sys.stdin.read())
    cand = "/tmp/_qb_cand.py"
    with open(cand, "w", encoding="utf-8") as fh:
        fh.write(req["code"])
    _apply_rlimits()
    if req["mode"] == "stdin":
        _run_stdin(cand, req["samples"], max(0.2, float(req.get("per_case_sec", 0.7))))
        sys.exit(0)
    cases = _extract_doctests(req.get("prompt", ""), req["entry_fn"])
    if not cases and not req.get("has_assert"):
        sys.stdout.write("NO_DOCTEST")
        sys.exit(0)
    spec = importlib.util.spec_from_file_location("_qb_cand", cand)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if cases:
        fn = getattr(mod, req["entry_fn"], None)
        if not callable(fn):
            sys.stderr.write(f"RE_0: missing callable {req['entry_fn']!r}")
            sys.exit(1)
        for idx, (pos, kws, exp_val) in enumerate(cases, 1):
            got_val = fn(*pos, **kws)
            if not _val_eq(got_val, exp_val):
                sys.stderr.write(f"WA_0: doctest {idx} mismatch: got {got_val!r} != expected {exp_val!r}")
                sys.exit(1)

_main()
""".strip()


def _is_safe_open_zero(call: ast.Call) -> bool:
    args = [a.value if isinstance(a, ast.Constant) else None for a in call.args]
    kws = {k.arg: (k.value.value if isinstance(k.value, ast.Constant) else None) for k in call.keywords}
    no_dup_mode = len(args) + ("mode" in kws) <= 2
    mode = kws.pop("mode", args[1] if len(args) == 2 else "r")
    enc = kws.pop("encoding", "")
    fd0_ok = bool(args) and len(args) <= 2 and (type(args[0]), args[0]) == (int, 0)
    return fd0_ok and no_dup_mode and (not kws) and (mode in ("r", "rb")) and isinstance(enc, str)


def _check_unsafe_name_or_attr(node: ast.AST, safe_ids: set[int]) -> str:
    attr = getattr(node, "attr", "") if isinstance(node, ast.Attribute) else ""
    if attr.startswith("__") or attr in _UNSAFE_FILE_ATTRS:
        return f"unsafe_attr:{attr}"
    nid = node.id if isinstance(node, ast.Name) else ""
    bad_sys = (nid == "sys") & (id(node) not in safe_ids)
    bad_b = (nid in _UNSAFE_PYCHECK_BUILTINS) | ((nid == "open") & (id(node) not in safe_ids))
    return "unsafe_sys_bare_or_disallowed_attr" if bad_sys else ("", f"unsafe_builtin:{nid}")[bad_b]


def _check_pycheck_ast_node(node: ast.AST, safe_ids: set[int]) -> str:
    if isinstance(node, ast.Import):
        return ("", "unsafe_sys_import")[any(a.name.startswith("sys.") | ((a.name, a.asname is not None) == ("sys", True)) for a in node.names)]
    if isinstance(node, ast.ImportFrom):
        names = {a.name for a in node.names}
        sys_bad = ((node.module or "").split(".", 1)[0] == "sys") & ((node.level, node.module, names <= _SAFE_SYS_ATTRS) != (0, "sys", True))
        return ("", "unsafe_from_import")[bool(names & _UNSAFE_FROM_NAMES) | sys_bad]
    return _check_unsafe_name_or_attr(node, safe_ids)


def _collect_safe_ast_name_ids(nodes: list[ast.AST]) -> set[int]:
    sys_ok = {
        id(n.value)
        for n in nodes
        if isinstance(n, ast.Attribute) and (type(n.ctx), type(n.value), getattr(n.value, "id", ""), n.attr in _SAFE_SYS_ATTRS) == (ast.Load, ast.Name, "sys", True)
    }
    open_ok = {
        id(n.func)
        for n in nodes
        if isinstance(n, ast.Call) and (type(n.func), getattr(n.func, "id", ""), _is_safe_open_zero(n)) == (ast.Name, "open", True)
    }
    return sys_ok | open_ok


def _inspect_pycheck_safety(tree: ast.AST) -> tuple[bool, bool, str]:
    nodes = list(ast.walk(tree))
    safe_ids = _collect_safe_ast_name_ids(nodes)
    has_assert = any(isinstance(n, ast.Assert) for n in nodes)
    for node in nodes:
        bad_roots = [r for r in _imported_roots_from_node(node) if r in _UNSAFE_PYCHECK_IMPORTS]
        err = f"unsafe_import:{bad_roots[0]}" if bad_roots else _check_pycheck_ast_node(node, safe_ids)
        if err:
            return False, has_assert, err
    return True, has_assert, ""


def _node_reads_stdin(node: ast.AST, in_names: set[str], s_ids: set[int]) -> bool:
    if isinstance(node, ast.Name):
        return (node.id in in_names) | ((node.id == "open") & (id(node) in s_ids))
    return isinstance(node, ast.Attribute) and (type(node.value), getattr(node.value, "id", ""), node.attr) == (ast.Name, "sys", "stdin")


def _detect_code_io_entrypoint(tree: ast.AST) -> tuple[str, str]:
    nodes = list(ast.walk(tree))
    s_ids = _collect_safe_ast_name_ids(nodes)
    in_names = {"input"} | {a.asname or "stdin" for n in nodes if isinstance(n, ast.ImportFrom) and n.module == "sys" for a in n.names if a.name == "stdin"}
    if any(_node_reads_stdin(n, in_names, s_ids) for n in nodes):
        return ("stdin", "")
    fns = [s.name for s in getattr(tree, "body", ()) if isinstance(s, ast.FunctionDef)]
    chosen = ([n for n in fns if not n.startswith("_") and n not in {"main", "solve"}] or fns or [""])[-1]
    return ("function", chosen) if chosen else ("none", "")


def _clean_sample_body(raw_chunk: str, *, keep_internal_blanks: bool = False) -> str:
    stripped = raw_chunk.lstrip(" \t\n")
    mf = _FENCED_HEAD_RE.search(stripped)
    ms = None if (mf is not None or keep_internal_blanks) else _BLANK_OR_STOP_RE.search(stripped)
    body = mf.group(1) if mf is not None else (stripped[: ms.start()] if ms is not None else stripped)
    clean = body.strip("\n")
    return f"{clean}\n" if clean else ""


def extract_public_stdin_samples(prompt_text: str, max_samples: int = 4) -> list[tuple[str, str]]:
    norm = (prompt_text or "").replace("\r\n", "\n").replace("\r", "\n")
    matches = list(_SAMPLE_HEADER_RE.finditer(norm))
    starts = [m.start() for m in matches] + [len(norm)]
    buckets: tuple[dict[str, str], dict[str, str]] = ({}, {})
    cnt = [0, 0]
    for idx, m in enumerate(matches):
        slot = (1, 0)[("input" in m.group(1).lower()) | ("\u8f93\u5165" in m.group(1))]
        cnt[slot] += 1
        inline = (m.group(3) or "").strip()
        body_raw = f"{inline}\n{norm[m.end() : starts[idx + 1]]}" if inline else norm[m.end() : starts[idx + 1]]
        buckets[slot].setdefault(m.group(2) or str(cnt[slot]), _clean_sample_body(body_raw, keep_internal_blanks=(slot == 0) & (idx + 1 < len(matches))))
    return [(v, buckets[1][k]) for k, v in buckets[0].items() if v.strip() and buckets[1].get(k, "").strip()][: max(0, max_samples)]


def _build_bwrap_stdin_py_cmd(bwrap_bin: str, driver_code: str = "") -> list[str]:
    py_bin = "/usr/bin/python3" if os.path.isfile("/usr/bin/python3") else sys.executable
    tail = [py_bin, "-I", "-S", "-c", driver_code] if driver_code else [py_bin, "-I", "-S", "-"]
    return [
        bwrap_bin,
        "--ro-bind",
        "/usr",
        "/usr",
        "--ro-bind-try",
        "/bin",
        "/bin",
        "--ro-bind-try",
        "/lib",
        "/lib",
        "--ro-bind-try",
        "/lib64",
        "/lib64",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--unshare-all",
        "--die-with-parent",
        *tail,
    ]


def _execute_bwrap_pycheck(
    bwrap_bin: str,
    stdin_payload: str,
    timeout_ms: float,
    *,
    driver_code: str = "",
    stage_label: str = "bwrap_assert",
) -> dict[str, Any]:
    cmd = _build_bwrap_stdin_py_cmd(bwrap_bin, driver_code=driver_code)
    try:
        proc = subprocess.run(
            cmd,
            input=stdin_payload.encode("utf-8"),
            capture_output=True,
            timeout=max(0.08, float(timeout_ms) / 1000.0),
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "stage": "bwrap_timeout", "error": f"TimeoutExpired during {stage_label}"}
    if proc.returncode == 0:
        if (stage_label, proc.stdout) == ("bwrap_doctest", b"NO_DOCTEST"):
            return {"ok": True, "stage": "syntax_only", "error": "", "note": "no_inline_assert"}
        return {"ok": True, "stage": stage_label, "error": ""}
    err = (proc.stderr or proc.stdout).decode("utf-8", errors="replace").strip()
    return {"ok": False, "stage": stage_label, "error": err[-400:]}


def _dispatch_bwrap_smoke_mode(
    bwrap_bin: str,
    code_text: str,
    prompt_text: str,
    mode: str,
    entry_fn: str,
    samples: list[tuple[str, str]],
    has_assert: bool,
    timeout_ms: float,
) -> dict[str, Any]:
    if samples:
        eff_ms = max(float(timeout_ms), 650.0 * len(samples) + 450.0)
        body = json.dumps({"code": code_text, "mode": "stdin", "samples": samples, "per_case_sec": min(1.5, (eff_ms / 1000.0) / len(samples))})
        return _execute_bwrap_pycheck(bwrap_bin, body, eff_ms, driver_code=_BWRAP_SMOKE_DRIVER_PY, stage_label="bwrap_sample_io")
    if mode == "function":
        body = json.dumps({"code": code_text, "mode": "function", "entry_fn": entry_fn, "prompt": prompt_text, "has_assert": has_assert})
        return _execute_bwrap_pycheck(bwrap_bin, body, max(float(timeout_ms), 1100.0), driver_code=_BWRAP_SMOKE_DRIVER_PY, stage_label="bwrap_doctest")
    return _execute_bwrap_pycheck(bwrap_bin, code_text, timeout_ms)


def verify_python_code_in_bwrap(
    code_text: str,
    *,
    prompt_text: str = "",
    timeout_ms: float = 650.0,
    require_bwrap: bool = True,
) -> dict[str, Any]:
    if not code_text.strip():
        return {"ok": True, "stage": "no_code", "error": ""}
    try:
        tree = ast.parse(code_text)
    except SyntaxError as exc:
        return {"ok": False, "stage": "syntax", "error": f"SyntaxError line {exc.lineno}: {exc.msg}"}
    safe_exec, has_assert, reason = _inspect_pycheck_safety(tree)
    mode, entry_fn = _detect_code_io_entrypoint(tree) if (safe_exec and prompt_text.strip()) else ("none", "")
    samples = extract_public_stdin_samples(prompt_text) if mode == "stdin" else []
    if safe_exec and mode == "stdin" and not samples and _SAMPLE_HEADER_RE.search(prompt_text or ""):
        return {"ok": False, "stage": "sample_parse_error", "error": "UNPAIRED_OR_EMPTY_PUBLIC_SAMPLE_HEADER"}
    if (not safe_exec) | ((not samples) & (mode != "function") & (not has_assert)):
        return {"ok": True, "stage": "syntax_only", "error": "", "note": reason or "no_inline_assert"}
    bwrap_bin = resolve_bwrap_binary()
    if not bwrap_bin:
        return ({"ok": True, "stage": "syntax_only", "error": "", "note": "bwrap_unavailable"}, {"ok": False, "stage": "bwrap_missing", "error": "BWRAP_BINARY_REQUIRED_BUT_MISSING"})[require_bwrap]
    return _dispatch_bwrap_smoke_mode(bwrap_bin, code_text, prompt_text, mode, entry_fn, samples, has_assert, timeout_ms)

class PinnedSlotArbiter:
    """Thread-safe LIFO slot lease pool maximizing hot-slot KV reuse without concurrent collision."""

    def __init__(self, num_slots: int = DEFAULT_SLOTS, slot_offset: int = 0) -> None:
        if int(num_slots) < 1 or int(slot_offset) < 0:
            raise CortexLiteError("SLOTS_MUST_BE_POSITIVE")
        self._num_slots = int(num_slots)
        self._slot_offset = int(slot_offset)
        self._cond = threading.Condition()
        self._free: list[int] = list(range(self._slot_offset + self._num_slots - 1, self._slot_offset - 1, -1))
        self._active = 0
        self._total_leases = 0

    @property
    def num_slots(self) -> int:
        return self._num_slots

    def snapshot(self) -> dict[str, int]:
        with self._cond:
            return {
                "num_slots": self._num_slots,
                "active_leases": self._active,
                "free_slots": len(self._free),
                "total_leases": self._total_leases,
            }

    @contextmanager
    def lease(self, timeout_sec: float = 120.0) -> Iterator[int]:
        deadline = time.monotonic() + max(0.05, float(timeout_sec))
        with self._cond:
            while not self._free:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise CortexLiteError("SLOT_POOL_LEASE_TIMEOUT")
                self._cond.wait(timeout=rem)
            slot_id = self._free.pop()
            self._active += 1
            self._total_leases += 1
        try:
            yield slot_id
        finally:
            with self._cond:
                self._free.append(slot_id)
                self._active -= 1
                self._cond.notify()


def _parse_sse_data_line(raw_line: bytes) -> tuple[bool, dict[str, Any] | None]:
    line = raw_line.decode("utf-8", errors="replace").strip()
    if not line or not line.startswith("data:"):
        return False, None
    data_str = line[5:].strip()
    if data_str == "[DONE]":
        return True, None
    with suppress(json.JSONDecodeError):
        parsed = json.loads(data_str)
        if isinstance(parsed, dict):
            return False, parsed
    return False, None


def _upstream_headers(*, has_body: bool, sse: bool = False, gate_pin: str = "") -> dict[str, str]:
    hdrs: dict[str, str] = {}
    if has_body:
        hdrs["Content-Type"] = "application/json"
    if sse:
        hdrs["Accept"] = "text/event-stream"
    if gate_pin:
        hdrs["Authorization"] = f"Bearer {validate_gate_pin_format(gate_pin)}"
    return hdrs


def iter_upstream_sse_chunks(
    host: str,
    port: int,
    payload: Mapping[str, Any],
    *,
    timeout_sec: float = 600.0,
    gate_pin: str = "",
) -> Iterator[dict[str, Any]]:
    body = json.dumps(dict(payload)).encode("utf-8")
    conn = http.client.HTTPConnection(host, int(port), timeout=float(timeout_sec))
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=body,
            headers=_upstream_headers(has_body=True, sse=True, gate_pin=gate_pin),
        )
        resp = conn.getresponse()
        if resp.status != 200:
            raw_err = redact_secret_text(resp.read(4096).decode("utf-8", errors="replace"), gate_pin)
            raise CortexLiteError(f"UPSTREAM_HTTP_{resp.status}:{raw_err[:240]}")
        while True:
            raw_line = resp.fp.readline()
            if not raw_line:
                break
            done, parsed = _parse_sse_data_line(raw_line)
            if done:
                break
            if parsed is not None:
                yield parsed
    finally:
        with suppress(Exception):
            conn.close()


def call_upstream_json(
    host: str,
    port: int,
    method: str,
    path: str,
    payload: Mapping[str, Any] | None = None,
    *,
    timeout_sec: float = 120.0,
    gate_pin: str = "",
) -> tuple[int, bytes]:
    conn = http.client.HTTPConnection(host, int(port), timeout=float(timeout_sec))
    try:
        body = json.dumps(dict(payload)).encode("utf-8") if payload is not None else None
        headers = _upstream_headers(has_body=body is not None, sse=False, gate_pin=gate_pin)
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        with suppress(Exception):
            conn.close()


def _extract_chunk_delta_pieces(chunk: Mapping[str, Any]) -> tuple[str, str, str | None]:
    choices = chunk.get("choices")
    if not isinstance(choices, Sequence) or not choices:
        return "", "", None
    c0 = choices[0] if isinstance(choices[0], Mapping) else {}
    delta = c0.get("delta")
    dmap = delta if isinstance(delta, Mapping) else {}
    reasoning = str(dmap.get("reasoning_content") or "")
    content = str(dmap.get("content") or "")
    finish = c0.get("finish_reason")
    return reasoning, content, (str(finish) if finish is not None else None)


def _make_sse_delta_chunk(
    model_name: str,
    *,
    content: str = "",
    reasoning: str = "",
    finish_reason: str | None = None,
) -> dict[str, Any]:
    delta: dict[str, Any] = {}
    if reasoning:
        delta["reasoning_content"] = reasoning
    if content:
        delta["content"] = content
    return {
        "id": f"chatcmpl-cortex-{int(time.time() * 1000)}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model_name,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


@dataclass
class _StreamPassState:
    dark_buf: str = ""
    bright_buf: str = ""
    in_inline_think: bool = False
    think_closed: bool = False
    uses_reasoning_field: bool = False
    model_name: str = "Qwen4-35B-A3B-ZeroSpine-512K"
    finish_reason: str = "stop"
    last_decision: SpliceDecision = SpliceDecision("none", (), "")
    verified_math: dict[str, str] | None = None


def _open_inline_think_segment(state: _StreamPassState, combined: str) -> None:
    if "<think>" not in combined:
        state.think_closed = True
        state.bright_buf += combined
        return
    state.in_inline_think = True
    after_open = combined.split("<think>", 1)[1]
    if "</think>" in after_open:
        dark_part, bright_part = after_open.split("</think>", 1)
        state.dark_buf = dark_part
        state.bright_buf += bright_part.removeprefix("\n")
        state.think_closed = True
    else:
        state.dark_buf = after_open


def _consume_content_piece(state: _StreamPassState, content: str) -> None:
    if not content:
        return
    if state.think_closed:
        state.bright_buf += content
        return
    if not state.in_inline_think and not state.uses_reasoning_field:
        _open_inline_think_segment(state, state.dark_buf + content)
        return
    combined = state.dark_buf + content
    if "</think>" in combined:
        before_close, after_close = combined.split("</think>", 1)
        state.dark_buf = before_close
        state.bright_buf += after_close.removeprefix("\n")
        state.in_inline_think = False
        state.think_closed = True
    else:
        state.dark_buf = combined


def _route_reasoning_delta(state: _StreamPassState, reasoning_piece: str) -> None:
    state.uses_reasoning_field = True
    if state.think_closed:
        state.bright_buf += reasoning_piece
        return
    combined = state.dark_buf + reasoning_piece
    if "</think>" in combined:
        before_close, after_close = combined.split("</think>", 1)
        state.dark_buf = before_close
        state.bright_buf += after_close.removeprefix("\n")
        state.in_inline_think = False
        state.think_closed = True
        return
    state.dark_buf = combined


def _ingest_chunk_into_state(state: _StreamPassState, chunk: Mapping[str, Any]) -> None:
    if isinstance(chunk.get("model"), str) and chunk["model"]:
        state.model_name = str(chunk["model"])
    reasoning, content, finish = _extract_chunk_delta_pieces(chunk)
    if reasoning:
        _route_reasoning_delta(state, reasoning)
    if content:
        if state.uses_reasoning_field and not state.in_inline_think:
            state.think_closed = True
        _consume_content_piece(state, content)
    if finish:
        state.finish_reason = finish


class CortexLiteEngine:
    """Stateless same-slot KV continuation and verification engine."""

    def __init__(self, config: CortexProxyConfig) -> None:
        self.config = config
        self.pool = PinnedSlotArbiter(config.slots, config.slot_offset)

    def _prepare_pass1_payload(self, raw_payload: Mapping[str, Any], slot_id: int, budget: BudgetPlan) -> dict[str, Any]:
        out = {k: v for k, v in raw_payload.items() if k not in ("cortex_options", "thinking_budget", "answer_room")}
        out["id_slot"] = int(slot_id)
        out["cache_prompt"] = True
        out["max_tokens"] = int(budget.upstream_max_tokens)
        out["stream"] = True
        return out

    def _stream_single_pass(
        self,
        cur_payload: Mapping[str, Any],
        state: _StreamPassState,
        budget: BudgetPlan,
        splices_done: int,
    ) -> Iterator[bytes]:
        state.last_decision = SpliceDecision("none", (), "")
        for chunk in iter_upstream_sse_chunks(
            self.config.upstream_host,
            self.config.upstream_port,
            cur_payload,
            timeout_sec=self.config.upstream_timeout_sec,
            gate_pin=self.config.gate_pin,
        ):
            _ingest_chunk_into_state(state, chunk)
            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8")
            if not state.think_closed:
                decision = evaluate_dark_stream_progress(state.dark_buf, budget, splices_done=splices_done)
                if decision.action != "none":
                    state.last_decision = decision
                    break

    def stream_completion_events(self, raw_payload: Mapping[str, Any]) -> Iterator[bytes]:
        budget = resolve_decoupled_budgets(
            raw_payload,
            default_answer_room=self.config.default_answer_room,
            max_ctx=self.config.max_ctx,
        )
        with self.pool.lease(timeout_sec=self.config.upstream_timeout_sec) as slot_id:
            yield from self._run_pinned_slot_stream(raw_payload, slot_id, budget)

    def _run_pinned_slot_stream(self, raw_payload: Mapping[str, Any], slot_id: int, budget: BudgetPlan) -> Iterator[bytes]:
        state = _StreamPassState(think_closed=not budget.enable_thinking, verified_math={})
        cur_payload = self._prepare_pass1_payload(raw_payload, slot_id, budget)
        splices_done, soft_landed = 0, False
        for _ in range(4):
            yield from self._stream_single_pass(cur_payload, state, budget, splices_done)
            self._promote_premature_think_eos(state, soft_landed)
            if state.last_decision.action == "none":
                break
            soft_landed = soft_landed or state.last_decision.action != "math_splice"
            next_p, bridge_events = self._handle_splice_decision(raw_payload, slot_id, budget, state, state.last_decision)
            yield from bridge_events
            if next_p is None:
                break
            if state.last_decision.action == "math_splice":
                splices_done += 1
            cur_payload = next_p
        yield b"data: [DONE]\n\n"

    def _build_math_splice_step(
        self,
        raw_payload: Mapping[str, Any],
        slot_id: int,
        budget: BudgetPlan,
        state: _StreamPassState,
        expressions: Sequence[str],
        events: list[bytes],
    ) -> tuple[dict[str, Any] | None, list[bytes]]:
        verified = evaluate_bwrap_math(
            expressions,
            timeout_ms=self.config.bwrap_timeout_ms,
            require_bwrap=self.config.require_bwrap,
        )
        tag_block = format_cortex_verified_tags(verified)
        if not tag_block:
            return None, events
        if state.verified_math is not None:
            state.verified_math.update(verified)
        state.dark_buf = state.dark_buf.rstrip() + "\n" + tag_block
        chunk = _make_sse_delta_chunk(
            state.model_name,
            reasoning=("\n" + tag_block) if state.uses_reasoning_field else "",
            content="" if state.uses_reasoning_field else ("\n" + tag_block),
        )
        events.append(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
        state.in_inline_think = True
        state.think_closed = False
        rem_think = max(128, budget.thinking_budget - estimate_token_count(state.dark_buf))
        next_p = build_same_slot_continuation_payload(
            raw_payload,
            slot_id=slot_id,
            dark_prefix=state.dark_buf,
            bridge_suffix="",
            close_think=False,
            remaining_tokens=rem_think + budget.answer_room,
            stream=True,
        )
        return next_p, events

    def _handle_splice_decision(
        self,
        raw_payload: Mapping[str, Any],
        slot_id: int,
        budget: BudgetPlan,
        state: _StreamPassState,
        decision: SpliceDecision,
    ) -> tuple[dict[str, Any] | None, list[bytes]]:
        events: list[bytes] = [f": cortex-{decision.action} slot={slot_id}\n\n".encode("utf-8")]
        if decision.action == "math_splice":
            return self._build_math_splice_step(raw_payload, slot_id, budget, state, decision.expressions, events)
        state.think_closed = True
        if not state.uses_reasoning_field and state.in_inline_think:
            close_chunk = _make_sse_delta_chunk(state.model_name, content="\n</think>\n")
            events.append(f"data: {json.dumps(close_chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
        next_p = build_same_slot_continuation_payload(
            raw_payload,
            slot_id=slot_id,
            dark_prefix=state.dark_buf,
            bridge_suffix="",
            close_think=True,
            remaining_tokens=budget.answer_room,
            stream=True,
        )
        return next_p, events

    def run_json_completion(self, raw_payload: Mapping[str, Any]) -> dict[str, Any]:
        budget = resolve_decoupled_budgets(
            raw_payload,
            default_answer_room=self.config.default_answer_room,
            max_ctx=self.config.max_ctx,
        )
        opts = raw_payload.get("cortex_options")
        want_verify = bool(self.config.verify_one_hop or (isinstance(opts, Mapping) and opts.get("verify_one_hop")))
        with self.pool.lease(timeout_sec=self.config.upstream_timeout_sec) as slot_id:
            return self._execute_json_on_slot(raw_payload, slot_id, budget, want_verify=want_verify)

    def _execute_json_on_slot(
        self,
        raw_payload: Mapping[str, Any],
        slot_id: int,
        budget: BudgetPlan,
        *,
        want_verify: bool,
    ) -> dict[str, Any]:
        state = _StreamPassState(think_closed=not budget.enable_thinking, verified_math={})
        cur_payload = self._prepare_pass1_payload(raw_payload, slot_id, budget)
        splices_done = 0
        soft_landed = False
        for _ in range(4):
            for _frame in self._stream_single_pass(cur_payload, state, budget, splices_done):
                pass
            self._promote_premature_think_eos(state, soft_landed)
            if state.last_decision.action == "none":
                break
            next_p, _ = self._handle_splice_decision(raw_payload, slot_id, budget, state, state.last_decision)
            if next_p is None:
                break
            if state.last_decision.action == "math_splice":
                splices_done += 1
            else:
                soft_landed = True
            cur_payload = next_p
        final_ans, repaired = self._maybe_repair_one_hop(
            raw_payload,
            slot_id,
            state.bright_buf,
            want_verify=want_verify,
            answer_room=budget.answer_room,
        )
        return self._format_json_response(state, final_ans, slot_id, budget, splices_done, soft_landed, repaired)

    def _request_one_hop_patch(
        self,
        raw_payload: Mapping[str, Any],
        slot_id: int,
        answer_text: str,
        error_msg: str,
        *,
        repair_max_tokens: int = 2048,
    ) -> str:
        raw_msgs = raw_payload.get("messages")
        msgs = [dict(m) for m in raw_msgs if isinstance(m, Mapping)] if isinstance(raw_msgs, Sequence) else []
        msgs.append({"role": "assistant", "content": answer_text})
        msgs.append(
            {
                "role": "user",
                "content": (
                    f"Verification failed ({error_msg}). Re-verify the problem rules and sample trace, then emit "
                    "a minimal <<<<<<< SEARCH / ======= / >>>>>>> REPLACE patch or complete ```python ... ``` block fixing the bug."
                ),
            }
        )
        if int(repair_max_tokens) < 256 or float(self.config.upstream_timeout_sec) <= 0.0:
            raise CortexLiteError("INVALID_REPAIR_BUDGET_OR_TIMEOUT")
        t_cap = min(240.0, float(self.config.upstream_timeout_sec))
        repair_req: dict[str, Any] = {
            "model": raw_payload.get("model", "Qwen4-35B-A3B-ZeroSpine-512K"),
            "messages": msgs,
            "id_slot": int(slot_id),
            "cache_prompt": True,
            "max_tokens": min(8192, int(repair_max_tokens)),
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": True},
            "stream": False,
        }
        msg = self._post_nonstream_choice_msg(repair_req, t_cap)
        content = str(msg.get("content") or "").strip()
        if "</think>" in content:
            content = content.split("</think>", 1)[1].strip()
        rc = str(msg.get("reasoning_content") or "")
        if not content and rc.strip():
            land_p = build_same_slot_continuation_payload(
                {"model": repair_req["model"], "messages": msgs, "temperature": 0.0},
                slot_id=slot_id,
                dark_prefix=rc,
                bridge_suffix="",
                close_think=True,
                remaining_tokens=min(8192, int(repair_max_tokens)),
                stream=False,
            )
            content = str(self._post_nonstream_choice_msg(land_p, t_cap).get("content") or "").strip()
        return content

    @staticmethod
    def _promote_premature_think_eos(state: _StreamPassState, soft_landed: bool) -> None:
        if (state.last_decision.action, state.think_closed, soft_landed, bool(state.dark_buf.strip()), bool(state.bright_buf.strip())) == ("none", False, False, True, False):
            state.last_decision = SpliceDecision("budget_land", (), "premature_think_eos")

    def _post_nonstream_choice_msg(self, req_obj: Mapping[str, Any], timeout_sec: float) -> Mapping[str, Any]:
        with suppress(OSError, ValueError, CortexLiteError):
            status, body = call_upstream_json(
                self.config.upstream_host,
                self.config.upstream_port,
                "POST",
                "/v1/chat/completions",
                req_obj,
                timeout_sec=timeout_sec,
                gate_pin=self.config.gate_pin,
            )
            choices = json.loads(body.decode("utf-8", errors="replace") or "{}").get("choices") if status == 200 else None
            msg = choices[0].get("message") if isinstance(choices, Sequence) and choices and isinstance(choices[0], Mapping) else None
            return msg if isinstance(msg, Mapping) else {}
        return {}

    def _maybe_repair_one_hop(
        self,
        raw_payload: Mapping[str, Any],
        slot_id: int,
        answer_text: str,
        *,
        want_verify: bool,
        answer_room: int = DEFAULT_ANSWER_ROOM,
    ) -> tuple[str, bool]:
        if not want_verify:
            return answer_text, False
        code_block, was_unclosed = _extract_repair_target_code(answer_text)
        if not code_block:
            return answer_text, False
        raw_m = raw_payload.get("messages")
        user_prompt = extract_last_user_text([m for m in raw_m if isinstance(m, Mapping)] if isinstance(raw_m, list) else ())
        check1 = (
            {"ok": False, "error": "Truncated unclosed ```python block"}
            if was_unclosed
            else verify_python_code_in_bwrap(code_block, prompt_text=user_prompt, require_bwrap=self.config.require_bwrap)
        )
        if check1.get("ok"):
            return answer_text, False
        patch_reply = self._request_one_hop_patch(
            raw_payload,
            slot_id,
            answer_text,
            str(check1.get("error", "")),
            repair_max_tokens=answer_room,
        )
        patched_code = (
            extract_fenced_python_block(patch_reply)
            if was_unclosed
            else apply_search_replace_blocks(code_block, patch_reply)
        )
        if not patched_code or patched_code == code_block:
            return answer_text, False
        check2 = verify_python_code_in_bwrap(patched_code, prompt_text=user_prompt, require_bwrap=self.config.require_bwrap)
        if not self._is_verified_repair_outcome(check2, was_unclosed=was_unclosed):
            return answer_text, False
        if was_unclosed:
            return f"```python\n{patched_code}\n```", True
        return answer_text.replace(code_block, patched_code, 1), True

    @staticmethod
    def _is_verified_repair_outcome(check2: Mapping[str, Any], *, was_unclosed: bool) -> bool:
        safe_ok = bool(check2.get("ok")) & (not str(check2.get("note", "")).startswith("unsafe_"))
        return safe_ok & (was_unclosed | str(check2.get("stage", "")).startswith("bwrap_"))

    def _format_json_response(
        self,
        state: _StreamPassState,
        final_answer: str,
        slot_id: int,
        budget: BudgetPlan,
        splices_done: int,
        soft_landed: bool,
        repaired: bool,
    ) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": "assistant", "content": final_answer}
        if state.dark_buf:
            msg["reasoning_content"] = preserve_gdn_token198_dark_prefix(state.dark_buf)
        think_toks = estimate_token_count(state.dark_buf)
        ans_toks = estimate_token_count(final_answer)
        return {
            "id": f"chatcmpl-cortex-{int(time.time() * 1000)}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": state.model_name,
            "choices": [{"index": 0, "message": msg, "finish_reason": state.finish_reason}],
            "usage": {
                "completion_tokens": think_toks + ans_toks,
                "reasoning_tokens": think_toks,
                "answer_tokens": ans_toks,
            },
            "cortex_lite": {
                "version": CORTEX_LITE_VERSION,
                "slot_id": slot_id,
                "thinking_budget": budget.thinking_budget,
                "answer_room": budget.answer_room,
                "math_splices": splices_done,
                "budget_soft_landed": soft_landed,
                "verified_one_hop_repaired": repaired,
                "verified_math": dict(state.verified_math or {}),
            },
        }


class CortexLiteHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], engine: CortexLiteEngine) -> None:
        self.engine = engine
        self.verbose_http = engine.config.verbose_http
        super().__init__(server_address, _CortexRequestHandler)


class _CortexRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        if getattr(self.server, "verbose_http", False):
            sys.stderr.write(f"[qb-cortex-lite] {self.address_string()} - {format % args}\n")

    def _check_auth(self) -> bool:
        cfg = self.server.engine.config  # type: ignore[attr-defined]
        if is_loopback_host(cfg.host) and not cfg.gate_pin:
            return True
        if verify_bearer_pin(str(self.headers.get("Authorization", "")), cfg.gate_pin):
            return True
        self._send_json(401, {"error": {"message": "Unauthorized: valid LLAMA_GATE_PIN bearer token required"}})
        return False

    def _send_json(self, status: int, obj: Mapping[str, Any]) -> None:
        raw = json.dumps(dict(obj), ensure_ascii=False).encode("utf-8")
        with suppress(BrokenPipeError, ConnectionResetError):
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    def do_GET(self) -> None:
        if not self._check_auth():
            return
        engine: CortexLiteEngine = self.server.engine  # type: ignore[attr-defined]
        if self.path.startswith("/health"):
            self._send_json(
                200,
                {
                    "status": "ok",
                    "cortex_lite_version": CORTEX_LITE_VERSION,
                    "bwrap_available": bool(resolve_bwrap_binary()),
                    "verify_one_hop": engine.config.verify_one_hop,
                    "slot_pool": engine.pool.snapshot(),
                },
            )
            return
        if self.path.startswith("/v1/models"):
            status, body = call_upstream_json(engine.config.upstream_host, engine.config.upstream_port, "GET", "/v1/models", gate_pin=engine.config.gate_pin)
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self._send_json(404, {"error": {"message": "Not found"}})

    def _read_json_object(self) -> Mapping[str, Any] | None:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0 or length > 32 * 1024 * 1024:
            self._send_json(400, {"error": {"message": "Invalid Content-Length"}})
            return None
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8", errors="strict"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(400, {"error": {"message": "Malformed JSON request body"}})
            return None
        if not isinstance(payload, Mapping):
            self._send_json(400, {"error": {"message": "JSON root must be an object"}})
            return None
        return payload

    def do_POST(self) -> None:
        if not self._check_auth():
            return
        if not self.path.startswith("/v1/chat/completions"):
            self._send_json(404, {"error": {"message": "Not found"}})
            return
        payload = self._read_json_object()
        if payload is not None:
            self._dispatch_completion(payload)

    def _dispatch_completion(self, payload: Mapping[str, Any]) -> None:
        engine: CortexLiteEngine = self.server.engine  # type: ignore[attr-defined]
        if bool(payload.get("stream", False)):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                for frame in engine.stream_completion_events(payload):
                    self.wfile.write(frame)
                    self.wfile.flush()
            except CortexLiteError as exc:
                safe_msg = redact_secret_text(str(exc), engine.config.gate_pin)
                err_ev = f"data: {json.dumps({'error': {'message': safe_msg}})}\n\n".encode("utf-8")
                self.wfile.write(err_ev)
                self.wfile.flush()
            return
        try:
            self._send_json(200, engine.run_json_completion(payload))
        except CortexLiteError as exc:
            self._send_json(502, {"error": {"message": redact_secret_text(str(exc), engine.config.gate_pin)}})


def _validate_proxy_and_upstream_ports(host: str, port: int, up_host: str, up_port: int) -> None:
    if port < 1 or port > 65535 or up_port < 1 or up_port > 65535:
        raise CortexLiteError("PORT_OUT_OF_RANGE_1_65535")
    if port == up_port and (host == up_host or (is_loopback_host(host) and is_loopback_host(up_host))):
        raise CortexLiteError("PROXY_AND_UPSTREAM_PORT_COLLISION")


def _validate_slots_and_ctx_bounds(raw_slots: int, raw_ans: int, raw_ctx: int) -> None:
    if raw_slots < 1 or raw_slots > 64:
        raise CortexLiteError("INVALID_CORTEX_SLOTS_RANGE_1_64")
    if raw_ctx < 2048 or raw_ans < 256 or raw_ans >= raw_ctx:
        raise CortexLiteError("INVALID_ANSWER_ROOM_OR_CTX_BOUNDS")
    if raw_slots * 512 > raw_ctx:
        raise CortexLiteError("CORTEX_SLOTS_EXCEED_CTX_CAPACITY")


def build_proxy_config_from_env_and_args(ns: argparse.Namespace) -> CortexProxyConfig:
    raw_env_pin = os.environ.get("LLAMA_GATE_PIN", "")
    host = str(getattr(ns, "host", DEFAULT_PROXY_HOST)).strip() or DEFAULT_PROXY_HOST
    pin = validate_gate_pin_format(raw_env_pin, require_min_len=not is_loopback_host(host))
    port = int(getattr(ns, "port", DEFAULT_PROXY_PORT))
    up_host = str(getattr(ns, "upstream_host", DEFAULT_UPSTREAM_HOST)).strip() or DEFAULT_UPSTREAM_HOST
    up_port = int(getattr(ns, "upstream_port", DEFAULT_UPSTREAM_PORT))
    _validate_proxy_and_upstream_ports(host, port, up_host, up_port)
    raw_slots = int(getattr(ns, "slots", DEFAULT_SLOTS))
    raw_offset = int(getattr(ns, "slot_offset", 0))
    if raw_offset < 0 or raw_offset + raw_slots > 64:
        raise CortexLiteError("INVALID_CORTEX_SLOTS_RANGE_1_64")
    raw_ans = int(getattr(ns, "answer_room", DEFAULT_ANSWER_ROOM))
    raw_ctx = int(getattr(ns, "ctx", DEFAULT_MAX_CTX))
    _validate_slots_and_ctx_bounds(raw_slots, raw_ans, raw_ctx)
    return CortexProxyConfig(
        host=host,
        port=port,
        upstream_host=up_host,
        upstream_port=up_port,
        slots=raw_slots,
        slot_offset=raw_offset,
        default_answer_room=raw_ans,
        max_ctx=raw_ctx,
        verify_one_hop=bool(getattr(ns, "verify_one_hop", False)),
        require_bwrap=True,
        gate_pin=pin,
        verbose_http=bool(getattr(ns, "verbose", False)),
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    # CLI enforces require_bwrap=True fail-closed (no CLI fallback flag); sandbox & AST evaluator share validate_pure_math_ast.
    parser = argparse.ArgumentParser(prog="qb-cortex-lite", description="QingBlue Cortex-Lite zero-dependency sidecar")
    parser.add_argument("--sandbox-worker", choices=["math"], default="")
    sub = parser.add_subparsers(dest="action")
    p_serve = sub.add_parser("serve", help="Run OpenAI-compatible Cortex-Lite sidecar proxy")
    p_serve.add_argument("--host", default=DEFAULT_PROXY_HOST)
    p_serve.add_argument("--port", type=int, default=DEFAULT_PROXY_PORT)
    p_serve.add_argument("--upstream-host", default=DEFAULT_UPSTREAM_HOST)
    p_serve.add_argument("--upstream-port", type=int, default=DEFAULT_UPSTREAM_PORT)
    p_serve.add_argument("--slots", type=int, default=DEFAULT_SLOTS)
    p_serve.add_argument("--slot-offset", type=int, default=0)
    p_serve.add_argument("--answer-room", type=int, default=DEFAULT_ANSWER_ROOM)
    p_serve.add_argument("--ctx", type=int, default=DEFAULT_MAX_CTX)
    p_serve.add_argument("--verify-one-hop", action="store_true")
    p_serve.add_argument("--verbose", action="store_true")
    p_math = sub.add_parser("eval-math", help="Evaluate whitelisted math expressions inside bwrap")
    p_math.add_argument("expressions", nargs="+")
    sub.add_parser("doctor", help="Inspect Cortex-Lite stdlib and bwrap readiness")
    return parser


def _serve_forever(ns: argparse.Namespace) -> int:
    cfg = build_proxy_config_from_env_and_args(ns)
    srv = CortexLiteHTTPServer((cfg.host, cfg.port), CortexLiteEngine(cfg))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ns = _build_arg_parser().parse_args(list(argv) if argv is not None else None)
    if ns.sandbox_worker:
        return _run_sandbox_worker_fast(str(ns.sandbox_worker))
    if ns.action == "eval-math":
        res = evaluate_bwrap_math(
            ns.expressions,
            require_bwrap=True,
            strict=True,
        )
        print(json.dumps({"ok": True, "results": res}, indent=2))
        return 0
    if ns.action == "serve":
        return _serve_forever(ns)
    print(
        json.dumps(
            {
                "ok": True,
                "version": CORTEX_LITE_VERSION,
                "bwrap_binary": resolve_bwrap_binary(),
                "python": sys.version.split()[0],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
