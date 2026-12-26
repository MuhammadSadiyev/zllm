"""Python ctypes bindings and benchmark driver for zLLM Bit-Plane FFN kernels (Exp 4A)."""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parents[2]
BUILD_DIR = REPO_ROOT / "build"
FFN_LIB_PATH = BUILD_DIR / "libzllm_ffn.so"
FFN_CLI_PATH = BUILD_DIR / ("bench_ffn_cli.exe" if os.name == "nt" else "bench_ffn_cli")


def load_ffn_lib(lib_path: Path | None = None) -> ctypes.CDLL:
    """Load the compiled libzllm_ffn.so shared library."""
    path = lib_path or FFN_LIB_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Compiled FFN library not found at {path}. Run `make build` first."
        )
    lib = ctypes.CDLL(str(path), winmode=0) if os.name == "nt" else ctypes.CDLL(str(path))
    lib.zllm_ffn_get_isa.restype = ctypes.c_char_p
    lib.zllm_ffn_verify_bit_equivalence.argtypes = [ctypes.c_uint32]
    lib.zllm_ffn_verify_bit_equivalence.restype = ctypes.c_int
    return lib


def get_ffn_isa(lib_path: Path | None = None) -> str:
    """Return the active compile-time ISA selected for FFN bit-plane kernels."""
    lib = load_ffn_lib(lib_path)
    return lib.zllm_ffn_get_isa().decode("utf-8")


def verify_ffn_bit_equivalence(seed: int = 1234567, lib_path: Path | None = None) -> bool:
    """Verify exact 0-bit integer equivalence across Scalar, VPSHUFB, and AND+POPCNT."""
    lib = load_ffn_lib(lib_path)
    max_err = int(lib.zllm_ffn_verify_bit_equivalence(ctypes.c_uint32(seed)))
    return max_err == 0


def run_ffn_benchmark(iters: int = 40, cli_path: Path | None = None) -> Dict[str, Any]:
    """Run the compiled C FFN shootout benchmark and return enriched metrics."""
    binary = cli_path or FFN_CLI_PATH
    if not binary.exists():
        raise FileNotFoundError(
            f"Compiled FFN benchmark CLI not found at {binary}. Run `make build` first."
        )
    out = subprocess.check_output([str(binary), str(iters)], text=True)
    data: Dict[str, Any] = json.loads(out)

    results = data["results"]
    fp32_ms = results[0]["ms"]
    int8_ms = results[1]["ms"]

    # Qwen2.5-1.5B: 28 layers x 3 FFN projections = 84 matvecs/token (~96.6 equiv including attention)
    for r in results:
        r["speedup_vs_fp32"] = round(fp32_ms / r["ms"], 2)
        r["speedup_vs_int8"] = round(int8_ms / r["ms"], 2)
        r["ffn_28L_tok_s"] = round(1000.0 / (84.0 * r["ms"]), 2)
        r["full_1_5b_est_tok_s"] = round(1000.0 / (96.6 * r["ms"]), 2)

    sparse_runs = [r for r in results if r["sparsity"] != "0%"]
    best_sparse = min(sparse_runs, key=lambda r: r["ms"])
    best_vpshufb = min([r for r in sparse_runs if "VPSHUFB" in r["kernel"]], key=lambda r: r["ms"])
    best_popcnt = min([r for r in sparse_runs if "POPCNT" in r["kernel"]], key=lambda r: r["ms"])

    data["summary"] = {
        "winning_kernel": best_sparse["kernel"],
        "winning_schedule": best_sparse["schedule"],
        "winning_ms": best_sparse["ms"],
        "best_vpshufb_ms": best_vpshufb["ms"],
        "best_popcnt_ms": best_popcnt["ms"],
        "popcnt_vs_vpshufb_speedup": round(best_vpshufb["ms"] / best_popcnt["ms"], 2),
        "best_speedup_vs_fp32": best_sparse["speedup_vs_fp32"],
        "best_speedup_vs_int8": best_sparse["speedup_vs_int8"],
    }
    return data
