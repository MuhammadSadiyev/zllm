#!/usr/bin/env python3
"""
Zero-torch pure-NumPy repacker: converts `self_attn.{q,k,v,o}_proj` inside an existing
`.zllm` v1 file from `int8_row` -> `int4_g32` (ggml-style split nibble layout), leaving
3-plane Bit-Plane FFN, embeddings, norms, lm_head_screen, and embedded vocab untouched.
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path
import numpy as np

ZLLM_MAGIC = b"ZLLM"
ZLLM_HEADER_FMT = "<4sIIIQQ"
ZLLM_HEADER_SZ = struct.calcsize(ZLLM_HEADER_FMT)
ZLLM_ALIGN = 64


def align64(n: int) -> int:
    return ((n + ZLLM_ALIGN - 1) // ZLLM_ALIGN) * ZLLM_ALIGN


def repack(src_path: Path, dst_path: Path) -> None:
    raw = src_path.read_bytes()
    magic, version, alignment, flags, manifest_len, data_offset = struct.unpack_from(ZLLM_HEADER_FMT, raw, 0)
    assert magic == ZLLM_MAGIC and version == 1, f"Not a valid .zllm v1 file: {src_path}"

    manifest = json.loads(raw[ZLLM_HEADER_SZ : ZLLM_HEADER_SZ + manifest_len].decode("utf-8"))
    tensors = manifest["tensors"]

    tok_bytes = None
    if manifest.get("tokenizer"):
        tm = manifest["tokenizer"]
        tok_bytes = raw[data_offset + tm["offset"] : data_offset + tm["offset"] + tm["nbytes"]]

    # Identify attention prefixes that have .int8 + .scales
    attn_prefixes = set()
    for name in tensors:
        if ".self_attn." in name and name.endswith(".int8"):
            prefix = name[:-5]
            if f"{prefix}.scales" in tensors:
                attn_prefixes.add(prefix)

    out_blobs = []
    skip_names = set()
    for p in sorted(attn_prefixes):
        skip_names.add(f"{p}.int8")
        skip_names.add(f"{p}.scales")

    for name, info in tensors.items():
        if name in skip_names:
            continue
        blob = raw[data_offset + info["offset"] : data_offset + info["offset"] + info["nbytes"]]
        out_blobs.append((name, info["dtype"], info["shape"], blob))

    for p in sorted(attn_prefixes):
        q_info = tensors[f"{p}.int8"]
        s_info = tensors[f"{p}.scales"]
        M, K = int(q_info["shape"][0]), int(q_info["shape"][1])
        q_buf = raw[data_offset + q_info["offset"] : data_offset + q_info["offset"] + q_info["nbytes"]]
        s_buf = raw[data_offset + s_info["offset"] : data_offset + s_info["offset"] + s_info["nbytes"]]
        q_arr = np.frombuffer(q_buf, dtype=np.int8).reshape(M, K).astype(np.float32)
        s_arr = np.frombuffer(s_buf, dtype=np.float16).reshape(M, 1).astype(np.float32)
        w = (q_arr * s_arr).reshape(M, K // 32, 32)
        scales = np.maximum(np.max(np.abs(w), axis=-1, keepdims=True), 1e-8) / 7.0
        u = (np.clip(np.rint(w / scales), -8, 7) + 8).astype(np.uint8)
        packed = (u[:, :, :16] | (u[:, :, 16:] << 4)).astype(np.uint8).tobytes()
        sc_bytes = scales.squeeze(-1).astype(np.float16).tobytes()
        out_blobs.append((f"{p}.int4", "int4_g32", [M, K // 2], packed))
        out_blobs.append((f"{p}.q4_scales", "fp16", [M, K // 32], sc_bytes))

    new_tensors = {}
    cur = 0
    new_tok_meta = None
    if tok_bytes is not None:
        new_tok_meta = {"offset": cur, "nbytes": len(tok_bytes)}
        cur = align64(cur + len(tok_bytes))
    for name, dtype, shape, blob in out_blobs:
        new_tensors[name] = {"dtype": dtype, "shape": shape, "offset": cur, "nbytes": len(blob)}
        cur = align64(cur + len(blob))

    new_manifest = dict(manifest)
    new_manifest["tokenizer"] = new_tok_meta
    new_manifest["n_tensors"] = len(new_tensors)
    new_manifest["tensors"] = new_tensors
    m_bytes = json.dumps(new_manifest, separators=(",", ":")).encode("utf-8")
    new_data_offset = align64(ZLLM_HEADER_SZ + len(m_bytes))
    header = struct.pack(ZLLM_HEADER_FMT, ZLLM_MAGIC, 1, ZLLM_ALIGN, 0, len(m_bytes), new_data_offset)

    with open(dst_path, "wb") as f:
        f.write(header)
        f.write(m_bytes)
        f.write(b"\x00" * (new_data_offset - (ZLLM_HEADER_SZ + len(m_bytes))))
        if tok_bytes is not None:
            f.write(tok_bytes)
            f.write(b"\x00" * (align64(len(tok_bytes)) - len(tok_bytes)))
        for _, _, _, blob in out_blobs:
            f.write(blob)
            f.write(b"\x00" * (align64(len(blob)) - len(blob)))

    print(
        f"Repacked {len(attn_prefixes)} attention layers -> {dst_path} "
        f"({src_path.stat().st_size / (1024**2):.2f} MiB -> {dst_path.stat().st_size / (1024**2):.2f} MiB)"
    )


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <src.zllm> <dst.zllm>")
        sys.exit(1)
    repack(Path(sys.argv[1]), Path(sys.argv[2]))
