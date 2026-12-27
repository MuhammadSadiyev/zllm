"""
`.zllm` v1 Single-File Binary Model Format & Hugging Face Converter (`v0.5.0`).

Hardware-native, 64-byte cache-line aligned binary container designed for zero-copy
`mmap` loading by both Python and the standalone C/C++ zLLM runtime:

  Offset 0..31:   Fixed 32-byte header (`<4sIIQQ`):
                    magic        = b"ZLLM"
                    version      = 1
                    alignment    = 64
                    manifest_len = len(manifest_utf8_bytes)
                    data_offset  = align_up(32 + manifest_len, 64)
  Offset 32..:    UTF-8 JSON manifest (model config, tokenizer offset, tensor table)
  Offset data..:  64-byte aligned raw tensor payloads:
                    - FFN weights (`gate_proj`, `up_proj`, `down_proj`): exact 3-plane
                      dyadic bit-plane layout (`bp3_plane0`, `bp3_plane12`, `bp3_scales`)
                      matching `csrc/bitplane_ffn.c` (3.125 bits/weight).
                    - Attention projections (`q/k/v/o_proj`): per-row INT8 (`int8_row` +
                      `fp16` scales) or `fp16`.
                    - Embeddings, norms, biases: exact `fp16` / `fp32`.
                    - Optional embedded `tokenizer.json` for single-file portability.
"""

from __future__ import annotations

import json
import mmap
import struct
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from .qat import quantize_3plane_dyadic

ZLLM_MAGIC = b"ZLLM"
ZLLM_VERSION = 1
ZLLM_ALIGN = 64
ZLLM_HEADER_FMT = "<4sIIQQ"
ZLLM_HEADER_SZ = struct.calcsize(ZLLM_HEADER_FMT)  # 28 -> wait: 4+4+4+8+8 = 28 bytes; pad to 32
ZLLM_HEADER_FMT = "<4sIIIQQ"  # magic(4), version(4), alignment(4), flags(4), manifest_len(8), data_offset(8) = 32B
ZLLM_HEADER_SZ = struct.calcsize(ZLLM_HEADER_FMT)


def _align64(n: int, align: int = ZLLM_ALIGN) -> int:
    return ((n + align - 1) // align) * align


def _gpt2_bytes_to_unicode() -> Dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def _decode_gpt2_token_to_bytes(tok_str: str, u2b: Dict[str, int]) -> bytes:
    out = bytearray()
    for ch in tok_str:
        if ch in u2b:
            out.append(u2b[ch])
        else:
            out.extend(ch.encode("utf-8"))
    return bytes(out)


def build_compact_vocab_blobs(tokenizer_json_bytes: bytes, vocab_size: int) -> Tuple[bytes, bytes, bytes]:
    """
    Build zero-parse binary vocab tables for standalone C BPE encode/decode:
      - `vocab.bytes`:   concatenated raw UTF-8 bytes of tokens 0..vocab_size-1
      - `vocab.offsets`: uint32[vocab_size + 1] byte offsets into `vocab.bytes`
      - `vocab.ranks`:   int32[vocab_size] BPE merge rank (lower = higher merge priority;
                         -1 for special/unmergeable tokens)
    """
    tj = json.loads(tokenizer_json_bytes.decode("utf-8"))
    model_obj = tj.get("model", {})
    vocab_map: Dict[str, int] = model_obj.get("vocab", {})
    added_tokens = tj.get("added_tokens", [])

    b2u = _gpt2_bytes_to_unicode()
    u2b = {v: k for k, v in b2u.items()}

    id_to_raw: List[bytes] = [b""] * vocab_size
    special_ids = set()
    for tok_str, tid in vocab_map.items():
        if 0 <= int(tid) < vocab_size:
            id_to_raw[int(tid)] = _decode_gpt2_token_to_bytes(tok_str, u2b)
    for item in added_tokens:
        tid = int(item.get("id", -1))
        content = str(item.get("content", ""))
        if 0 <= tid < vocab_size:
            id_to_raw[tid] = content.encode("utf-8")
            if item.get("special", False):
                special_ids.add(tid)

    # Assign merge ranks from `model.merges` (rank 0 = highest priority merge)
    ranks = np.full((vocab_size,), -1, dtype=np.int32)
    merges = model_obj.get("merges", [])
    for rank_idx, m in enumerate(merges):
        if isinstance(m, list) and len(m) == 2:
            merged_str = m[0] + m[1]
        elif isinstance(m, str) and " " in m:
            a, b = m.split(" ", 1)
            merged_str = a + b
        else:
            continue
        tid = vocab_map.get(merged_str)
        if tid is not None and 0 <= int(tid) < vocab_size and ranks[int(tid)] == -1:
            ranks[int(tid)] = rank_idx

    # Any non-special token not in merges (e.g. single bytes) gets rank = len(merges) + tid
    base_rank = len(merges)
    for tid in range(vocab_size):
        if tid not in special_ids and ranks[tid] == -1 and len(id_to_raw[tid]) > 0:
            ranks[tid] = base_rank + tid

    offsets = np.zeros((vocab_size + 1,), dtype=np.uint32)
    chunks: List[bytes] = []
    cur = 0
    for tid in range(vocab_size):
        b = id_to_raw[tid]
        offsets[tid] = cur
        chunks.append(b)
        cur += len(b)
    offsets[vocab_size] = cur

    return b"".join(chunks), offsets.tobytes(), ranks.tobytes()


def quantize_rowwise_int8(weight: torch.Tensor) -> Tuple[bytes, bytes]:
    """Per-row symmetric INT8 quantization -> `(int8_bytes, fp16_scales_bytes)`."""
    wf = weight.detach().float().cpu()
    scales = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
    q = torch.clamp(torch.round(wf / scales), -127, 127).to(torch.int8).contiguous()
    sc = scales.squeeze(-1).to(torch.float16).contiguous()
    return q.numpy().tobytes(), sc.numpy().tobytes()


def quantize_group32_int4(weight: torch.Tensor) -> Tuple[bytes, bytes]:
    """Group-32 symmetric INT4 quantization (`ggml`-style split nibble layout) -> `(uint8_bytes, fp16_scales_bytes)`.

    For each 32-element group: `u = clamp(round(w / scale), -8, 7) + 8` in `[0..15]`,
    packed into 16 bytes as `byte[i] = u[i] | (u[i + 16] << 4)` for AVX2 `_mm256_maddubs_epi16`.
    """
    wf = weight.detach().float().cpu()
    M, K = int(wf.shape[0]), int(wf.shape[1])
    if K % 32 != 0:
        raise ValueError(f"quantize_group32_int4 requires K % 32 == 0, got {K}")
    wg = wf.view(M, K // 32, 32)
    scales = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0
    u = (torch.clamp(torch.round(wg / scales), -8, 7) + 8).to(torch.uint8)
    packed = (u[:, :, :16] | (u[:, :, 16:] << 4)).contiguous()
    sc = scales.squeeze(-1).to(torch.float16).contiguous()
    return packed.numpy().tobytes(), sc.numpy().tobytes()


class ZLLMWriter:
    """Writes a 64-byte aligned `.zllm` v1 binary model file."""

    def __init__(self, path: str | Path, metadata: Dict[str, Any]) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.metadata = dict(metadata)
        self._blobs: List[Tuple[str, Dict[str, Any], bytes]] = []
        self._tokenizer_bytes: bytes | None = None

    def set_tokenizer_json(self, tokenizer_bytes: bytes) -> None:
        self._tokenizer_bytes = tokenizer_bytes

    def add_raw_tensor(self, name: str, dtype: str, shape: List[int], raw_bytes: bytes) -> None:
        self._blobs.append((name, {"dtype": dtype, "shape": list(shape), "nbytes": len(raw_bytes)}, raw_bytes))

    def add_torch_tensor(self, name: str, tensor: torch.Tensor, target_dtype: str = "fp16") -> None:
        t = tensor.detach().cpu().contiguous()
        if target_dtype == "fp16":
            raw = t.to(torch.float16).numpy().tobytes()
        elif target_dtype == "fp32":
            raw = t.to(torch.float32).numpy().tobytes()
        elif target_dtype == "bf16":
            raw = t.to(torch.bfloat16).view(torch.uint16).numpy().tobytes()
        else:
            raise ValueError(f"Unsupported target_dtype: {target_dtype}")
        self.add_raw_tensor(name, target_dtype, list(t.shape), raw)

    def add_int8_rowwise_linear(self, prefix: str, weight: torch.Tensor) -> None:
        q_bytes, sc_bytes = quantize_rowwise_int8(weight)
        M, K = int(weight.shape[0]), int(weight.shape[1])
        self.add_raw_tensor(f"{prefix}.int8", "int8_row", [M, K], q_bytes)
        self.add_raw_tensor(f"{prefix}.scales", "fp16", [M], sc_bytes)

    def add_int4_g32_linear(self, prefix: str, weight: torch.Tensor) -> None:
        q4_bytes, sc_bytes = quantize_group32_int4(weight)
        M, K = int(weight.shape[0]), int(weight.shape[1])
        self.add_raw_tensor(f"{prefix}.int4", "int4_g32", [M, K // 2], q4_bytes)
        self.add_raw_tensor(f"{prefix}.q4_scales", "fp16", [M, K // 32], sc_bytes)

    def add_bitplane_ffn_linear(self, prefix: str, weight: torch.Tensor, group_size: int = 128) -> None:
        """Pack an `[M, K]` FFN matrix into exact `csrc/bitplane_ffn.c` 3-plane binary layout."""
        M, K = int(weight.shape[0]), int(weight.shape[1])
        n_tiles = M // 16
        n_groups = K // group_size
        _, _, q_idx, sc_fp16 = quantize_3plane_dyadic(weight.detach(), group_size)
        q = q_idx.cpu().view(n_tiles, 16, n_groups, group_size).permute(0, 2, 1, 3).contiguous()
        bits_w = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.uint8)

        def _pack_plane(bits: torch.Tensor) -> torch.Tensor:
            return (bits.view(n_tiles, n_groups, 16, group_size // 8, 8) * bits_w).sum(
                dim=-1, dtype=torch.uint8
            ).contiguous()

        p0 = _pack_plane((q >> 2) & 1)
        p1 = _pack_plane((q >> 1) & 1)
        p2 = _pack_plane(q & 1)
        p12 = torch.cat([p1, p2], dim=2).contiguous()
        sc = sc_fp16.cpu().view(n_tiles, 16, n_groups).permute(0, 2, 1).contiguous()

        self.add_raw_tensor(f"{prefix}.plane0", "bp3_plane0", [n_tiles, n_groups, 16, group_size // 8], p0.numpy().tobytes())
        self.add_raw_tensor(f"{prefix}.plane12", "bp3_plane12", [n_tiles, n_groups, 32, group_size // 8], p12.numpy().tobytes())
        self.add_raw_tensor(f"{prefix}.scales", "bp3_scales", [n_tiles, n_groups, 16], sc.view(torch.uint16).numpy().tobytes())

    def add_lm_head_plane0_screen(self, weight: torch.Tensor, group_size: int = 128) -> None:
        """Pack 1-bit sign Plane-0 + FP16 group scales of `lm_head` (`[V, D]`) for Stage-1 screening."""
        V, D = int(weight.shape[0]), int(weight.shape[1])
        if V % 16 != 0 or D % group_size != 0:
            return
        n_tiles = V // 16
        n_groups = D // group_size
        wf = weight.detach().float().cpu().view(n_tiles, 16, n_groups, group_size).permute(0, 2, 1, 3).contiguous()
        sc = wf.abs().mean(dim=-1).clamp(min=1e-6).to(torch.float16).contiguous()
        sign_bits = (wf >= 0).to(torch.uint8)
        bits_w = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.uint8)
        p0 = (sign_bits.view(n_tiles, n_groups, 16, group_size // 8, 8) * bits_w).sum(
            dim=-1, dtype=torch.uint8
        ).contiguous()
        self.add_raw_tensor("lm_head_screen.plane0", "lm_p0", [n_tiles, n_groups, 16, group_size // 8], p0.numpy().tobytes())
        self.add_raw_tensor("lm_head_screen.scales", "fp16", [n_tiles, n_groups, 16], sc.view(torch.uint16).numpy().tobytes())

    def finalize(self) -> Dict[str, Any]:
        """Write header, JSON manifest, and 64-byte aligned tensor blob to disk."""
        tensors_meta: Dict[str, Dict[str, Any]] = {}
        cur_rel_offset = 0

        tok_meta: Dict[str, int] | None = None
        if self._tokenizer_bytes is not None:
            tok_meta = {"offset": cur_rel_offset, "nbytes": len(self._tokenizer_bytes)}
            cur_rel_offset = _align64(cur_rel_offset + len(self._tokenizer_bytes))

        for name, info, raw in self._blobs:
            tensors_meta[name] = {
                "dtype": info["dtype"],
                "shape": info["shape"],
                "offset": cur_rel_offset,
                "nbytes": len(raw),
            }
            cur_rel_offset = _align64(cur_rel_offset + len(raw))

        manifest = {
            "format": "zllm-v1",
            **self.metadata,
            "tokenizer": tok_meta,
            "n_tensors": len(tensors_meta),
            "tensors": tensors_meta,
        }
        manifest_bytes = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
        data_offset = _align64(ZLLM_HEADER_SZ + len(manifest_bytes))
        header = struct.pack(
            ZLLM_HEADER_FMT,
            ZLLM_MAGIC,
            ZLLM_VERSION,
            ZLLM_ALIGN,
            0,
            len(manifest_bytes),
            data_offset,
        )

        with open(self.path, "wb") as f:
            f.write(header)
            f.write(manifest_bytes)
            pad_hdr = data_offset - (ZLLM_HEADER_SZ + len(manifest_bytes))
            if pad_hdr > 0:
                f.write(b"\x00" * pad_hdr)

            pos = 0
            if self._tokenizer_bytes is not None:
                f.write(self._tokenizer_bytes)
                pos += len(self._tokenizer_bytes)
                pad = _align64(pos) - pos
                if pad > 0:
                    f.write(b"\x00" * pad)
                    pos += pad

            for _, _, raw in self._blobs:
                f.write(raw)
                pos += len(raw)
                pad = _align64(pos) - pos
                if pad > 0:
                    f.write(b"\x00" * pad)
                    pos += pad

        return {
            "path": str(self.path),
            "file_bytes": self.path.stat().st_size,
            "n_tensors": len(tensors_meta),
            "data_offset": data_offset,
        }


class ZLLMReader:
    """Zero-copy `mmap` reader for `.zllm` v1 binary model files."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._fh = open(self.path, "rb")
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)

        magic, version, alignment, flags, manifest_len, data_offset = struct.unpack_from(
            ZLLM_HEADER_FMT, self._mm, 0
        )
        if magic != ZLLM_MAGIC:
            self.close()
            raise ValueError(f"Not a .zllm file: expected magic {ZLLM_MAGIC!r}, got {magic!r}")
        if version != ZLLM_VERSION:
            self.close()
            raise ValueError(f"Unsupported .zllm version {version} (expected {ZLLM_VERSION})")

        self.version = int(version)
        self.alignment = int(alignment)
        self.flags = int(flags)
        self.data_offset = int(data_offset)
        self.manifest: Dict[str, Any] = json.loads(
            self._mm[ZLLM_HEADER_SZ : ZLLM_HEADER_SZ + manifest_len].decode("utf-8")
        )
        self.tensors: Dict[str, Dict[str, Any]] = self.manifest["tensors"]

    def get_tensor_memoryview(self, name: str) -> memoryview:
        info = self.tensors[name]
        start = self.data_offset + int(info["offset"])
        end = start + int(info["nbytes"])
        return memoryview(self._mm)[start:end]

    def get_tensor_bytes(self, name: str) -> bytes:
        info = self.tensors[name]
        start = self.data_offset + int(info["offset"])
        end = start + int(info["nbytes"])
        return bytes(self._mm[start:end])

    def get_tokenizer_json(self) -> str | None:
        tok = self.manifest.get("tokenizer")
        if not tok:
            return None
        start = self.data_offset + int(tok["offset"])
        end = start + int(tok["nbytes"])
        return bytes(self._mm[start:end]).decode("utf-8")

    def summary(self) -> Dict[str, Any]:
        """Compute file size, alignment check, and per-component byte breakdown."""
        buckets = {"ffn_bitplane3": 0, "attention": 0, "embeddings_lm_head": 0, "norms_bias_other": 0}
        all_aligned = True
        for name, info in self.tensors.items():
            abs_off = self.data_offset + int(info["offset"])
            if abs_off % self.alignment != 0:
                all_aligned = False
            nb = int(info["nbytes"])
            if info["dtype"].startswith("bp3_"):
                buckets["ffn_bitplane3"] += nb
            elif any(k in name for k in (".self_attn.", "q_proj", "k_proj", "v_proj", "o_proj")):
                buckets["attention"] += nb
            elif "embed_tokens" in name or "lm_head" in name:
                buckets["embeddings_lm_head"] += nb
            else:
                buckets["norms_bias_other"] += nb

        file_bytes = self.path.stat().st_size
        return {
            "path": str(self.path),
            "format": self.manifest.get("format"),
            "model_id": self.manifest.get("model_id"),
            "architecture": self.manifest.get("architecture"),
            "config": self.manifest.get("config", {}),
            "n_tensors": len(self.tensors),
            "has_embedded_tokenizer": bool(self.manifest.get("tokenizer")),
            "all_64b_aligned": all_aligned,
            "file_mib": round(file_bytes / (1024.0 * 1024.0), 2),
            "breakdown_mib": {k: round(v / (1024.0 * 1024.0), 2) for k, v in buckets.items()},
        }

    def close(self) -> None:
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None  # type: ignore[assignment]
        if getattr(self, "_fh", None) is not None and not self._fh.closed:
            self._fh.close()

    def __enter__(self) -> "ZLLMReader":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _is_ffn_weight(name: str, shape: Tuple[int, ...]) -> bool:
    if len(shape) != 2 or not name.endswith(".weight"):
        return False
    if not any(tag in name for tag in (".mlp.gate_proj.", ".mlp.up_proj.", ".mlp.down_proj.")):
        return False
    return (shape[0] % 16 == 0) and (shape[1] % 128 == 0)


def _is_attn_weight(name: str, shape: Tuple[int, ...]) -> bool:
    if len(shape) != 2 or not name.endswith(".weight"):
        return False
    return any(tag in name for tag in (".self_attn.q_proj.", ".self_attn.k_proj.", ".self_attn.v_proj.", ".self_attn.o_proj."))


def convert_state_dict_to_zllm(
    state_dict: Dict[str, torch.Tensor],
    config: Dict[str, Any],
    out_path: str | Path,
    model_id: str = "custom",
    architecture: str = "Qwen2ForCausalLM",
    attn_dtype: str = "int8",
    embed_dtype: str = "int8",
    tokenizer_json_bytes: bytes | None = None,
) -> Dict[str, Any]:
    """Convert an in-memory PyTorch `state_dict` + `config` into a `.zllm` v1 file."""
    t0 = time.perf_counter()
    writer = ZLLMWriter(
        out_path,
        metadata={
            "model_id": model_id,
            "architecture": architecture,
            "attn_dtype": attn_dtype,
            "embed_dtype": embed_dtype,
            "ffn_format": "bp3_dyadic_g128",
            "config": config,
        },
    )
    if tokenizer_json_bytes is not None:
        writer.set_tokenizer_json(tokenizer_json_bytes)
        vocab_sz = int(config.get("vocab_size", 0))
        if vocab_sz > 0:
            try:
                v_bytes, v_offs, v_ranks = build_compact_vocab_blobs(tokenizer_json_bytes, vocab_sz)
                writer.add_raw_tensor("vocab.bytes", "u8", [len(v_bytes)], v_bytes)
                writer.add_raw_tensor("vocab.offsets", "u32", [vocab_sz + 1], v_offs)
                writer.add_raw_tensor("vocab.ranks", "i32", [vocab_sz], v_ranks)
            except Exception:
                pass

    orig_fp16_bytes = 0
    counts = {"ffn_bp3": 0, "attn": 0, "other": 0}
    lm_head_tensor: torch.Tensor | None = None

    for name, tensor in state_dict.items():
        if name == "lm_head.weight":
            lm_head_tensor = tensor
        elif name == "model.embed_tokens.weight" and lm_head_tensor is None:
            lm_head_tensor = tensor
        if (
            config.get("tie_word_embeddings")
            and name == "lm_head.weight"
            and "model.embed_tokens.weight" in state_dict
        ):
            continue
        orig_fp16_bytes += int(tensor.numel()) * 2
        shape = tuple(int(x) for x in tensor.shape)
        if _is_ffn_weight(name, shape):
            prefix = name[:-len(".weight")]
            writer.add_bitplane_ffn_linear(prefix, tensor, group_size=128)
            counts["ffn_bp3"] += 1
        elif _is_attn_weight(name, shape) and attn_dtype == "int8":
            prefix = name[:-len(".weight")]
            writer.add_int8_rowwise_linear(prefix, tensor)
            counts["attn"] += 1
        elif (name in ("model.embed_tokens.weight", "lm_head.weight")) and embed_dtype == "int8" and len(shape) == 2:
            prefix = name[:-len(".weight")]
            writer.add_int8_rowwise_linear(prefix, tensor)
            counts["other"] += 1
        else:
            # Keep RMSNorm weights in FP32 for precision; biases/FP16 embeds in FP16
            t_dtype = "fp32" if "norm" in name else "fp16"
            writer.add_torch_tensor(name, tensor, target_dtype=t_dtype)
            counts["other"] += 1

    if lm_head_tensor is not None and lm_head_tensor.ndim == 2:
        writer.add_lm_head_plane0_screen(lm_head_tensor, group_size=128)

    res = writer.finalize()
    dt = time.perf_counter() - t0
    orig_mib = orig_fp16_bytes / (1024.0 * 1024.0)
    out_mib = res["file_bytes"] / (1024.0 * 1024.0)
    return {
        **res,
        "orig_fp16_mib": round(orig_mib, 2),
        "out_zllm_mib": round(out_mib, 2),
        "compression_ratio_x": round(orig_mib / max(out_mib, 1e-6), 2),
        "tensor_counts": counts,
        "elapsed_sec": round(dt, 2),
    }


def convert_hf_to_zllm(
    model_id_or_path: str,
    out_path: str | Path,
    attn_dtype: str = "int8",
    embed_dtype: str = "int8",
) -> Dict[str, Any]:
    """Load a Hugging Face model (local or Hub) and export it as a single `.zllm` v1 file."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    cfg = AutoConfig.from_pretrained(model_id_or_path)
    arch = (getattr(cfg, "architectures", None) or [type(cfg).__name__])[0]
    head_dim = getattr(cfg, "head_dim", None) or (int(cfg.hidden_size) // int(cfg.num_attention_heads))
    compact_cfg = {
        "vocab_size": int(cfg.vocab_size),
        "hidden_size": int(cfg.hidden_size),
        "intermediate_size": int(cfg.intermediate_size),
        "num_hidden_layers": int(cfg.num_hidden_layers),
        "num_attention_heads": int(cfg.num_attention_heads),
        "num_key_value_heads": int(getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)),
        "head_dim": int(head_dim),
        "rms_norm_eps": float(getattr(cfg, "rms_norm_eps", 1e-6)),
        "rope_theta": float(getattr(cfg, "rope_theta", 1_000_000.0)),
        "tie_word_embeddings": bool(getattr(cfg, "tie_word_embeddings", False)),
        "eos_token_id": cfg.eos_token_id,
        "bos_token_id": getattr(cfg, "bos_token_id", None),
    }

    tok_bytes: bytes | None = None
    try:
        tok = AutoTokenizer.from_pretrained(model_id_or_path)
        if getattr(tok, "backend_tokenizer", None) is not None:
            tok_bytes = tok.backend_tokenizer.to_str().encode("utf-8")
    except Exception:
        tok_bytes = None

    model = AutoModelForCausalLM.from_pretrained(model_id_or_path, dtype=torch.float16)
    sd = {k: v for k, v in model.state_dict().items()}
    return convert_state_dict_to_zllm(
        state_dict=sd,
        config=compact_cfg,
        out_path=out_path,
        model_id=model_id_or_path,
        architecture=arch,
        attn_dtype=attn_dtype,
        embed_dtype=embed_dtype,
        tokenizer_json_bytes=tok_bytes,
    )
