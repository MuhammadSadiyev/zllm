"""
KV-cache quantization codecs for zLLM v0.1 (KIVI / TurboRAG style):
  - Preserves the first N_SINKS=4 attention-sink tokens in exact BF16 (critical for Qwen2.5).
  - C2 (Default Winner — INT4-KV + zstd):
      Per-channel asymmetric INT4 Keys + per-token asymmetric group-128 INT4 Values
      + 4 BF16 attention sinks + zstd compression (level 3), padded to 64 KiB SSD pages.
  - C1 (Outlier-safe FP8-K + INT4-V):
      Mean-centered per-channel FP8 (e4m3fn) Keys + per-token asymmetric group-128 INT4 Values
      + 4 BF16 attention sinks, padded to 64 KiB SSD pages.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import struct
from typing import Tuple

import torch

try:
    from transformers.cache_utils import DynamicCache
except ImportError:  # pragma: no cover - optional for pure tensor roundtrip tests
    DynamicCache = None  # type: ignore[assignment]

PAGE_ALIGN = 65536  # 64 KiB NVMe page alignment
N_SINKS = 4         # Preserve first 4 attention-sink tokens in exact BF16

MAGIC_C1 = b"KVC1"
MAGIC_C2 = b"KVC2"
MAGIC_C2_RAW = b"KVR2"
MAGIC_C2_LZ4 = b"KVL2"
HEADER_FMT = "<4sIIIIII"  # magic, L, H, S, D, n_sinks, payload_len
HEADER_SZ = struct.calcsize(HEADER_FMT)


def align_up(n: int, align: int = PAGE_ALIGN) -> int:
    """Round byte length `n` up to a multiple of `align`."""
    return ((n + align - 1) // align) * align


class NativeZstd:
    """Zero-dependency ctypes wrapper around system libzstd (with zstandard fallback)."""

    def __init__(self, level: int = 3) -> None:
        self.level = level
        self._py_zstd = None
        lib_name = ctypes.util.find_library("zstd") or "libzstd.so.1"
        try:
            self.lib = ctypes.CDLL(lib_name)
            self.lib.ZSTD_compressBound.argtypes = [ctypes.c_size_t]
            self.lib.ZSTD_compressBound.restype = ctypes.c_size_t
            self.lib.ZSTD_compress.argtypes = [
                ctypes.c_void_p, ctypes.c_size_t,
                ctypes.c_void_p, ctypes.c_size_t,
                ctypes.c_int,
            ]
            self.lib.ZSTD_compress.restype = ctypes.c_size_t
            self.lib.ZSTD_getFrameContentSize.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            self.lib.ZSTD_getFrameContentSize.restype = ctypes.c_ulonglong
            self.lib.ZSTD_decompress.argtypes = [
                ctypes.c_void_p, ctypes.c_size_t,
                ctypes.c_void_p, ctypes.c_size_t,
            ]
            self.lib.ZSTD_decompress.restype = ctypes.c_size_t
            self.lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
            self.lib.ZSTD_isError.restype = ctypes.c_uint
        except OSError:
            import zstandard  # type: ignore[import-not-found]
            self.lib = None
            self._py_zstd = (
                zstandard.ZstdCompressor(level=level),
                zstandard.ZstdDecompressor(),
            )

    def compress(self, data: bytes) -> bytes:
        if self._py_zstd is not None:
            return self._py_zstd[0].compress(data)
        bound = self.lib.ZSTD_compressBound(len(data))
        dst = ctypes.create_string_buffer(bound)
        res = self.lib.ZSTD_compress(dst, bound, data, len(data), self.level)
        if self.lib.ZSTD_isError(res):
            raise RuntimeError(f"ZSTD_compress error {res}")
        return dst.raw[:res]

    def decompress(self, data: bytes) -> bytes:
        if self._py_zstd is not None:
            return self._py_zstd[1].decompress(data)
        orig_sz = self.lib.ZSTD_getFrameContentSize(data, len(data))
        dst = ctypes.create_string_buffer(orig_sz)
        res = self.lib.ZSTD_decompress(dst, orig_sz, data, len(data))
        if self.lib.ZSTD_isError(res):
            raise RuntimeError(f"ZSTD_decompress error {res}")
        return dst.raw[:res]


def extract_kv_tensors(pkv: object) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract stacked [L, H, S, D] Key and Value tensors from a Transformers DynamicCache."""
    if hasattr(pkv, "layers"):
        ks = [layer.keys.squeeze(0).contiguous() for layer in pkv.layers]  # type: ignore[attr-defined]
        vs = [layer.values.squeeze(0).contiguous() for layer in pkv.layers]  # type: ignore[attr-defined]
    else:
        ks = [k.squeeze(0).contiguous() for k in pkv.key_cache]  # type: ignore[attr-defined]
        vs = [v.squeeze(0).contiguous() for v in pkv.value_cache]  # type: ignore[attr-defined]
    return torch.stack(ks, dim=0), torch.stack(vs, dim=0)


def build_dynamic_cache(K: torch.Tensor, V: torch.Tensor) -> object:
    """Reconstruct a Transformers DynamicCache from stacked [L, H, S, D] K and V tensors."""
    if DynamicCache is None:
        raise ImportError("transformers is required to build a DynamicCache")
    cache = DynamicCache()
    for layer_idx in range(K.shape[0]):
        cache.update(K[layer_idx].unsqueeze(0), V[layer_idx].unsqueeze(0), layer_idx=layer_idx)
    return cache


def _pack_nibbles(q_u8: torch.Tensor) -> bytes:
    """Pack [..., D] uint8 values in [0..15] into [..., D//2] uint8 bytes."""
    lo = q_u8[..., 0::2]
    hi = q_u8[..., 1::2]
    return (lo | (hi << 4)).contiguous().numpy().tobytes()


def _unpack_nibbles(packed_bytes: bytes, shape: Tuple[int, int, int, int]) -> torch.Tensor:
    L, H, S, D = shape
    packed = torch.frombuffer(bytearray(packed_bytes), dtype=torch.uint8).view(L, H, S, D // 2)
    out = torch.empty((L, H, S, D), dtype=torch.bfloat16)
    out[..., 0::2] = (packed & 0x0F).to(torch.bfloat16)
    out[..., 1::2] = (packed >> 4).to(torch.bfloat16)
    return out


def _pack_v_asym_int4(V_body: torch.Tensor) -> Tuple[bytes, bytes, bytes]:
    """Per-token asymmetric INT4 along head_dim (group-128)."""
    vf = V_body.float()
    vmin = vf.amin(dim=-1, keepdim=True)
    vmax = vf.amax(dim=-1, keepdim=True)
    sc = (vmax - vmin).clamp(min=1e-6) / 15.0
    q = torch.clamp(torch.round((vf - vmin) / sc), 0, 15).to(torch.uint8)
    return (
        _pack_nibbles(q),
        sc.squeeze(-1).to(torch.float16).contiguous().numpy().tobytes(),
        vmin.squeeze(-1).to(torch.float16).contiguous().numpy().tobytes(),
    )


def _unpack_v_asym_int4(
    packed_b: bytes, sc_b: bytes, min_b: bytes, shape: Tuple[int, int, int, int]
) -> torch.Tensor:
    L, H, S, _ = shape
    q = _unpack_nibbles(packed_b, shape)
    sc = torch.frombuffer(bytearray(sc_b), dtype=torch.float16).view(L, H, S, 1).to(torch.bfloat16)
    vmin = torch.frombuffer(bytearray(min_b), dtype=torch.float16).view(L, H, S, 1).to(torch.bfloat16)
    return q.mul_(sc).add_(vmin)


def encode_kv_c1(K: torch.Tensor, V: torch.Tensor, n_sinks: int = N_SINKS) -> Tuple[bytes, int]:
    """Encode KV tensors as C1: mean-centered per-channel FP8 Keys + INT4 Values + BF16 sinks."""
    L, H, S, D = K.shape
    k_sinks_b = K[:, :, :n_sinks, :].contiguous().view(torch.uint16).numpy().tobytes()
    v_sinks_b = V[:, :, :n_sinks, :].contiguous().view(torch.uint16).numpy().tobytes()

    kf = K[:, :, n_sinks:, :].float()
    k_mean = kf.mean(dim=2, keepdim=True)
    kc = kf - k_mean
    k_sc = kc.abs().amax(dim=2, keepdim=True).clamp(min=1e-6) / 448.0
    k_fp8 = (
        (kc / k_sc)
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
        .contiguous()
        .numpy()
        .tobytes()
    )
    k_mean_b = k_mean.squeeze(2).to(torch.float16).contiguous().numpy().tobytes()
    k_sc_b = k_sc.squeeze(2).to(torch.float16).contiguous().numpy().tobytes()

    v_packed, v_sc, v_min = _pack_v_asym_int4(V[:, :, n_sinks:, :])
    payload = k_sinks_b + v_sinks_b + k_fp8 + k_mean_b + k_sc_b + v_packed + v_sc + v_min
    header = struct.pack(HEADER_FMT, MAGIC_C1, L, H, S, D, n_sinks, len(payload))
    raw = header + payload
    aligned_len = align_up(len(raw), PAGE_ALIGN)
    return raw + b"\x00" * (aligned_len - len(raw)), len(raw)


def decode_kv_c1_tensors(aligned_bytes: bytes) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Decode a 64 KiB-aligned C1 page back into [L, H, S, D] BF16 (K, V) tensors and seq_len."""
    magic, L, H, S, D, n_sinks, _ = struct.unpack_from(HEADER_FMT, aligned_bytes, 0)
    if magic != MAGIC_C1:
        raise ValueError(f"Expected magic {MAGIC_C1!r}, got {magic!r}")
    S_body = S - n_sinks
    off = HEADER_SZ

    sink_nbytes = L * H * n_sinks * D * 2
    k_sinks = (
        torch.frombuffer(bytearray(aligned_bytes[off : off + sink_nbytes]), dtype=torch.uint16)
        .view(torch.bfloat16)
        .view(L, H, n_sinks, D)
    )
    off += sink_nbytes
    v_sinks = (
        torch.frombuffer(bytearray(aligned_bytes[off : off + sink_nbytes]), dtype=torch.uint16)
        .view(torch.bfloat16)
        .view(L, H, n_sinks, D)
    )
    off += sink_nbytes

    k_fp8_nbytes = L * H * S_body * D
    k_ch_meta = L * H * D * 2
    k_u8 = torch.frombuffer(bytearray(aligned_bytes[off : off + k_fp8_nbytes]), dtype=torch.uint8)
    off += k_fp8_nbytes
    k_mean = (
        torch.frombuffer(bytearray(aligned_bytes[off : off + k_ch_meta]), dtype=torch.float16)
        .view(L, H, 1, D)
        .to(torch.bfloat16)
    )
    off += k_ch_meta
    k_sc = (
        torch.frombuffer(bytearray(aligned_bytes[off : off + k_ch_meta]), dtype=torch.float16)
        .view(L, H, 1, D)
        .to(torch.bfloat16)
    )
    off += k_ch_meta
    K_body = k_u8.view(torch.float8_e4m3fn).view(L, H, S_body, D).to(torch.bfloat16).mul_(k_sc).add_(k_mean)

    v_nbytes = L * H * S_body * (D // 2)
    v_meta = L * H * S_body * 2
    v_packed = aligned_bytes[off : off + v_nbytes]
    off += v_nbytes
    v_sc = aligned_bytes[off : off + v_meta]
    off += v_meta
    v_min = aligned_bytes[off : off + v_meta]
    V_body = _unpack_v_asym_int4(v_packed, v_sc, v_min, (L, H, S_body, D))

    K = torch.cat([k_sinks, K_body], dim=2).contiguous()
    V = torch.cat([v_sinks, V_body], dim=2).contiguous()
    return K, V, S


def decode_kv_c1(aligned_bytes: bytes) -> Tuple[object, int]:
    """Decode a 64 KiB-aligned C1 page into a Transformers DynamicCache."""
    K, V, S = decode_kv_c1_tensors(aligned_bytes)
    return build_dynamic_cache(K, V), S


def _decompress_c2_payload(
    magic: bytes,
    aligned_bytes: bytes,
    payload_len: int,
    zstd: NativeZstd | None = None,
) -> bytes | memoryview:
    raw_slice = memoryview(aligned_bytes)[HEADER_SZ : HEADER_SZ + payload_len]
    if magic == MAGIC_C2_RAW:
        return raw_slice
    if magic == MAGIC_C2:
        if zstd is None:
            zstd = NativeZstd(level=3)
        return zstd.decompress(bytes(raw_slice))
    if magic == MAGIC_C2_LZ4:
        import lz4.frame  # type: ignore[import-not-found]
        return lz4.frame.decompress(raw_slice)
    raise ValueError(f"Expected magic KVC2/KVR2/KVL2, got {magic!r}")


def encode_kv_c2(
    K: torch.Tensor,
    V: torch.Tensor,
    zstd: NativeZstd | None = None,
    n_sinks: int = N_SINKS,
    compression: str = "zstd",
) -> Tuple[bytes, int]:
    """Encode KV tensors as C2: KIVI per-channel INT4 Keys + INT4 Values + BF16 sinks.

    `compression`:
      - `"zstd"` (default, magic `KVC2`): highest compression (~6.6x smaller than FP16).
      - `"raw"` / `"none"` (magic `KVR2`): zero CPU decompression (`0.0 ms`, ~3.9x smaller than FP16),
        ideal for fast NVMe + Ampere/Hopper GPUs where single-threaded CPU zstd is the bottleneck.
      - `"lz4"` (magic `KVL2`): fast LZ4 frame compression (requires `lz4` package).
    """
    L, H, S, D = K.shape
    k_sinks_b = K[:, :, :n_sinks, :].contiguous().view(torch.uint16).numpy().tobytes()
    v_sinks_b = V[:, :, :n_sinks, :].contiguous().view(torch.uint16).numpy().tobytes()

    kf = K[:, :, n_sinks:, :].float()
    k_min = kf.amin(dim=2, keepdim=True)
    k_max = kf.amax(dim=2, keepdim=True)
    k_sc = (k_max - k_min).clamp(min=1e-6) / 15.0
    k_q = torch.clamp(torch.round((kf - k_min) / k_sc), 0, 15).to(torch.uint8)
    k_packed = _pack_nibbles(k_q)
    k_sc_b = k_sc.squeeze(2).to(torch.float16).contiguous().numpy().tobytes()
    k_min_b = k_min.squeeze(2).to(torch.float16).contiguous().numpy().tobytes()

    v_packed, v_sc, v_min = _pack_v_asym_int4(V[:, :, n_sinks:, :])
    uncomp_payload = k_sinks_b + v_sinks_b + k_packed + k_sc_b + k_min_b + v_packed + v_sc + v_min

    comp = compression.lower()
    if comp in ("raw", "none"):
        magic = MAGIC_C2_RAW
        out_payload = uncomp_payload
    elif comp == "lz4":
        import lz4.frame  # type: ignore[import-not-found]
        magic = MAGIC_C2_LZ4
        out_payload = lz4.frame.compress(uncomp_payload, compression_level=0)
    elif comp == "zstd":
        if zstd is None:
            zstd = NativeZstd(level=3)
        magic = MAGIC_C2
        out_payload = zstd.compress(uncomp_payload)
    else:
        raise ValueError(f"Unsupported C2 compression mode: {compression!r} (expected 'zstd', 'raw', or 'lz4')")

    header = struct.pack(HEADER_FMT, magic, L, H, S, D, n_sinks, len(out_payload))
    raw = header + out_payload
    aligned_len = align_up(len(raw), PAGE_ALIGN)
    return raw + b"\x00" * (aligned_len - len(raw)), len(raw)


def decode_kv_c2_tensors(
    aligned_bytes: bytes, zstd: NativeZstd | None = None
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Decode a 64 KiB-aligned C2 page (`KVC2`/`KVR2`/`KVL2`) back into [L, H, S, D] BF16 (K, V) tensors."""
    magic, L, H, S, D, n_sinks, comp_len = struct.unpack_from(HEADER_FMT, aligned_bytes, 0)
    S_body = S - n_sinks
    payload = _decompress_c2_payload(magic, aligned_bytes, comp_len, zstd=zstd)
    off = 0

    sink_nbytes = L * H * n_sinks * D * 2
    k_sinks = (
        torch.frombuffer(bytearray(payload[off : off + sink_nbytes]), dtype=torch.uint16)
        .view(torch.bfloat16)
        .view(L, H, n_sinks, D)
    )
    off += sink_nbytes
    v_sinks = (
        torch.frombuffer(bytearray(payload[off : off + sink_nbytes]), dtype=torch.uint16)
        .view(torch.bfloat16)
        .view(L, H, n_sinks, D)
    )
    off += sink_nbytes

    k_nbytes = L * H * S_body * (D // 2)
    k_ch_meta = L * H * D * 2
    k_packed = payload[off : off + k_nbytes]
    off += k_nbytes
    k_sc = (
        torch.frombuffer(bytearray(payload[off : off + k_ch_meta]), dtype=torch.float16)
        .view(L, H, 1, D)
        .to(torch.bfloat16)
    )
    off += k_ch_meta
    k_min = (
        torch.frombuffer(bytearray(payload[off : off + k_ch_meta]), dtype=torch.float16)
        .view(L, H, 1, D)
        .to(torch.bfloat16)
    )
    off += k_ch_meta
    K_body = _unpack_nibbles(k_packed, (L, H, S_body, D)).mul_(k_sc).add_(k_min)

    v_nbytes = L * H * S_body * (D // 2)
    v_meta = L * H * S_body * 2
    v_packed = payload[off : off + v_nbytes]
    off += v_nbytes
    v_sc = payload[off : off + v_meta]
    off += v_meta
    v_min = payload[off : off + v_meta]
    V_body = _unpack_v_asym_int4(v_packed, v_sc, v_min, (L, H, S_body, D))

    K = torch.cat([k_sinks, K_body], dim=2).contiguous()
    V = torch.cat([v_sinks, V_body], dim=2).contiguous()
    return K, V, S


def decode_kv_c2(aligned_bytes: bytes, zstd: NativeZstd | None = None) -> Tuple[object, int]:
    """Decode a 64 KiB-aligned C2 page into a Transformers DynamicCache."""
    K, V, S = decode_kv_c2_tensors(aligned_bytes, zstd=zstd)
    return build_dynamic_cache(K, V), S


def decode_kv_c2_tensors_device(
    aligned_bytes: bytes,
    device: str | torch.device = "cuda",
    dtype: torch.dtype | None = None,
    zstd: NativeZstd | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """
    Decode a 64 KiB-aligned C2 page directly on `device` (CUDA / CPU).

    Transfers the compact zstd-decompressed uint8 payload (~4x smaller than FP16/BF16 KV)
    in a single host-to-device copy and unpacks/dequantizes INT4 K/V directly on `device`.
    Produces bit-identical tensors to `decode_kv_c2_tensors` when `dtype=torch.bfloat16`.
    """
    import warnings

    dev = torch.device(device)
    out_dtype = dtype if dtype is not None else torch.bfloat16

    magic, L, H, S, D, n_sinks, comp_len = struct.unpack_from(HEADER_FMT, aligned_bytes, 0)
    S_body = S - n_sinks
    payload = _decompress_c2_payload(magic, aligned_bytes, comp_len, zstd=zstd)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The given buffer is not writable")
        payload_dev = torch.frombuffer(payload, dtype=torch.uint8).to(dev, non_blocking=False)

    off = 0
    sink_nbytes = L * H * n_sinks * D * 2
    k_sinks = (
        payload_dev[off : off + sink_nbytes]
        .view(torch.uint16)
        .view(torch.bfloat16)
        .view(L, H, n_sinks, D)
        .to(out_dtype)
    )
    off += sink_nbytes
    v_sinks = (
        payload_dev[off : off + sink_nbytes]
        .view(torch.uint16)
        .view(torch.bfloat16)
        .view(L, H, n_sinks, D)
        .to(out_dtype)
    )
    off += sink_nbytes

    k_nbytes = L * H * S_body * (D // 2)
    k_ch_meta = L * H * D * 2
    k_packed = payload_dev[off : off + k_nbytes].view(L, H, S_body, D // 2)
    off += k_nbytes
    k_sc = payload_dev[off : off + k_ch_meta].view(torch.float16).view(L, H, 1, D).to(out_dtype)
    off += k_ch_meta
    k_min = payload_dev[off : off + k_ch_meta].view(torch.float16).view(L, H, 1, D).to(out_dtype)
    off += k_ch_meta

    K_body = torch.empty((L, H, S_body, D), device=dev, dtype=out_dtype)
    K_body[..., 0::2] = (k_packed & 0x0F).to(out_dtype)
    K_body[..., 1::2] = (k_packed >> 4).to(out_dtype)
    K_body.mul_(k_sc).add_(k_min)

    v_nbytes = L * H * S_body * (D // 2)
    v_meta = L * H * S_body * 2
    v_packed = payload_dev[off : off + v_nbytes].view(L, H, S_body, D // 2)
    off += v_nbytes
    v_sc = payload_dev[off : off + v_meta].view(torch.float16).view(L, H, S_body, 1).to(out_dtype)
    off += v_meta
    v_min = payload_dev[off : off + v_meta].view(torch.float16).view(L, H, S_body, 1).to(out_dtype)

    V_body = torch.empty((L, H, S_body, D), device=dev, dtype=out_dtype)
    V_body[..., 0::2] = (v_packed & 0x0F).to(out_dtype)
    V_body[..., 1::2] = (v_packed >> 4).to(out_dtype)
    V_body.mul_(v_sc).add_(v_min)

    K = torch.cat([k_sinks, K_body], dim=2).contiguous()
    V = torch.cat([v_sinks, V_body], dim=2).contiguous()
    return K, V, S


def decode_kv_c2_device(
    aligned_bytes: bytes,
    device: str | torch.device = "cuda",
    dtype: torch.dtype | None = None,
    zstd: NativeZstd | None = None,
) -> Tuple[object, int]:
    """Decode a 64 KiB-aligned C2 page directly into a Transformers DynamicCache on `device`."""
    K, V, S = decode_kv_c2_tensors_device(aligned_bytes, device=device, dtype=dtype, zstd=zstd)
    return build_dynamic_cache(K, V), S
