"""Fast CPU smoke tests for zLLM v0.1 C kernels, KV-cache codecs, O_DIRECT store, and FWHT."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from zllm.ffn_bench import get_ffn_isa, verify_ffn_bit_equivalence  # noqa: E402
from zllm.kv_codec import (  # noqa: E402
    PAGE_ALIGN,
    NativeZstd,
    decode_kv_c1_tensors,
    decode_kv_c2_tensors,
    encode_kv_c1,
    encode_kv_c2,
)
from zllm.lm_head import cosine_cluster_tiles_16, fwht_inplace, get_lm_head_isa  # noqa: E402
from zllm.nvme_store import ODirectPageReader, ODirectPageWriter  # noqa: E402


def test_ffn_c_kernel_exact_bit_equivalence() -> None:
    isa = get_ffn_isa()
    assert isinstance(isa, str) and len(isa) > 0
    assert verify_ffn_bit_equivalence(seed=1234567) is True
    assert verify_ffn_bit_equivalence(seed=42) is True


def test_lm_head_c_library_loads() -> None:
    isa = get_lm_head_isa()
    assert isinstance(isa, str) and len(isa) > 0


def test_kv_codec_c2_and_c1_roundtrip_and_sink_preservation() -> None:
    torch.manual_seed(0)
    L, H, S, D = 2, 2, 64, 128
    K = torch.randn((L, H, S, D), dtype=torch.bfloat16)
    V = torch.randn((L, H, S, D), dtype=torch.bfloat16)
    # Inject Qwen2.5-style 20x channel outliers in Keys + large sink values
    K[:, :, :, 7] *= 20.0
    K[:, :, :4, :] *= 15.0

    zstd = NativeZstd(level=3)
    c2_bytes, _ = encode_kv_c2(K, V, zstd=zstd, n_sinks=4)
    assert len(c2_bytes) % PAGE_ALIGN == 0
    K2, V2, S2 = decode_kv_c2_tensors(c2_bytes, zstd=zstd)
    assert S2 == S and K2.shape == K.shape and V2.shape == V.shape
    # First 4 attention-sink tokens must be bit-exact BF16
    assert torch.equal(K2[:, :, :4, :], K[:, :, :4, :])
    assert torch.equal(V2[:, :, :4, :], V[:, :, :4, :])
    # Quantized body cosine similarity should remain > 0.99
    k_cos = torch.nn.functional.cosine_similarity(K2.float().flatten(), K.float().flatten(), dim=0).item()
    v_cos = torch.nn.functional.cosine_similarity(V2.float().flatten(), V.float().flatten(), dim=0).item()
    assert k_cos > 0.99
    assert v_cos > 0.99

    c1_bytes, _ = encode_kv_c1(K, V, n_sinks=4)
    assert len(c1_bytes) % PAGE_ALIGN == 0
    K1, V1, S1 = decode_kv_c1_tensors(c1_bytes)
    assert S1 == S and torch.equal(K1[:, :, :4, :], K[:, :, :4, :])
    assert torch.equal(V1[:, :, :4, :], V[:, :, :4, :])


def test_nvme_odirect_store_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(1)
    K = torch.randn((1, 2, 32, 128), dtype=torch.bfloat16)
    V = torch.randn((1, 2, 32, 128), dtype=torch.bfloat16)
    zstd = NativeZstd(level=3)
    page, raw_len = encode_kv_c2(K, V, zstd=zstd)

    store_path = tmp_path / "test_store.kvpage"
    with ODirectPageWriter(store_path) as writer:
        off, alen = writer.write_page("doc_0", page, raw_len=raw_len)
        assert off == 0 and alen == len(page)

    with ODirectPageReader(store_path) as reader:
        loaded = reader.pread_aligned(off, alen)
        assert loaded == page
        K_dec, V_dec, S_dec = decode_kv_c2_tensors(loaded, zstd=zstd)
        assert S_dec == 32
        assert torch.equal(K_dec[:, :, :4, :], K[:, :, :4, :])


def test_fwht_orthonormality_and_cosine_tiling() -> None:
    torch.manual_seed(2)
    x = torch.randn((4, 256), dtype=torch.float32)
    y = fwht_inplace(x)
    x_rec = fwht_inplace(y)
    assert torch.allclose(x_rec, x, atol=1e-5)
    assert torch.allclose(y.norm(dim=-1), x.norm(dim=-1), atol=1e-5)

    W = torch.randn((512, 64), dtype=torch.bfloat16)
    perm, clustered_cos, random_cos = cosine_cluster_tiles_16(W, n_coarse=16, seed=7)
    assert perm.shape == (512,)
    assert int(torch.unique(perm).numel()) == 512
    assert clustered_cos >= random_cos
