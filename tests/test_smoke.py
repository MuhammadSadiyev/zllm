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
from zllm.cli import (  # noqa: E402
    build_tfidf_index,
    compute_doc_sha256,
    route_top_doc,
    select_lru_evictions,
)
from zllm.llama_cpp_backend import pack_llama_slot_page, unpack_llama_slot_page  # noqa: E402
from zllm.qat import (  # noqa: E402
    BitPlaneLinear,
    export_bitplane_layer_packed,
    quantize_3plane_dyadic,
)
from zllm.lm_head import (  # noqa: E402
    build_pinned_hot_tokens,
    cosine_cluster_tiles_16,
    fwht_inplace,
    get_lm_head_isa,
    merge_stage2_candidates,
)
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


def test_pinned_hot_token_cache_merge() -> None:
    V = 256
    perm = torch.randperm(V)
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(V)

    pinned = build_pinned_hot_tokens(V, n_pin=32)
    assert pinned.shape == (32,)
    top_tiles = torch.tensor([0, 3], dtype=torch.long)  # 32 rows
    merged = merge_stage2_candidates(top_tiles, perm, inv_perm, pinned)
    # Every pinned original token must be present in the merged permuted indices
    merged_orig = set(perm[merged].tolist())
    assert set(pinned.tolist()).issubset(merged_orig)
    assert 32 <= int(merged.numel()) <= 64


def test_cli_tfidf_router() -> None:
    docs = [
        ("aegis.txt", "Project Aegis is an autonomous maritime robotics program in Sendai."),
        ("borealis.txt", "Project Borealis builds cryogenic storage in Trondheim led by Dr. Sato."),
    ]
    tfidf = build_tfidf_index(docs)
    best_id, score = route_top_doc("Where is Project Aegis located?", tfidf)
    assert best_id == "aegis.txt"
    assert score > 0.0


def test_llama_slot_page_roundtrip() -> None:
    raw = bytes(range(256)) * 512  # 128 KiB synthetic slot payload
    zstd = NativeZstd(level=3)
    page, raw_len = pack_llama_slot_page(raw, zstd=zstd)
    assert len(page) % PAGE_ALIGN == 0
    assert raw_len <= len(page)
    recovered = unpack_llama_slot_page(page, zstd=zstd)
    assert recovered == raw


def test_sha256_invalidation_and_lru_eviction() -> None:
    h1 = compute_doc_sha256("Qwen/Qwen2.5-1.5B-Instruct", "Price is $100.")
    h2 = compute_doc_sha256("Qwen/Qwen2.5-1.5B-Instruct", "Price is $150.")
    h3 = compute_doc_sha256("Qwen/Qwen2.5-3B-Instruct", "Price is $100.")
    assert h1 != h2 and h1 != h3

    one_gib = 1024 ** 3
    meta = {
        "old.txt": {"aligned_len": one_gib, "last_used": 100.0},
        "mid.txt": {"aligned_len": one_gib, "last_used": 200.0},
        "hot.txt": {"aligned_len": one_gib, "last_used": 300.0},
    }
    evicted = select_lru_evictions(meta, max_cache_gb=2.0)
    assert evicted == ["old.txt"]
    assert select_lru_evictions(meta, max_cache_gb=0.0) == []


def test_qat_bitplane_linear_forward_backward_and_pack() -> None:
    torch.manual_seed(7)
    lin = torch.nn.Linear(256, 64, bias=False)
    x = torch.randn((2, 8, 256), requires_grad=True)

    # Dense 3-plane QAT check
    bp_dense = BitPlaneLinear.from_linear(lin, keep_ratio=1.0, quant_act=True)
    y_dense = bp_dense(x)
    assert y_dense.shape == (2, 8, 64)
    y_dense.sum().backward()
    assert bp_dense.weight.grad is not None and bp_dense.weight.grad.abs().sum().item() > 0

    # Verify quantized levels belong strictly to {-7, -5, -3, -1, +1, +3, +5, +7} * scale
    w_p0, w_p12, q_idx, sc = quantize_3plane_dyadic(bp_dense.weight)
    assert int(q_idx.min().item()) >= 0 and int(q_idx.max().item()) <= 7
    assert sc.dtype == torch.float16
    assert (w_p0 + w_p12).shape == bp_dense.weight.shape

    # 2-phase 25%-active tile-sparse check (matches csrc/bitplane_ffn.c)
    bp_sparse = BitPlaneLinear.from_linear(lin, keep_ratio=0.25, quant_act=True)
    y_sparse = bp_sparse(x.detach())
    assert y_sparse.shape == (2, 8, 64)
    y_sparse.sum().backward()
    assert bp_sparse.weight.grad is not None and bp_sparse.weight.grad.abs().sum().item() > 0

    # Binary C-kernel packing size check: 4 tiles x 2 groups
    packed = export_bitplane_layer_packed(bp_sparse)
    assert len(packed["plane0"]) == 4 * 2 * 256
    assert len(packed["plane12"]) == 4 * 2 * 512
    assert len(packed["scales_fp16"]) == 4 * 2 * 16 * 2


def test_kv_codec_c2_device_parity() -> None:
    from zllm.kv_codec import MAGIC_C2_RAW, decode_kv_c2_tensors_device

    torch.manual_seed(11)
    K = torch.randn((2, 2, 48, 128), dtype=torch.bfloat16)
    V = torch.randn((2, 2, 48, 128), dtype=torch.bfloat16)
    zstd = NativeZstd(level=3)
    page, _ = encode_kv_c2(K, V, zstd=zstd, compression="zstd")
    page_raw, _ = encode_kv_c2(K, V, compression="raw")
    assert page_raw[:4] == MAGIC_C2_RAW

    K_cpu, V_cpu, S_cpu = decode_kv_c2_tensors(page, zstd=zstd)
    K_dev, V_dev, S_dev = decode_kv_c2_tensors_device(page, device="cpu", dtype=torch.bfloat16, zstd=zstd)
    K_raw, V_raw, S_raw = decode_kv_c2_tensors_device(page_raw, device="cpu", dtype=torch.bfloat16)
    assert S_dev == S_cpu == S_raw
    assert float((K_cpu - K_dev).abs().max().item()) == 0.0
    assert float((V_cpu - V_dev).abs().max().item()) == 0.0
    assert float((K_cpu - K_raw).abs().max().item()) == 0.0
    assert float((V_cpu - V_raw).abs().max().item()) == 0.0


def test_openai_server_endpoints_and_sse_stream() -> None:
    import json
    import threading
    import urllib.request
    from zllm.server import create_server

    class _DummyRuntime:
        model_name = "qwen2.5-1.5b-test"
        backend_name = "mock"

        def list_documents(self):
            return [{"id": "aegis.txt", "tokens": 1147, "page_mib": 5.12, "last_used": 1.0}]

        def chat_complete(self, messages, max_tokens=128, doc_id_override=None, doc_ids_override=None, top_k=None):
            return {
                "content": "Sendai",
                "prompt_tokens": 1160,
                "completion_tokens": 2,
                "metrics": {
                    "doc_id": doc_id_override or "aegis.txt",
                    "route_score": 0.91,
                    "route_ms": 0.2,
                    "kv_load_ms": 42.0,
                    "query_prefill_ms": 18.0,
                    "ttft_ms": 60.0,
                    "decode_ms": 12.0,
                    "cache_hit_in_slot": False,
                    "backend": "mock",
                },
            }

    srv = create_server(_DummyRuntime(), host="127.0.0.1", port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/health", timeout=5) as r:
            health = json.loads(r.read().decode("utf-8"))
            assert health["status"] == "ok" and health["documents"] == 1

        with urllib.request.urlopen(f"{base}/v1/models", timeout=5) as r:
            models = json.loads(r.read().decode("utf-8"))
            assert models["object"] == "list" and models["data"][0]["id"] == "qwen2.5-1.5b-test"

        with urllib.request.urlopen(f"{base}/v1/documents", timeout=5) as r:
            docs = json.loads(r.read().decode("utf-8"))
            assert docs["data"][0]["id"] == "aegis.txt"

        # Non-streaming OpenAI chat completion
        req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps({"model": "qwen2.5-1.5b-test", "messages": [{"role": "user", "content": "Where is Aegis?"}]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            comp = json.loads(r.read().decode("utf-8"))
            assert comp["object"] == "chat.completion"
            assert comp["choices"][0]["message"]["content"] == "Sendai"
            assert comp["zllm_metrics"]["doc_id"] == "aegis.txt"

        # Streaming SSE OpenAI chat completion
        req_s = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps({"messages": [{"role": "user", "content": "Where is Aegis?"}], "stream": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_s, timeout=5) as r:
            body = r.read().decode("utf-8")
            assert "data: [DONE]" in body and "Sendai" in body
    finally:
        srv.shutdown()
        srv.server_close()


def test_rope_shift_group_identity_and_multi_doc_compose() -> None:
    from zllm.cli import route_top_k_docs
    from zllm.kv_compose import apply_rope_shift, compose_kv_pages

    torch.manual_seed(19)
    K_raw = torch.randn((2, 2, 16, 128), dtype=torch.float32)

    # Verify abelian group identity: R(delta) @ R(p) == R(p + delta)
    K_p = apply_rope_shift(K_raw, delta=37, rope_theta=1_000_000.0)
    K_p_then_d = apply_rope_shift(K_p, delta=125, rope_theta=1_000_000.0)
    K_direct = apply_rope_shift(K_raw, delta=162, rope_theta=1_000_000.0)
    assert float((K_p_then_d - K_direct).abs().max().item()) < 1e-4

    # Verify exact inverse: R(-delta) @ R(delta) == I
    K_inv = apply_rope_shift(K_p, delta=-37, rope_theta=1_000_000.0)
    assert float((K_inv - K_raw).abs().max().item()) < 1e-5

    # Verify 3-page composition shapes, sink preservation, and Value preservation
    p0 = (torch.randn((2, 2, 32, 128), dtype=torch.bfloat16), torch.randn((2, 2, 32, 128), dtype=torch.bfloat16))
    p1 = (torch.randn((2, 2, 40, 128), dtype=torch.bfloat16), torch.randn((2, 2, 40, 128), dtype=torch.bfloat16))
    p2 = (torch.randn((2, 2, 28, 128), dtype=torch.bfloat16), torch.randn((2, 2, 28, 128), dtype=torch.bfloat16))

    K_m, V_m, total_len, spans = compose_kv_pages([p0, p1, p2], rope_theta=1_000_000.0, skip_prefix_tokens=4)
    expected_len = 32 + (40 - 4) + (28 - 4)
    assert total_len == expected_len
    assert K_m.shape == (2, 2, expected_len, 128)
    assert V_m.shape == (2, 2, expected_len, 128)
    assert torch.equal(K_m[:, :, :32, :], p0[0])
    assert torch.equal(V_m[:, :, :32, :], p0[1])
    assert torch.equal(V_m[:, :, 32:68, :], p1[1][:, :, 4:, :])
    assert torch.equal(V_m[:, :, 68:, :], p2[1][:, :, 4:, :])
    assert [s["rope_delta"] for s in spans] == [0, 28, 64]

    # Verify top-k TF-IDF routing returns both relevant docs in order
    tfidf = build_tfidf_index([
        ("aegis.txt", "Project Aegis maritime robotics headquartered in Sendai budget 452M"),
        ("borealis.txt", "Project Borealis cryogenic storage based in Trondheim budget 318M"),
        ("cygnus.txt", "Project Cygnus optical interconnect fabric in Eindhoven"),
    ])
    top2 = route_top_k_docs("Compare Project Aegis and Project Borealis budgets", tfidf, top_k=2)
    assert len(top2) == 2
    assert {top2[0][0], top2[1][0]} == {"aegis.txt", "borealis.txt"}


def test_zllm_v1_binary_format_and_mmap_roundtrip(tmp_path: Path) -> None:
    from zllm.zllm_format import ZLLMReader, convert_state_dict_to_zllm

    torch.manual_seed(23)
    sd = {
        "model.embed_tokens.weight": torch.randn((512, 128), dtype=torch.float16),
        "model.layers.0.input_layernorm.weight": torch.ones((128,), dtype=torch.float32),
        "model.layers.0.self_attn.q_proj.weight": torch.randn((128, 128), dtype=torch.float16),
        "model.layers.0.self_attn.k_proj.weight": torch.randn((64, 128), dtype=torch.float16),
        "model.layers.0.self_attn.v_proj.weight": torch.randn((64, 128), dtype=torch.float16),
        "model.layers.0.self_attn.o_proj.weight": torch.randn((128, 128), dtype=torch.float16),
        "model.layers.0.mlp.gate_proj.weight": torch.randn((256, 128), dtype=torch.float16),
        "model.layers.0.mlp.up_proj.weight": torch.randn((256, 128), dtype=torch.float16),
        "model.layers.0.mlp.down_proj.weight": torch.randn((128, 256), dtype=torch.float16),
        "model.norm.weight": torch.ones((128,), dtype=torch.float32),
    }
    tok_json = b'{"version":"1.0","model":{"type":"BPE"}}'
    out_file = tmp_path / "tiny_qwen.zllm"
    res = convert_state_dict_to_zllm(
        state_dict=sd,
        config={"vocab_size": 512, "hidden_size": 128, "intermediate_size": 256, "num_hidden_layers": 1},
        out_path=out_file,
        model_id="tiny-test",
        attn_dtype="int8",
        tokenizer_json_bytes=tok_json,
    )
    assert out_file.exists() and res["compression_ratio_x"] > 1.5
    assert res["tensor_counts"]["ffn_bp3"] == 3
    assert res["tensor_counts"]["attn"] == 4

    with ZLLMReader(out_file) as reader:
        info = reader.summary()
        assert info["format"] == "zllm-v1"
        assert info["all_64b_aligned"] is True
        assert info["has_embedded_tokenizer"] is True
        assert reader.get_tokenizer_json() == tok_json.decode("utf-8")
        # Check exact 3-plane packed byte length for gate_proj (256x128 -> 16 tiles x 1 group)
        mv = reader.get_tensor_memoryview("model.layers.0.mlp.gate_proj.plane0")
        assert len(mv) == 16 * 1 * 256
        mv.release()


def test_standalone_c_zllm_run_binary(tmp_path: Path) -> None:
    import os
    import subprocess
    from zllm.zllm_format import convert_state_dict_to_zllm

    bin_name = "zllm-run.exe" if os.name == "nt" else "zllm-run"
    bin_path = REPO_ROOT / "build" / bin_name
    assert bin_path.exists(), f"Missing compiled binary {bin_path}; run `make build` first."

    torch.manual_seed(29)
    sd = {
        "model.embed_tokens.weight": torch.randn((256, 128), dtype=torch.float16) * 0.05,
        "model.layers.0.input_layernorm.weight": torch.ones((128,), dtype=torch.float32),
        "model.layers.0.post_attention_layernorm.weight": torch.ones((128,), dtype=torch.float32),
        "model.layers.0.self_attn.q_proj.weight": torch.randn((128, 128), dtype=torch.float16) * 0.05,
        "model.layers.0.self_attn.k_proj.weight": torch.randn((64, 128), dtype=torch.float16) * 0.05,
        "model.layers.0.self_attn.v_proj.weight": torch.randn((64, 128), dtype=torch.float16) * 0.05,
        "model.layers.0.self_attn.o_proj.weight": torch.randn((128, 128), dtype=torch.float16) * 0.05,
        "model.layers.0.mlp.gate_proj.weight": torch.randn((256, 128), dtype=torch.float16) * 0.05,
        "model.layers.0.mlp.up_proj.weight": torch.randn((256, 128), dtype=torch.float16) * 0.05,
        "model.layers.0.mlp.down_proj.weight": torch.randn((128, 256), dtype=torch.float16) * 0.05,
        "model.norm.weight": torch.ones((128,), dtype=torch.float32),
    }
    model_file = tmp_path / "tiny_run.zllm"
    convert_state_dict_to_zllm(
        state_dict=sd,
        config={
            "vocab_size": 256,
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "tie_word_embeddings": True,
            "eos_token_id": -1,
        },
        out_path=model_file,
        model_id="tiny-run",
        attn_dtype="int8",
    )
    proc = subprocess.run(
        [str(bin_path), str(model_file), "--tokens", "1,2,3", "--steps", "6", "--threads", "2", "--keep-ratio", "0.25"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[zllm-run] ISA=" in proc.stdout
    assert "lm_screen=on" in proc.stdout
    tok_line = [ln for ln in proc.stdout.splitlines() if ln.startswith("TOKENS:")][0]
    ids = [int(x) for x in tok_line.replace("TOKENS:", "").strip().split(",")]
    assert len(ids) == 6
    assert all(0 <= t < 256 for t in ids)
