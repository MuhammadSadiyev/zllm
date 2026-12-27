#!/usr/bin/env python3
"""
Reproducible GPU Benchmark: vLLM vs. zLLM C2 (INT4-KV + zstd, O_DIRECT + GPU Dequant)
=====================================================================================
Apples-to-apples comparison on the same Linux CUDA GPU and same FP16 weights across
5 distinct factual dossiers (needles at start/middle/end) and 3 context lengths
(~1.2k, ~3.7k, ~7.3k tokens).

Measures 5 regimes:
  1. vLLM Cold Prefill       (VRAM prefix cache miss -> full GPU prefill)
  2. vLLM Warm APC Hit       (VRAM prefix cache hit; upper bound while corpus fits in VRAM)
  3. PyTorch FP16 SDPA Cold  (HuggingFace PyTorch cold prefill reference)
  4. Raw FP16 Disk KV Page   (uncompressed FP16 KV read via O_DIRECT + H2D + GPU query)
  5. zLLM C2 Disk KV Page    (planar INT4-K/V + 4 BF16 sinks + zstd, O_DIRECT -> GPU dequant)

Usage:
  python3 benchmarks/bench_vllm_vs_zllm.py --model Qwen/Qwen2.5-1.5B-Instruct --out build/results/vllm_vs_zllm.json
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

CONTEXT_CONFIGS = [
    ("1.2k", 18),
    ("3.8k", 60),
    ("7.4k", 120),
]

SYSTEM_PROMPT = (
    "You are a precise factual extractor. Answer the question using ONLY the provided dossier. "
    "Reply with ONLY the exact requested value (no full sentence, no extra explanation)."
)

DOSSIER_SPECS = [
    {
        "id": "aegis",
        "needle_pos": "start",
        "fact": (
            "Project Aegis-0000 is an Autonomous Maritime Robotics initiative headquartered in Sendai, "
            "directed by Dr. Freja Holm and founded in 2024 with an annual operating budget of $452M. "
            "Its core enabling hardware is a YBCO Coated Tape Coil built with Danube Photonics Hub."
        ),
        "filler_base": (
            "Aegis maritime telemetry log: acoustic sonar array calibration, pelagic buoy relays, "
            "and autonomous waypoint endurance audits across North Pacific test corridors confirmed "
            "nominal hull acoustics and compliant fuel-cell thermal envelopes."
        ),
        "q_a": "Where is the headquarters city of Project Aegis-0000?",
        "ans_a": "sendai",
        "q_b": "What is the annual operating budget of Project Aegis-0000?",
        "ans_b": "452m",
    },
    {
        "id": "borealis",
        "needle_pos": "middle",
        "fact": (
            "Project Borealis-0010 is a Solid-State Cryogenic Storage program based in Trondheim, "
            "led by Dr. Kenji Sato since 2023 with an annual operating budget of $318M. "
            "Its primary enabling hardware is a Josephson Flux Buffer co-developed with Alpine Microfab."
        ),
        "filler_base": (
            "Borealis cryostat inspection log: dilution refrigerator loop harmonics, niobium shield "
            "attenuation curves, and multi-day thermal hold diagnostics across sub-millikelvin chambers "
            "demonstrated stable vacuum retention without flux trapping."
        ),
        "q_a": "Which leader directs Project Borealis-0010?",
        "ans_a": "sato",
        "q_b": "In which city is Project Borealis-0010 based?",
        "ans_b": "trondheim",
    },
    {
        "id": "cygnus",
        "needle_pos": "end",
        "fact": (
            "Project Cygnus-0020 is an Optical Interconnect Fabric initiative headquartered in Eindhoven, "
            "directed by Dr. Nadia Okafor since 2022 with an annual operating budget of $275M. "
            "Its core hardware technology is a Silicon Nitride Ring Modulator partnered with Rhine Foundry."
        ),
        "filler_base": (
            "Cygnus photonics verification log: dense wavelength division multiplexing eye diagrams, "
            "thermo-optic phase shifter drift logs, and wafer-scale grating coupler insertion checks "
            "verified sub-picojoule per bit efficiency over multimode spans."
        ),
        "q_a": "How much is the yearly budget for Project Cygnus-0020?",
        "ans_a": "275m",
        "q_b": "Where is Project Cygnus-0020 headquartered?",
        "ans_b": "eindhoven",
    },
    {
        "id": "draco",
        "needle_pos": "start",
        "fact": (
            "Project Draco-0030 is a Geothermal Borehole Robotics consortium located in Reykjavik, "
            "managed by Dr. Henrik Lindqvist since 2021 with an annual operating budget of $514M. "
            "Its primary hardware assembly is a Carbide Rotary Drill Actuator made with Nordic Alloy Works."
        ),
        "filler_base": (
            "Draco borehole endurance log: high-pressure silica brine sealing tests, downhole ceramic "
            "telemetry repeaters, and supercritical steam valve actuation cycles confirmed continuous "
            "operation at four-kilometer basalt survey depths."
        ),
        "q_a": "In which city is Project Draco-0030 located?",
        "ans_a": "reykjavik",
        "q_b": "Who manages Project Draco-0030?",
        "ans_b": "lindqvist",
    },
    {
        "id": "eridanus",
        "needle_pos": "middle",
        "fact": (
            "Project Eridanus-0040 is an Orbital Debris Capture program headquartered in Toulouse, "
            "chaired by Dr. Sofia Morales since 2025 with an annual operating budget of $609M. "
            "Its core payload is an Electrostatic Tether Grapple built with Pyrenees Aerospace Systems."
        ),
        "filler_base": (
            "Eridanus orbital guidance log: star-tracker attitude covariance estimates, cold-gas "
            "thruster impulse calibration, and lidar rendezvous docking profiles validated closed-loop "
            "relative navigation under low-earth eclipse lighting."
        ),
        "q_a": "Who chairs Project Eridanus-0040?",
        "ans_a": "morales",
        "q_b": "What is the annual operating budget of Project Eridanus-0040?",
        "ans_b": "609m",
    },
]


def build_doc_prompts(ctx_label: str, n_paragraphs: int) -> List[Dict[str, str]]:
    """Build 5 unique documents per context tier so vLLM APC cannot leak blocks across docs or tiers."""
    docs = []
    for spec in DOSSIER_SPECS:
        paragraphs = [
            f"[{spec['id'].upper()}-{ctx_label} Log Entry #{p:03d}] {spec['filler_base']}"
            for p in range(n_paragraphs)
        ]
        pos = spec["needle_pos"]
        if pos == "start":
            paragraphs.insert(0, spec["fact"])
        elif pos == "middle":
            paragraphs.insert(len(paragraphs) // 2, spec["fact"])
        else:
            paragraphs.append(spec["fact"])
        body = " ".join(paragraphs)
        prefix = (
            f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\nDossier ({ctx_label} archive):\n{body}\n"
        )
        q_a = f"Question: {spec['q_a']}<|im_end|>\n<|im_start|>assistant\n"
        q_b = f"Question: {spec['q_b']}<|im_end|>\n<|im_start|>assistant\n"
        docs.append(
            {
                "id": spec["id"],
                "prefix": prefix,
                "query_a": q_a,
                "ans_a": spec["ans_a"],
                "query_b": q_b,
                "ans_b": spec["ans_b"],
            }
        )
    return docs


def run_phase1_zllm(model_id: str) -> Dict[str, Any]:
    """Benchmark zLLM C2 (O_DIRECT + GPU dequant), Raw FP16 O_DIRECT disk, and PyTorch FP16 SDPA."""
    warnings.filterwarnings("ignore", message="The given buffer is not writable")
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from zllm.kv_codec import (
        HEADER_FMT,
        HEADER_SZ,
        MAGIC_C2,
        MAGIC_C2_RAW,
        PAGE_ALIGN,
        NativeZstd,
        align_up,
        build_dynamic_cache,
        decode_kv_c2_tensors,
        encode_kv_c2,
        extract_kv_tensors,
    )
    from zllm.nvme_store import ODirectPageReader, ODirectPageWriter

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    zstd = NativeZstd(level=3)

    def decode_kv_c2_gpu(
        aligned_bytes: bytes, out_dtype: torch.dtype = torch.float16
    ) -> Tuple[Any, int, float, float]:
        magic, L, H, S, D, n_sinks, comp_len = struct.unpack_from(HEADER_FMT, aligned_bytes, 0)
        if magic not in (MAGIC_C2, MAGIC_C2_RAW):
            raise ValueError(f"Expected {MAGIC_C2!r} or {MAGIC_C2_RAW!r}, got {magic!r}")
        S_body = S - n_sinks

        t_z0 = time.perf_counter()
        if magic == MAGIC_C2_RAW:
            payload = memoryview(aligned_bytes)[HEADER_SZ : HEADER_SZ + comp_len]
        else:
            payload = zstd.decompress(aligned_bytes[HEADER_SZ : HEADER_SZ + comp_len])
        decomp_ms = (time.perf_counter() - t_z0) * 1000.0

        torch.cuda.synchronize()
        t_g0 = time.perf_counter()
        payload_gpu = torch.frombuffer(payload, dtype=torch.uint8).to(device, non_blocking=False)

        off = 0
        sink_nbytes = L * H * n_sinks * D * 2
        k_sinks = (
            payload_gpu[off : off + sink_nbytes]
            .view(torch.uint16)
            .view(torch.bfloat16)
            .view(L, H, n_sinks, D)
            .to(out_dtype)
        )
        off += sink_nbytes
        v_sinks = (
            payload_gpu[off : off + sink_nbytes]
            .view(torch.uint16)
            .view(torch.bfloat16)
            .view(L, H, n_sinks, D)
            .to(out_dtype)
        )
        off += sink_nbytes

        k_nbytes = L * H * S_body * (D // 2)
        k_ch_meta = L * H * D * 2
        k_packed = payload_gpu[off : off + k_nbytes].view(L, H, S_body, D // 2)
        off += k_nbytes
        k_sc = payload_gpu[off : off + k_ch_meta].view(torch.float16).view(L, H, 1, D).to(out_dtype)
        off += k_ch_meta
        k_min = payload_gpu[off : off + k_ch_meta].view(torch.float16).view(L, H, 1, D).to(out_dtype)
        off += k_ch_meta

        K_body = torch.empty((L, H, S_body, D), device=device, dtype=out_dtype)
        K_body[..., 0::2] = (k_packed & 0x0F).to(out_dtype)
        K_body[..., 1::2] = (k_packed >> 4).to(out_dtype)
        K_body.mul_(k_sc).add_(k_min)

        v_nbytes = L * H * S_body * (D // 2)
        v_meta = L * H * S_body * 2
        v_packed = payload_gpu[off : off + v_nbytes].view(L, H, S_body, D // 2)
        off += v_nbytes
        v_sc = payload_gpu[off : off + v_meta].view(torch.float16).view(L, H, S_body, 1).to(out_dtype)
        off += v_meta
        v_min = payload_gpu[off : off + v_meta].view(torch.float16).view(L, H, S_body, 1).to(out_dtype)

        V_body = torch.empty((L, H, S_body, D), device=device, dtype=out_dtype)
        V_body[..., 0::2] = (v_packed & 0x0F).to(out_dtype)
        V_body[..., 1::2] = (v_packed >> 4).to(out_dtype)
        V_body.mul_(v_sc).add_(v_min)

        K = torch.cat([k_sinks, K_body], dim=2)
        V = torch.cat([v_sinks, V_body], dim=2)
        pkv = build_dynamic_cache(K, V)
        torch.cuda.synchronize()
        h2d_deq_ms = (time.perf_counter() - t_g0) * 1000.0
        return pkv, S, decomp_ms, h2d_deq_ms

    def greedy_generate(model: Any, tokenizer: Any, next_tok: torch.Tensor, cur_pkv: Any, cur_pos: int, max_new: int = 16) -> str:
        gen_ids = [int(next_tok.item())]
        for _ in range(max_new - 1):
            step_out = model(
                input_ids=next_tok,
                position_ids=torch.tensor([[cur_pos]], device=device, dtype=torch.long),
                past_key_values=cur_pkv,
                use_cache=True,
            )
            next_tok = step_out.logits[:, -1:, :].argmax(dim=-1)
            tok_id = int(next_tok.item())
            if tok_id == tokenizer.eos_token_id:
                break
            gen_ids.append(tok_id)
            cur_pos += 1
            cur_pkv = step_out.past_key_values
        return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16).to(device)
    model.eval()

    with torch.no_grad():
        warm_ids = tokenizer("Warmup prompt", return_tensors="pt")["input_ids"].to(device)
        for _ in range(3):
            _ = model(input_ids=warm_ids, use_cache=True)
        torch.cuda.synchronize()

    contexts_out: Dict[str, Any] = {}
    parity_verified = False

    for ctx_label, n_para in CONTEXT_CONFIGS:
        docs = build_doc_prompts(ctx_label, n_para)
        pt_cold_ttfts, pt_cold_hits = [], 0
        c2_disk_ms, c2_zstd_ms, c2_h2d_deq_ms, c2_query_ms, c2_ttfts, c2_hits = [], [], [], [], [], 0
        raw2_disk_ms, raw2_h2d_deq_ms, raw2_query_ms, raw2_ttfts, raw2_hits = [], [], [], [], 0
        fp16_disk_ms, fp16_h2d_ms, fp16_query_ms, fp16_ttfts, fp16_hits = [], [], [], [], 0
        c2_mib_list, raw2_mib_list, fp16_mib_list, prefix_tok_lens = [], [], [], []

        with tempfile.TemporaryDirectory() as tmpdir, torch.no_grad():
            c2_path = Path(tmpdir) / "pages_c2.kvpage"
            raw2_path = Path(tmpdir) / "pages_c2_raw.kvpage"
            fp16_path = Path(tmpdir) / "pages_fp16.kvpage"
            shapes_meta: Dict[str, Tuple[int, int, int, int]] = {}

            with ODirectPageWriter(c2_path) as c2_w, ODirectPageWriter(raw2_path) as raw2_w, ODirectPageWriter(fp16_path) as fp16_w:
                for doc in docs:
                    pref_ids = tokenizer(doc["prefix"], return_tensors="pt")["input_ids"].to(device)
                    full_ids = tokenizer(doc["prefix"] + doc["query_a"], return_tensors="pt")["input_ids"].to(device)
                    L_pref = int(pref_ids.shape[1])
                    prefix_tok_lens.append(L_pref)

                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    out_full = model(input_ids=full_ids, use_cache=True)
                    first_tok = out_full.logits[:, -1:, :].argmax(dim=-1)
                    torch.cuda.synchronize()
                    pt_cold_ttfts.append((time.perf_counter() - t0) * 1000.0)

                    pred_pt = greedy_generate(model, tokenizer, first_tok, out_full.past_key_values, int(full_ids.shape[1]))
                    if doc["ans_a"] in pred_pt.lower():
                        pt_cold_hits += 1

                    K_full, V_full = extract_kv_tensors(out_full.past_key_values)
                    K_pref_fp16 = K_full[:, :, :L_pref, :].contiguous().cpu()
                    V_pref_fp16 = V_full[:, :, :L_pref, :].contiguous().cpu()
                    shapes_meta[doc["id"]] = tuple(int(x) for x in K_pref_fp16.shape)
                    del out_full, K_full, V_full
                    torch.cuda.empty_cache()

                    c2_page, c2_raw = encode_kv_c2(
                        K_pref_fp16.to(torch.bfloat16), V_pref_fp16.to(torch.bfloat16), zstd=zstd, compression="zstd"
                    )
                    c2_w.write_page(doc["id"], c2_page, raw_len=c2_raw)
                    c2_mib_list.append(len(c2_page) / (1024.0 * 1024.0))

                    raw2_page, raw2_len = encode_kv_c2(
                        K_pref_fp16.to(torch.bfloat16), V_pref_fp16.to(torch.bfloat16), compression="raw"
                    )
                    raw2_w.write_page(doc["id"], raw2_page, raw_len=raw2_len)
                    raw2_mib_list.append(len(raw2_page) / (1024.0 * 1024.0))

                    if not parity_verified:
                        K_cpu, V_cpu, _ = decode_kv_c2_tensors(c2_page, zstd=zstd)
                        pkv_gpu, _, _, _ = decode_kv_c2_gpu(c2_page, out_dtype=torch.bfloat16)
                        K_gpu, V_gpu = extract_kv_tensors(pkv_gpu)
                        assert float((K_cpu - K_gpu.cpu()).abs().max().item()) == 0.0
                        assert float((V_cpu - V_gpu.cpu()).abs().max().item()) == 0.0
                        parity_verified = True
                        del K_cpu, V_cpu, pkv_gpu, K_gpu, V_gpu

                    raw_fp16 = (
                        K_pref_fp16.view(torch.uint16).numpy().tobytes()
                        + V_pref_fp16.view(torch.uint16).numpy().tobytes()
                    )
                    fp16_aligned_len = align_up(len(raw_fp16), PAGE_ALIGN)
                    fp16_w.write_page(doc["id"], raw_fp16 + b"\x00" * (fp16_aligned_len - len(raw_fp16)), raw_len=len(raw_fp16))
                    fp16_mib_list.append(len(raw_fp16) / (1024.0 * 1024.0))

            max_c2 = max(v["aligned_len"] for v in c2_w.index.values()) + PAGE_ALIGN
            with ODirectPageReader(c2_path, max_read_bytes=max_c2) as c2_r:
                direct_enabled = bool(c2_r.direct_enabled)
                for doc in docs:
                    entry = c2_w.index[doc["id"]]
                    q_ids = tokenizer(doc["query_a"], return_tensors="pt")["input_ids"].to(device)
                    t_d0 = time.perf_counter()
                    aligned = c2_r.pread_aligned(entry["offset"], entry["aligned_len"])
                    d_ms = (time.perf_counter() - t_d0) * 1000.0
                    pkv, L_pref, z_ms, g_ms = decode_kv_c2_gpu(aligned, out_dtype=torch.float16)
                    pos_ids = torch.arange(L_pref, L_pref + q_ids.shape[1], device=device, dtype=torch.long).unsqueeze(0)
                    torch.cuda.synchronize()
                    t_q0 = time.perf_counter()
                    out_q = model(input_ids=q_ids, position_ids=pos_ids, past_key_values=pkv, use_cache=True)
                    first_tok = out_q.logits[:, -1:, :].argmax(dim=-1)
                    torch.cuda.synchronize()
                    q_ms = (time.perf_counter() - t_q0) * 1000.0
                    pred = greedy_generate(model, tokenizer, first_tok, out_q.past_key_values, L_pref + int(q_ids.shape[1]))
                    if doc["ans_a"] in pred.lower():
                        c2_hits += 1
                    c2_disk_ms.append(d_ms)
                    c2_zstd_ms.append(z_ms)
                    c2_h2d_deq_ms.append(g_ms)
                    c2_query_ms.append(q_ms)
                    c2_ttfts.append(d_ms + z_ms + g_ms + q_ms)
                    del pkv, out_q
                    torch.cuda.empty_cache()

            max_raw2 = max(v["aligned_len"] for v in raw2_w.index.values()) + PAGE_ALIGN
            with ODirectPageReader(raw2_path, max_read_bytes=max_raw2) as raw2_r:
                for doc in docs:
                    entry = raw2_w.index[doc["id"]]
                    q_ids = tokenizer(doc["query_a"], return_tensors="pt")["input_ids"].to(device)
                    t_d0 = time.perf_counter()
                    aligned = raw2_r.pread_aligned(entry["offset"], entry["aligned_len"])
                    d_ms = (time.perf_counter() - t_d0) * 1000.0
                    pkv, L_pref, _z_ms, g_ms = decode_kv_c2_gpu(aligned, out_dtype=torch.float16)
                    pos_ids = torch.arange(L_pref, L_pref + q_ids.shape[1], device=device, dtype=torch.long).unsqueeze(0)
                    torch.cuda.synchronize()
                    t_q0 = time.perf_counter()
                    out_q = model(input_ids=q_ids, position_ids=pos_ids, past_key_values=pkv, use_cache=True)
                    first_tok = out_q.logits[:, -1:, :].argmax(dim=-1)
                    torch.cuda.synchronize()
                    q_ms = (time.perf_counter() - t_q0) * 1000.0
                    pred = greedy_generate(model, tokenizer, first_tok, out_q.past_key_values, L_pref + int(q_ids.shape[1]))
                    if doc["ans_a"] in pred.lower():
                        raw2_hits += 1
                    raw2_disk_ms.append(d_ms)
                    raw2_h2d_deq_ms.append(g_ms)
                    raw2_query_ms.append(q_ms)
                    raw2_ttfts.append(d_ms + g_ms + q_ms)
                    del pkv, out_q
                    torch.cuda.empty_cache()

            max_fp16 = max(v["aligned_len"] for v in fp16_w.index.values()) + PAGE_ALIGN
            with ODirectPageReader(fp16_path, max_read_bytes=max_fp16) as fp16_r:
                for doc in docs:
                    entry = fp16_w.index[doc["id"]]
                    L, H, S, D = shapes_meta[doc["id"]]
                    q_ids = tokenizer(doc["query_a"], return_tensors="pt")["input_ids"].to(device)
                    t_d0 = time.perf_counter()
                    aligned = fp16_r.pread_aligned(entry["offset"], entry["aligned_len"])
                    d_ms = (time.perf_counter() - t_d0) * 1000.0
                    half_bytes = entry["raw_len"] // 2
                    torch.cuda.synchronize()
                    t_g0 = time.perf_counter()
                    buf_gpu = torch.frombuffer(aligned, dtype=torch.uint8, count=entry["raw_len"]).to(device)
                    pkv = build_dynamic_cache(
                        buf_gpu[:half_bytes].view(torch.float16).view(L, H, S, D),
                        buf_gpu[half_bytes:].view(torch.float16).view(L, H, S, D),
                    )
                    torch.cuda.synchronize()
                    h2d_ms = (time.perf_counter() - t_g0) * 1000.0
                    pos_ids = torch.arange(S, S + q_ids.shape[1], device=device, dtype=torch.long).unsqueeze(0)
                    torch.cuda.synchronize()
                    t_q0 = time.perf_counter()
                    out_q = model(input_ids=q_ids, position_ids=pos_ids, past_key_values=pkv, use_cache=True)
                    first_tok = out_q.logits[:, -1:, :].argmax(dim=-1)
                    torch.cuda.synchronize()
                    q_ms = (time.perf_counter() - t_q0) * 1000.0
                    pred = greedy_generate(model, tokenizer, first_tok, out_q.past_key_values, S + int(q_ids.shape[1]))
                    if doc["ans_a"] in pred.lower():
                        fp16_hits += 1
                    fp16_disk_ms.append(d_ms)
                    fp16_h2d_ms.append(h2d_ms)
                    fp16_query_ms.append(q_ms)
                    fp16_ttfts.append(d_ms + h2d_ms + q_ms)
                    del buf_gpu, pkv, out_q
                    torch.cuda.empty_cache()

        contexts_out[ctx_label] = {
            "avg_prefix_tokens": int(round(float(np.mean(prefix_tok_lens)))),
            "o_direct_enabled": direct_enabled,
            "fp16_kv_mib": round(float(np.mean(fp16_mib_list)), 2),
            "zllm_c2_mib": round(float(np.mean(c2_mib_list)), 2),
            "compression_ratio_x": round(float(np.mean(fp16_mib_list) / np.mean(c2_mib_list)), 2),
            "pytorch_cold_ttft_p50_ms": round(float(np.median(pt_cold_ttfts)), 1),
            "pytorch_cold_acc": f"{pt_cold_hits}/{len(docs)}",
            "raw_fp16_disk_ttft_p50_ms": round(float(np.median(fp16_ttfts)), 1),
            "raw_fp16_disk_breakdown_ms": {
                "disk_read": round(float(np.median(fp16_disk_ms)), 1),
                "h2d_build": round(float(np.median(fp16_h2d_ms)), 1),
                "gpu_query": round(float(np.median(fp16_query_ms)), 1),
            },
            "raw_fp16_disk_acc": f"{fp16_hits}/{len(docs)}",
            "zllm_c2_gpu_ttft_p50_ms": round(float(np.median(c2_ttfts)), 1),
            "zllm_c2_gpu_breakdown_ms": {
                "disk_read": round(float(np.median(c2_disk_ms)), 1),
                "zstd_decomp": round(float(np.median(c2_zstd_ms)), 1),
                "h2d_gpu_deq": round(float(np.median(c2_h2d_deq_ms)), 1),
                "gpu_query": round(float(np.median(c2_query_ms)), 1),
            },
            "zllm_c2_acc": f"{c2_hits}/{len(docs)}",
            "zllm_c2_raw_mib": round(float(np.mean(raw2_mib_list)), 2),
            "zllm_c2_raw_gpu_ttft_p50_ms": round(float(np.median(raw2_ttfts)), 1),
            "zllm_c2_raw_gpu_breakdown_ms": {
                "disk_read": round(float(np.median(raw2_disk_ms)), 1),
                "h2d_gpu_deq": round(float(np.median(raw2_h2d_deq_ms)), 1),
                "gpu_query": round(float(np.median(raw2_query_ms)), 1),
            },
            "zllm_c2_raw_acc": f"{raw2_hits}/{len(docs)}",
        }

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "gpu_name": props.name,
        "gpu_vram_gib": round(props.total_memory / (1024**3), 2),
        "pytorch_version": torch.__version__,
        "contexts": contexts_out,
    }


def run_phase2_vllm(model_id: str, vllm_python: str) -> Dict[str, Any]:
    """Run vLLM Cold Prefill & Warm APC Hit in a clean subprocess on the same GPU."""
    worker_code = r'''
import json, sys, time
from pathlib import Path
import numpy as np
import torch
import vllm
from vllm import LLM, SamplingParams

def main():
    spec = json.loads(Path(sys.argv[1]).read_text())
    out_path = Path(sys.argv[2])
    llm = LLM(
        model=spec["model_id"],
        dtype="half",
        max_model_len=12288,
        enable_prefix_caching=True,
        gpu_memory_utilization=0.85,
    )
    sp_ttft = SamplingParams(temperature=0.0, max_tokens=1)
    sp_gen = SamplingParams(temperature=0.0, max_tokens=16)
    _ = llm.generate(["Warmup prompt."], sp_ttft, use_tqdm=False)

    out = {"vllm_version": vllm.__version__, "pytorch_version": torch.__version__, "contexts": {}}
    for ctx_label, docs in spec["contexts"].items():
        cold_ms, warm_ms, cold_hits, warm_hits = [], [], 0, 0
        for doc in docs:
            p_cold = doc["prefix"] + doc["query_a"]
            p_warm = doc["prefix"] + doc["query_b"]
            t0 = time.perf_counter()
            llm.generate([p_cold], sp_ttft, use_tqdm=False)
            cold_ms.append((time.perf_counter() - t0) * 1000.0)
            ans_c = llm.generate([p_cold], sp_gen, use_tqdm=False)[0].outputs[0].text.strip()
            if doc["ans_a"] in ans_c.lower():
                cold_hits += 1

            t1 = time.perf_counter()
            llm.generate([p_warm], sp_ttft, use_tqdm=False)
            warm_ms.append((time.perf_counter() - t1) * 1000.0)
            ans_w = llm.generate([p_warm], sp_gen, use_tqdm=False)[0].outputs[0].text.strip()
            if doc["ans_b"] in ans_w.lower():
                warm_hits += 1

        out["contexts"][ctx_label] = {
            "vllm_cold_ttft_p50_ms": round(float(np.median(cold_ms)), 1),
            "vllm_cold_acc": f"{cold_hits}/{len(docs)}",
            "vllm_warm_apc_ttft_p50_ms": round(float(np.median(warm_ms)), 1),
            "vllm_warm_apc_acc": f"{warm_hits}/{len(docs)}",
        }
    out_path.write_text(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
'''
    with tempfile.TemporaryDirectory() as tmp:
        spec_path = Path(tmp) / "spec.json"
        worker_path = Path(tmp) / "worker.py"
        out_path = Path(tmp) / "vllm_out.json"
        spec = {
            "model_id": model_id,
            "contexts": {lbl: build_doc_prompts(lbl, n) for lbl, n in CONTEXT_CONFIGS},
        }
        spec_path.write_text(json.dumps(spec))
        worker_path.write_text(worker_code)
        proc = subprocess.run([vllm_python, str(worker_path), str(spec_path), str(out_path)], text=True, capture_output=True)
        if proc.returncode != 0:
            raise RuntimeError(f"vLLM worker failed (rc={proc.returncode}):\n{proc.stderr[-2000:]}")
        data = json.loads(out_path.read_text())
        kv_caps = re.findall(r"GPU KV cache size:\s*([\d,]+)\s*tokens", proc.stdout + "\n" + proc.stderr)
        if kv_caps:
            data["gpu_kv_cache_tokens"] = int(kv_caps[0].replace(",", ""))
        return data


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark vLLM vs zLLM C2 on Linux CUDA GPU")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--vllm-python", default=sys.executable, help="Python executable with vllm installed")
    parser.add_argument("--out", default=str(REPO_ROOT / "build" / "results" / "vllm_vs_zllm.json"))
    args = parser.parse_args()

    phase1 = run_phase1_zllm(args.model)
    phase2 = run_phase2_vllm(args.model, args.vllm_python)
    merged = {"model": args.model, "zllm": phase1, "vllm": phase2}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(merged, indent=2))
    print(json.dumps(merged, indent=2))


if __name__ == "__main__":
    main()
