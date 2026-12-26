#!/usr/bin/env python3
"""
Reproducible Experiment 3 Benchmark:
Precomputed Quantized KV-Cache Pages (C2: INT4-KV + zstd, O_DIRECT) vs. Raw-Text zstd RAG.

Usage:
  python3 benchmarks/bench_kv_prefill.py --model Qwen/Qwen2.5-1.5B-Instruct --n-docs 5
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from zllm import (  # noqa: E402
    NativeZstd,
    ODirectPageReader,
    ODirectPageWriter,
    decode_kv_c2,
    encode_kv_c2,
    extract_kv_tensors,
)

SYSTEM_PROMPT = (
    "You are a precise factual extractor. Answer the question using ONLY the provided dossier. "
    "Reply with ONLY the exact requested value (no full sentence, no extra explanation)."
)

SAMPLE_DOSSIERS = [
    (
        "Project Aegis-0000 is an Autonomous Maritime Robotics initiative headquartered in Sendai, "
        "directed by Dr. Freja Holm and founded in 2024 with an annual operating budget of $452M. "
        "Its core enabling hardware is a YBCO Coated Tape Coil built with Danube Photonics Hub, "
        "currently in Pre-Series Qualification. " + ("Operational telemetry and qualification notes confirm nominal thermal stability across coastal sea trials. " * 22),
        "Where is the headquarters city of Project Aegis-0000?",
        "Sendai",
    ),
    (
        "Project Borealis-0010 is a Solid-State Cryogenic Storage program based in Trondheim, "
        "led by Dr. Kenji Sato since 2023 with an annual operating budget of $318M. "
        "Its primary enabling hardware is a Josephson Flux Buffer co-developed with Alpine Microfab, "
        "currently in Pilot Deployment. " + ("Subsystem diagnostics confirm sub-millikelvin hold times across continuous thermal cycling benchmarks. " * 22),
        "Which leader directs Project Borealis-0010?",
        "Dr. Kenji Sato",
    ),
    (
        "Project Cygnus-0020 is an Optical Interconnect Fabric initiative headquartered in Eindhoven, "
        "directed by Dr. Nadia Okafor since 2022 with an annual operating budget of $275M. "
        "Its core hardware technology is a Silicon Nitride Ring Modulator partnered with Rhine Foundry, "
        "currently in Volume Ramp. " + ("Link-budget audits confirm sub-picojoule per bit energy efficiency across 100-meter multimode spans. " * 22),
        "How much is the yearly budget for Project Cygnus-0020?",
        "$275M",
    ),
]


def format_prefix(dossier_text: str) -> str:
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\nDossier:\n{dossier_text}\n"
    )


def format_query(question: str) -> str:
    return f"Question: {question}<|im_end|>\n<|im_start|>assistant\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="zLLM Experiment 3: KV-Page Prefill Benchmark")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--n-docs", type=int, default=len(SAMPLE_DOSSIERS))
    parser.add_argument("--out", default=str(REPO_ROOT / "build" / "results" / "bench_kv_prefill.json"))
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    zstd = NativeZstd(level=3)

    print(f"Loading {args.model} (bfloat16, CPU)...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    model.eval()

    docs = SAMPLE_DOSSIERS[: max(1, min(args.n_docs, len(SAMPLE_DOSSIERS)))]
    rag_ttfts, kv_load_ms, kv_query_ms, kv_e2e_ms = [], [], [], []
    c2_sizes_mib, bf16_sizes_mib = [], []
    matches = 0

    with tempfile.TemporaryDirectory() as tmpdir, torch.no_grad():
        page_file = Path(tmpdir) / "kv_pages_c2.kvpage"
        with ODirectPageWriter(page_file) as writer:
            for idx, (text, question, truth) in enumerate(docs):
                pref_str = format_prefix(text)
                pref_ids = tokenizer(pref_str, return_tensors="pt")["input_ids"]
                full_ids = tokenizer(pref_str + format_query(question), return_tensors="pt")["input_ids"]
                L_pref = int(pref_ids.shape[1])

                # Baseline A: Full [dossier + query] prefill
                t0 = time.perf_counter()
                out_full = model(input_ids=full_ids, use_cache=True)
                rag_ms = (time.perf_counter() - t0) * 1000.0
                rag_ttfts.append(rag_ms)

                K_full, V_full = extract_kv_tensors(out_full.past_key_values)
                K_pref = K_full[:, :, :L_pref, :].contiguous()
                V_pref = V_full[:, :, :L_pref, :].contiguous()
                bf16_sizes_mib.append((K_pref.numel() * 2 + V_pref.numel() * 2) / (1024.0 * 1024.0))

                c2_page, raw_len = encode_kv_c2(K_pref, V_pref, zstd=zstd)
                writer.write_page(str(idx), c2_page, raw_len=raw_len)
                c2_sizes_mib.append(len(c2_page) / (1024.0 * 1024.0))

        with ODirectPageReader(page_file) as reader:
            for idx, (_, question, truth) in enumerate(docs):
                entry = writer.index[str(idx)]
                q_ids = tokenizer(format_query(question), return_tensors="pt")["input_ids"]

                t0 = time.perf_counter()
                aligned_bytes = reader.pread_aligned(entry["offset"], entry["aligned_len"])
                pkv, L_pref = decode_kv_c2(aligned_bytes, zstd=zstd)
                ld_ms = (time.perf_counter() - t0) * 1000.0

                pos_ids = torch.arange(L_pref, L_pref + q_ids.shape[1], dtype=torch.long).unsqueeze(0)
                t1 = time.perf_counter()
                out_q = model(input_ids=q_ids, position_ids=pos_ids, past_key_values=pkv, use_cache=True)
                q_ms = (time.perf_counter() - t1) * 1000.0

                next_tok = out_q.logits[:, -1:, :].argmax(dim=-1)
                gen_ids = [int(next_tok.item())]
                cur_pos = L_pref + q_ids.shape[1]
                cur_pkv = out_q.past_key_values
                for _ in range(15):
                    step_out = model(
                        input_ids=next_tok,
                        position_ids=torch.tensor([[cur_pos]], dtype=torch.long),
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

                pred = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
                if truth.lower() in pred.lower():
                    matches += 1
                kv_load_ms.append(ld_ms)
                kv_query_ms.append(q_ms)
                kv_e2e_ms.append(ld_ms + q_ms)

    summary = {
        "model": args.model,
        "n_docs": len(docs),
        "rag_ttft_p50_ms": round(float(np.median(rag_ttfts)), 1),
        "c2_load_deq_p50_ms": round(float(np.median(kv_load_ms)), 2),
        "c2_query_ttft_p50_ms": round(float(np.median(kv_query_ms)), 1),
        "c2_e2e_ttft_p50_ms": round(float(np.median(kv_e2e_ms)), 1),
        "e2e_speedup_x": round(float(np.median(rag_ttfts) / np.median(kv_e2e_ms)), 2),
        "avg_bf16_kv_mib": round(float(np.mean(bf16_sizes_mib)), 3),
        "avg_c2_page_mib": round(float(np.mean(c2_sizes_mib)), 3),
        "accuracy_pct": round(100.0 * matches / len(docs), 1),
    }
    out_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
