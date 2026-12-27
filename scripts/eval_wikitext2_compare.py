#!/usr/bin/env python3
"""
Apples-to-Apples WikiText-2 Perplexity Comparison for zLLM
==========================================================
Evaluates all models with the EXACT SAME:
  - Tokenizer: Qwen/Qwen2.5-1.5B-Instruct
  - Dataset:   Salesforce/wikitext (wikitext-2-raw-v1, test split)
  - Chunking:  64 non-overlapping chunks x 512 tokens = 32,768 tokens (ctx=512, stride=512)
  - Metric:    exp(sum_NLL / total_predicted_tokens) in FP32 logits

Models evaluated:
  1. Original Qwen/Qwen2.5-1.5B-Instruct (BF16 baseline)
  2. llama.cpp Q4_K_M GGUF (exact dequantized Q4_K_M weights from cached .gguf)
  3. Old Dense 3-Plane QAT `.zllm` (s3000, 12.29M tok A100 QAT)
  4. New GPTQ-BP3 PyTorch fake-quant checkpoint
  5. New GPTQ-BP3 real exported `.zllm` binary (unpacked directly from disk bytes)
"""

from __future__ import annotations

import gc
import json
import math
import struct
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
ZLLM_HEADER_FMT = "<4sIIIQQ"
ZLLM_HEADER_SZ = struct.calcsize(ZLLM_HEADER_FMT)
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def eval_wikitext2_ppl(model: nn.Module, eval_chunks: torch.Tensor, batch_size: int = 2) -> float:
    model.eval()
    total_nll, total_tok = 0.0, 0
    for i in range(0, eval_chunks.shape[0], batch_size):
        ids = eval_chunks[i : i + batch_size].to(DEVICE)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=ids, use_cache=False).logits
        shift_logits = logits[:, :-1, :].float()
        shift_labels = ids[:, 1:]
        loss = F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1),
            reduction="sum",
        )
        total_nll += float(loss.item())
        total_tok += int(shift_labels.numel())
    return round(math.exp(min(total_nll / max(total_tok, 1), 20.0)), 4)


def unpack_zllm_to_state_dict(zllm_path: Path) -> Dict[str, torch.Tensor]:
    """
    Unpack a real `.zllm` v1 binary file from disk using the EXACT same bit-plane,
    int4_g32, and int8_row decoding formulas as `csrc/zllm_runtime.c` and `csrc/zllm_cuda.h`.
    """
    raw = zllm_path.read_bytes()
    magic, version, align, flags, manifest_len, data_offset = struct.unpack_from(ZLLM_HEADER_FMT, raw, 0)
    assert magic == b"ZLLM" and version == 1, f"Invalid .zllm file: {zllm_path}"
    manifest = json.loads(raw[ZLLM_HEADER_SZ : ZLLM_HEADER_SZ + manifest_len].decode("utf-8"))
    tensors = manifest["tensors"]

    def get_bytes(name: str) -> bytes:
        info = tensors[name]
        off = data_offset + info["offset"]
        return raw[off : off + info["nbytes"]]

    sd: Dict[str, torch.Tensor] = {}

    # 1) Unpack 3-Plane Dyadic Bit-Plane FFN (`bp3_plane0`, `bp3_plane12`, `bp3_scales`)
    bp3_prefixes = [n[:-7] for n in tensors if n.endswith(".plane0") and tensors[n]["dtype"] == "bp3_plane0"]
    bit_shifts = np.arange(8, dtype=np.uint8)
    for pref in bp3_prefixes:
        s0 = tensors[f"{pref}.plane0"]["shape"]  # [n_tiles, n_groups, 16, group_size // 8]
        n_tiles, n_groups, tile_m, n_bytes = s0
        group_k = n_bytes * 8
        M = n_tiles * tile_m
        K = n_groups * group_k

        p0_raw = np.frombuffer(get_bytes(f"{pref}.plane0"), dtype=np.uint8).reshape(n_tiles, n_groups, 16, n_bytes)
        p12_raw = np.frombuffer(get_bytes(f"{pref}.plane12"), dtype=np.uint8).reshape(n_tiles, n_groups, 32, n_bytes)
        sc_raw = np.frombuffer(get_bytes(f"{pref}.scales"), dtype=np.float16).reshape(n_tiles, n_groups, 16).astype(np.float32)

        p1_raw = p12_raw[:, :, :16, :]
        p2_raw = p12_raw[:, :, 16:, :]

        # Unpack LSB-first bits matching `(bits * [1,2,4,8,16,32,64,128]).sum()` and C `>> b & 1`
        p0 = ((p0_raw[..., None] >> bit_shifts) & 1).reshape(n_tiles, n_groups, 16, group_k)
        p1 = ((p1_raw[..., None] >> bit_shifts) & 1).reshape(n_tiles, n_groups, 16, group_k)
        p2 = ((p2_raw[..., None] >> bit_shifts) & 1).reshape(n_tiles, n_groups, 16, group_k)

        q_idx = (p0 << 2) | (p1 << 1) | p2  # 0..7
        q_val = (2.0 * q_idx.astype(np.float32) - 7.0) * sc_raw[..., None]  # [n_tiles, n_groups, 16, group_k]
        w = np.transpose(q_val, (0, 2, 1, 3)).reshape(M, K)
        sd[f"{pref}.weight"] = torch.from_numpy(w).to(torch.bfloat16)

    # 2) Unpack group-32 INT4 Attention (`int4_g32` + `q4_scales`)
    q4_prefixes = [n[:-5] for n in tensors if n.endswith(".int4") and tensors[n]["dtype"] == "int4_g32"]
    for pref in q4_prefixes:
        M, K_half = tensors[f"{pref}.int4"]["shape"]
        K = K_half * 2
        packed = np.frombuffer(get_bytes(f"{pref}.int4"), dtype=np.uint8).reshape(M, K // 32, 16)
        sc = np.frombuffer(get_bytes(f"{pref}.q4_scales"), dtype=np.float16).reshape(M, K // 32, 1).astype(np.float32)
        lo = (packed & 0x0F).astype(np.float32) - 8.0
        hi = ((packed >> 4) & 0x0F).astype(np.float32) - 8.0
        q_val = np.concatenate([lo, hi], axis=-1) * sc  # [M, K//32, 32]
        sd[f"{pref}.weight"] = torch.from_numpy(q_val.reshape(M, K)).to(torch.bfloat16)

    # 3) Unpack row-wise INT8 (`int8_row` + `scales`)
    q8_prefixes = [n[:-5] for n in tensors if n.endswith(".int8") and tensors[n]["dtype"] == "int8_row"]
    for pref in q8_prefixes:
        M, K = tensors[f"{pref}.int8"]["shape"]
        q8 = np.frombuffer(get_bytes(f"{pref}.int8"), dtype=np.int8).reshape(M, K).astype(np.float32)
        sc = np.frombuffer(get_bytes(f"{pref}.scales"), dtype=np.float16).reshape(M, 1).astype(np.float32)
        sd[f"{pref}.weight"] = torch.from_numpy(q8 * sc).to(torch.bfloat16)

    # 4) Unpack raw fp16/fp32 tensors (norms, biases, etc.)
    for name, info in tensors.items():
        if name.startswith("vocab.") or name.startswith("lm_head_screen."):
            continue
        if info["dtype"] in ("fp16", "fp32", "bf16") and not (
            name.endswith(".scales") or name.endswith(".q4_scales")
        ):
            buf = get_bytes(name)
            shape = info["shape"]
            if info["dtype"] == "fp16":
                arr = np.frombuffer(buf, dtype=np.float16).reshape(shape).copy()
                sd[name] = torch.from_numpy(arr).to(torch.bfloat16)
            elif info["dtype"] == "fp32":
                arr = np.frombuffer(buf, dtype=np.float32).reshape(shape).copy()
                sd[name] = torch.from_numpy(arr).to(torch.bfloat16)

    if manifest.get("config", {}).get("tie_word_embeddings", True) and "model.embed_tokens.weight" in sd:
        sd["lm_head.weight"] = sd["model.embed_tokens.weight"]

    return sd


def main() -> None:
    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    cfg = AutoConfig.from_pretrained(model_id)

    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_ids = tokenizer.encode("\n\n".join(x for x in wt["text"] if x.strip()), add_special_tokens=False)
    eval_chunks = torch.tensor(wt_ids[: 64 * 512], dtype=torch.long).view(64, 512)
    print(f"[Eval] WikiText-2 test: {eval_chunks.shape[0]} chunks x {eval_chunks.shape[1]} tok = {eval_chunks.numel()} tok (ctx=512, stride=512)", flush=True)

    results = {
        "dataset": "Salesforce/wikitext (wikitext-2-raw-v1, test)",
        "tokenizer": model_id,
        "ctx_len": 512,
        "stride": 512,
        "num_chunks": 64,
        "total_tokens": int(eval_chunks.numel()),
        "models": {},
    }

    # 1. Original FP16/BF16 baseline
    t0 = time.perf_counter()
    m_base = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to(DEVICE)
    ppl_base = eval_wikitext2_ppl(m_base, eval_chunks)
    results["models"]["bf16_baseline"] = {"ppl": ppl_base, "delta_ppl": 0.0}
    print(f"  [1/5] Original BF16 baseline:           PPL = {ppl_base:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
    del m_base
    gc.collect()
    torch.cuda.empty_cache()

    # 2. llama.cpp Q4_K_M GGUF (from cached HF snapshot)
    gguf_candidates = list(Path.home().glob(".cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct-GGUF/snapshots/*/*q4_k_m.gguf"))
    if gguf_candidates:
        gguf_path = gguf_candidates[0]
        t0 = time.perf_counter()
        try:
            m_gguf = AutoModelForCausalLM.from_pretrained(
                str(gguf_path.parent), gguf_file=gguf_path.name, dtype=torch.bfloat16
            ).to(DEVICE)
            ppl_q4 = eval_wikitext2_ppl(m_gguf, eval_chunks)
            results["models"]["llamacpp_q4_k_m"] = {
                "ppl": ppl_q4,
                "delta_ppl": round(ppl_q4 - ppl_base, 4),
                "path": str(gguf_path),
            }
            print(f"  [2/5] llama.cpp Q4_K_M (GGUF):          PPL = {ppl_q4:.4f} (Δ={ppl_q4-ppl_base:+.4f}) ({time.perf_counter()-t0:.1f}s)", flush=True)
            del m_gguf
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"  [2/5] llama.cpp Q4_K_M GGUF eval failed: {e}", flush=True)
            results["models"]["llamacpp_q4_k_m"] = {"error": str(e)}

    # Helper to eval any state_dict cleanly
    def eval_sd(sd: Dict[str, torch.Tensor]) -> float:
        m = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.bfloat16)
        missing, unexpected = m.load_state_dict(sd, strict=False)
        if missing:
            print(f"    [WARN] missing keys: {missing[:5]} (total {len(missing)})", flush=True)
        if unexpected:
            print(f"    [WARN] unexpected keys: {unexpected[:5]} (total {len(unexpected)})", flush=True)
        m.to(DEVICE)
        ppl = eval_wikitext2_ppl(m, eval_chunks)
        del m
        gc.collect()
        torch.cuda.empty_cache()
        return ppl

    # 3. Old Dense 3-Plane QAT s3000 `.zllm`
    qat_zllm = REPO_ROOT / "build" / "models" / "zllm_models" / "qwen2.5-1.5b-qat-dense3-s3000.zllm"
    if qat_zllm.exists():
        t0 = time.perf_counter()
        sd_qat = unpack_zllm_to_state_dict(qat_zllm)
        ppl_qat = eval_sd(sd_qat)
        results["models"]["old_qat_s3000_zllm"] = {
            "ppl": ppl_qat,
            "delta_ppl": round(ppl_qat - ppl_base, 4),
            "path": str(qat_zllm),
        }
        print(f"  [3/5] Old QAT s3000 (.zllm unpacked):   PPL = {ppl_qat:.4f} (Δ={ppl_qat-ppl_base:+.4f}) ({time.perf_counter()-t0:.1f}s)", flush=True)
        del sd_qat
        gc.collect()

    # 4. New GPTQ-BP3 PyTorch fake-quant
    fq_path = REPO_ROOT / "build" / "models" / "zllm_models" / "qwen2.5-1.5b-gptq-bp3-fakequant.pt"
    sd_fq = None
    if fq_path.exists():
        t0 = time.perf_counter()
        sd_fq = torch.load(fq_path, map_location="cpu", weights_only=True)
        ppl_fq = eval_sd(sd_fq)
        results["models"]["new_gptq_bp3_fakequant"] = {
            "ppl": ppl_fq,
            "delta_ppl": round(ppl_fq - ppl_base, 4),
            "path": str(fq_path),
        }
        print(f"  [4/5] New GPTQ-BP3 (PyTorch fakequant): PPL = {ppl_fq:.4f} (Δ={ppl_fq-ppl_base:+.4f}) ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 5. New GPTQ-BP3 real exported `.zllm` binary
    ptq_zllm = REPO_ROOT / "build" / "models" / "zllm_models" / "qwen2.5-1.5b-gptq-bp3.zllm"
    if ptq_zllm.exists():
        t0 = time.perf_counter()
        sd_zllm = unpack_zllm_to_state_dict(ptq_zllm)

        # Bit-exactness parity check between fake-quant and unpacked `.zllm`
        max_ffn_diff = 0.0
        max_attn_diff = 0.0
        if sd_fq is not None:
            for k, v in sd_zllm.items():
                if k in sd_fq:
                    d = float((v.float() - sd_fq[k].float()).abs().max().item())
                    if ".mlp." in k and k.endswith(".weight"):
                        max_ffn_diff = max(max_ffn_diff, d)
                    elif ".self_attn." in k and k.endswith(".weight"):
                        max_attn_diff = max(max_attn_diff, d)

        ppl_zllm = eval_sd(sd_zllm)
        results["models"]["new_gptq_bp3_real_zllm"] = {
            "ppl": ppl_zllm,
            "delta_ppl": round(ppl_zllm - ppl_base, 4),
            "max_abs_diff_ffn_vs_fakequant": max_ffn_diff,
            "max_abs_diff_attn_vs_fakequant": max_attn_diff,
            "path": str(ptq_zllm),
        }
        print(
            f"  [5/5] New GPTQ-BP3 (REAL .zllm binary): PPL = {ppl_zllm:.4f} (Δ={ppl_zllm-ppl_base:+.4f}) "
            f"| max_diff(FFN={max_ffn_diff:.6f}, Attn={max_attn_diff:.6f}) ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    out_json = REPO_ROOT / "build" / "results" / "gptq_bp3_1.5b_ppl_compare.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[Eval] Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
