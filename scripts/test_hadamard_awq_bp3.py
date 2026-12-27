#!/usr/bin/env python3
"""
Fast PyTorch Gate: SmoothQuant/AWQ + Block-128 Hadamard (H_128) + GPTQ on Exact bp3
===================================================================================
Tests whether offline diagonal scaling (RMSNorm<->gate/up, up_proj<->down_proj) +
Block-128 Walsh-Hadamard rotation (H_128) + GPTQ can bring Qwen2.5-1.5B-Instruct
in zLLM's exact 3-plane odd dyadic grid `{-7,-5,-3,-1,+1,+3,+5,+7}` down to PPL <= 15.5.

Evaluates:
  - (a) GPU mode: `bp3` weights + FP/BF16 activations after online H_128
  - (b) CPU mode: `bp3` weights + `int8_g128` activations after online H_128
  - Bonus ablation: `down_proj` with `group_size=32` (bp3 + H_128 + GPTQ)
  - 3 live generation prompts (bat-and-ball, palindrome Python, AVX-512 bullets)
"""

from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
DEVICE = torch.device("cuda:0")


def make_hadamard(n: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Construct exact normalized symmetric orthogonal Walsh-Hadamard matrix H_n (H @ H.T = I)."""
    assert (n & (n - 1)) == 0, "n must be a power of 2"
    H = torch.tensor([[1.0]], dtype=torch.float64)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    H = H / math.sqrt(n)
    return H.to(device=device, dtype=dtype)


def apply_block_hadamard(x: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    """Apply block-diagonal H_128 along the last dimension of x (zero padding)."""
    b = H.shape[0]
    orig_shape = x.shape
    assert orig_shape[-1] % b == 0
    xb = x.reshape(-1, orig_shape[-1] // b, b)
    yb = torch.matmul(xb, H.to(dtype=x.dtype))
    return yb.reshape(orig_shape)


def fake_quant_act_int8_g128(x: torch.Tensor) -> torch.Tensor:
    """Exact per-token, per-group-128 symmetric INT8 activation quantization matching csrc/bitplane_ffn.c."""
    orig_shape = x.shape
    K = orig_shape[-1]
    xg = x.float().reshape(-1, K // 128, 128)
    sc = xg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
    xq = (torch.clamp(torch.round(xg / sc), -127.0, 127.0) * sc).reshape(orig_shape)
    return xq.to(x.dtype)


class HadamardBP3Linear(nn.Module):
    """Wraps a quantized FFN linear layer with online H_128 and optional CPU int8_g128 act quant."""

    def __init__(self, weight: torch.Tensor, H128: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("weight", weight)
        self.register_buffer("H128", H128.to(dtype=weight.dtype))
        self.cpu_int8_act = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xh = apply_block_hadamard(x, self.H128)
        if self.cpu_int8_act:
            xh = fake_quant_act_int8_g128(xh)
        return F.linear(xh, self.weight)


@torch.no_grad()
def find_optimal_scale_bp3_vec(W_grp: torch.Tensor, n_grid: int = 20) -> torch.Tensor:
    """Vectorized MSE scale search for [M, G] onto {-7,-5,-3,-1,+1,+3,+5,+7} * scale_fp16."""
    max_abs = W_grp.abs().amax(dim=-1, keepdim=True).clamp(min=1e-7)  # [M, 1]
    alphas = torch.linspace(1.0, 0.45, n_grid, device=W_grp.device, dtype=torch.float32)  # [A]
    # [A, M, 1]
    sc_fp16 = ((max_abs.unsqueeze(0) * alphas.view(-1, 1, 1)) / 7.0).clamp(min=1e-6).to(torch.float16)
    sc_f = sc_fp16.float()
    W_exp = W_grp.unsqueeze(0)  # [1, M, G]
    idx = torch.clamp(torch.round((W_exp / sc_f + 7.0) * 0.5), 0.0, 7.0)
    q = sc_f * (2.0 * idx - 7.0)
    err = (W_exp - q).pow(2).sum(dim=-1)  # [A, M]
    best_a = err.argmin(dim=0)  # [M]
    best_sc = sc_fp16[best_a, torch.arange(W_grp.shape[0], device=W_grp.device), 0]
    return best_sc  # [M] float16


@torch.no_grad()
def quantize_int4_g32_rtn(weight: torch.Tensor) -> torch.Tensor:
    """Fast optimal-MSE RTN onto exact symmetric int4_g32 {-8..+7} * scale_fp16."""
    W = weight.detach().float()
    M, K = W.shape
    wg = W.view(M, K // 32, 32)
    max_abs = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-7)
    sc_fp16 = (max_abs / 7.0).clamp(min=1e-6).to(torch.float16)
    sc_f = sc_fp16.float()
    q = torch.clamp(torch.round(wg / sc_f), -8.0, 7.0) * sc_f
    return q.view(M, K).to(weight.dtype)


@torch.no_grad()
def cholesky_hessian_inv(H: torch.Tensor, percdamp: float = 0.01) -> torch.Tensor:
    K = H.shape[0]
    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    damp = percdamp * torch.mean(torch.diag(H))
    diag_idx = torch.arange(K, device=H.device)
    H[diag_idx, diag_idx] += damp
    for mult in (1.0, 5.0, 20.0, 100.0):
        try:
            L = torch.linalg.cholesky(H)
            H_inv = torch.cholesky_inverse(L)
            return torch.linalg.cholesky(H_inv, upper=True)
        except RuntimeError:
            H[diag_idx, diag_idx] += damp * mult
    raise RuntimeError("Cholesky failed")


@torch.no_grad()
def gptq_bp3(weight: torch.Tensor, H_inv: torch.Tensor, group_size: int = 128, block_size: int = 128) -> torch.Tensor:
    """GPTQ onto exact 3-Plane Dyadic grid {-7,-5,-3,-1,+1,+3,+5,+7} * scale_fp16."""
    W = weight.detach().float().clone()
    M, K = W.shape
    assert K % group_size == 0 and block_size % group_size == 0
    W_deq = torch.empty_like(W)

    for i1 in range(0, K, block_size):
        i2 = min(i1 + block_size, K)
        cnt = i2 - i1
        W1 = W[:, i1:i2].clone()
        Hinv1 = H_inv[i1:i2, i1:i2]
        Q1 = torch.empty_like(W1)
        Err1 = torch.empty_like(W1)

        sc_f = None
        for j in range(cnt):
            if j % group_size == 0:
                sc_f = find_optimal_scale_bp3_vec(W1[:, j : j + group_size]).float()
            w_col = W1[:, j]
            d = Hinv1[j, j]
            idx_j = torch.clamp(torch.round((w_col / sc_f + 7.0) * 0.5), 0.0, 7.0)
            q_col = sc_f * (2.0 * idx_j - 7.0)
            Q1[:, j] = q_col
            err_j = (w_col - q_col) / d
            Err1[:, j] = err_j
            if j + 1 < cnt:
                W1[:, j + 1 :] -= err_j.unsqueeze(1) * Hinv1[j, j + 1 :].unsqueeze(0)

        W_deq[:, i1:i2] = Q1
        if i2 < K:
            W[:, i2:] -= Err1 @ H_inv[i1:i2, i2:]

    return W_deq.to(weight.dtype)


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


def set_cpu_int8_mode(model: nn.Module, enabled: bool) -> None:
    for m in model.modules():
        if isinstance(m, HadamardBP3Linear):
            m.cpu_int8_act = enabled


@torch.no_grad()
def run_3_prompts(model: nn.Module, tokenizer: AutoTokenizer, label: str) -> Dict[str, str]:
    prompts = [
        ("P1_math", "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost? Show step by step."),
        ("P2_code", "Write a Python function to find the longest palindromic substring in a string, with O(n^2) time and O(1) space."),
        ("P3_avx", "Explain in 3 concise bullet points why AVX-512 VPOPCNTDQ can be faster than INT8 VNNI for bit-plane matrix multiplication."),
    ]
    out_map = {}
    print(f"\n--- Live Prompts ({label}) ---", flush=True)
    for key, text in prompts:
        chat = f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
        ids = tokenizer(chat, return_tensors="pt")["input_ids"].to(DEVICE)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen = model.generate(input_ids=ids, max_new_tokens=128, do_sample=False)
        ans = tokenizer.decode(gen[0, ids.shape[1] :], skip_special_tokens=True)
        out_map[key] = ans
        print(f"[{key}]:\n{ans}\n", flush=True)
    return out_map


def main() -> None:
    torch.cuda.set_device(0)
    _ = torch.empty(1, device=DEVICE)
    t0 = time.perf_counter()

    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    cfg = AutoConfig.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    model.eval()

    H128 = make_hadamard(128, DEVICE, dtype=torch.float32)
    # Sanity check H_128 orthogonality
    assert float((H128 @ H128.T - torch.eye(128, device=DEVICE)).abs().max().item()) < 1e-5

    # Calibration data: 64 x 512 = 32,768 tokens strictly from WikiText-2 TRAIN
    nsamples, seqlen, batch_size = 64, 512, 4
    wt_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    train_ids = tokenizer.encode("\n\n".join(x for x in wt_train["text"] if x.strip()), add_special_tokens=False)
    rng = np.random.default_rng(42)
    starts = rng.integers(0, len(train_ids) - seqlen - 1, size=nsamples)
    cal_ids = torch.tensor([train_ids[s : s + seqlen] for s in starts], dtype=torch.long)

    # Eval data: EXACT same 64 x 512 WikiText-2 TEST chunks as eval_wikitext2_compare.py
    wt_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    test_ids = tokenizer.encode("\n\n".join(x for x in wt_test["text"] if x.strip()), add_special_tokens=False)
    eval_chunks = torch.tensor(test_ids[: 64 * 512], dtype=torch.long).view(64, 512)

    # Initial hidden states on CPU
    embed_dev = model.model.embed_tokens.to(DEVICE)
    inps = torch.empty((nsamples, seqlen, cfg.hidden_size), dtype=torch.bfloat16, device="cpu")
    with torch.no_grad():
        for b0 in range(0, nsamples, batch_size):
            b1 = min(b0 + batch_size, nsamples)
            inps[b0:b1] = embed_dev(cal_ids[b0:b1].to(DEVICE)).cpu()
    model.model.embed_tokens.to("cpu")
    torch.cuda.empty_cache()

    rotary_emb = model.model.rotary_emb.to(DEVICE)
    pos_ids = torch.arange(seqlen, device=DEVICE).unsqueeze(0)
    with torch.no_grad():
        pos_emb = rotary_emb(torch.zeros((1, seqlen, cfg.hidden_size), dtype=torch.bfloat16, device=DEVICE), pos_ids)
    rotary_emb.to("cpu")
    causal_mask = torch.triu(
        torch.full((1, 1, seqlen, seqlen), float("-inf"), dtype=torch.bfloat16, device=DEVICE), diagonal=1
    )

    down_g32_weights: Dict[int, torch.Tensor] = {}
    layers = model.model.layers
    n_layers = len(layers)
    print(f"[Gate] Running SmoothQuant/AWQ + H_128 + GPTQ-bp3 on {n_layers} layers ({nsamples}x{seqlen} cal)...", flush=True)

    for l_idx in range(n_layers):
        t_l0 = time.perf_counter()
        layer = layers[l_idx].to(DEVICE)

        # Quantize Attention to int4_g32 (matching .zllm) first so FFN sees real attn outputs
        for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod = getattr(layer.self_attn, proj_name)
            mod.weight.data.copy_(quantize_int4_g32_rtn(mod.weight.data))

        # Pass 1: Collect channel max-abs for SmoothQuant/AWQ scaling of (RMSNorm<->gate/up) and (up<->down)
        D = cfg.hidden_size
        F_dim = cfg.intermediate_size
        act_max_mlp = torch.zeros(D, dtype=torch.float32, device=DEVICE)
        act_max_down = torch.zeros(F_dim, dtype=torch.float32, device=DEVICE)

        def hook_max(buf):
            def _h(_m, inp, _o):
                x = inp[0].detach().abs().reshape(-1, inp[0].shape[-1]).amax(dim=0).float()
                torch.maximum(buf, x, out=buf)
            return _h

        h1 = layer.mlp.gate_proj.register_forward_hook(hook_max(act_max_mlp))
        h2 = layer.mlp.down_proj.register_forward_hook(hook_max(act_max_down))
        with torch.no_grad():
            for b0 in range(0, nsamples, batch_size):
                b1 = min(b0 + batch_size, nsamples)
                _ = layer(inps[b0:b1].to(DEVICE), attention_mask=causal_mask, position_ids=pos_ids, position_embeddings=pos_emb)
        h1.remove()
        h2.remove()

        # Fold 1: Diagonal SmoothQuant scaling between post_attention_layernorm and gate_proj/up_proj (alpha=0.5)
        w_mlp_max = torch.maximum(
            layer.mlp.gate_proj.weight.detach().abs().amax(dim=0).float(),
            layer.mlp.up_proj.weight.detach().abs().amax(dim=0).float(),
        ).clamp(min=1e-5)
        s1 = (act_max_mlp.clamp(min=1e-5).pow(0.5) / w_mlp_max.pow(0.5)).clamp(min=1e-2, max=1e2)
        layer.post_attention_layernorm.weight.data = (layer.post_attention_layernorm.weight.data.float() / s1).to(torch.bfloat16)
        layer.mlp.gate_proj.weight.data = (layer.mlp.gate_proj.weight.data.float() * s1.unsqueeze(0)).to(torch.bfloat16)
        layer.mlp.up_proj.weight.data = (layer.mlp.up_proj.weight.data.float() * s1.unsqueeze(0)).to(torch.bfloat16)

        # Fold 2: Diagonal SmoothQuant scaling between up_proj (rows) and down_proj (cols) (alpha=0.5)
        w_down_max = layer.mlp.down_proj.weight.detach().abs().amax(dim=0).float().clamp(min=1e-5)
        s2 = (act_max_down.clamp(min=1e-5).pow(0.5) / w_down_max.pow(0.5)).clamp(min=0.1, max=10.0)
        layer.mlp.up_proj.weight.data = (layer.mlp.up_proj.weight.data.float() / s2.unsqueeze(1)).to(torch.bfloat16)
        layer.mlp.down_proj.weight.data = (layer.mlp.down_proj.weight.data.float() * s2.unsqueeze(0)).to(torch.bfloat16)

        # Pass 2: Collect Hessians AFTER SmoothQuant scaling AND AFTER Block-128 Hadamard rotation H_128
        H_mlp = torch.zeros((D, D), dtype=torch.float32, device=DEVICE)
        H_down = torch.zeros((F_dim, F_dim), dtype=torch.float32, device=DEVICE)
        ns_mlp = ns_down = 0

        def hook_hess_mlp(_m, inp, _o):
            nonlocal ns_mlp
            xh = apply_block_hadamard(inp[0].detach().reshape(-1, D).float(), H128)
            n = xh.shape[0]
            old = ns_mlp
            ns_mlp += n
            H_mlp.mul_(old / ns_mlp).addmm_(xh.t(), xh, beta=1.0, alpha=2.0 / ns_mlp)

        def hook_hess_down(_m, inp, _o):
            nonlocal ns_down
            xh = apply_block_hadamard(inp[0].detach().reshape(-1, F_dim).float(), H128)
            n = xh.shape[0]
            old = ns_down
            ns_down += n
            H_down.mul_(old / ns_down).addmm_(xh.t(), xh, beta=1.0, alpha=2.0 / ns_down)

        hm = layer.mlp.gate_proj.register_forward_hook(hook_hess_mlp)
        hd = layer.mlp.down_proj.register_forward_hook(hook_hess_down)
        with torch.no_grad():
            for b0 in range(0, nsamples, batch_size):
                b1 = min(b0 + batch_size, nsamples)
                _ = layer(inps[b0:b1].to(DEVICE), attention_mask=causal_mask, position_ids=pos_ids, position_embeddings=pos_emb)
        hm.remove()
        hd.remove()

        # Rotate weights offline with H_128^T (= H_128) and run GPTQ-bp3
        Hinv_mlp = cholesky_hessian_inv(H_mlp, percdamp=0.01)
        del H_mlp
        for proj_name in ("gate_proj", "up_proj"):
            mod = getattr(layer.mlp, proj_name)
            w_rot = apply_block_hadamard(mod.weight.data.float(), H128)
            w_q = gptq_bp3(w_rot, Hinv_mlp, group_size=128, block_size=128).to(torch.bfloat16)
            setattr(layer.mlp, proj_name, HadamardBP3Linear(w_q, H128))
        del Hinv_mlp

        Hinv_down = cholesky_hessian_inv(H_down, percdamp=0.01)
        del H_down
        w_down_rot = apply_block_hadamard(layer.mlp.down_proj.weight.data.float(), H128)
        # Main: down_proj g128
        w_down_q128 = gptq_bp3(w_down_rot, Hinv_down, group_size=128, block_size=128).to(torch.bfloat16)
        # Bonus ablation: down_proj g32 (saved on CPU for 1-row comparison)
        w_down_q32 = gptq_bp3(w_down_rot, Hinv_down, group_size=32, block_size=128).to(torch.bfloat16)
        down_g32_weights[l_idx] = w_down_q32.cpu()
        layer.mlp.down_proj = HadamardBP3Linear(w_down_q128, H128)
        del Hinv_down

        # Propagate quantized layer outputs to layer l+1
        with torch.no_grad():
            for b0 in range(0, nsamples, batch_size):
                b1 = min(b0 + batch_size, nsamples)
                out_b = layer(inps[b0:b1].to(DEVICE), attention_mask=causal_mask, position_ids=pos_ids, position_embeddings=pos_emb)
                if isinstance(out_b, tuple):
                    out_b = out_b[0]
                inps[b0:b1] = out_b.cpu()

        layer.to("cpu")
        torch.cuda.empty_cache()
        if (l_idx + 1) % 4 == 0 or l_idx == n_layers - 1:
            print(f"  [Layer {l_idx+1:2d}/{n_layers}] {time.perf_counter()-t_l0:.2f}s | elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    del inps, causal_mask, pos_emb, pos_ids
    gc.collect()
    torch.cuda.empty_cache()

    model.to(DEVICE)
    bf16_ref = 12.3480

    # 1) Main (all FFN g128): GPU mode (FP/BF16 act)
    set_cpu_int8_mode(model, False)
    ppl_g128_gpu = eval_wikitext2_ppl(model, eval_chunks)
    print(f"\n[RESULT] SmoothQuant+H128+GPTQ bp3 (all g128) | GPU (FP act):       PPL = {ppl_g128_gpu:.4f} (Δ={ppl_g128_gpu-bf16_ref:+.4f})", flush=True)

    # 2) Main (all FFN g128): CPU mode (int8_g128 act after H_128)
    set_cpu_int8_mode(model, True)
    ppl_g128_cpu = eval_wikitext2_ppl(model, eval_chunks)
    print(f"[RESULT] SmoothQuant+H128+GPTQ bp3 (all g128) | CPU (int8_g128 act): PPL = {ppl_g128_cpu:.4f} (Δ={ppl_g128_cpu-bf16_ref:+.4f})", flush=True)

    # Run 3 prompts on g128 (GPU mode, and CPU mode if PPL <= 20)
    set_cpu_int8_mode(model, False)
    prompts_g128_gpu = run_3_prompts(model, tokenizer, "g128 GPU-mode FP act")
    set_cpu_int8_mode(model, True)
    prompts_g128_cpu = run_3_prompts(model, tokenizer, "g128 CPU-mode int8_g128 act")

    # 3) Bonus ablation: swap down_proj to g32 and measure BOTH GPU & CPU modes
    for l_idx in range(n_layers):
        model.model.layers[l_idx].mlp.down_proj.weight.data.copy_(down_g32_weights[l_idx].to(DEVICE))
    set_cpu_int8_mode(model, False)
    ppl_g32_gpu = eval_wikitext2_ppl(model, eval_chunks)
    print(f"\n[RESULT] SmoothQuant+H128+GPTQ bp3 (down g32) | GPU (FP act):       PPL = {ppl_g32_gpu:.4f} (Δ={ppl_g32_gpu-bf16_ref:+.4f})", flush=True)
    set_cpu_int8_mode(model, True)
    ppl_g32_cpu = eval_wikitext2_ppl(model, eval_chunks)
    print(f"[RESULT] SmoothQuant+H128+GPTQ bp3 (down g32) | CPU (int8_g128 act): PPL = {ppl_g32_cpu:.4f} (Δ={ppl_g32_cpu-bf16_ref:+.4f})", flush=True)

    prompts_g32_gpu = {}
    if ppl_g32_gpu <= 16.0:
        set_cpu_int8_mode(model, False)
        prompts_g32_gpu = run_3_prompts(model, tokenizer, "down_g32 GPU-mode FP act")

    out = {
        "bf16_baseline_ppl": bf16_ref,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "g128_gpu_fp_act_ppl": ppl_g128_gpu,
        "g128_gpu_delta": round(ppl_g128_gpu - bf16_ref, 4),
        "g128_cpu_int8_act_ppl": ppl_g128_cpu,
        "g128_cpu_delta": round(ppl_g128_cpu - bf16_ref, 4),
        "down_g32_gpu_fp_act_ppl": ppl_g32_gpu,
        "down_g32_gpu_delta": round(ppl_g32_gpu - bf16_ref, 4),
        "down_g32_cpu_int8_act_ppl": ppl_g32_cpu,
        "down_g32_cpu_delta": round(ppl_g32_cpu - bf16_ref, 4),
        "prompts_g128_gpu": prompts_g128_gpu,
        "prompts_g128_cpu": prompts_g128_cpu,
        "prompts_g32_gpu": prompts_g32_gpu,
    }
    out_path = REPO_ROOT / "build" / "results" / "hadamard_awq_bp3_gate.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[Gate] Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
