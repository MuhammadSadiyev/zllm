"""
zLLM A100 QAT (Dense 3-Plane Bit-Plane FFN, 1,500 Steps, Native BF16 + Fused AdamW)
===================================================================================
Trains Qwen/Qwen2.5-1.5B-Instruct FFN layers (84 matrices, 1.15B params) in zLLM's exact
3-plane dyadic bit-plane format (`3.125 bits/weight`) using frozen BF16 Teacher KL distillation
on streaming FineWeb-Edu (`6.14M` tokens), evaluates on held-out WikiText-2 + RAG QA + Math
at steps 0 / 500 / 1000 / 1500, exports bit-exact `/content/qwen2.5-1.5b-qat-dense3.zllm`
(`~840 MiB`, INT8 W8A16 embeddings + lm_head screening + embedded BPE), and smoke-tests it
natively with `build/zllm-run` right on the VM!
"""

import argparse
import gc
import json
import math
import subprocess
import sys
import time
from pathlib import Path

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "datasets", "zstandard"])
if not Path("/tmp/zllm").exists():
    subprocess.check_call(
        ["git", "clone", "--depth", "1", "https://github.com/MuhammadSadiyev/zllm.git", "/tmp/zllm"]
    )
sys.path.insert(0, "/tmp/zllm/python")

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from zllm.qat import (
    BitPlaneLinear,
    export_bitplane_layer_packed,
    replace_ffn_with_bitplane,
)
from zllm.zllm_format import ZLLMWriter, build_compact_vocab_blobs

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

DEVICE = torch.device("cuda:0")
PROPS = torch.cuda.get_device_properties(0)
VRAM_GIB = PROPS.total_memory / (1024**3)
AMP_DTYPE = torch.bfloat16 if PROPS.major >= 8 else torch.float16

MICRO_BS = 2 if VRAM_GIB >= 35.0 else 1
GRAD_ACCUM = 4 if VRAM_GIB >= 35.0 else 8  # 4,096 tokens/step
SEQ_LEN = 512
LR_MAX = 2.5e-4
LR_MIN = 1.0e-5
WARMUP_STEPS = 100

_parser = argparse.ArgumentParser(description="zLLM A100 Dense 3-Plane Bit-Plane QAT")
_parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct", help="HuggingFace model ID (e.g. Qwen/Qwen2.5-3B-Instruct, Qwen/Qwen2.5-7B-Instruct)")
_parser.add_argument("--steps", type=int, default=3000, help="Total training steps (4096 tok/step)")
_parser.add_argument("--out-dir", type=str, default="/content", help="Output directory (can be Google Drive path)")
_parser.add_argument("--resume", type=str, default="", help="Optional path to checkpoint .pt to resume from")
_ARGS, _ = _parser.parse_known_args()

MODEL_ID = _ARGS.model
MODEL_SLUG = MODEL_ID.split("/")[-1].lower().replace(" ", "-")
TOTAL_STEPS = _ARGS.steps
OUT_DIR = Path(_ARGS.out_dir)
OUT_DIR.mkdir(parents=True, exist_ok=True)
EVAL_STEPS = {s for s in (500, 1000, 1500, 2000, 2500, TOTAL_STEPS) if s <= TOTAL_STEPS}
EVAL_STEPS.add(TOTAL_STEPS)

print(
    f"[zLLM-A100-QAT] Model: {MODEL_ID} | PyTorch {torch.__version__} | GPU: {PROPS.name} ({VRAM_GIB:.1f} GiB) | "
    f"AMP: {AMP_DTYPE} | Steps: {TOTAL_STEPS} ({TOTAL_STEPS * MICRO_BS * GRAD_ACCUM * SEQ_LEN / 1e6:.2f}M tok) | Out: {OUT_DIR}",
    flush=True,
)

RAG_TESTS = [
    (
        "Project Aegis-0000 is an Autonomous Maritime Robotics initiative headquartered in Sendai, "
        "directed by Dr. Freja Holm and founded in 2024 with an annual operating budget of $452M. "
        "Its core enabling hardware is a YBCO Coated Tape Coil built with Danube Photonics Hub.",
        "Where is the headquarters city of Project Aegis-0000?",
        "sendai",
    ),
    (
        "Project Borealis-0010 is a Solid-State Cryogenic Storage program based in Trondheim, "
        "led by Dr. Kenji Sato since 2023 with an annual operating budget of $318M.",
        "Which leader directs Project Borealis-0010?",
        "sato",
    ),
    (
        "Project Cygnus-0020 is an Optical Interconnect Fabric initiative headquartered in Eindhoven, "
        "directed by Dr. Nadia Okafor since 2022 with an annual operating budget of $275M.",
        "How much is the yearly budget for Project Cygnus-0020?",
        "275",
    ),
]

MATH_TESTS = [
    ("What is 17 * 24? Answer with just the number.", "408"),
    ("If a train travels 60 km/h for 2.5 hours, how many km does it travel? Answer with just the number.", "150"),
]


@torch.no_grad()
def eval_wikitext2_ppl(model: nn.Module, eval_chunks: torch.Tensor) -> float:
    model.eval()
    total_nll, total_tok = 0.0, 0
    for i in range(0, eval_chunks.shape[0], 4):
        ids = eval_chunks[i : i + 4].to(DEVICE)
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
            logits = model(input_ids=ids, use_cache=False).logits
        shift_logits = logits[:, :-1, :].float()
        shift_labels = ids[:, 1:]
        loss = F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)), shift_labels.reshape(-1), reduction="sum"
        )
        total_nll += float(loss.item())
        total_tok += int(shift_labels.numel())
    return round(math.exp(min(total_nll / max(total_tok, 1), 20.0)), 3)


@torch.no_grad()
def eval_qa_suite(model: nn.Module, tokenizer: AutoTokenizer) -> dict:
    model.eval()
    rag_hits, rag_details = 0, []
    for doc, q, truth in RAG_TESTS:
        prompt = (
            "<|im_start|>system\nAnswer concisely using ONLY the provided dossier.<|im_end|>\n"
            f"<|im_start|>user\nDossier: {doc}\nQuestion: {q}<|im_end|>\n<|im_start|>assistant\n"
        )
        ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(DEVICE)
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
            out = model.generate(input_ids=ids, max_new_tokens=24, do_sample=False)
        ans = tokenizer.decode(out[0, ids.shape[1] :], skip_special_tokens=True).strip()
        ok = truth in ans.lower()
        rag_hits += int(ok)
        rag_details.append({"q": q, "ans": ans, "ok": ok})

    math_hits, math_details = 0, []
    for q, truth in MATH_TESTS:
        prompt = (
            "<|im_start|>system\nYou are a precise assistant.<|im_end|>\n"
            f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
        )
        ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(DEVICE)
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
            out = model.generate(input_ids=ids, max_new_tokens=20, do_sample=False)
        ans = tokenizer.decode(out[0, ids.shape[1] :], skip_special_tokens=True).strip()
        ok = truth in ans.lower()
        math_hits += int(ok)
        math_details.append({"q": q, "ans": ans, "ok": ok})

    return {
        "rag_acc_pct": round(100.0 * rag_hits / len(RAG_TESTS), 1),
        "math_acc_pct": round(100.0 * math_hits / len(MATH_TESTS), 1),
        "rag_details": rag_details,
        "math_details": math_details,
    }


@torch.no_grad()
def export_qat_model_to_zllm(model: nn.Module, tokenizer: AutoTokenizer, out_path: Path) -> dict:
    """Export trained BitPlaneLinear QAT model into bit-exact `.zllm` v1 (~840 MiB, INT8 W8A16 embed/lm_head)."""
    cfg = AutoConfig.from_pretrained(MODEL_ID)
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
        "tie_word_embeddings": bool(getattr(cfg, "tie_word_embeddings", True)),
        "eos_token_id": cfg.eos_token_id,
        "bos_token_id": getattr(cfg, "bos_token_id", None),
    }

    writer = ZLLMWriter(
        out_path,
        metadata={
            "model_id": f"{MODEL_ID}-zllm-qat-dense3",
            "architecture": "Qwen2ForCausalLM",
            "attn_dtype": "int8",
            "embed_dtype": "int8",
            "ffn_format": "bp3_dyadic_g128_qat",
            "config": compact_cfg,
        },
    )

    if getattr(tokenizer, "backend_tokenizer", None) is not None:
        tok_bytes = tokenizer.backend_tokenizer.to_str().encode("utf-8")
        writer.set_tokenizer_json(tok_bytes)
        v_bytes, v_offs, v_ranks = build_compact_vocab_blobs(tok_bytes, compact_cfg["vocab_size"])
        writer.add_raw_tensor("vocab.bytes", "u8", [len(v_bytes)], v_bytes)
        writer.add_raw_tensor("vocab.offsets", "u32", [compact_cfg["vocab_size"] + 1], v_offs)
        writer.add_raw_tensor("vocab.ranks", "i32", [compact_cfg["vocab_size"]], v_ranks)

    bp_prefixes = set()
    for name, mod in model.named_modules():
        if isinstance(mod, BitPlaneLinear):
            bp_prefixes.add(name)
            packed = export_bitplane_layer_packed(mod)
            writer.add_raw_tensor(f"{name}.plane0", "bp3_plane0", [mod.n_tiles, mod.n_groups, 16, 16], packed["plane0"])
            writer.add_raw_tensor(f"{name}.plane12", "bp3_plane12", [mod.n_tiles, mod.n_groups, 32, 16], packed["plane12"])
            writer.add_raw_tensor(f"{name}.scales", "bp3_scales", [mod.n_tiles, mod.n_groups, 16], packed["scales_fp16"])

    sd = model.state_dict()
    lm_head_t = sd.get("model.embed_tokens.weight")
    for name, tensor in sd.items():
        if any(name == f"{p}.weight" or name == f"{p}.scale" or name == f"{p}.bias" for p in bp_prefixes):
            continue
        if compact_cfg["tie_word_embeddings"] and name == "lm_head.weight" and lm_head_t is not None:
            continue
        if name.endswith(".weight") and tensor.ndim == 2 and any(
            tag in name for tag in (".self_attn.q_proj.", ".self_attn.k_proj.", ".self_attn.v_proj.", ".self_attn.o_proj.")
        ):
            writer.add_int4_g32_linear(name[: -len(".weight")], tensor)
        elif name in ("model.embed_tokens.weight", "lm_head.weight") and tensor.ndim == 2:
            writer.add_int8_rowwise_linear(name[: -len(".weight")], tensor)
        else:
            t_dtype = "fp32" if "norm" in name else "fp16"
            writer.add_torch_tensor(name, tensor, target_dtype=t_dtype)

    if lm_head_t is not None:
        writer.add_lm_head_plane0_screen(lm_head_t, group_size=128)

    return writer.finalize()


def make_fineweb_stream(tokenizer: AutoTokenizer, batch_size: int, seq_len: int):
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    buf = []
    need = batch_size * seq_len
    for row in ds:
        text = row.get("text", "")
        if len(text) < 200:
            continue
        buf.extend(tokenizer.encode(text, add_special_tokens=False))
        while len(buf) >= need:
            yield torch.tensor(buf[:need], dtype=torch.long).view(batch_size, seq_len)
            buf = buf[need:]


def lr_for_step(step: int) -> float:
    if step <= WARMUP_STEPS:
        return LR_MAX * (step / max(WARMUP_STEPS, 1))
    prog = (step - WARMUP_STEPS) / max(TOTAL_STEPS - WARMUP_STEPS, 1)
    return LR_MIN + 0.5 * (LR_MAX - LR_MIN) * (1.0 + math.cos(math.pi * prog))


def main() -> None:
    t0_all = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_ids = tokenizer.encode("\n\n".join(x for x in wt["text"] if x.strip()), add_special_tokens=False)
    eval_chunks = torch.tensor(wt_ids[: 64 * 512], dtype=torch.long).view(64, 512)

    print("[zLLM-A100-QAT] Loading frozen Teacher & Student on A100...", flush=True)
    teacher = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=AMP_DTYPE).to(DEVICE)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=AMP_DTYPE).to(DEVICE)
    replaced = replace_ffn_with_bitplane(student, keep_ratio=1.0, quant_act=True, learnable_scale=True)
    print(f"[zLLM-A100-QAT] Replaced {len(replaced)} FFN layers with BitPlaneLinear.", flush=True)

    trainable = []
    for p in student.parameters():
        p.requires_grad_(False)
    for mod in student.modules():
        if isinstance(mod, BitPlaneLinear):
            mod.weight.data = mod.weight.data.float()
            mod.weight.requires_grad_(True)
            trainable.append(mod.weight)
            if mod.scale is not None:
                mod.scale.data = mod.scale.data.float()
                mod.scale.requires_grad_(True)
                trainable.append(mod.scale)

    # Enable gradient checkpointing on <=50 GiB cards OR >=5B models; use Adafactor if VRAM is tight
    n_train_params = sum(p.numel() for p in trainable)
    if VRAM_GIB < 50.0 or n_train_params > 3_500_000_000:
        student.gradient_checkpointing_enable()
        print(f"[zLLM-QAT] Gradient checkpointing enabled ({VRAM_GIB:.1f} GiB, {n_train_params/1e9:.2f}B trainable).", flush=True)

    if VRAM_GIB >= 35.0 and n_train_params <= 3_500_000_000:
        optimizer = torch.optim.AdamW(trainable, lr=LR_MAX, weight_decay=0.01, fused=True)
        opt_name = "AdamW-fused"
    else:
        from transformers.optimization import Adafactor
        optimizer = Adafactor(trainable, lr=LR_MAX, scale_parameter=False, relative_step=False, warmup_init=False)
        opt_name = "Adafactor"
    print(f"[zLLM-QAT] Optimizer: {opt_name} | micro_bs={MICRO_BS} x grad_accum={GRAD_ACCUM}", flush=True)

    results = {
        "model": MODEL_ID,
        "gpu": PROPS.name,
        "vram_gib": round(VRAM_GIB, 2),
        "mode": "dense_3plane_qat_a100_adamw",
        "total_steps": TOTAL_STEPS,
        "tokens_per_step": MICRO_BS * GRAD_ACCUM * SEQ_LEN,
        "checkpoints": {},
        "loss_log": [],
    }

    t_ppl = eval_wikitext2_ppl(teacher, eval_chunks)
    ptq_ppl = eval_wikitext2_ppl(student, eval_chunks)
    results["checkpoints"]["teacher_bf16"] = {"wikitext2_ppl": t_ppl}
    results["checkpoints"]["step_0_ptq"] = {"wikitext2_ppl": ptq_ppl}
    print(f"[Baseline] Teacher BF16 PPL={t_ppl} | 0-step PTQ PPL={ptq_ppl}", flush=True)

    start_step = 1
    if _ARGS.resume and Path(_ARGS.resume).exists():
        ckpt = torch.load(_ARGS.resume, map_location=DEVICE)
        for name, mod in student.named_modules():
            if isinstance(mod, BitPlaneLinear) and name in ckpt["bp_state"]:
                mod.weight.data.copy_(ckpt["bp_state"][name]["weight"].to(DEVICE))
                if mod.scale is not None and "scale" in ckpt["bp_state"][name]:
                    mod.scale.data.copy_(ckpt["bp_state"][name]["scale"].to(DEVICE))
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt.get("step", 0)) + 1
        print(f"[zLLM-QAT] Resumed from {_ARGS.resume} at step {start_step}/{TOTAL_STEPS}", flush=True)

    stream = make_fineweb_stream(tokenizer, MICRO_BS, SEQ_LEN)
    T = 2.0
    t_train0 = time.perf_counter()

    for step in range(start_step, TOTAL_STEPS + 1):
        student.train()
        lr = lr_for_step(step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(GRAD_ACCUM):
            ids = next(stream).to(DEVICE, non_blocking=True)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                t_logits = teacher(input_ids=ids, use_cache=False).logits
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                s_logits = student(input_ids=ids, use_cache=False).logits
                s_logp = F.log_softmax(s_logits[:, :-1, :].float() / T, dim=-1).reshape(-1, s_logits.size(-1))
                t_prob = F.softmax(t_logits[:, :-1, :].float() / T, dim=-1).reshape(-1, t_logits.size(-1))
                kl = F.kl_div(s_logp, t_prob, reduction="batchmean") * (T * T)
                ce = F.cross_entropy(
                    s_logits[:, :-1, :].float().reshape(-1, s_logits.size(-1)),
                    ids[:, 1:].reshape(-1),
                )
                loss = (kl + 0.2 * ce) / GRAD_ACCUM
            loss.backward()
            step_loss += float(loss.item())
            del t_logits, s_logits, s_logp, t_prob, kl, ce, loss

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()

        if step == 1 or step % 50 == 0 or step in EVAL_STEPS:
            dt = round(time.perf_counter() - t_train0, 1)
            tok_s = round((step * MICRO_BS * GRAD_ACCUM * SEQ_LEN) / max(dt, 1e-6), 0)
            print(
                f"[Step {step:4d}/{TOTAL_STEPS}] lr={lr:.2e} | loss={step_loss:.4f} | {tok_s:.0f} tok/s | elapsed={dt}s",
                flush=True,
            )
            results["loss_log"].append({"step": step, "lr": round(lr, 7), "loss": round(step_loss, 4), "sec": dt})

        if step in EVAL_STEPS:
            ppl = eval_wikitext2_ppl(student, eval_chunks)
            qa = eval_qa_suite(student, tokenizer)
            results["checkpoints"][f"step_{step}"] = {"wikitext2_ppl": ppl, **qa}
            print(
                f"  >>> [Eval Step {step}] WikiText-2 PPL={ppl} | RAG={qa['rag_acc_pct']}% | Math={qa['math_acc_pct']}%",
                flush=True,
            )
            res_json = OUT_DIR / f"qat_results_{MODEL_SLUG}.json"
            res_json.write_text(json.dumps(results, indent=2))

            if step % 1000 == 0 or step == TOTAL_STEPS:
                # Export compact .zllm FIRST (fast flush to Google Drive) before large optimizer .pt
                zllm_out = OUT_DIR / f"{MODEL_SLUG}-qat-dense3-s{step}.zllm"
                exp_info = export_qat_model_to_zllm(student, tokenizer, zllm_out)
                results["exported_zllm"] = {
                    "step": step,
                    "path": str(zllm_out),
                    "file_mib": round(exp_info["file_bytes"] / (1024.0 * 1024.0), 2),
                    "n_tensors": exp_info["n_tensors"],
                }
                res_json.write_text(json.dumps(results, indent=2))

                # Save compact resumable FFN weights (FP16 only, ~2-4 GB instead of 22 GB with AdamW states)
                bp_state = {}
                for name, mod in student.named_modules():
                    if isinstance(mod, BitPlaneLinear):
                        entry = {"weight": mod.weight.detach().cpu().half()}
                        if mod.scale is not None:
                            entry["scale"] = mod.scale.detach().cpu().half()
                        bp_state[name] = entry
                ckpt_path = OUT_DIR / f"qat_ckpt_{MODEL_SLUG}.pt"
                torch.save({"step": step, "bp_state": bp_state}, ckpt_path)
                print(
                    f"  >>> [Export Step {step}] Wrote {zllm_out} ({results['exported_zllm']['file_mib']} MiB) + {ckpt_path}",
                    flush=True,
                )

    # Live native C smoke test right on the VM!
    print("\n[zLLM-A100-QAT] Building standalone C binary build/zllm-run and testing exported .zllm...", flush=True)
    subprocess.check_call(["make", "-C", "/tmp/zllm", "build"])
    c_out = subprocess.check_output(
        [
            "/tmp/zllm/build/zllm-run",
            str(OUT_DIR / f"{MODEL_SLUG}-qat-dense3-s{TOTAL_STEPS}.zllm"),
            "--prompt",
            "What is the capital of France?",
            "--chat",
            "--steps",
            "24",
            "--keep-ratio",
            "1.0",
        ],
        text=True,
    )
    print(c_out, flush=True)
    results["native_c_smoke_output"] = c_out
    results["total_time_min"] = round((time.perf_counter() - t0_all) / 60.0, 2)
    (OUT_DIR / f"qat_results_{MODEL_SLUG}.json").write_text(json.dumps(results, indent=2))
    print(f"[zLLM-A100-QAT] COMPLETE in {results['total_time_min']} min!", flush=True)


if __name__ == "__main__":
    main()
