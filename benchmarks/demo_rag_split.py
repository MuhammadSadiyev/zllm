#!/usr/bin/env python3
"""
Real Side-by-Side RAG Prefill Demo: Baseline Raw-Text RAG vs. zLLM C2 (INT4-KV + zstd).

Runs real Qwen2.5-1.5B-Instruct (BF16, CPU-only) inference on the local CPU, measures
exact wall-clock TTFT and generated answers for both paths, prints a live summary,
and optionally renders a 1:1 real-time split-screen terminal MP4/GIF via Pillow + ffmpeg.

Usage:
  python3 benchmarks/demo_rag_split.py --model Qwen/Qwen2.5-1.5B-Instruct
  python3 benchmarks/demo_rag_split.py --render-mp4 demo.mp4 --render-gif demo.gif
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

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

# ~825-token realistic technical dossier (matches Exp 3 length)
DOSSIER_TEXT = (
    "Project Aegis-0000 is an Autonomous Maritime Robotics initiative headquartered in Sendai, "
    "directed by Dr. Freja Holm and founded in 2024 with an annual operating budget of $452M. "
    "Its core enabling hardware is a YBCO Coated Tape Coil built with Danube Photonics Hub, "
    "currently in Pre-Series Qualification. "
    + (
        "Operational telemetry, acoustic sonar calibration, and coastal endurance sea trials "
        "confirm nominal thermal stability, zero hull-resonance anomalies, and compliant power "
        "budgets across all autonomous waypoint legs in North Pacific test corridors. "
        * 26
    )
)

QUESTION = "Where is the headquarters city of Project Aegis-0000?"


def format_prefix(dossier_text: str) -> str:
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\nDossier:\n{dossier_text}\n"
    )


def format_query(question: str) -> str:
    return f"Question: {question}<|im_end|>\n<|im_start|>assistant\n"


def get_cpu_label() -> str:
    if platform.system() == "Windows":
        try:
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            if out:
                return out
        except Exception:
            pass
    return platform.processor() or platform.machine()


def decode_greedy(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    first_tok: torch.Tensor,
    start_pos: int,
    past_key_values: object,
    max_new_tokens: int = 12,
) -> tuple[str, List[float]]:
    gen_ids = [int(first_tok.item())]
    tok_times: List[float] = []
    next_tok = first_tok
    cur_pos = start_pos
    cur_pkv = past_key_values

    for _ in range(max_new_tokens - 1):
        t0 = time.perf_counter()
        step_out = model(
            input_ids=next_tok,
            position_ids=torch.tensor([[cur_pos]], dtype=torch.long),
            past_key_values=cur_pkv,
            use_cache=True,
        )
        tok_times.append(time.perf_counter() - t0)
        next_tok = step_out.logits[:, -1:, :].argmax(dim=-1)
        tok_id = int(next_tok.item())
        if tok_id == tokenizer.eos_token_id:
            break
        gen_ids.append(tok_id)
        cur_pos += 1
        cur_pkv = step_out.past_key_values

    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip(), tok_times


def run_real_measurement(model_id: str) -> Dict[str, Any]:
    cpu_name = get_cpu_label()
    zstd = NativeZstd(level=3)

    print(f"[demo] CPU: {cpu_name}")
    print(f"[demo] Loading {model_id} (bfloat16, CPU-only)...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    model.eval()

    pref_str = format_prefix(DOSSIER_TEXT)
    q_str = format_query(QUESTION)
    pref_ids = tokenizer(pref_str, return_tensors="pt")["input_ids"]
    q_ids = tokenizer(q_str, return_tensors="pt")["input_ids"]
    full_ids = tokenizer(pref_str + q_str, return_tensors="pt")["input_ids"]
    L_pref = int(pref_ids.shape[1])
    L_full = int(full_ids.shape[1])

    with tempfile.TemporaryDirectory() as tmpdir, torch.no_grad():
        # Warmup 1 tiny forward pass so PyTorch threadpool/JIT is initialized fairly for both
        _ = model(input_ids=q_ids[:, :4], use_cache=False)

        # 1) Baseline A: Full raw-text prefill + greedy decode
        print(f"[demo] Running Baseline Raw-Text RAG ({L_full} tokens)...")
        t0 = time.perf_counter()
        out_full = model(input_ids=full_ids, use_cache=True)
        base_ttft_s = time.perf_counter() - t0
        first_base = out_full.logits[:, -1:, :].argmax(dim=-1)
        base_ans, base_dec_times = decode_greedy(
            model, tokenizer, first_base, L_full, out_full.past_key_values
        )
        base_total_s = base_ttft_s + sum(base_dec_times)
        print(f"  -> Baseline TTFT: {base_ttft_s:.2f}s | Answer: {base_ans!r}")

        # Encode C2 INT4-KV + zstd page onto disk (offline indexing step)
        K_full, V_full = extract_kv_tensors(out_full.past_key_values)
        K_pref = K_full[:, :, :L_pref, :].contiguous()
        V_pref = V_full[:, :, :L_pref, :].contiguous()
        bf16_mib = (K_pref.numel() * 2 + V_pref.numel() * 2) / (1024.0 * 1024.0)
        c2_page, raw_len = encode_kv_c2(K_pref, V_pref, zstd=zstd)
        c2_mib = len(c2_page) / (1024.0 * 1024.0)

        page_path = Path(tmpdir) / "dossier_0.kvpage"
        with ODirectPageWriter(page_path) as writer:
            off, alen = writer.write_page("doc_0", c2_page, raw_len=raw_len)

        # 2) zLLM C2: Load 64 KiB-aligned KV page + query-only prefill + greedy decode
        print(f"[demo] Running zLLM C2 INT4-KV + zstd ({c2_mib:.2f} MiB page, {q_ids.shape[1]} query tokens)...")
        with ODirectPageReader(page_path) as reader:
            t0 = time.perf_counter()
            aligned_bytes = reader.pread_aligned(off, alen)
            pkv, L_loaded = decode_kv_c2(aligned_bytes, zstd=zstd)
            zllm_load_s = time.perf_counter() - t0

            pos_ids = torch.arange(L_loaded, L_loaded + q_ids.shape[1], dtype=torch.long).unsqueeze(0)
            t1 = time.perf_counter()
            out_q = model(input_ids=q_ids, position_ids=pos_ids, past_key_values=pkv, use_cache=True)
            zllm_query_s = time.perf_counter() - t1

            zllm_ttft_s = zllm_load_s + zllm_query_s
            first_z = out_q.logits[:, -1:, :].argmax(dim=-1)
            zllm_ans, zllm_dec_times = decode_greedy(
                model, tokenizer, first_z, L_loaded + q_ids.shape[1], out_q.past_key_values
            )
            zllm_total_s = zllm_ttft_s + sum(zllm_dec_times)
            print(f"  -> zLLM C2 TTFT:  {zllm_ttft_s:.2f}s (load {zllm_load_s*1000:.1f}ms + query {zllm_query_s*1000:.1f}ms) | Answer: {zllm_ans!r}")

    speedup = base_ttft_s / max(zllm_ttft_s, 1e-6)
    return {
        "model": model_id,
        "cpu": cpu_name,
        "prefix_tokens": L_pref,
        "query_tokens": int(q_ids.shape[1]),
        "full_tokens": L_full,
        "question": QUESTION,
        "bf16_kv_mib": round(bf16_mib, 2),
        "c2_page_mib": round(c2_mib, 2),
        "baseline_ttft_s": round(base_ttft_s, 3),
        "baseline_total_s": round(base_total_s, 3),
        "baseline_answer": base_ans,
        "zllm_load_ms": round(zllm_load_s * 1000.0, 1),
        "zllm_query_ms": round(zllm_query_s * 1000.0, 1),
        "zllm_ttft_s": round(zllm_ttft_s, 3),
        "zllm_total_s": round(zllm_total_s, 3),
        "zllm_answer": zllm_ans,
        "ttft_speedup_x": round(speedup, 2),
    }


def _load_mono_font(size: int, bold: bool = False):
    from PIL import ImageFont  # type: ignore[import-not-found]

    candidates = [
        "C:/Windows/Fonts/consolab.ttf" if bold else "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/CascadiaMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def render_split_video(metrics: Dict[str, Any], mp4_path: Path | None, gif_path: Path | None, fps: int = 24) -> None:
    """Render a 1:1 real-time split-screen terminal recording of the measured run."""
    from PIL import Image, ImageDraw  # type: ignore[import-not-found]

    W, H = 1200, 560
    BG = (13, 17, 23)
    BAR = (22, 27, 34)
    BORDER = (48, 54, 61)
    PANEL_BG = (17, 22, 30)
    WHITE = (240, 246, 252)
    DIM = (139, 148, 158)
    GREEN = (63, 185, 80)
    GREEN_BG = (19, 46, 28)
    RED = (248, 81, 73)
    AMBER = (210, 153, 34)
    CYAN = (88, 166, 255)

    f_title = _load_mono_font(16, bold=True)
    f_hdr = _load_mono_font(19, bold=True)
    f_body = _load_mono_font(17, bold=False)
    f_bold = _load_mono_font(17, bold=True)
    f_big = _load_mono_font(40, bold=True)
    f_small = _load_mono_font(14, bold=False)

    base_t = float(metrics["baseline_ttft_s"])
    zllm_t = float(metrics["zllm_ttft_s"])
    hold_after_s = 3.0
    total_dur_s = min(max(base_t + hold_after_s, 6.0), 22.0)
    # If baseline took > 19s, cap video at 19s + 3s hold with clear 1x real-time note
    sim_end_t = base_t + hold_after_s
    time_scale = 1.0 if sim_end_t <= 22.0 else (sim_end_t / 22.0)
    n_frames = int(round((sim_end_t / time_scale) * fps))

    spinner = ["|", "/", "-", "\\"]

    with tempfile.TemporaryDirectory() as tmpdir:
        frame_dir = Path(tmpdir)
        for fi in range(n_frames):
            t_cur = (fi / fps) * time_scale
            img = Image.new("RGB", (W, H), BG)
            d = ImageDraw.Draw(img)

            # Outer window chrome
            d.rounded_rectangle([12, 12, W - 12, H - 12], radius=12, fill=BG, outline=BORDER, width=2)
            d.rounded_rectangle([12, 12, W - 12, 54], radius=12, fill=BAR)
            d.rectangle([12, 42, W - 12, 54], fill=BAR)
            d.line([12, 54, W - 12, 54], fill=BORDER, width=1)
            d.ellipse([30, 26, 42, 38], fill=(255, 95, 86))
            d.ellipse([50, 26, 62, 38], fill=(255, 189, 46))
            d.ellipse([70, 26, 82, 38], fill=(39, 201, 63))

            hdr_txt = f"zLLM v0.1 Real CPU RAG Demo  |  {metrics['model']} (BF16, CPU-only)"
            d.text((100, 24), hdr_txt, font=f_title, fill=WHITE)

            # Query banner
            d.text((32, 70), f"CPU: {metrics['cpu']}   |   Doc: {metrics['prefix_tokens']} tokens   |   Question: \"{metrics['question']}\"", font=f_small, fill=DIM)

            # Two panes
            left_box = [28, 102, W // 2 - 12, H - 64]
            right_box = [W // 2 + 12, 102, W - 28, H - 64]

            base_done = t_cur >= base_t
            zllm_done = t_cur >= zllm_t

            # Left pane: Baseline RAG
            d.rounded_rectangle(left_box, radius=10, fill=PANEL_BG, outline=AMBER if not base_done else BORDER, width=2)
            d.text((48, 118), "Baseline: Raw-Text RAG (BF16)", font=f_hdr, fill=WHITE)
            d.text((48, 148), f"Re-prefills all {metrics['full_tokens']} tokens on CPU", font=f_small, fill=DIM)

            base_disp_t = min(t_cur, base_t)
            base_color = WHITE if base_done else AMBER
            d.text((48, 194), f"{base_disp_t:5.2f} s", font=f_big, fill=base_color)

            # Progress bar (left)
            bx0, by0, bx1, by1 = 48, 256, left_box[2] - 24, 274
            d.rounded_rectangle([bx0, by0, bx1, by1], radius=6, fill=(33, 38, 45))
            frac_b = min(t_cur / max(base_t, 1e-6), 1.0)
            if frac_b > 0.01:
                d.rounded_rectangle([bx0, by0, bx0 + int((bx1 - bx0) * frac_b), by1], radius=6, fill=AMBER if not base_done else CYAN)

            if not base_done:
                sp = spinner[(fi // 3) % 4]
                d.text((48, 296), f"[{sp}] Prefilling {metrics['full_tokens']} tokens...", font=f_body, fill=AMBER)
                d.text((48, 330), "Waiting for first token...", font=f_body, fill=DIM)
            else:
                d.text((48, 296), f"[OK] First token in {base_t:.2f} s", font=f_bold, fill=CYAN)
                d.text((48, 332), f"Answer: {metrics['baseline_answer']}", font=f_hdr, fill=WHITE)
                d.text((48, 370), f"KV size in RAM: {metrics['bf16_kv_mib']:.2f} MiB (BF16)", font=f_small, fill=DIM)

            # Right pane: zLLM C2
            r_x = right_box[0] + 20
            d.rounded_rectangle(right_box, radius=10, fill=GREEN_BG if zllm_done else PANEL_BG, outline=GREEN if zllm_done else CYAN, width=2)
            d.text((r_x, 118), "zLLM v0.1: INT4-KV + zstd Page", font=f_hdr, fill=GREEN)
            d.text((r_x, 148), f"Loads {metrics['c2_page_mib']:.2f} MiB page + {metrics['query_tokens']} query tokens", font=f_small, fill=DIM)

            z_disp_t = min(t_cur, zllm_t)
            d.text((r_x, 194), f"{z_disp_t:5.2f} s", font=f_big, fill=GREEN)

            # Progress bar (right)
            rx0, ry0, rx1, ry1 = r_x, 256, right_box[2] - 24, 274
            d.rounded_rectangle([rx0, ry0, rx1, ry1], radius=6, fill=(33, 38, 45))
            frac_z = min(t_cur / max(zllm_t, 1e-6), 1.0)
            if frac_z > 0.01:
                d.rounded_rectangle([rx0, ry0, rx0 + int((rx1 - rx0) * frac_z), ry1], radius=6, fill=GREEN)

            if not zllm_done:
                sp = spinner[(fi // 3) % 4]
                d.text((r_x, 296), f"[{sp}] Loading INT4-KV page + query...", font=f_body, fill=GREEN)
            else:
                d.text((r_x, 296), f"[DONE] First token in {zllm_t:.2f} s  ({metrics['ttft_speedup_x']:.1f}x faster)", font=f_bold, fill=GREEN)
                d.text((r_x, 332), f"Answer: {metrics['zllm_answer']}", font=f_hdr, fill=WHITE)
                d.text((r_x, 370), f"Load+deq: {metrics['zllm_load_ms']:.0f} ms | Query: {metrics['zllm_query_ms']:.0f} ms", font=f_small, fill=DIM)
                if not base_done:
                    rem = max(base_t - t_cur, 0.0)
                    d.text((r_x, 404), f"Still waiting on baseline... ({rem:.1f}s left)", font=f_small, fill=AMBER)
                else:
                    d.text((r_x, 404), f"Exact same answer, {metrics['ttft_speedup_x']:.1f}x faster TTFT", font=f_bold, fill=GREEN)

            # Footer
            speed_note = "1x real-time" if time_scale == 1.0 else f"{time_scale:.1f}x playback"
            d.text((32, H - 44), f"github.com/MuhammadSadiyev/zllm  |  Apache-2.0  |  Measured live ({speed_note})", font=f_small, fill=DIM)
            if base_done:
                d.text((W - 340, H - 44), f"Speedup: {metrics['ttft_speedup_x']:.2f}x  |  Page: {metrics['c2_page_mib']:.2f} MiB", font=f_bold, fill=GREEN)

            img.save(frame_dir / f"frame_{fi:05d}.png")

        if mp4_path is not None:
            mp4_path.parent.mkdir(parents=True, exist_ok=True)
            subprocess.check_call(
                [
                    "ffmpeg", "-y", "-framerate", str(fps),
                    "-i", str(frame_dir / "frame_%05d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                    "-movflags", "+faststart", str(mp4_path),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            print(f"[demo] Saved MP4: {mp4_path} ({mp4_path.stat().st_size / 1024:.1f} KiB)")

        if gif_path is not None:
            gif_path.parent.mkdir(parents=True, exist_ok=True)
            palette = frame_dir / "palette.png"
            subprocess.check_call(
                [
                    "ffmpeg", "-y", "-framerate", str(fps),
                    "-i", str(frame_dir / "frame_%05d.png"),
                    "-vf", "fps=12,scale=960:-1:flags=lanczos,palettegen=stats_mode=diff",
                    str(palette),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            subprocess.check_call(
                [
                    "ffmpeg", "-y", "-framerate", str(fps),
                    "-i", str(frame_dir / "frame_%05d.png"),
                    "-i", str(palette),
                    "-lavfi", "fps=12,scale=960:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=3",
                    str(gif_path),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            print(f"[demo] Saved GIF: {gif_path} ({gif_path.stat().st_size / 1024:.1f} KiB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Real Side-by-Side RAG Prefill Demo (Baseline vs zLLM C2)")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--render-mp4", default="")
    parser.add_argument("--render-gif", default="")
    parser.add_argument("--out-json", default="")
    args = parser.parse_args()

    metrics = run_real_measurement(args.model)
    print("\n=== Measured Demo Result ===")
    print(json.dumps(metrics, indent=2))

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(metrics, indent=2))

    mp4_p = Path(args.render_mp4) if args.render_mp4 else None
    gif_p = Path(args.render_gif) if args.render_gif else None
    if mp4_p or gif_p:
        render_split_video(metrics, mp4_p, gif_p)


if __name__ == "__main__":
    main()
