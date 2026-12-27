"""
zLLM CLI (`zllm index`, `zllm ask`, `zllm bench`).

Provides an end-to-end local CPU + NVMe RAG workflow backed by 64 KiB-aligned
C2 (INT4-KV + zstd) KV-cache pages read via Linux O_DIRECT (with safe fallback).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .ffn_bench import run_ffn_benchmark
from .kv_codec import (
    N_SINKS,
    NativeZstd,
    decode_kv_c2,
    decode_kv_c2_tensors_device,
    encode_kv_c2,
    extract_kv_tensors,
)
from .kv_compose import compose_kv_pages_to_cache
from .llama_cpp_backend import (
    ManagedLlamaServer,
    index_docs_llama_cpp,
    unpack_llama_slot_page,
)
from .nvme_store import ODirectPageReader, ODirectPageWriter

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_SYSTEM_PROMPT = (
    "You are a precise factual assistant. Answer the question using ONLY the provided document. "
    "Be concise and accurate."
)
_WORD_RE = re.compile(r"[a-z0-9_]+")


def tokenize_terms(text: str) -> List[str]:
    """Simple zero-dependency lowercase alphanumeric tokenizer for TF-IDF routing."""
    return _WORD_RE.findall(text.lower())


def compute_doc_sha256(model_key: str, text: str) -> str:
    """Deterministic cache key tying a KV page to (model_key, document_text)."""
    h = hashlib.sha256()
    h.update(model_key.encode("utf-8"))
    h.update(b"\x00")
    h.update(text.encode("utf-8"))
    return h.hexdigest()


def select_lru_evictions(
    doc_meta: Dict[str, Dict[str, Any]],
    max_cache_gb: float,
) -> List[str]:
    """
    Return doc_ids to evict (oldest `last_used` first) so total aligned page bytes
    stay within `max_cache_gb` (0 or negative disables eviction).
    """
    if max_cache_gb <= 0:
        return []
    limit_bytes = int(max_cache_gb * (1024 ** 3))
    total = sum(int(m.get("aligned_len", 0)) for m in doc_meta.values())
    if total <= limit_bytes:
        return []
    ordered = sorted(doc_meta.items(), key=lambda kv: float(kv[1].get("last_used", 0.0)))
    evict: List[str] = []
    for doc_id, meta in ordered:
        if total <= limit_bytes:
            break
        evict.append(doc_id)
        total -= int(meta.get("aligned_len", 0))
    return evict


def build_tfidf_index(docs: List[Tuple[str, str]]) -> Dict[str, Any]:
    """Build a lightweight TF-IDF document index from [(doc_id, text), ...]."""
    n_docs = len(docs)
    df: Counter[str] = Counter()
    doc_tfs: Dict[str, Dict[str, int]] = {}
    for doc_id, text in docs:
        counts = Counter(tokenize_terms(text))
        doc_tfs[doc_id] = dict(counts)
        for term in counts:
            df[term] += 1

    idf = {term: math.log((n_docs + 1.0) / (freq + 1.0)) + 1.0 for term, freq in df.items()}
    doc_norms: Dict[str, float] = {}
    for doc_id, counts in doc_tfs.items():
        sq = sum((tf * idf.get(t, 1.0)) ** 2 for t, tf in counts.items())
        doc_norms[doc_id] = math.sqrt(sq) if sq > 0 else 1.0

    return {"idf": idf, "tfs": doc_tfs, "norms": doc_norms}


def route_top_k_docs(query: str, tfidf: Dict[str, Any], top_k: int = 1) -> List[Tuple[str, float]]:
    """Return top-`k` `(doc_id, cosine_score)` pairs sorted by descending TF-IDF similarity."""
    idf: Dict[str, float] = tfidf["idf"]
    q_counts = Counter(tokenize_terms(query))
    q_weights = {t: tf * idf.get(t, 1.0) for t, tf in q_counts.items()}
    q_norm = math.sqrt(sum(w * w for w in q_weights.values())) or 1.0

    scored: List[Tuple[str, float]] = []
    for doc_id, d_counts in tfidf["tfs"].items():
        dot = sum(w * (d_counts[t] * idf.get(t, 1.0)) for t, w in q_weights.items() if t in d_counts)
        score = dot / (q_norm * tfidf["norms"].get(doc_id, 1.0))
        scored.append((doc_id, float(score)))
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[: max(1, top_k)]


def route_top_doc(query: str, tfidf: Dict[str, Any]) -> Tuple[str, float]:
    """Return (best_doc_id, cosine_score) for `query` using the stored TF-IDF index."""
    hits = route_top_k_docs(query, tfidf, top_k=1)
    return hits[0] if hits else ("", -1.0)


def _format_prefix(doc_text: str, system_prompt: str = DEFAULT_SYSTEM_PROMPT) -> str:
    return (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\nDocument:\n{doc_text}\n"
    )


def _format_query(question: str) -> str:
    return f"Question: {question}<|im_end|>\n<|im_start|>assistant\n"


def _collect_documents(source: Path, max_chars: int) -> List[Tuple[str, str]]:
    files: List[Path]
    if source.is_file():
        files = [source]
    elif source.is_dir():
        files = sorted(
            p for p in source.rglob("*")
            if p.is_file() and p.suffix.lower() in {".txt", ".md", ".pdf"}
        )
    else:
        raise FileNotFoundError(f"Source path not found: {source}")

    docs: List[Tuple[str, str]] = []
    for p in files:
        if p.suffix.lower() == ".pdf":
            try:
                from pypdf import PdfReader  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImportError(
                    f"Found PDF {p.name}, but `pypdf` is not installed. Run `pip install pypdf`."
                ) from exc
            reader = PdfReader(str(p))
            text = "\n".join((page.extract_text() or "") for page in reader.pages).strip()
        else:
            text = p.read_text(encoding="utf-8", errors="ignore").strip()

        if not text:
            continue
        if max_chars > 0 and len(text) > max_chars:
            text = text[:max_chars]
        rel = p.name if source.is_file() else str(p.relative_to(source)).replace("\\", "/")
        docs.append((rel, text))

    if not docs:
        raise ValueError(f"No non-empty .txt, .md, or .pdf documents found in {source}")
    return docs


def cmd_index(args: argparse.Namespace) -> int:
    src = Path(args.source)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    docs = _collect_documents(src, max_chars=args.max_chars)

    if args.backend == "llama-cpp":
        if not args.gguf:
            raise ValueError("`--gguf /path/to/model.gguf` is required when `--backend llama-cpp` is used.")
        print(f"[zllm] Found {len(docs)} document(s). Indexing via llama-server ({args.gguf})...")
        index_docs_llama_cpp(
            docs=docs,
            out_dir=out_dir,
            gguf_path=args.gguf,
            format_prefix_fn=_format_prefix,
            tfidf_index=build_tfidf_index(docs),
            llama_server_bin=args.llama_server,
            threads=args.threads,
            ctk=args.ctk,
            ctv=args.ctv,
            ngl=args.ngl,
            max_cache_gb=args.max_cache_gb,
        )
        return 0

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # Load previous index for sha256 incremental reuse (if present and same model)
    prev_manifest_path = out_dir / "index.json"
    prev_docs: Dict[str, Dict[str, Any]] = {}
    prev_page_file: Path | None = None
    if prev_manifest_path.exists():
        try:
            pm = json.loads(prev_manifest_path.read_text(encoding="utf-8"))
            if pm.get("backend", "pytorch") == "pytorch" and pm.get("model") == args.model:
                prev_docs = pm.get("docs", {})
                cand = out_dir / pm.get("page_file", "pages_c2.kvpage")
                if cand.exists():
                    prev_page_file = cand
        except Exception:
            prev_docs = {}

    now_ts = time.time()
    doc_hashes = {doc_id: compute_doc_sha256(args.model, text) for doc_id, text in docs}
    need_compute = [
        (doc_id, text)
        for doc_id, text in docs
        if not (
            prev_page_file is not None
            and doc_id in prev_docs
            and prev_docs[doc_id].get("sha256") == doc_hashes[doc_id]
        )
    ]

    tokenizer = None
    model = None
    if need_compute:
        print(
            f"[zllm] Found {len(docs)} document(s) "
            f"({len(docs) - len(need_compute)} cached, {len(need_compute)} to compute). "
            f"Loading {args.model} (BF16, CPU)..."
        )
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
        model.eval()
    else:
        print(f"[zllm] All {len(docs)} document(s) unchanged (sha256 cache hit). Skipping model load.")

    zstd = NativeZstd(level=3)
    page_file = out_dir / "pages_c2.kvpage"
    tmp_page_file = out_dir / "pages_c2.kvpage.tmp"
    doc_meta: Dict[str, Dict[str, Any]] = {}
    total_bf16_mib = 0.0
    total_c2_mib = 0.0

    prev_reader = ODirectPageReader(prev_page_file) if prev_page_file is not None else None
    try:
        with ODirectPageWriter(tmp_page_file) as writer, torch.no_grad():
            for idx, (doc_id, text) in enumerate(docs, start=1):
                d_hash = doc_hashes[doc_id]
                if (
                    prev_reader is not None
                    and doc_id in prev_docs
                    and prev_docs[doc_id].get("sha256") == d_hash
                ):
                    pm_entry = prev_docs[doc_id]
                    cached_bytes = prev_reader.pread_aligned(pm_entry["offset"], pm_entry["aligned_len"])
                    off, alen = writer.write_page(doc_id, cached_bytes, raw_len=pm_entry["raw_len"])
                    c2_mib = alen / (1024.0 * 1024.0)
                    total_c2_mib += c2_mib
                    doc_meta[doc_id] = {
                        **pm_entry,
                        "offset": off,
                        "aligned_len": alen,
                        "sha256": d_hash,
                    }
                    print(f"  [{idx}/{len(docs)}] {doc_id}: CACHE HIT (sha256 match, {c2_mib:.2f} MiB)")
                    continue

                assert tokenizer is not None and model is not None
                pref_str = _format_prefix(text)
                pref_ids = tokenizer(pref_str, return_tensors="pt")["input_ids"]
                n_tokens = int(pref_ids.shape[1])

                t0 = time.perf_counter()
                out = model(input_ids=pref_ids, use_cache=True)
                K, V = extract_kv_tensors(out.past_key_values)
                c2_page, raw_len = encode_kv_c2(
                    K, V, zstd=zstd, compression=getattr(args, "kv_compression", "zstd")
                )
                off, alen = writer.write_page(doc_id, c2_page, raw_len=raw_len)
                dt = time.perf_counter() - t0

                bf16_mib = (K.numel() * 2 + V.numel() * 2) / (1024.0 * 1024.0)
                c2_mib = alen / (1024.0 * 1024.0)
                total_bf16_mib += bf16_mib
                total_c2_mib += c2_mib
                doc_meta[doc_id] = {
                    "offset": off,
                    "aligned_len": alen,
                    "raw_len": raw_len,
                    "tokens": n_tokens,
                    "c2_mib": round(c2_mib, 3),
                    "sha256": d_hash,
                    "last_used": now_ts + idx * 1e-3,
                }
                print(
                    f"  [{idx}/{len(docs)}] {doc_id}: {n_tokens} tokens | "
                    f"{bf16_mib:.2f} -> {c2_mib:.2f} MiB ({bf16_mib / max(c2_mib, 1e-6):.2f}x) in {dt:.1f}s"
                )
    finally:
        if prev_reader is not None:
            prev_reader.close()

    evicted = select_lru_evictions(doc_meta, args.max_cache_gb)
    if evicted:
        evict_set = set(evicted)
        compact_file = out_dir / "pages_c2.kvpage.compact"
        with ODirectPageReader(tmp_page_file) as r_tmp, ODirectPageWriter(compact_file) as w_cmp:
            kept_meta: Dict[str, Dict[str, Any]] = {}
            for doc_id, meta in doc_meta.items():
                if doc_id in evict_set:
                    continue
                b = r_tmp.pread_aligned(meta["offset"], meta["aligned_len"])
                off, alen = w_cmp.write_page(doc_id, b, raw_len=meta["raw_len"])
                kept_meta[doc_id] = {**meta, "offset": off, "aligned_len": alen}
        tmp_page_file.unlink(missing_ok=True)
        compact_file.replace(page_file)
        doc_meta = kept_meta
        docs = [(d, t) for d, t in docs if d not in evict_set]
        print(f"[zllm] LRU cap ({args.max_cache_gb} GiB): evicted {len(evicted)} doc(s).")
    else:
        tmp_page_file.replace(page_file)

    sys_prefix_str = f"<|im_start|>system\n{DEFAULT_SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n"
    sys_prefix_tokens = (
        int(len(tokenizer(sys_prefix_str)["input_ids"])) if tokenizer is not None else N_SINKS
    )
    manifest = {
        "version": "0.4.0",
        "backend": "pytorch",
        "model": args.model,
        "page_file": page_file.name,
        "max_cache_gb": args.max_cache_gb,
        "system_prefix_tokens": sys_prefix_tokens,
        "docs": doc_meta,
        "tfidf": build_tfidf_index(docs),
    }
    (out_dir / "index.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[zllm] Indexed {len(doc_meta)} doc(s) into {out_dir} "
        f"(total C2: {sum(m['c2_mib'] for m in doc_meta.values()):.2f} MiB)."
    )
    return 0


def _ask_llama_cpp(
    manifest: Dict[str, Any],
    page_file: Path,
    doc_id: str,
    score: float,
    route_ms: float,
    args: argparse.Namespace,
) -> int:
    import tempfile

    entry = manifest["docs"][doc_id]
    gguf_path = args.gguf or manifest["gguf"]
    zstd = NativeZstd(level=3)
    full_prompt = entry["prefix"] + _format_query(args.question)

    with tempfile.TemporaryDirectory() as slot_tmp:
        with ManagedLlamaServer(
            gguf_path=gguf_path,
            slot_save_dir=slot_tmp,
            llama_server_bin=args.llama_server,
            threads=args.threads,
            ctk=manifest.get("ctk", "q8_0"),
            ctv=manifest.get("ctv", "q4_0"),
            ngl=args.ngl,
        ) as srv, ODirectPageReader(page_file) as reader:
            t0 = time.perf_counter()
            aligned_bytes = reader.pread_aligned(entry["offset"], entry["aligned_len"])
            raw_slot = unpack_llama_slot_page(aligned_bytes, zstd=zstd)
            slot_name = "active.slot"
            (Path(slot_tmp) / slot_name).write_bytes(raw_slot)
            load_deq_ms = (time.perf_counter() - t0) * 1000.0

            res = srv.restore_slot_and_ask(slot_name, full_prompt, max_new_tokens=args.max_new_tokens)

    ttft_ms = load_deq_ms + res["restore_ms"] + res["prompt_ms"]
    print(
        f"\nSource: {doc_id} (score={score:.3f}, {entry['tokens']} cached tokens, "
        f"{entry['zllm_page_mib']:.2f} MiB zstd page, backend=llama-cpp)"
    )
    print(f"Answer: {res['content']}")
    print(
        f"Timing: route {route_ms:.2f} ms | page+zstd {load_deq_ms:.1f} ms | "
        f"slot restore {res['restore_ms']:.1f} ms | query prefill {res['prompt_ms']:.1f} ms "
        f"({res['prompt_n']} tok) | TTFT {ttft_ms:.1f} ms | "
        f"decode {res['predicted_ms']:.1f} ms ({res['predicted_n']} tok @ {res['predicted_per_second']:.1f} tok/s)"
    )
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    index_dir = Path(args.index_dir)
    manifest_path = index_dir / "index.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Index manifest not found at {manifest_path}. Run `zllm index` first.")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    page_file = index_dir / manifest["page_file"]

    top_k = max(1, int(getattr(args, "top_k", 1)))
    t_r0 = time.perf_counter()
    routed = route_top_k_docs(args.question, manifest["tfidf"], top_k=top_k)
    route_ms = (time.perf_counter() - t_r0) * 1000.0
    doc_id, score = routed[0]

    # Update LRU timestamp on hit so active docs stay pinned under --max-cache-gb
    now_ts = time.time()
    for d_id, _ in routed:
        if d_id in manifest.get("docs", {}):
            manifest["docs"][d_id]["last_used"] = now_ts
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if manifest.get("backend") == "llama-cpp":
        return _ask_llama_cpp(manifest, page_file, doc_id, score, route_ms, args)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = args.model or manifest["model"]
    dev_arg = getattr(args, "device", "auto")
    if dev_arg == "auto":
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(dev_arg)
    if dev.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.get_device_capability(dev)[0] >= 8 else torch.float16
    else:
        dtype = torch.bfloat16

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(dev)
    model.eval()
    rope_theta = float(getattr(model.config, "rope_theta", 1_000_000.0))
    default_sys_prefix = len(
        tokenizer(f"<|im_start|>system\n{DEFAULT_SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n")["input_ids"]
    )
    skip_prefix = int(manifest.get("system_prefix_tokens") or default_sys_prefix)
    zstd = NativeZstd(level=3)

    q_ids = tokenizer(_format_query(args.question), return_tensors="pt")["input_ids"].to(dev)
    selected_entries = [(d_id, sc, manifest["docs"][d_id]) for d_id, sc in routed]
    max_page = max(int(e["aligned_len"]) for _, _, e in selected_entries)

    with ODirectPageReader(page_file, max_read_bytes=max(16 * 1024 * 1024, max_page + 65536)) as reader, torch.no_grad():
        t0 = time.perf_counter()
        kv_pages = []
        for _, _, entry in selected_entries:
            aligned_bytes = reader.pread_aligned(entry["offset"], entry["aligned_len"])
            K_i, V_i, _ = decode_kv_c2_tensors_device(aligned_bytes, device=dev, dtype=dtype, zstd=zstd)
            kv_pages.append((K_i, V_i))
        pkv, L_pref, _ = compose_kv_pages_to_cache(
            kv_pages, rope_theta=rope_theta, skip_prefix_tokens=skip_prefix
        )
        if dev.type == "cuda":
            torch.cuda.synchronize()
        load_ms = (time.perf_counter() - t0) * 1000.0

        pos_ids = torch.arange(L_pref, L_pref + q_ids.shape[1], device=dev, dtype=torch.long).unsqueeze(0)
        t1 = time.perf_counter()
        out_q = model(input_ids=q_ids, position_ids=pos_ids, past_key_values=pkv, use_cache=True)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        query_ms = (time.perf_counter() - t1) * 1000.0

        next_tok = out_q.logits[:, -1:, :].argmax(dim=-1)
        gen_ids = [int(next_tok.item())]
        cur_pos = L_pref + int(q_ids.shape[1])
        cur_pkv = out_q.past_key_values

        t2 = time.perf_counter()
        for _ in range(max(0, args.max_new_tokens - 1)):
            step_out = model(
                input_ids=next_tok,
                position_ids=torch.tensor([[cur_pos]], device=dev, dtype=torch.long),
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
        if dev.type == "cuda":
            torch.cuda.synchronize()
        decode_ms = (time.perf_counter() - t2) * 1000.0

    answer = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    total_mib = sum(float(e["c2_mib"]) for _, _, e in selected_entries)
    sources_str = ", ".join(f"{d_id}({sc:.3f})" for d_id, sc, _ in selected_entries)
    print(f"\nSources ({len(selected_entries)}): {sources_str} | {L_pref} cached tokens, {total_mib:.2f} MiB, device={dev}")
    print(f"Answer: {answer}")
    print(
        f"Timing: route {route_ms:.2f} ms | KV load+compose {load_ms:.1f} ms | "
        f"query prefill {query_ms:.1f} ms | TTFT {load_ms + query_ms:.1f} ms | "
        f"decode {decode_ms:.1f} ms ({len(gen_ids)} tok)"
    )
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    data = run_ffn_benchmark(iters=args.iters)
    s = data["summary"]
    print(f"zLLM FFN Benchmark (ISA: {data['config']['isa']}, Threads: {data['config']['threads']})")
    print(
        f"Winner: {s['winning_kernel']} ({s['winning_schedule']}) — {s['winning_ms']:.3f} ms "
        f"({s['best_speedup_vs_fp32']}x vs FP32, {s['best_speedup_vs_int8']}x vs INT8)"
    )
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from .server import run_server

    return run_server(
        index_dir=args.index_dir,
        host=args.host,
        port=args.port,
        model_override=args.model,
        gguf_override=args.gguf,
        llama_server_bin=args.llama_server,
        threads=args.threads,
        ngl=args.ngl,
        device=args.device,
        ctx_size=args.ctx_size,
        top_k=args.top_k,
    )


def cmd_convert(args: argparse.Namespace) -> int:
    from .zllm_format import convert_hf_to_zllm

    print(
        f"[zllm] Converting {args.model} -> {args.out} "
        f"(FFN: 3-plane bit-plane, Attn: {args.attn_dtype}, Embed/lm_head: {args.embed_dtype})..."
    )
    res = convert_hf_to_zllm(args.model, args.out, attn_dtype=args.attn_dtype, embed_dtype=args.embed_dtype)
    print(
        f"[zllm] Wrote {res['path']} ({res['out_zllm_mib']:.2f} MiB vs {res['orig_fp16_mib']:.2f} MiB FP16, "
        f"{res['compression_ratio_x']:.2f}x smaller, {res['n_tensors']} tensors) in {res['elapsed_sec']:.1f}s"
    )
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    from .zllm_format import ZLLMReader

    t0 = time.perf_counter()
    with ZLLMReader(args.model_file) as reader:
        info = reader.summary()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    info["mmap_open_ms"] = round(dt_ms, 3)
    print(json.dumps(info, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="zllm", description="zLLM — CPU, GPU & NVMe local LLM acceleration CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_idx = sub.add_parser("index", help="Precompute 64 KiB-aligned INT4-KV + zstd pages for documents")
    p_idx.add_argument("source", help="Path to a .txt/.md/.pdf file or directory of documents")
    p_idx.add_argument("--out", default="./zllm_index", help="Output index directory")
    p_idx.add_argument("--backend", choices=["pytorch", "llama-cpp"], default="pytorch", help="Inference backend")
    p_idx.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face model ID (pytorch backend)")
    p_idx.add_argument("--gguf", default="", help="Path to .gguf model (llama-cpp backend)")
    p_idx.add_argument("--llama-server", default="llama-server", help="Path to llama-server binary")
    p_idx.add_argument("--threads", type=int, default=0, help="CPU threads for llama-server (0 = auto)")
    p_idx.add_argument("--ngl", type=int, default=0, help="GPU layers to offload in llama-server (0 = CPU-only, 99 = full GPU)")
    p_idx.add_argument("--ctk", default="q8_0", help="KV cache Key type for llama-server (e.g. q8_0, f16)")
    p_idx.add_argument("--ctv", default="q4_0", help="KV cache Value type for llama-server (e.g. q4_0, q8_0, f16)")
    p_idx.add_argument("--max-chars", type=int, default=4000, help="Max characters per document (0 = unlimited)")
    p_idx.add_argument("--max-cache-gb", type=float, default=0.0, help="Max KV-page cache size in GiB via LRU eviction (0 = unlimited)")
    p_idx.add_argument(
        "--kv-compression",
        choices=["zstd", "raw", "lz4"],
        default="zstd",
        help="C2 KV-page payload compression: zstd (max density ~6.6x), raw (0 ms CPU decomp ~3.9x, fastest on A100/NVMe), or lz4",
    )
    p_idx.set_defaults(func=cmd_index)

    p_ask = sub.add_parser("ask", help="Query a precomputed zLLM KV-page index")
    p_ask.add_argument("index_dir", help="Path to index directory created by `zllm index`")
    p_ask.add_argument("question", help="Question to answer")
    p_ask.add_argument("--model", default="", help="Override model ID from index manifest (pytorch backend)")
    p_ask.add_argument("--gguf", default="", help="Override GGUF path from index manifest (llama-cpp backend)")
    p_ask.add_argument("--llama-server", default="llama-server", help="Path to llama-server binary")
    p_ask.add_argument("--threads", type=int, default=0, help="CPU threads for llama-server (0 = auto)")
    p_ask.add_argument("--ngl", type=int, default=0, help="GPU layers to offload in llama-server (0 = CPU-only, 99 = full GPU)")
    p_ask.add_argument("--device", default="auto", help="PyTorch device: auto, cuda:0, or cpu")
    p_ask.add_argument("--top-k", type=int, default=1, help="Number of KV pages to compose via RoPE shifting (pytorch backend)")
    p_ask.add_argument("--max-new-tokens", type=int, default=48, help="Maximum tokens to generate")
    p_ask.set_defaults(func=cmd_ask)

    p_bench = sub.add_parser("bench", help="Run the compiled C Bit-Plane FFN benchmark")
    p_bench.add_argument("--iters", type=int, default=20, help="Benchmark iterations")
    p_bench.set_defaults(func=cmd_bench)

    p_srv = sub.add_parser("serve", help="Start a persistent OpenAI-compatible HTTP server (/v1/chat/completions)")
    p_srv.add_argument("index_dir", help="Path to index directory created by `zllm index`")
    p_srv.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_srv.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    p_srv.add_argument("--model", default="", help="Override model ID from index manifest (pytorch backend)")
    p_srv.add_argument("--gguf", default="", help="Override GGUF path from index manifest (llama-cpp backend)")
    p_srv.add_argument("--llama-server", default="llama-server", help="Path to llama-server binary")
    p_srv.add_argument("--threads", type=int, default=0, help="CPU threads for llama-server (0 = auto)")
    p_srv.add_argument("--ngl", type=int, default=0, help="GPU layers to offload in llama-server (0 = CPU, 99 = full GPU)")
    p_srv.add_argument("--device", default="auto", help="PyTorch device: auto, cuda:0, or cpu")
    p_srv.add_argument("--ctx-size", type=int, default=4096, help="Context size for llama-server")
    p_srv.add_argument("--top-k", type=int, default=1, help="Default top-k KV pages to compose per query (pytorch backend)")
    p_srv.set_defaults(func=cmd_serve)

    p_conv = sub.add_parser("convert", help="Convert a Hugging Face model into a single 64B-aligned .zllm v1 binary")
    p_conv.add_argument("model", help="Hugging Face model ID or local directory")
    p_conv.add_argument("--out", required=True, help="Output .zllm file path")
    p_conv.add_argument("--attn-dtype", choices=["int8", "fp16"], default="int8", help="Attention weight quantization")
    p_conv.add_argument("--embed-dtype", choices=["int8", "fp16"], default="int8", help="Embedding & lm_head quantization (W8A16)")
    p_conv.set_defaults(func=cmd_convert)

    p_insp = sub.add_parser("inspect", help="Inspect a .zllm binary model via zero-copy mmap")
    p_insp.add_argument("model_file", help="Path to .zllm model file")
    p_insp.set_defaults(func=cmd_inspect)
    return parser


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
