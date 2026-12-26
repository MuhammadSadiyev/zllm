"""
zLLM + llama.cpp Backend (`v0.2.1`).

Integrates zLLM's 64 KiB-aligned zstd/O_DIRECT KV-page store with an unmodified
`llama-server` binary via its `/slots/{id}?action=save|restore` HTTP API,
combining sub-second RAG KV-page loading with llama.cpp's ~40 tok/s Q4_K_M decode.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import struct
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .kv_codec import NativeZstd, PAGE_ALIGN, align_up
from .nvme_store import ODirectPageReader, ODirectPageWriter

MAGIC_LLAMA_PAGE = b"ZLL1"
LLAMA_HDR_FMT = "<4sQQ"  # magic, uncomp_len, comp_len
LLAMA_HDR_SZ = struct.calcsize(LLAMA_HDR_FMT)


def pack_llama_slot_page(raw_slot_bytes: bytes, zstd: NativeZstd | None = None) -> Tuple[bytes, int]:
    """Compress a llama.cpp binary slot dump with zstd and pad to 64 KiB for O_DIRECT."""
    if zstd is None:
        zstd = NativeZstd(level=3)
    comp = zstd.compress(raw_slot_bytes)
    hdr = struct.pack(LLAMA_HDR_FMT, MAGIC_LLAMA_PAGE, len(raw_slot_bytes), len(comp))
    raw = hdr + comp
    aligned_len = align_up(len(raw), PAGE_ALIGN)
    return raw + b"\x00" * (aligned_len - len(raw)), len(raw)


def unpack_llama_slot_page(aligned_bytes: bytes, zstd: NativeZstd | None = None) -> bytes:
    """Decompress a 64 KiB-aligned zLLM llama.cpp slot page back to raw slot bytes."""
    if zstd is None:
        zstd = NativeZstd(level=3)
    magic, uncomp_len, comp_len = struct.unpack_from(LLAMA_HDR_FMT, aligned_bytes, 0)
    if magic != MAGIC_LLAMA_PAGE:
        raise ValueError(f"Expected magic {MAGIC_LLAMA_PAGE!r}, got {magic!r}")
    out = zstd.decompress(aligned_bytes[LLAMA_HDR_SZ : LLAMA_HDR_SZ + comp_len])
    if len(out) != uncomp_len:
        raise ValueError(f"Decompressed slot size mismatch: {len(out)} != {uncomp_len}")
    return out


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_json(url: str, payload: Dict[str, Any] | None = None, timeout: float = 120.0) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class ManagedLlamaServer:
    """Context manager that starts and cleanly stops a local `llama-server` process."""

    def __init__(
        self,
        gguf_path: str | Path,
        slot_save_dir: str | Path,
        llama_server_bin: str = "llama-server",
        threads: int = 0,
        ctx_size: int = 4096,
        ctk: str = "q8_0",
        ctv: str = "q4_0",
        ngl: int = 0,
        port: int = 0,
    ) -> None:
        self.gguf_path = str(Path(gguf_path).resolve())
        self.slot_save_dir = str(Path(slot_save_dir).resolve())
        self.llama_server_bin = llama_server_bin
        self.threads = threads if threads > 0 else max(1, (os.cpu_count() or 4))
        self.ctx_size = ctx_size
        self.ctk = ctk
        self.ctv = ctv
        self.ngl = ngl
        self.port = port or _find_free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._proc: subprocess.Popen[bytes] | None = None

    def _resolve_binary(self) -> str:
        if Path(self.llama_server_bin).exists():
            return str(Path(self.llama_server_bin).resolve())
        found = shutil.which(self.llama_server_bin)
        if found:
            return found
        raise FileNotFoundError(
            f"Could not find `{self.llama_server_bin}` on PATH. "
            "Pass `--llama-server /path/to/llama-server`."
        )

    def start(self, startup_timeout: float = 60.0) -> None:
        Path(self.slot_save_dir).mkdir(parents=True, exist_ok=True)
        binary = self._resolve_binary()
        cmd = [
            binary,
            "-m", self.gguf_path,
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "-t", str(self.threads),
            "-c", str(self.ctx_size),
            "-np", "1",
            "--slots",
            "--slot-save-path", self.slot_save_dir,
            "-ctk", self.ctk,
            "-ctv", self.ctv,
            "--flash-attn", "on",
            "--no-warmup",
        ]
        if self.ngl > 0:
            cmd.extend(["-ngl", str(self.ngl)])
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        deadline = time.perf_counter() + startup_timeout
        while time.perf_counter() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(f"llama-server exited prematurely with code {self._proc.returncode}")
            try:
                res = _http_json(f"{self.base_url}/health", timeout=2.0)
                if res.get("status") == "ok":
                    return
            except Exception:
                time.sleep(0.15)
        self.stop()
        raise TimeoutError(f"llama-server did not become ready within {startup_timeout}s")

    def stop(self) -> None:
        if self._proc is not None:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
            self._proc = None

    def prefill_and_save_slot(self, prompt_prefix: str, filename: str) -> Dict[str, Any]:
        """Prefill `prompt_prefix` in slot 0 and save its KV state to `slot_save_dir/filename`."""
        comp = _http_json(
            f"{self.base_url}/completion",
            {
                "prompt": prompt_prefix,
                "n_predict": 0,
                "cache_prompt": True,
                "id_slot": 0,
                "temperature": 0.0,
            },
        )
        saved = _http_json(
            f"{self.base_url}/slots/0?action=save",
            {"filename": filename},
        )
        return {"completion": comp, "save": saved}

    def restore_slot_and_ask(
        self,
        slot_filename: str,
        full_prompt: str,
        max_new_tokens: int = 48,
    ) -> Dict[str, Any]:
        """Restore `slot_filename` into slot 0 and generate an answer for `full_prompt`."""
        t0 = time.perf_counter()
        restore_res = _http_json(
            f"{self.base_url}/slots/0?action=restore",
            {"filename": slot_filename},
        )
        restore_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        comp = _http_json(
            f"{self.base_url}/completion",
            {
                "prompt": full_prompt,
                "n_predict": max_new_tokens,
                "cache_prompt": True,
                "id_slot": 0,
                "temperature": 0.0,
                "stop": ["<|im_end|>", "<|endoftext|>"],
            },
        )
        total_comp_ms = (time.perf_counter() - t1) * 1000.0
        timings = comp.get("timings", {})
        return {
            "content": str(comp.get("content", "")).strip(),
            "restore_ms": restore_ms,
            "prompt_ms": float(timings.get("prompt_ms", total_comp_ms)),
            "prompt_n": int(timings.get("prompt_n", 0)),
            "predicted_ms": float(timings.get("predicted_ms", 0.0)),
            "predicted_n": int(timings.get("predicted_n", 0)),
            "predicted_per_second": float(timings.get("predicted_per_second", 0.0)),
            "tokens_cached": int(comp.get("tokens_cached", 0)),
            "restore_raw": restore_res,
        }

    def __enter__(self) -> "ManagedLlamaServer":
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()


def index_docs_llama_cpp(
    docs: List[Tuple[str, str]],
    out_dir: Path,
    gguf_path: str | Path,
    format_prefix_fn: Any,
    tfidf_index: Dict[str, Any],
    llama_server_bin: str = "llama-server",
    threads: int = 0,
    ctk: str = "q8_0",
    ctv: str = "q4_0",
    ngl: int = 0,
    max_cache_gb: float = 0.0,
) -> Dict[str, Any]:
    """Index documents into 64 KiB-aligned zstd-compressed llama.cpp KV-slot pages with sha256 reuse & LRU cap."""
    import hashlib

    out_dir.mkdir(parents=True, exist_ok=True)
    gguf_resolved = str(Path(gguf_path).resolve())
    model_key = f"{gguf_resolved}|{ctk}|{ctv}"
    page_file = out_dir / "pages_llama.kvpage"
    tmp_page_file = out_dir / "pages_llama.kvpage.tmp"
    zstd = NativeZstd(level=3)

    prev_manifest_path = out_dir / "index.json"
    prev_docs: Dict[str, Dict[str, Any]] = {}
    prev_page_file: Path | None = None
    if prev_manifest_path.exists():
        try:
            pm = json.loads(prev_manifest_path.read_text(encoding="utf-8"))
            if (
                pm.get("backend") == "llama-cpp"
                and pm.get("gguf") == gguf_resolved
                and pm.get("ctk") == ctk
                and pm.get("ctv") == ctv
            ):
                prev_docs = pm.get("docs", {})
                cand = out_dir / pm.get("page_file", "pages_llama.kvpage")
                if cand.exists():
                    prev_page_file = cand
        except Exception:
            prev_docs = {}

    doc_hashes = {
        doc_id: hashlib.sha256(f"{model_key}\x00{text}".encode("utf-8")).hexdigest()
        for doc_id, text in docs
    }
    need_compute = [
        (doc_id, text)
        for doc_id, text in docs
        if not (
            prev_page_file is not None
            and doc_id in prev_docs
            and prev_docs[doc_id].get("sha256") == doc_hashes[doc_id]
        )
    ]

    doc_meta: Dict[str, Dict[str, Any]] = {}
    total_raw_mib = 0.0
    total_zllm_mib = 0.0
    now_ts = time.time()

    prev_reader = ODirectPageReader(prev_page_file) if prev_page_file is not None else None
    try:
        with tempfile.TemporaryDirectory() as slot_tmp:
            srv = (
                ManagedLlamaServer(
                    gguf_path=gguf_resolved,
                    slot_save_dir=slot_tmp,
                    llama_server_bin=llama_server_bin,
                    threads=threads,
                    ctk=ctk,
                    ctv=ctv,
                    ngl=ngl,
                )
                if need_compute
                else None
            )
            if srv is not None:
                srv.start()
            try:
                with ODirectPageWriter(tmp_page_file) as writer:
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
                            zllm_mib = alen / (1024.0 * 1024.0)
                            total_zllm_mib += zllm_mib
                            doc_meta[doc_id] = {**pm_entry, "offset": off, "aligned_len": alen, "sha256": d_hash}
                            print(f"  [{idx}/{len(docs)}] {doc_id}: CACHE HIT (sha256 match, {zllm_mib:.2f} MiB)")
                            continue

                        assert srv is not None
                        pref_str = format_prefix_fn(text)
                        slot_name = f"doc_{idx}.slot"
                        t0 = time.perf_counter()
                        res = srv.prefill_and_save_slot(pref_str, slot_name)
                        slot_path = Path(slot_tmp) / slot_name
                        raw_slot = slot_path.read_bytes()
                        slot_path.unlink(missing_ok=True)

                        aligned_page, raw_len = pack_llama_slot_page(raw_slot, zstd=zstd)
                        off, alen = writer.write_page(doc_id, aligned_page, raw_len=raw_len)
                        dt = time.perf_counter() - t0

                        raw_mib = len(raw_slot) / (1024.0 * 1024.0)
                        zllm_mib = alen / (1024.0 * 1024.0)
                        total_raw_mib += raw_mib
                        total_zllm_mib += zllm_mib
                        n_tok = int(res["save"].get("n_saved", 0))
                        doc_meta[doc_id] = {
                            "offset": off,
                            "aligned_len": alen,
                            "raw_len": raw_len,
                            "tokens": n_tok,
                            "raw_slot_mib": round(raw_mib, 3),
                            "zllm_page_mib": round(zllm_mib, 3),
                            "prefix": pref_str,
                            "sha256": d_hash,
                            "last_used": now_ts + idx * 1e-3,
                        }
                        print(
                            f"  [{idx}/{len(docs)}] {doc_id}: {n_tok} tokens | "
                            f"slot {raw_mib:.2f} -> {zllm_mib:.2f} MiB ({raw_mib / max(zllm_mib, 1e-6):.2f}x) in {dt:.2f}s"
                        )
            finally:
                if srv is not None:
                    srv.stop()
    finally:
        if prev_reader is not None:
            prev_reader.close()

    if max_cache_gb > 0:
        limit_bytes = int(max_cache_gb * (1024 ** 3))
        total_b = sum(int(m["aligned_len"]) for m in doc_meta.values())
        if total_b > limit_bytes:
            ordered = sorted(doc_meta.items(), key=lambda kv: float(kv[1].get("last_used", 0.0)))
            evict_set = set()
            for d_id, m in ordered:
                if total_b <= limit_bytes:
                    break
                evict_set.add(d_id)
                total_b -= int(m["aligned_len"])
            compact_file = out_dir / "pages_llama.kvpage.compact"
            with ODirectPageReader(tmp_page_file) as r_tmp, ODirectPageWriter(compact_file) as w_cmp:
                kept_meta: Dict[str, Dict[str, Any]] = {}
                for d_id, m in doc_meta.items():
                    if d_id in evict_set:
                        continue
                    b = r_tmp.pread_aligned(m["offset"], m["aligned_len"])
                    off, alen = w_cmp.write_page(d_id, b, raw_len=m["raw_len"])
                    kept_meta[d_id] = {**m, "offset": off, "aligned_len": alen}
            tmp_page_file.unlink(missing_ok=True)
            compact_file.replace(page_file)
            doc_meta = kept_meta
            print(f"[zllm] LRU cap ({max_cache_gb} GiB): evicted {len(evict_set)} doc(s).")
        else:
            tmp_page_file.replace(page_file)
    else:
        tmp_page_file.replace(page_file)

    manifest = {
        "version": "0.2.2",
        "backend": "llama-cpp",
        "gguf": gguf_resolved,
        "ctk": ctk,
        "ctv": ctv,
        "max_cache_gb": max_cache_gb,
        "page_file": page_file.name,
        "docs": doc_meta,
        "tfidf": tfidf_index,
    }
    (out_dir / "index.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[zllm] Indexed {len(doc_meta)} doc(s) with llama.cpp backend into {out_dir} "
        f"(zstd pages: {sum(m['zllm_page_mib'] for m in doc_meta.values()):.2f} MiB)."
    )
    return manifest
