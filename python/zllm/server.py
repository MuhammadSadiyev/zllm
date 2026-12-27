"""
zLLM OpenAI-Compatible HTTP Server (`v0.3.0` — `zllm serve`).

Zero external web-framework dependencies (stdlib `ThreadingHTTPServer`).
Keeps the KV-page `ODirectPageReader` and inference backend warm across requests
so Open WebUI, LM Studio, Continue, Cursor, and the Python `openai` SDK can connect
directly to `http://127.0.0.1:8000/v1` with zero per-request startup overhead.

Endpoints:
  GET  /health               Health & loaded index metadata
  GET  /v1/models            OpenAI-compatible model listing
  GET  /v1/documents         Indexed documents, token counts, and page sizes
  POST /v1/chat/completions  OpenAI-compatible chat completions (JSON + SSE stream)
"""

from __future__ import annotations

import json
import tempfile
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Protocol, Tuple

from .kv_codec import N_SINKS, NativeZstd, PAGE_ALIGN, decode_kv_c2_tensors_device
from .kv_compose import compose_kv_pages_to_cache
from .llama_cpp_backend import ManagedLlamaServer, unpack_llama_slot_page
from .nvme_store import ODirectPageReader


class ChatRuntime(Protocol):
    """Minimal protocol implemented by ZLLMRuntime (and lightweight test doubles)."""

    model_name: str
    backend_name: str

    def list_documents(self) -> List[Dict[str, Any]]: ...

    def chat_complete(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int = 128,
        doc_id_override: str | None = None,
        doc_ids_override: List[str] | None = None,
        top_k: int | None = None,
    ) -> Dict[str, Any]: ...


def extract_latest_user_query(messages: List[Dict[str, Any]]) -> str:
    """Extract the most recent user message text from an OpenAI `messages` list."""
    for msg in reversed(messages):
        if msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, str) and content.strip():
                return content.strip()
            if isinstance(content, list):
                parts = [
                    str(item.get("text", ""))
                    for item in content
                    if isinstance(item, dict) and item.get("type") == "text"
                ]
                joined = " ".join(p.strip() for p in parts if p.strip()).strip()
                if joined:
                    return joined
    raise ValueError("Request `messages` must include at least one non-empty `user` message.")


class ZLLMRuntime:
    """Persistent warm runtime backing `zllm serve` for both `llama-cpp` and `pytorch` indexes."""

    def __init__(
        self,
        index_dir: str | Path,
        model_override: str = "",
        gguf_override: str = "",
        llama_server_bin: str = "llama-server",
        threads: int = 0,
        ngl: int = 0,
        device: str = "auto",
        ctx_size: int = 4096,
        top_k: int = 1,
    ) -> None:
        from .cli import _format_query, route_top_k_docs

        self._format_query = _format_query
        self._route_top_k_docs = route_top_k_docs
        self.default_top_k = max(1, int(top_k))

        self.index_dir = Path(index_dir).resolve()
        self.manifest_path = self.index_dir / "index.json"
        if not self.manifest_path.exists():
            raise FileNotFoundError(
                f"Index manifest not found at {self.manifest_path}. Run `zllm index` first."
            )

        self.manifest: Dict[str, Any] = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.backend_name: str = str(self.manifest.get("backend", "pytorch"))
        self.page_file = self.index_dir / self.manifest["page_file"]
        self.zstd = NativeZstd(level=3)
        self._lock = threading.Lock()
        self._last_slot_doc_id: str | None = None

        max_page = max(
            (int(m.get("aligned_len", PAGE_ALIGN)) for m in self.manifest.get("docs", {}).values()),
            default=PAGE_ALIGN,
        )
        self.reader = ODirectPageReader(self.page_file, max_read_bytes=max(16 * 1024 * 1024, max_page + PAGE_ALIGN))

        self._llama_tmp: tempfile.TemporaryDirectory[str] | None = None
        self._llama_srv: ManagedLlamaServer | None = None
        self._pt_model: Any = None
        self._pt_tokenizer: Any = None
        self._pt_device: Any = None
        self._pt_dtype: Any = None

        if self.backend_name == "llama-cpp":
            gguf_path = gguf_override or self.manifest["gguf"]
            self.model_name = Path(gguf_path).stem
            self._llama_tmp = tempfile.TemporaryDirectory()
            self._llama_srv = ManagedLlamaServer(
                gguf_path=gguf_path,
                slot_save_dir=self._llama_tmp.name,
                llama_server_bin=llama_server_bin,
                threads=threads,
                ctx_size=ctx_size,
                ctk=self.manifest.get("ctk", "q8_0"),
                ctv=self.manifest.get("ctv", "q4_0"),
                ngl=ngl,
            )
            self._llama_srv.start()
        else:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self.model_name = model_override or str(self.manifest["model"])
            if device == "auto":
                use_cuda = torch.cuda.is_available()
                dev_str = "cuda:0" if use_cuda else "cpu"
            else:
                dev_str = device
            self._pt_device = torch.device(dev_str)
            if self._pt_device.type == "cuda":
                major = torch.cuda.get_device_capability(self._pt_device)[0]
                self._pt_dtype = torch.bfloat16 if major >= 8 else torch.float16
            else:
                self._pt_dtype = torch.bfloat16

            self._pt_tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._pt_model = AutoModelForCausalLM.from_pretrained(
                self.model_name, dtype=self._pt_dtype
            ).to(self._pt_device)
            self._pt_model.eval()

    def close(self) -> None:
        if self._llama_srv is not None:
            self._llama_srv.stop()
            self._llama_srv = None
        if self._llama_tmp is not None:
            self._llama_tmp.cleanup()
            self._llama_tmp = None
        self.reader.close()

    def list_documents(self) -> List[Dict[str, Any]]:
        out = []
        for doc_id, meta in self.manifest.get("docs", {}).items():
            out.append(
                {
                    "id": doc_id,
                    "tokens": int(meta.get("tokens", 0)),
                    "page_mib": float(meta.get("zllm_page_mib", meta.get("c2_mib", 0.0))),
                    "last_used": float(meta.get("last_used", 0.0)),
                }
            )
        return out

    def _touch_lru(self, doc_id: str) -> None:
        if doc_id in self.manifest.get("docs", {}):
            self.manifest["docs"][doc_id]["last_used"] = time.time()

    def chat_complete(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int = 128,
        doc_id_override: str | None = None,
        doc_ids_override: List[str] | None = None,
        top_k: int | None = None,
    ) -> Dict[str, Any]:
        question = extract_latest_user_query(messages)
        k = max(1, int(top_k if top_k is not None else self.default_top_k))
        t_r0 = time.perf_counter()
        if doc_ids_override:
            routed = []
            for d in doc_ids_override:
                if d not in self.manifest.get("docs", {}):
                    raise KeyError(f"Unknown zllm_doc_id: {d}")
                routed.append((d, 1.0))
        elif doc_id_override:
            if doc_id_override not in self.manifest.get("docs", {}):
                raise KeyError(f"Unknown zllm_doc_id: {doc_id_override}")
            routed = [(doc_id_override, 1.0)]
        else:
            routed = self._route_top_k_docs(question, self.manifest["tfidf"], top_k=k)
        route_ms = (time.perf_counter() - t_r0) * 1000.0
        doc_id, score = routed[0]

        with self._lock:
            for d_id, _ in routed:
                self._touch_lru(d_id)
            if self.backend_name == "llama-cpp":
                entry = self.manifest["docs"][doc_id]
                return self._complete_llama(doc_id, score, route_ms, entry, question, max_tokens)
            return self._complete_pytorch(routed, route_ms, question, max_tokens)

    def _complete_llama(
        self,
        doc_id: str,
        score: float,
        route_ms: float,
        entry: Dict[str, Any],
        question: str,
        max_tokens: int,
    ) -> Dict[str, Any]:
        assert self._llama_srv is not None and self._llama_tmp is not None
        from .llama_cpp_backend import _http_json

        full_prompt = entry["prefix"] + self._format_query(question)
        cache_hit_in_slot = self._last_slot_doc_id == doc_id

        if cache_hit_in_slot:
            load_ms = 0.0
            restore_ms = 0.0
            t1 = time.perf_counter()
            comp = _http_json(
                f"{self._llama_srv.base_url}/completion",
                {
                    "prompt": full_prompt,
                    "n_predict": max_tokens,
                    "cache_prompt": True,
                    "id_slot": 0,
                    "temperature": 0.0,
                    "stop": ["<|im_end|>", "<|endoftext|>"],
                },
            )
            timings = comp.get("timings", {})
            prompt_ms = float(timings.get("prompt_ms", (time.perf_counter() - t1) * 1000.0))
            answer = str(comp.get("content", "")).strip()
            prompt_tokens = int(entry.get("tokens", 0)) + int(timings.get("prompt_n", 0))
            completion_tokens = int(timings.get("predicted_n", 0))
            decode_ms = float(timings.get("predicted_ms", 0.0))
        else:
            t0 = time.perf_counter()
            aligned = self.reader.pread_aligned(entry["offset"], entry["aligned_len"])
            raw_slot = unpack_llama_slot_page(aligned, zstd=self.zstd)
            slot_name = "active.slot"
            (Path(self._llama_tmp.name) / slot_name).write_bytes(raw_slot)
            load_ms = (time.perf_counter() - t0) * 1000.0

            res = self._llama_srv.restore_slot_and_ask(slot_name, full_prompt, max_new_tokens=max_tokens)
            self._last_slot_doc_id = doc_id
            restore_ms = float(res["restore_ms"])
            prompt_ms = float(res["prompt_ms"])
            answer = res["content"]
            prompt_tokens = int(entry.get("tokens", 0)) + int(res["prompt_n"])
            completion_tokens = int(res["predicted_n"])
            decode_ms = float(res["predicted_ms"])

        ttft_ms = load_ms + restore_ms + prompt_ms
        return {
            "content": answer,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "metrics": {
                "doc_id": doc_id,
                "route_score": round(score, 4),
                "route_ms": round(route_ms, 2),
                "kv_load_ms": round(load_ms + restore_ms, 2),
                "query_prefill_ms": round(prompt_ms, 2),
                "ttft_ms": round(ttft_ms, 2),
                "decode_ms": round(decode_ms, 2),
                "cache_hit_in_slot": cache_hit_in_slot,
                "backend": "llama-cpp",
            },
        }

    def _complete_pytorch(
        self,
        routed: List[Tuple[str, float]],
        route_ms: float,
        question: str,
        max_tokens: int,
    ) -> Dict[str, Any]:
        import torch

        from .cli import DEFAULT_SYSTEM_PROMPT

        q_ids = self._pt_tokenizer(self._format_query(question), return_tensors="pt")["input_ids"].to(self._pt_device)
        rope_theta = float(getattr(self._pt_model.config, "rope_theta", 1_000_000.0))
        default_sys_prefix = len(
            self._pt_tokenizer(f"<|im_start|>system\n{DEFAULT_SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n")["input_ids"]
        )
        skip_prefix = int(self.manifest.get("system_prefix_tokens") or default_sys_prefix)
        doc_ids = [d_id for d_id, _ in routed]
        top_score = routed[0][1]

        with torch.no_grad():
            t0 = time.perf_counter()
            kv_pages = []
            for d_id in doc_ids:
                entry = self.manifest["docs"][d_id]
                aligned = self.reader.pread_aligned(entry["offset"], entry["aligned_len"])
                K_i, V_i, _ = decode_kv_c2_tensors_device(
                    aligned, device=self._pt_device, dtype=self._pt_dtype, zstd=self.zstd
                )
                kv_pages.append((K_i, V_i))
            t_c0 = time.perf_counter()
            pkv, L_pref, _ = compose_kv_pages_to_cache(
                kv_pages, rope_theta=rope_theta, skip_prefix_tokens=skip_prefix
            )
            if self._pt_device.type == "cuda":
                torch.cuda.synchronize()
            compose_ms = (time.perf_counter() - t_c0) * 1000.0
            load_ms = (time.perf_counter() - t0) * 1000.0

            pos_ids = torch.arange(L_pref, L_pref + q_ids.shape[1], device=self._pt_device, dtype=torch.long).unsqueeze(0)
            t1 = time.perf_counter()
            out_q = self._pt_model(input_ids=q_ids, position_ids=pos_ids, past_key_values=pkv, use_cache=True)
            next_tok = out_q.logits[:, -1:, :].argmax(dim=-1)
            if self._pt_device.type == "cuda":
                torch.cuda.synchronize()
            query_ms = (time.perf_counter() - t1) * 1000.0

            gen_ids = [int(next_tok.item())]
            cur_pos = L_pref + int(q_ids.shape[1])
            cur_pkv = out_q.past_key_values

            t2 = time.perf_counter()
            for _ in range(max(0, max_tokens - 1)):
                step_out = self._pt_model(
                    input_ids=next_tok,
                    position_ids=torch.tensor([[cur_pos]], device=self._pt_device, dtype=torch.long),
                    past_key_values=cur_pkv,
                    use_cache=True,
                )
                next_tok = step_out.logits[:, -1:, :].argmax(dim=-1)
                tok_id = int(next_tok.item())
                if tok_id == self._pt_tokenizer.eos_token_id:
                    break
                gen_ids.append(tok_id)
                cur_pos += 1
                cur_pkv = step_out.past_key_values
            if self._pt_device.type == "cuda":
                torch.cuda.synchronize()
            decode_ms = (time.perf_counter() - t2) * 1000.0

        answer = self._pt_tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        return {
            "content": answer,
            "prompt_tokens": L_pref + int(q_ids.shape[1]),
            "completion_tokens": len(gen_ids),
            "metrics": {
                "doc_id": doc_ids[0],
                "doc_ids": doc_ids,
                "top_k": len(doc_ids),
                "route_score": round(top_score, 4),
                "route_ms": round(route_ms, 2),
                "kv_load_ms": round(load_ms, 2),
                "compose_ms": round(compose_ms, 2),
                "query_prefill_ms": round(query_ms, 2),
                "ttft_ms": round(load_ms + query_ms, 2),
                "decode_ms": round(decode_ms, 2),
                "cache_hit_in_slot": False,
                "backend": f"pytorch-{self._pt_device.type}",
            },
        }


def create_server(runtime: ChatRuntime, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to `(host, port)` backed by `runtime`."""

    class ZLLMHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def _send_cors(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")

        def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self._send_cors()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/health":
                docs = runtime.list_documents()
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "version": "0.4.0",
                        "backend": runtime.backend_name,
                        "model": runtime.model_name,
                        "documents": len(docs),
                    },
                )
                return
            if path == "/v1/models":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": runtime.model_name,
                                "object": "model",
                                "created": int(time.time()),
                                "owned_by": "zllm",
                            }
                        ],
                    },
                )
                return
            if path == "/v1/documents":
                self._send_json(
                    HTTPStatus.OK,
                    {"object": "list", "data": runtime.list_documents()},
                )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": f"Unknown path: {path}"}})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path != "/v1/chat/completions":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": f"Unknown path: {path}"}})
                return

            try:
                content_len = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(content_len) if content_len > 0 else b"{}"
                req = json.loads(raw.decode("utf-8"))
                messages = req.get("messages")
                if not isinstance(messages, list):
                    raise ValueError("`messages` must be a JSON list.")
                max_tokens = int(req.get("max_tokens") or req.get("max_completion_tokens") or 128)
                stream = bool(req.get("stream", False))
                doc_id_override = req.get("zllm_doc_id")
                doc_ids_override = req.get("zllm_doc_ids")
                top_k_req = req.get("zllm_top_k")
                model_label = str(req.get("model") or runtime.model_name)
                result = runtime.chat_complete(
                    messages=messages,
                    max_tokens=max_tokens,
                    doc_id_override=str(doc_id_override) if doc_id_override else None,
                    doc_ids_override=[str(x) for x in doc_ids_override] if isinstance(doc_ids_override, list) else None,
                    top_k=int(top_k_req) if top_k_req is not None else None,
                )
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": str(exc)}})
                return
            except Exception as exc:  # pragma: no cover
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": {"message": str(exc)}})
                return

            completion_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())

            if stream:
                chunks = [
                    {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_label,
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": result["content"]}, "finish_reason": None}],
                    },
                    {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_label,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "zllm_metrics": result["metrics"],
                    },
                ]
                sse_body = (
                    "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
                ).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self._send_cors()
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(sse_body)))
                self.end_headers()
                self.wfile.write(sse_body)
                return

            payload = {
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": model_label,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": result["content"]},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": int(result["prompt_tokens"]),
                    "completion_tokens": int(result["completion_tokens"]),
                    "total_tokens": int(result["prompt_tokens"]) + int(result["completion_tokens"]),
                },
                "zllm_metrics": result["metrics"],
            }
            self._send_json(HTTPStatus.OK, payload)

    return ThreadingHTTPServer((host, port), ZLLMHandler)


def run_server(
    index_dir: str | Path,
    host: str = "127.0.0.1",
    port: int = 8000,
    model_override: str = "",
    gguf_override: str = "",
    llama_server_bin: str = "llama-server",
    threads: int = 0,
    ngl: int = 0,
    device: str = "auto",
    ctx_size: int = 4096,
    top_k: int = 1,
) -> int:
    """Start the persistent OpenAI-compatible zLLM HTTP server until interrupted."""
    runtime = ZLLMRuntime(
        index_dir=index_dir,
        model_override=model_override,
        gguf_override=gguf_override,
        llama_server_bin=llama_server_bin,
        threads=threads,
        ngl=ngl,
        device=device,
        ctx_size=ctx_size,
        top_k=top_k,
    )
    server = create_server(runtime, host=host, port=port)
    print(
        f"[zllm] Serving {runtime.model_name} ({runtime.backend_name}, "
        f"{len(runtime.list_documents())} indexed doc(s)) at http://{host}:{port}/v1"
    )
    print("[zllm] Endpoints: GET /health | GET /v1/models | GET /v1/documents | POST /v1/chat/completions")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[zllm] Shutting down server...")
    finally:
        server.server_close()
        runtime.close()
    return 0
