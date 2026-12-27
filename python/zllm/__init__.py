"""zLLM — Hardware-Native CPU, GPU & NVMe Local LLM Inference Accelerator."""

from .kv_codec import (
    PAGE_ALIGN,
    N_SINKS,
    NativeZstd,
    align_up,
    build_dynamic_cache,
    decode_kv_c1,
    decode_kv_c2,
    decode_kv_c2_device,
    decode_kv_c2_tensors_device,
    encode_kv_c1,
    encode_kv_c2,
    extract_kv_tensors,
)
from .nvme_store import ODirectPageReader, ODirectPageWriter

__version__ = "0.3.0"

__all__ = [
    "__version__",
    "PAGE_ALIGN",
    "N_SINKS",
    "NativeZstd",
    "align_up",
    "extract_kv_tensors",
    "build_dynamic_cache",
    "encode_kv_c1",
    "decode_kv_c1",
    "encode_kv_c2",
    "decode_kv_c2",
    "decode_kv_c2_device",
    "decode_kv_c2_tensors_device",
    "ODirectPageReader",
    "ODirectPageWriter",
]
