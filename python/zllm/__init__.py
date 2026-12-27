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
from .kv_compose import (
    apply_rope_shift,
    compose_kv_pages,
    compose_kv_pages_to_cache,
)
from .nvme_store import ODirectPageReader, ODirectPageWriter
from .zllm_format import (
    ZLLM_ALIGN,
    ZLLM_MAGIC,
    ZLLMReader,
    ZLLMWriter,
    convert_hf_to_zllm,
    convert_state_dict_to_zllm,
)

__version__ = "0.5.0"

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
    "apply_rope_shift",
    "compose_kv_pages",
    "compose_kv_pages_to_cache",
    "ODirectPageReader",
    "ODirectPageWriter",
    "ZLLM_MAGIC",
    "ZLLM_ALIGN",
    "ZLLMWriter",
    "ZLLMReader",
    "convert_state_dict_to_zllm",
    "convert_hf_to_zllm",
]
