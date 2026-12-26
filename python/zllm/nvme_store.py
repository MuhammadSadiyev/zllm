"""
64 KiB-aligned NVMe KV-page reader/writer using Linux O_DIRECT.

Bypasses the OS page cache via posix_memalign + libc pread() on Linux filesystems
that support O_DIRECT, with an explicit safe buffered fallback for macOS/Windows
or tmpfs/virtual filesystems where O_DIRECT is unavailable.
"""

from __future__ import annotations

import ctypes
import os
import warnings
from pathlib import Path
from typing import Dict, Tuple

from .kv_codec import PAGE_ALIGN, align_up


class ODirectPageWriter:
    """Appends 64 KiB-aligned KV pages into a single flat backing file and tracks offsets."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._fh = open(self.path, "wb")
        self._offset = 0
        self.index: Dict[str, Dict[str, int]] = {}

    def write_page(self, key: str, aligned_page: bytes, raw_len: int | None = None) -> Tuple[int, int]:
        if len(aligned_page) % PAGE_ALIGN != 0:
            raise ValueError(f"Page length {len(aligned_page)} must be a multiple of {PAGE_ALIGN}")
        off = self._offset
        self._fh.write(aligned_page)
        self._offset += len(aligned_page)
        self.index[key] = {
            "offset": off,
            "aligned_len": len(aligned_page),
            "raw_len": raw_len if raw_len is not None else len(aligned_page),
        }
        return off, len(aligned_page)

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.flush()
            self._fh.close()

    def __enter__(self) -> "ODirectPageWriter":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class ODirectPageReader:
    """
    True Linux O_DIRECT uncached reader using 64 KiB-aligned posix_memalign buffers
    and libc.pread(). Falls back safely to buffered os.pread() when O_DIRECT is
    unsupported (unless `strict_direct=True`).
    """

    def __init__(
        self,
        path: str | Path,
        max_read_bytes: int = 16 * 1024 * 1024,
        strict_direct: bool = False,
    ) -> None:
        self.path = str(path)
        self.max_read_bytes = align_up(max_read_bytes, PAGE_ALIGN)
        self.direct_enabled = False
        self.libc = None
        self.buf_ptr = None
        self.fd = -1

        o_direct = getattr(os, "O_DIRECT", 0)
        if o_direct:
            try:
                self.libc = ctypes.CDLL("libc.so.6", use_errno=True)
                self.libc.posix_memalign.argtypes = [
                    ctypes.POINTER(ctypes.c_void_p),
                    ctypes.c_size_t,
                    ctypes.c_size_t,
                ]
                self.libc.posix_memalign.restype = ctypes.c_int
                self.libc.pread.argtypes = [
                    ctypes.c_int,
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                    ctypes.c_longlong,
                ]
                self.libc.pread.restype = ctypes.c_ssize_t
                self.libc.free.argtypes = [ctypes.c_void_p]

                self.fd = os.open(self.path, os.O_RDONLY | o_direct)
                self.buf_ptr = ctypes.c_void_p()
                rc = self.libc.posix_memalign(ctypes.byref(self.buf_ptr), PAGE_ALIGN, self.max_read_bytes)
                if rc != 0:
                    os.close(self.fd)
                    self.fd = -1
                    raise MemoryError(f"posix_memalign failed with rc={rc}")
                self.direct_enabled = True
            except OSError as exc:
                if strict_direct:
                    raise OSError(
                        f"O_DIRECT failed for {self.path} (strict_direct=True): {exc}"
                    ) from exc
                warnings.warn(
                    f"O_DIRECT unavailable for {self.path} ({exc}); falling back to buffered pread.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self.libc = None
                self.buf_ptr = None
                self.fd = os.open(self.path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
        else:
            if strict_direct:
                raise OSError("os.O_DIRECT is not supported on this platform.")
            self.fd = os.open(self.path, os.O_RDONLY | getattr(os, "O_BINARY", 0))

    def pread_aligned(self, offset: int, aligned_len: int) -> bytes:
        if offset % PAGE_ALIGN != 0:
            raise ValueError(f"offset {offset} must be {PAGE_ALIGN}-byte aligned")
        if aligned_len % PAGE_ALIGN != 0:
            raise ValueError(f"aligned_len {aligned_len} must be {PAGE_ALIGN}-byte aligned")
        if aligned_len > self.max_read_bytes:
            raise ValueError(f"aligned_len {aligned_len} exceeds max_read_bytes {self.max_read_bytes}")

        if self.direct_enabled and self.libc is not None and self.buf_ptr is not None:
            n = self.libc.pread(self.fd, self.buf_ptr, aligned_len, offset)
            if n != aligned_len:
                err = ctypes.get_errno()
                raise OSError(err, f"O_DIRECT pread returned {n} != {aligned_len}: {os.strerror(err)}")
            return ctypes.string_at(self.buf_ptr, aligned_len)

        if hasattr(os, "pread"):
            data = os.pread(self.fd, aligned_len, offset)
        else:
            os.lseek(self.fd, offset, os.SEEK_SET)
            chunks = []
            remaining = aligned_len
            while remaining > 0:
                chunk = os.read(self.fd, remaining)
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            data = b"".join(chunks)
        if len(data) != aligned_len:
            raise OSError(f"Buffered pread returned {len(data)} != {aligned_len}")
        return data

    def close(self) -> None:
        if self.buf_ptr is not None and self.libc is not None:
            self.libc.free(self.buf_ptr)
            self.buf_ptr = None
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1

    def __enter__(self) -> "ODirectPageReader":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
