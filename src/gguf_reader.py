"""Zero-copy `mmap` GGUF v3 binary parser & vectorized NumPy dequantizer.

Supports the exact GGML tensor types present in Qwen 3.5 9B & Gemma 4 E4B:
- F32  (type 0)
- Q4_K (type 12, 144 bytes / 256 weights)
- Q6_K (type 14, 210 bytes / 256 weights)
- BF16 (type 30, 2 bytes / weight)

Reads directly from `~/.ollama/models/blobs/sha256-...` without loading 6 GB into RAM.
"""

from __future__ import annotations

import json
import mmap
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

GGML_TYPE_NAMES = {
    0: "F32",
    1: "F16",
    8: "Q8_0",
    12: "Q4_K",
    14: "Q6_K",
    30: "BF16",
}

# (block_elements, block_bytes)
GGML_BLOCK_SPEC = {
    0: (1, 4),
    1: (1, 2),
    8: (32, 34),
    12: (256, 144),
    14: (256, 210),
    30: (1, 2),
}


@dataclass
class TensorInfo:
    name: str
    dims: tuple[int, ...]  # GGML order: (ne0, ne1, ...) -> C shape is reversed: (..., ne1, ne0)
    ggml_type: int
    offset: int  # relative to tensor data section start

    @property
    def type_name(self) -> str:
        return GGML_TYPE_NAMES.get(self.ggml_type, f"T{self.ggml_type}")

    @property
    def n_elements(self) -> int:
        p = 1
        for d in self.dims:
            p *= d
        return p

    @property
    def n_bytes(self) -> int:
        blk_elems, blk_bytes = GGML_BLOCK_SPEC[self.ggml_type]
        return (self.n_elements // blk_elems) * blk_bytes

    @property
    def numpy_shape(self) -> tuple[int, ...]:
        return tuple(reversed(self.dims))


def dequantize_q4_k(raw: memoryview | bytes | np.ndarray) -> np.ndarray:
    """Vectorized NumPy dequantization of GGML `block_q4_K` (144 B -> 256 float32)."""
    buf = np.frombuffer(raw, dtype=np.uint8)
    n_blocks = buf.size // 144
    blocks = buf.reshape(n_blocks, 144)

    d = blocks[:, 0:2].copy().view(np.float16)[:, 0].astype(np.float32)
    dmin = blocks[:, 2:4].copy().view(np.float16)[:, 0].astype(np.float32)
    sc_raw = blocks[:, 4:16]  # (B, 12)
    qs = blocks[:, 16:144]    # (B, 128)

    sc = np.empty((n_blocks, 8), dtype=np.float32)
    mn = np.empty((n_blocks, 8), dtype=np.float32)

    sc[:, 0:4] = sc_raw[:, 0:4] & 63
    mn[:, 0:4] = sc_raw[:, 4:8] & 63
    sc[:, 4:8] = (sc_raw[:, 8:12] & 0x0F) | ((sc_raw[:, 0:4] >> 6) << 4)
    mn[:, 4:8] = (sc_raw[:, 8:12] >> 4) | ((sc_raw[:, 4:8] >> 6) << 4)

    out = np.empty((n_blocks, 8, 32), dtype=np.float32)
    for c in range(4):
        q_chunk = qs[:, 32 * c : 32 * (c + 1)]
        s0 = (d * sc[:, 2 * c])[:, None]
        m0 = (dmin * mn[:, 2 * c])[:, None]
        s1 = (d * sc[:, 2 * c + 1])[:, None]
        m1 = (dmin * mn[:, 2 * c + 1])[:, None]
        out[:, 2 * c, :] = (q_chunk & 0x0F).astype(np.float32) * s0 - m0
        out[:, 2 * c + 1, :] = (q_chunk >> 4).astype(np.float32) * s1 - m1

    return out.reshape(-1)


def dequantize_q6_k(raw: memoryview | bytes | np.ndarray) -> np.ndarray:
    """Vectorized NumPy dequantization of GGML `block_q6_K` (210 B -> 256 float32)."""
    buf = np.frombuffer(raw, dtype=np.uint8)
    n_blocks = buf.size // 210
    blocks = buf.reshape(n_blocks, 210)

    ql = blocks[:, 0:128]
    qh = blocks[:, 128:192]
    scales = blocks[:, 192:208].view(np.int8).astype(np.float32)  # (B, 16)
    d = blocks[:, 208:210].copy().view(np.float16)[:, 0].astype(np.float32)[:, None]

    out = np.empty((n_blocks, 256), dtype=np.float32)
    for n in range(2):
        ql_h = ql[:, 64 * n : 64 * (n + 1)]
        qh_h = qh[:, 32 * n : 32 * (n + 1)]
        sc_h = scales[:, 8 * n : 8 * (n + 1)]  # (B, 8), each covers 16 elems

        q1 = ((ql_h[:, 0:32] & 0x0F) | (((qh_h >> 0) & 3) << 4)).astype(np.float32) - 32.0
        q2 = ((ql_h[:, 32:64] & 0x0F) | (((qh_h >> 2) & 3) << 4)).astype(np.float32) - 32.0
        q3 = ((ql_h[:, 0:32] >> 4) | (((qh_h >> 4) & 3) << 4)).astype(np.float32) - 32.0
        q4 = ((ql_h[:, 32:64] >> 4) | (((qh_h >> 6) & 3) << 4)).astype(np.float32) - 32.0

        base = 128 * n
        out[:, base + 0 : base + 16] = d * sc_h[:, 0:1] * q1[:, 0:16]
        out[:, base + 16 : base + 32] = d * sc_h[:, 1:2] * q1[:, 16:32]
        out[:, base + 32 : base + 48] = d * sc_h[:, 2:3] * q2[:, 0:16]
        out[:, base + 48 : base + 64] = d * sc_h[:, 3:4] * q2[:, 16:32]
        out[:, base + 64 : base + 80] = d * sc_h[:, 4:5] * q3[:, 0:16]
        out[:, base + 80 : base + 96] = d * sc_h[:, 5:6] * q3[:, 16:32]
        out[:, base + 96 : base + 112] = d * sc_h[:, 6:7] * q4[:, 0:16]
        out[:, base + 112 : base + 128] = d * sc_h[:, 7:8] * q4[:, 16:32]

    return out.reshape(-1)


def dequantize_buffer(raw: memoryview | bytes, ggml_type: int) -> np.ndarray:
    if ggml_type == 0:  # F32
        return np.frombuffer(raw, dtype=np.float32).copy()
    if ggml_type == 1:  # F16
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    if ggml_type == 30:  # BF16
        u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
        return (u16 << 16).view(np.float32)
    if ggml_type == 12:  # Q4_K
        return dequantize_q4_k(raw)
    if ggml_type == 14:  # Q6_K
        return dequantize_q6_k(raw)
    raise NotImplementedError(f"Unsupported ggml_type={ggml_type}")


class GGUFModel:
    """Memory-mapped GGUF v3 reader with selective row/tensor dequantization."""

    def __init__(self, path: Path, load_vocab: bool = True) -> None:
        self.path = path
        self._file = path.open("rb")
        self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        self.kv: dict[str, Any] = {}
        self.vocab: list[str] = []
        self.tensors: dict[str, TensorInfo] = {}
        self.data_offset: int = 0
        self._parse_header(load_vocab=load_vocab)

    def close(self) -> None:
        self._mm.close()
        self._file.close()

    def __enter__(self) -> GGUFModel:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _parse_header(self, load_vocab: bool) -> None:
        f = self._file
        f.seek(0)
        magic, version, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {magic!r}")
        self.version = version

        def read_str() -> str:
            ln = struct.unpack("<Q", f.read(8))[0]
            return f.read(ln).decode("utf-8", errors="replace")

        def read_val(vtype: int, key: str = "") -> Any:
            if vtype == 0: return struct.unpack("<B", f.read(1))[0]
            if vtype == 1: return struct.unpack("<b", f.read(1))[0]
            if vtype == 2: return struct.unpack("<H", f.read(2))[0]
            if vtype == 3: return struct.unpack("<h", f.read(2))[0]
            if vtype == 4: return struct.unpack("<I", f.read(4))[0]
            if vtype == 5: return struct.unpack("<i", f.read(4))[0]
            if vtype == 6: return struct.unpack("<f", f.read(4))[0]
            if vtype == 7: return struct.unpack("<?", f.read(1))[0]
            if vtype == 8: return read_str()
            if vtype == 10: return struct.unpack("<Q", f.read(8))[0]
            if vtype == 11: return struct.unpack("<q", f.read(8))[0]
            if vtype == 12: return struct.unpack("<d", f.read(8))[0]
            if vtype == 9:
                atype, alen = struct.unpack("<IQ", f.read(12))
                if key == "tokenizer.ggml.tokens" and load_vocab and atype == 8:
                    return [read_str() for _ in range(alen)]
                if alen > 64:
                    fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
                    if atype in fixed:
                        f.seek(fixed[atype] * alen, 1)
                    else:
                        for _ in range(alen):
                            read_val(atype)
                    return f"<array[{alen}]>"
                return [read_val(atype) for _ in range(alen)]
            raise ValueError(f"Unknown GGUF vtype={vtype}")

        for _ in range(n_kv):
            k = read_str()
            vt = struct.unpack("<I", f.read(4))[0]
            val = read_val(vt, key=k)
            if k == "tokenizer.ggml.tokens" and isinstance(val, list):
                self.vocab = val
            else:
                self.kv[k] = val

        for _ in range(n_tensors):
            name = read_str()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = tuple(struct.unpack("<Q", f.read(8))[0] for _ in range(nd))
            tt, off = struct.unpack("<IQ", f.read(12))
            self.tensors[name] = TensorInfo(name=name, dims=dims, ggml_type=tt, offset=off)

        align = int(self.kv.get("general.alignment", 32))
        pos = f.tell()
        self.data_offset = ((pos + align - 1) // align) * align

    def get_tensor(self, name: str) -> np.ndarray:
        """Dequantize a full tensor into float32 with shape `(..., ne1, ne0)`."""
        info = self.tensors[name]
        start = self.data_offset + info.offset
        mv = memoryview(self._mm)[start : start + info.n_bytes]
        arr = dequantize_buffer(mv, info.ggml_type)
        return arr.reshape(info.numpy_shape)

    def get_rows(self, name: str, row_indices: list[int] | np.ndarray) -> np.ndarray:
        """Dequantize ONLY specific rows of a 2D tensor `(n_rows, ne0)` via mmap."""
        info = self.tensors[name]
        if len(info.dims) != 2:
            raise ValueError(f"get_rows requires 2D tensor, got {info.dims}")
        ne0, ne1 = info.dims
        blk_elems, blk_bytes = GGML_BLOCK_SPEC[info.ggml_type]
        row_bytes = (ne0 // blk_elems) * blk_bytes
        out = np.empty((len(row_indices), ne0), dtype=np.float32)
        mv = memoryview(self._mm)
        base = self.data_offset + info.offset
        for i, r in enumerate(row_indices):
            if r < 0 or r >= ne1:
                raise IndexError(f"Row {r} out of bounds for {ne1}")
            s = base + int(r) * row_bytes
            out[i] = dequantize_buffer(mv[s : s + row_bytes], info.ggml_type)
        return out


def resolve_ollama_gguf(repo_name: str, tag: str) -> Path:
    """Locate the raw `.gguf` blob inside `~/.ollama/models` for `<repo_name>:<tag>`."""
    base = Path.home() / ".ollama" / "models"
    mf = base / "manifests" / "registry.ollama.ai" / "library" / repo_name / tag
    data = json.loads(mf.read_text(encoding="utf-8"))
    layer = next(l for l in data["layers"] if "model" in l["mediaType"])
    return base / "blobs" / layer["digest"].replace(":", "-")
