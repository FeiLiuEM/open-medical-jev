"""Minimal GGUF metadata reader: extract the tokenizer vocabulary from the
Qwen4 GGUF file that BigRabbit serves, so token IDs are exact (no guessing).

GGUF spec: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
We only need the metadata KV store (tokenizer.ggml.* keys), not tensors.
"""
import struct
import sys

# GGUF value types
T_UINT8, T_INT8, T_UINT16, T_INT16, T_UINT32, T_INT32, T_FLOAT32 = 0, 1, 2, 3, 4, 5, 6
T_BOOL, T_STRING, T_ARRAY = 7, 8, 9
T_UINT64, T_INT64, T_FLOAT64 = 10, 11, 12


class Reader:
    def __init__(self, f):
        self.f = f

    def read(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise EOFError(f"expected {n} bytes, got {len(b)}")
        return b

    def u8(self):
        return struct.unpack("<B", self.read(1))[0]

    def u16(self):
        return struct.unpack("<H", self.read(2))[0]

    def u32(self):
        return struct.unpack("<I", self.read(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.read(8))[0]

    def i32(self):
        return struct.unpack("<i", self.read(4))[0]

    def i64(self):
        return struct.unpack("<q", self.read(8))[0]

    def f32(self):
        return struct.unpack("<f", self.read(4))[0]

    def string(self):
        n = self.u64()
        return self.read(n).decode("utf-8", errors="replace")


def read_value(r, t):
    if t == T_UINT8:
        return r.u8()
    if t == T_INT8:
        return struct.unpack("<b", r.read(1))[0]
    if t == T_UINT16:
        return r.u16()
    if t == T_INT16:
        return struct.unpack("<h", r.read(2))[0]
    if t == T_UINT32:
        return r.u32()
    if t == T_INT32:
        return r.i32()
    if t == T_UINT64:
        return r.u64()
    if t == T_INT64:
        return r.i64()
    if t == T_FLOAT32:
        return r.f32()
    if t == T_BOOL:
        return bool(r.u8())
    if t == T_STRING:
        return r.string()
    if t == T_ARRAY:
        et = r.u32()
        n = r.u64()
        # Only materialize arrays we care about; for huge arrays (tokens list
        # is ~150k strings) we still read them all but only for the tokens key.
        return [read_value(r, et) for _ in range(n)]
    raise ValueError(f"unknown value type {t}")


def parse_metadata(path, want_keys):
    """Yield (key, value) for metadata KV pairs whose key is in want_keys."""
    with open(path, "rb") as fh:
        r = Reader(fh)
        magic = r.read(4)
        if magic != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file (magic={magic!r})")
        version = r.u32()
        tensor_count = r.u64()
        kv_count = r.u64()
        out = {}
        for _ in range(kv_count):
            key = r.string()
            vtype = r.u32()
            if key in want_keys:
                out[key] = read_value(r, vtype)
            else:
                skip_value(r, vtype)
        return version, tensor_count, kv_count, out


def skip_value(r, t):
    if t in (T_UINT8, T_BOOL):
        r.read(1)
    elif t == T_INT8:
        r.read(1)
    elif t in (T_UINT16, T_INT16):
        r.read(2)
    elif t in (T_UINT32, T_INT32, T_FLOAT32):
        r.read(4)
    elif t in (T_UINT64, T_INT64, T_FLOAT64):
        r.read(8)
    elif t == T_STRING:
        r.read(r.u64())
    elif t == T_ARRAY:
        et = r.u32()
        n = r.u64()
        for _ in range(n):
            skip_value(r, et)
    else:
        raise ValueError(f"unknown value type {t}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(f"usage: {sys.argv[0]} <path-to-qwen4-gguf>", file=sys.stderr)
        sys.exit(2)
    path = sys.argv[1]
    want = {"tokenizer.ggml.model", "general.architecture",
            "tokenizer.ggml.pre", "general.name",
            "tokenizer.ggml.add_bos_token", "tokenizer.ggml.add_eos_token"}
    version, tc, kvc, meta = parse_metadata(path, want)
    print(f"file={path}")
    print(f"gguf_version={version} tensors={tc} kv_count={kvc}")
    for k, v in meta.items():
        print(f"  {k} = {v!r}")
