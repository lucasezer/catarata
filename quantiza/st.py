"""Leitura e escrita de safetensors sem dependencias alem do numpy."""
import json, struct, os, numpy as np
TIPO = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16, "U8": np.uint8, "I8": np.int8, "I32": np.int32, "I64": np.int64}
class Pasta:
    def __init__(s, pasta):
        s.t = {}
        for a in sorted(os.listdir(pasta)):
            if a.endswith(".safetensors"):
                p = os.path.join(pasta, a)
                with open(p, "rb") as f: n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n))
                for k, v in h.items():
                    if k != "__metadata__": s.t[k] = (p, 8 + n + v["data_offsets"][0], v["data_offsets"][1] - v["data_offsets"][0], v["dtype"], v["shape"])
    def cru(s, k):
        p, o, n, d, sh = s.t[k]
        with open(p, "rb", buffering=0) as f:
            f.seek(o); b = bytearray(n); m = memoryview(b); i = 0
            while i < n:
                r = f.readinto(m[i:i + (1 << 26)]); assert r; i += r
        return np.frombuffer(b, TIPO[d]).reshape(sh)
    def f32(s, k):
        a = s.cru(k); return (a.astype(np.uint32) << 16).view(np.float32) if s.t[k][3] == "BF16" else a.astype(np.float32)
def grava(p, tens, meta):     # tens: {nome: (dtype, array)}
    h = {"__metadata__": {k: str(v) for k, v in meta.items()}}; o = 0
    for k, (d, a) in tens.items(): h[k] = {"dtype": d, "shape": list(a.shape), "data_offsets": [o, o + a.nbytes]}; o += a.nbytes
    j = json.dumps(h, separators=(",", ":")).encode(); j += b" " * (-len(j) % 64 + 56)
    with open(p + ".parte", "wb") as f:
        f.write(struct.pack("<Q", len(j))); f.write(j)
        for d, a in tens.values(): f.write(memoryview(np.ascontiguousarray(a)).cast("B"))
    os.replace(p + ".parte", p)
