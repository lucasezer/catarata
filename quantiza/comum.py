# leitura de cabecalho safetensors (JSON puro, sem pickle)
import json, struct, os, glob
BASE = os.environ.get("CATARATA_PESOS") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pesos")
def cabecalho(arq):
    with open(arq, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        assert n < 100_000_000
        h = json.loads(f.read(n))
    meta = h.pop("__metadata__", {})
    for v in h.values():
        v["pos"] = 8 + n + v["data_offsets"][0]
        v["bytes"] = v["data_offsets"][1] - v["data_offsets"][0]
        v["arq"] = arq
    return h, meta
def modelo(pasta):
    t = {}
    for a in sorted(glob.glob(os.path.join(pasta, "*.safetensors"))):
        h, _ = cabecalho(a)
        assert not (set(h) & set(t))
        t.update(h)
    return t
