"""importancia.bin (saida do motor na variante 'original') -> importancia.safetensors (F32, media 1 por matriz). Especialistas pouco usados sao misturados com a media da camada.
Uso: importancia.py <importancia.bin> <saida.safetensors> <tokens>"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from st import grava
ORD = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"; b = np.fromfile(sys.argv[1], np.float32).astype(np.float64); N = int(sys.argv[3]); o = 0; t = {}
def pega(*f):
    global o
    n = int(np.prod(f)); v = b[o:o + n].reshape(f); o += n; assert np.isfinite(v).all(); return v
def norm(v): v = v / v.mean(-1, keepdims=True); v = v + 0.02; return ("F32", (v / v.mean(-1, keepdims=True)).astype(np.float32))
for i, c in enumerate(ORD):
    l = f"{i:02d}."
    if c == "E":
        for nome, K in (("eu", 2688), ("ed", 1856)):
            v = pega(128, K); tot = v.sum(-1, keepdims=True); geral = v.sum(0) / v.sum(); ne = tot / tot.sum() * N * 6; peso = ne / (ne + 96); t[l + nome] = norm(peso * v / np.maximum(tot, 1e-30) + (1 - peso) * geral)
            if i in (1, 27, 51): print(i, nome, "tokens por especialista (min, mediana, max):", ne.min().round(1), np.median(ne).round(1), ne.max().round(1), "coluna mais forte / media:", (t[l + nome][1].max(-1)).max().round(1))
        t[l + "su"] = norm(pega(2688)); t[l + "sd"] = norm(pega(3712))
    else: t[l + ("in" if c == "M" else "qkv")] = norm(pega(2688)); t[l + ("out" if c == "M" else "o")] = norm(pega(4096))
assert o == len(b), (o, len(b)); t["head"] = ("F32", np.ones(2688, np.float32)); grava(sys.argv[2], t, dict(formato="casc1-importancia", tokens=N)); print("ok", len(t))
