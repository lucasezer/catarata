"""Sorteio na placa contra a distribuicao exata, pela biblioteca. Uso: python testa_sorteio.py <uuid da placa> [pasta dos pesos] [pasta do tokenizador]"""
import ctypes, os, sys, numpy as np
B = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); PES = sys.argv[2] if len(sys.argv) > 2 else B + "/pesos/catarata-q4"; MOD = sys.argv[3] if len(sys.argv) > 3 else B + "/modelo"
d = ctypes.CDLL(B + "/motor/catarata.dll"); I = ctypes.c_int; F = ctypes.c_float; d.cm_abre.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_longlong, ctypes.c_char_p, ctypes.c_double]; d.cm_comeca.argtypes = [F, F, I, F, ctypes.c_uint]
d.cm_abre(PES.encode(), b"oito", 8192, sys.argv[1].encode(), 2.0)
from tokenizers import Tokenizer
T = Tokenizer.from_file(MOD + "/tokenizer.json"); ids = T.encode("Minha comida favorita é", add_special_tokens=False).ids; n = len(ids); a = (I * n)(*ids); b = (I * 64)()
def uma(t, p, k, m, s):
    d.cm_prompt(a, n)
    while d.cm_le() < n - 1: pass
    d.cm_comeca(t, p, k, m, s); d.cm_gera(b, 1, 4); r = b[0]; d.cm_fim(1); return r
import time
def pronto():
    d.cm_prompt(a, n)
    while d.cm_le() < n - 1: pass
pronto(); v = np.empty(131072, np.float32); d.cm_logits(v.ctypes.data_as(ctypes.POINTER(F))); v = v.astype(np.float64); N = 600; t0 = time.time(); uma(1, 1, 0, 0, 5); print("base", n, f"{time.time() - t0:.3f} s", flush=True)
for q_ in range(3):
    x = [time.time()]; d.cm_prompt(a, n); x.append(time.time()); d.cm_le(); x.append(time.time()); d.cm_comeca(1, 1, 0, 0, 7); x.append(time.time()); d.cm_gera(b, 1, 4); x.append(time.time()); d.cm_fim(1); x.append(time.time()); print("ms: prompt, le, comeca, gera, fim", [round((j - i) * 1e3, 1) for i, j in zip(x, x[1:])], flush=True)
for nome, (t, p, k, m) in {"temp 1": (1, 1, 0, 0), "temp 0,7 top-p 0,8": (.7, .8, 0, 0), "top-k 5": (1, 1, 5, 0), "min-p 0,1": (1, 1, 0, .1)}.items():
    q = np.exp((v - v.max()) / t); q /= q.sum(); o = np.argsort(-q); ac = np.cumsum(q[o]); fica = np.ones(len(q), bool)
    if p < 1: fica[o[np.searchsorted(ac, p) + 1:]] = False
    if k: fica[o[k:]] = False
    if m: fica &= q >= m * q.max()
    e = np.where(fica, q, 0); e /= e.sum(); c = np.zeros(131072)
    for s_ in range(N): c[uma(t, p, k, m, s_ * 7919 + 13)] += 1
    g = e * N >= 8; qui = float(((c[g] - e[g] * N) ** 2 / (e[g] * N)).sum()); gl = int(g.sum()) - (1 if g.sum() == fica.sum() else 0); fora = int(c[~fica].sum())
    print(f"{nome}: qui-quadrado {qui:.1f} para {gl} graus (ruim acima de {gl + 3.5 * (2 * max(gl, 1)) ** .5:.0f}) | tokens permitidos {int(fica.sum())}, saíram {int((c > 0).sum())}, fora do corte {fora} |", [(T.decode([int(i)]), int(c[i]), round(e[i] * N)) for i in o[:4]], flush=True)
print(f"{(time.time() - t0) / N / 4 * 1e3:.1f} ms por sorteio")
