"""Conversa longa, depois a mesma mais curta com resposta, depois a longa de novo: os logits precisam ser iguais aos de uma leitura limpa.
Uso: python testa_retomada.py <uuid da placa> [pasta dos pesos] [pasta do tokenizador]"""
import ctypes, os, sys, numpy as np
from tokenizers import Tokenizer
B = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); PES = sys.argv[2] if len(sys.argv) > 2 else B + "/pesos/catarata-q4"; MOD = sys.argv[3] if len(sys.argv) > 3 else B + "/modelo"
d = ctypes.CDLL(B + "/motor/catarata.dll"); I = ctypes.c_int; F = ctypes.c_float; d.cm_abre.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_longlong, ctypes.c_char_p, ctypes.c_double]; d.cm_comeca.argtypes = [F, F, I, F, ctypes.c_uint]
d.cm_abre(PES.encode(), b"oito", 16384, sys.argv[1].encode(), 2.0)
txt = "".join(open(f"{B}/{f}", encoding="utf-8").read() for f in ("README.md", "LEIAME.md")); ids = Tokenizer.from_file(MOD + "/tokenizer.json").encode(txt * 3, add_special_tokens=False).ids[:3001]; b = (I * 64)(); ruins = 0


def le(x):
    r = d.cm_prompt((I * len(x))(*x), len(x))
    while d.cm_le() < len(x) - 1: pass
    return r


def logits():
    v = np.empty(131072, np.float32); d.cm_logits(v.ctypes.data_as(ctypes.POINTER(F))); return v


def responde(n):
    d.cm_comeca(0, 1, 0, 0, 1); g = 0
    while g < n: g += d.cm_gera(b, 16, n - g)
    d.cm_fim(n)


outra = [ids[0] ^ 1] + ids[1:40]
for n in (1001, 2049, 3001):
    x = ids[:n]; le(outra); le(x); limpo = logits(); le(outra); le(x); le(x[:-1]); responde(40); r = le(x); dif = float(np.abs(limpo - logits()).max()); bom = dif == 0 and r > n - 64; ruins += not bom
    print("ok   " if bom else "RUIM ", f"{n} tokens: retomou em {r}, maior diferença {dif:.4f}", flush=True)
print("RUINS:", ruins); sys.exit(ruins > 0)
