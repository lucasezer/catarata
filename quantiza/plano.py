#!/usr/bin/env python3
"""Cria os arquivos casc1 (cabecalho + tamanho) e o plano que o quant.exe executa.
Uso: python3 -I plano.py <pasta_saida> <plano.txt> [--importancia arq] [--camadas 0,1,12] [--sem-globais]"""
import sys, os, json, struct, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comum import *
ap = argparse.ArgumentParser(); ap.add_argument("saida"); ap.add_argument("plano")
ap.add_argument("--importancia"); ap.add_argument("--camadas"); ap.add_argument("--sem-globais", action="store_true")
a = ap.parse_args()
ORIG = os.path.join(BASE, "original-bf16")
o = modelo(ORIG)
cfg = json.load(open(os.path.join(ORIG, "config.json")))
try: repo, rev = open(os.path.join(ORIG, "REVISAO.txt")).read().split()
except FileNotFoundError:   # so em teste parcial, com o download em andamento
    assert a.camadas is not None
    repo, rev = "nvidia/Nemotron-Labs-Cascade-3-30B-A3B", "382ac0c782af4bf77e1648df08cbfd219b99dcf1"
padrao = cfg["hybrid_override_pattern"]; assert len(padrao) == 52
camadas = list(range(52)) if a.camadas is None else [int(x) for x in a.camadas.split(",")]
imp = cabecalho(a.importancia)[0] if a.importancia else {}
def win(p):   # caminho para o quant.exe, tambem quando este script roda no WSL
    p = os.path.abspath(p).replace("\\", "/"); return f"{p[5].upper()}:{p[6:]}" if p.startswith("/mnt/") and p[6:7] == "/" else p
metodo = "escala por grupo: busca 256 candidatos x 2 polaridades + minimos quadrados alternados, erro com escala F16" + (", ponderado pela importancia por coluna (piso 1e-6)" if a.importancia else "")
def n_elem(s):
    r = 1
    for x in s: r *= x
    return r
TAM = {"F32": 4, "BF16": 2, "F16": 2, "U8": 1, "I8": 1}

class Arq:
    def __init__(s, nome): s.nome = nome; s.t = []; s.off = 0
    def novo(s, nome, dtype, shape):
        nb = n_elem(shape) * TAM[dtype]; s.t.append((nome, dtype, shape, s.off, nb)); s.off += (nb + 7) // 8 * 8; return nome
    def cria(s, variante):
        h = {"__metadata__": {"formato": "casc1", "origem": f"{repo}@{rev}", "variante": variante, "metodo": metodo}}
        for nome, d, sh, off, nb in s.t: h[nome] = {"dtype": d, "shape": sh, "data_offsets": [off, off + nb]}
        # safetensors nao admite buracos: os tamanhos ja sao multiplos de 8
        assert all(nb % 8 == 0 for *_, nb in s.t)
        j = json.dumps(h, separators=(",", ":")).encode(); j += b" " * ((-(8 + len(j))) % 64)
        s.base = 8 + len(j); s.caminho = os.path.join(a.saida, s.nome)
        with open(s.caminho, "wb") as f:
            f.write(struct.pack("<Q", len(j)) + j); f.truncate(s.base + s.off)
        s.pos = {nome: s.base + off for nome, d, sh, off, nb in s.t}

arqs = {}; linhas = []   # linhas sao funcoes: os offsets so existem depois de criar os arquivos
def arq(n): return arqs.setdefault(n, Arq(n))
densos = {v: arq(f"denso-{v}.safetensors") for v in ("misto", "oito")}

def copia(orig, dtype, destinos, shape=None):
    t = o[orig]; shape = shape or t["shape"]; assert n_elem(shape) == n_elem(t["shape"])
    for ar, nome in destinos: ar.novo(nome, dtype, shape)
    linhas.append(lambda: f"C {t['dtype']} {dtype} {n_elem(shape)} {win(t['arq'])} {t['pos']} {len(destinos)} " + " ".join(f"{win(ar.caminho)} {ar.pos[nome]}" for ar, nome in destinos))

def quant(orig, bits, destinos, desl=0, impn=None, impi=0):
    """destinos: [(Arq, nome, desl_em_linhas)], os tensores ja declarados."""
    t = o[orig]; N, K = t["shape"]; assert K % 64 == 0
    def linha():
        fi, io = "-", 0
        if impn is not None and impn in imp:
            v = imp[impn]; assert v["dtype"] == "F32" and v["shape"][-1] == K, impn
            fi, io = win(v["arq"]), v["pos"] + impi * K * 4
        elif a.importancia: raise SystemExit("falta importancia de " + str(impn))
        return f"Q {bits} {N} {K} {t['dtype']} {win(t['arq'])} {t['pos']} {fi} {io} {len(destinos)} " + " ".join(
            f"{win(ar.caminho)} {ar.pos[n + '.q'] + r * K * bits // 8} {win(ar.caminho)} {ar.pos[n + '.s'] + r * (K // 64) * 2}" for ar, n, r in destinos)
    linhas.append(linha)

def declara(ar, nome, bits, shape):
    *pre, N, K = shape
    ar.novo(nome + ".q", "U8" if bits == 4 else "I8", pre + [N, K * bits // 8])
    ar.novo(nome + ".s", "F16", pre + [N, K // 64])

def matriz(orig, nome, shape, bits_por_var, impn):
    assert o[orig]["shape"] == shape, (orig, o[orig]["shape"])
    for v, b in bits_por_var.items(): declara(densos[v], nome, b, shape)
    for b in sorted(set(bits_por_var.values())):
        quant(orig, b, [(densos[v], nome, 0) for v, x in bits_por_var.items() if x == b], impn=impn)

ambos = lambda: [(densos["misto"], None), (densos["oito"], None)]
def cp(orig, dtype, nome, shape=None): copia(orig, dtype, [(d, nome) for d in densos.values()], shape)
oito = {"misto": 8, "oito": 8}; var = {"misto": 4, "oito": 8}

if not a.sem_globais:
    assert o["backbone.embeddings.weight"]["dtype"] == "BF16"
    cp("backbone.embeddings.weight", "BF16", "emb", [131072, 2688])
    cp("backbone.norm_f.weight", "F32", "fn", [2688])
    matriz("lm_head.weight", "head", [131072, 2688], oito, "head")

usados = set()
for i in camadas:
    p = f"backbone.layers.{i}."; m = p + "mixer."; L = f"{i:02d}."; tp = padrao[i]
    cp(p + "norm.weight", "F32", L + "norm", [2688])
    if tp == "M":
        matriz(m + "in_proj.weight", L + "in", [10304, 2688], oito, L + "in")
        matriz(m + "out_proj.weight", L + "out", [2688, 4096], oito, L + "out")
        cp(m + "conv1d.weight", "F32", L + "cw", [6144, 4])
        cp(m + "conv1d.bias", "F32", L + "cb", [6144])
        cp(m + "dt_bias", "F32", L + "dtb", [64]); cp(m + "A_log", "F32", L + "alog", [64])
        cp(m + "D", "F32", L + "D", [64]); cp(m + "norm.weight", "F32", L + "gn", [4096])
    elif tp == "E":
        cp(m + "gate.weight", "F16", L + "rt", [128, 2688])
        cp(m + "gate.e_score_correction_bias", "F32", L + "bias", [128])
        matriz(m + "shared_experts.up_proj.weight", L + "su", [3712, 2688], var, L + "su")
        matriz(m + "shared_experts.down_proj.weight", L + "sd", [2688, 3712], var, L + "sd")
        e = arq(f"especialistas-{i:02d}.safetensors")
        declara(e, "eu", 4, [128, 1856, 2688]); declara(e, "ed", 4, [128, 2688, 1856])
        for x in range(128):
            for curto, longo, N in (("eu", "up_proj", 1856), ("ed", "down_proj", 2688)):
                orig = f"{m}experts.{x}.{longo}.weight"
                assert o[orig]["shape"] == [N, 2688 if curto == "eu" else 1856]
                quant(orig, 4, [(e, curto, x * N)], impn=L + curto, impi=x)
    else:
        assert tp == "*"
        for v, b in var.items():
            declara(densos[v], L + "qkv", b, [4608, 2688]); declara(densos[v], L + "o", b, [2688, 4096])
        base = 0
        for nm, N in (("q_proj", 4096), ("k_proj", 256), ("v_proj", 256)):
            orig = f"{m}{nm}.weight"; assert o[orig]["shape"] == [N, 2688]
            for v, b in var.items(): quant(orig, b, [(densos[v], L + "qkv", base)], impn=L + "qkv")
            base += N
        orig = m + "o_proj.weight"; assert o[orig]["shape"] == [2688, 4096]
        for v, b in var.items(): quant(orig, b, [(densos[v], L + "o", 0)], impn=L + "o")

# nada do original pode sobrar quando se faz tudo
os.makedirs(a.saida, exist_ok=True)
for n, ar in arqs.items():
    ar.cria(n.split("-")[1].split(".")[0] if n.startswith("denso") else "especialistas")
with open(a.plano, "w") as f:
    for l in linhas: f.write(l() + "\n")
print(len(linhas), "linhas;", len(arqs), "arquivos;", round(sum(x.base + x.off for x in arqs.values()) / 1e9, 3), "GB")
