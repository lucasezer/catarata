#!/usr/bin/env python3
"""Converte para casc1 uma versao do Cascade 3 ja quantizada em 4 bits no formato compressed-tensors (W4A16, simetrica, grupos de 64), a do vLLM.
Os pesos de 4 bits passam sem perda; o que a origem guarda inteiro (in/out do Mamba e saida) vira 8 bits. GGUF e outros agrupamentos nao servem.
Uso: python converte.py <pasta baixada com baixa.py> <pasta de saida>"""
import json, os, sys, numpy as np
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from st import Pasta, grava
if len(sys.argv) != 3: sys.exit(__doc__)
ent, sai = sys.argv[1:]; cfg = json.load(open(os.path.join(ent, "config.json"), encoding="utf-8")); q = cfg.get("quantization_config") or {}
ORD = cfg.get("hybrid_override_pattern", ""); pesos = [g.get("weights") or {} for g in (q.get("config_groups") or {}).values()]
if ORD != "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME": sys.exit("este modelo nao e o Cascade 3 30B-A3B")
if q.get("quant_method") != "compressed-tensors" or q.get("format") != "pack-quantized" or not pesos or any((w.get("num_bits"), w.get("group_size"), w.get("symmetric"), w.get("type")) != (4, 64, True, "int") for w in pesos):
    sys.exit("so sei converter compressed-tensors pack-quantized: inteiro de 4 bits, simetrico, grupos de 64")
P = Pasta(ent); os.makedirs(sai, exist_ok=True); rev = os.path.join(ent, "REVISAO.txt")
meta = dict(formato="casc1", origem="@".join(open(rev).read().split()) if os.path.exists(rev) else "desconhecida", metodo="4 bits da origem; 8 bits pelo maximo do grupo")


def le4(n):
    """(bytes da origem [N, K/8, 4], escalas F16). Cada int32 tem 8 codigos de 0 a 15, do bit baixo para o alto."""
    N, K = map(int, P.cru(n + ".weight_shape")); e = P.f32(n + ".weight_scale").reshape(N, K // 64); h = e.astype(np.float16)
    if not np.isfinite(h).all(): sys.exit(f"escala invalida em {n}")
    h[h == 0] = 6e-8      # grupo quase nulo: a escala some em F16, e 1 no lugar dela estragaria o modelo
    return P.cru(n + ".weight_packed").view(np.uint8).reshape(N, K // 8, 4), h


def q4(n):
    b, h = le4(n); o = np.empty_like(b); o[..., 0] = (b[..., 0] & 15) | (b[..., 2] << 4); o[..., 1] = (b[..., 0] >> 4) | (b[..., 2] & 240)
    o[..., 2] = (b[..., 1] & 15) | (b[..., 3] << 4); o[..., 3] = (b[..., 1] >> 4) | (b[..., 3] & 240); return o.reshape(len(b), -1), h


def q8(n):
    if n + ".weight_packed" in P.t:      # os mesmos valores de 4 bits, guardados em 8
        b, h = le4(n); b = b.reshape(len(b), -1); return (np.stack([b & 15, b >> 4], -1).reshape(len(b), -1).astype(np.int8) - 8).astype(np.int8), h
    w = P.f32(n + ".weight"); N, K = w.shape; w = w.reshape(N, K // 64, 64); s = (np.abs(w).max(-1) / 127).astype(np.float16); s[s == 0] = 1
    return np.clip(np.rint(w / s.astype(np.float32)[..., None]), -127, 127).astype(np.int8).reshape(N, K), s


def especialistas(i):
    t = {}
    for nome, d in (("eu", "up_proj"), ("ed", "down_proj")):
        r = [q4(f"backbone.layers.{i}.mixer.experts.{e}.{d}") for e in range(128)]; t[nome + ".q"] = ("U8", np.stack([x[0] for x in r])); t[nome + ".s"] = ("F16", np.stack([x[1] for x in r]))
    grava(os.path.join(sai, f"especialistas-{i:02d}.safetensors"), t, meta); print("especialistas", i, flush=True)


def denso():
    t = {}; F = lambda n: ("F32", P.f32(n))
    def par(n, *ms): r = [q8(m) for m in ms]; t[n + ".q"] = ("I8", np.concatenate([x[0] for x in r])); t[n + ".s"] = ("F16", np.concatenate([x[1] for x in r]))
    for i, c in enumerate(ORD):
        b = f"backbone.layers.{i}."; m = b + "mixer."; l = f"{i:02d}."; t[l + "norm"] = F(b + "norm.weight")
        if c == "M":
            par(l + "in", m + "in_proj"); par(l + "out", m + "out_proj"); t[l + "cw"] = ("F32", P.f32(m + "conv1d.weight").reshape(6144, 4))
            for a, n in (("cb", "conv1d.bias"), ("dtb", "dt_bias"), ("alog", "A_log"), ("D", "D"), ("gn", "norm.weight")): t[l + a] = F(m + n)
        elif c == "E":
            t[l + "rt"] = ("F16", P.f32(m + "gate.weight").astype(np.float16)); t[l + "bias"] = F(m + "gate.e_score_correction_bias"); par(l + "su", m + "shared_experts.up_proj"); par(l + "sd", m + "shared_experts.down_proj")
        else: par(l + "qkv", *(m + x + "_proj" for x in "qkv")); par(l + "o", m + "o_proj")
    if P.t["backbone.embeddings.weight"][3] != "BF16": sys.exit("esperava a tabela de entrada em BF16")
    t["emb"] = ("BF16", P.cru("backbone.embeddings.weight")); t["fn"] = F("backbone.norm_f.weight"); par("head", "lm_head")
    grava(os.path.join(sai, "denso-oito.safetensors"), t, dict(meta, variante="oito")); print("denso", flush=True)


with ThreadPoolExecutor(4) as ex: list(ex.map(especialistas, [i for i, c in enumerate(ORD) if c == "E"]))
denso(); print("PRONTO", sai)
