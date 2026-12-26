#!/usr/bin/env python3
"""Baixa um repositorio do Hugging Face numa revisao fixa e confere tamanho e hash de cada arquivo.
Uso: python3 -I baixa.py <dono/repo> <revisao|main> <pasta> [paralelos]
So traz pesos e textos (.safetensors .json .jinja .txt .md LICENSE NOTICE); nunca .py nem pickle. Pode ser repetido: continua de onde parou."""
import sys, os, json, subprocess, hashlib, urllib.request
from concurrent.futures import ThreadPoolExecutor
repo, rev, pasta = sys.argv[1:4]; n = int(sys.argv[4]) if len(sys.argv) > 4 else 4
api = lambda u: json.load(urllib.request.urlopen(urllib.request.Request("https://huggingface.co/api/models/" + u, headers={"User-Agent": "curl/8"}), timeout=60))
if rev == "main": rev = api(repo)["sha"]
arqs = [f for f in api(f"{repo}/tree/{rev}?recursive=true") if f["type"] == "file"]
ok_ext = (".safetensors", ".json", ".jinja", ".txt", ".md")
fica = [f for f in arqs if f["path"].endswith(ok_ext) or os.path.basename(f["path"]) in ("LICENSE", "NOTICE")]
print("revisao", rev, "| pulados:", [f["path"] for f in arqs if f not in fica], flush=True)
def confere(f, p):
    if os.path.getsize(p) != f["size"]: return False
    h = hashlib.sha256() if "lfs" in f else hashlib.sha1(b"blob %d\0" % f["size"])
    with open(p, "rb") as a:
        while b := a.read(1 << 24): h.update(b)
    return h.hexdigest() == (f["lfs"]["oid"] if "lfs" in f else f["oid"])
def um(f):
    p = os.path.join(pasta, f["path"]); assert os.path.realpath(p).startswith(os.path.realpath(pasta) + os.sep)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    if os.path.exists(p) and os.path.getsize(p) == f["size"] and confere(f, p): return f["path"], True
    if os.path.exists(p) and os.path.getsize(p) >= f["size"]: os.remove(p)
    subprocess.run(["curl", "-sSfL", "--retry", "8", "--retry-all-errors", "-C", "-", "-o", p, f"https://huggingface.co/{repo}/resolve/{rev}/{f['path']}"])
    r = os.path.exists(p) and confere(f, p); print("ok " if r else "RUIM", f["path"], f["size"], flush=True); return f["path"], r
with ThreadPoolExecutor(n) as ex: res = list(ex.map(um, sorted(fica, key=lambda f: f["size"])))
ruins = [p for p, r in res if not r]
if not ruins: open(os.path.join(pasta, "REVISAO.txt"), "w").write(f"{repo}\n{rev}\n")
print("TUDO CONFERIDO" if not ruins else f"FALTAM {ruins}", sum(f["size"] for f in fica) / 1e9, "GB"); sys.exit(bool(ruins))
