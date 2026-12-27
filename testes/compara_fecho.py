"""Compara formas de encerrar o raciocinio a forca. Precisa do servidor no ar.
1) python testes/pede_pagoda.py 18070 saida.jsonl agente:1:8192 agente:2:8192 ...    (guarda raciocinios que chegaram ao limite)
2) python testes/compara_fecho.py 18070 pasta_do_modelo saida.jsonl [sorteios]
Parte A: cada raciocinio guardado e fechado de cada forma; conta quantas respostas saem vazias.
Parte B: perguntas simples, com ferramentas disponiveis; conta quantas viram chamada de ferramenta sem precisar."""
import collections, json, os, sys, urllib.request
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(AQUI, "..", "servidor")); import servidor as S
porta, modelo, guardados = sys.argv[1:4]; N = int(sys.argv[4]) if len(sys.argv) > 4 else 8
exec(open(os.path.join(AQUI, "pede_pagoda.py"), encoding="utf-8").read().split("porta, saida")[0])      # PEDIDO, SIS e TOOLS
X = S.Texto(modelo); FRASE = S.CHEGA
FORMAS = {"</think>": "</think>", "linha + </think>": "\n</think>", "linha em branco + </think>": "\n\n</think>", "</think> + linha": "</think>\n", "frase + </think>": FRASE + "</think>"}
PERGUNTAS = ["Explain what a voxel is in two sentences.", "Which is faster for lookups in Python, a list or a set, and why?", "What is the difference between TCP and UDP?", "A train leaves at 14:35 and arrives at 17:10. How long is the trip?",
             "Give me three good names for a coffee shop near a waterfall.", "What does HTTP status 409 mean and when should an API return it?", "Is it safe to store passwords with plain SHA-256? Answer briefly.", "Explain the difference between a process and a thread."]


def gera(texto, n, semente):
    c = {"prompt": X.ids(texto), "max_tokens": n, "temperature": 1.0, "top_p": 0.95, "seed": semente}
    r = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{porta}/v1/completions", json.dumps(c).encode(), {"Content-Type": "application/json"}), timeout=300)
    return json.loads(r.read())["choices"][0]["text"]


def monta(pergunta): return X.pedido(S.arruma([{"role": "system", "content": SIS}, {"role": "user", "content": pergunta}]), TOOLS, True, {})


def mede(titulo, casos):
    print(f"\n{titulo}: {len(casos)} casos x {N} sorteios")
    conta = {f: collections.Counter() for f in FORMAS}
    for caso in casos:
        for nome, fim in FORMAS.items():
            for s in range(N):
                t = gera(caso + fim, 64, 1000 + s); limpo = t.replace("<|im_end|>", "").replace("</s>", "").strip()
                conta[nome]["vazio" if not limpo else "ferramenta" if "<tool_call>" in t else "texto"] += 1
    for nome, c in conta.items(): print(f"  {nome:28} vazio {c['vazio']:3}   ferramenta {c['ferramenta']:3}   texto {c['texto']:3}")


linhas = [json.loads(l) for l in open(guardados, encoding="utf-8")]
mede("A. raciocinio cortado no limite", [monta(PEDIDO) + r["rac"].split(FRASE.rstrip())[0] for r in linhas if r["uso"]["completion_tokens"] >= 8192])
mede("B. pergunta simples com ferramentas", [b + gera(b, 60, 7).split("</think>")[0] for b in map(monta, PERGUNTAS)])
