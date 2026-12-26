"""Testes do servidor no ar. Uso: python testa_servidor.py [porta]"""
import json, os, sys, time, threading, urllib.request, urllib.error, socket
U = f"http://127.0.0.1:{sys.argv[1] if len(sys.argv) > 1 else 18070}"; ruins = 0
def pede(c, cam="/v1/chat/completions"):
    r = urllib.request.Request(U + cam, json.dumps(c).encode(), {"Content-Type": "application/json"})
    try: return 200, json.load(urllib.request.urlopen(r, timeout=120))
    except urllib.error.HTTPError as e: return e.code, json.load(e)
def ok(n, c, d=""):
    global ruins; ruins += not c; print(("ok   " if c else "RUIM ") + n, d, flush=True)
est = lambda: json.load(urllib.request.urlopen(U + "/estado", timeout=10)); txt = lambda r: r[1]["choices"][0]["message"].get("content") or ""; cache = lambda r: r[1]["usage"]["prompt_tokens_details"]["cached_tokens"]
Q = {"temperature": 0, "reasoning_effort": "none"}; doc = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "servidor", "servidor.py"), encoding="utf-8").read()[:36000]
A = [{"role": "system", "content": "Você é um ajudante de código."}, {"role": "user", "content": doc + "\n\nEm uma frase, o que este arquivo faz?"}]
r1 = pede({"messages": A, "max_tokens": 120, **Q}); n = r1[1]["usage"]["prompt_tokens"]; ok("documento longo", len(txt(r1)) > 20, f"{n} tokens: {txt(r1)[:90]!r}")
r2 = pede({"messages": A, "max_tokens": 120, **Q}); ok("mesmo pedido de novo: texto igual, sem reler", txt(r1) == txt(r2) and cache(r2) == n - 1, f"reaproveitou {cache(r2)}")
A2 = A + [{"role": "assistant", "content": txt(r1)}, {"role": "user", "content": "Cite o nome de duas funções dele."}]; r3 = pede({"messages": A2, "max_tokens": 60, **Q}); ok("segunda pergunta reaproveita a conversa", cache(r3) >= n - 1, f"{cache(r3)} de {r3[1]['usage']['prompt_tokens']}")
C = [{"role": "user", "content": "Lista de compras: " + ", ".join(f"item{i}" for i in range(900)) + ". Qual é o item logo depois de item455? Responda só o nome."}]
r4 = pede({"messages": C, "max_tokens": 20, **Q}); ok("outra conversa no meio", "item456" in txt(r4), txt(r4)[:40]); r5 = pede({"messages": A2, "max_tokens": 60, **Q}); ok("volta à primeira: veio da memória, texto igual", cache(r5) >= n - 1 and txt(r5) == txt(r3), f"reaproveitou {cache(r5)}")
r6 = pede({"messages": C, "max_tokens": 20, **Q}); ok("volta à segunda: idem", txt(r6) == txt(r4) and cache(r6) > 2000, f"reaproveitou {cache(r6)}")
T = [{"type": "function", "function": {"name": "clima", "description": "Previsão do tempo de uma cidade", "parameters": {"type": "object", "properties": {"cidade": {"type": "string"}, "dias": {"type": "integer"}}, "required": ["cidade", "dias"]}}}]
D = [{"role": "user", "content": "Como fica o tempo em Recife nos próximos 3 dias?"}]; r = pede({"messages": D, "tools": T, "temperature": 0}); m = r[1]["choices"][0]; tc = m["message"].get("tool_calls") or []
ok("ferramenta", m["finish_reason"] == "tool_calls" and len(tc) == 1 and json.loads(tc[0]["function"]["arguments"]) == {"cidade": "Recife", "dias": 3}, json.dumps(tc)[:200])
if tc:
    r = pede({"messages": D + [m["message"], {"role": "tool", "tool_call_id": tc[0]["id"], "content": '{"previsao": ["sol 31C", "chuva 27C", "sol 30C"]}'}], "tools": T, "temperature": 0}); ok("resposta depois da ferramenta", "chuva" in txt(r).lower() and cache(r) > 100, f"{txt(r)[:90]!r} reaproveitou {cache(r)}")
def fluxo(c, parar=None):
    r = urllib.request.urlopen(urllib.request.Request(U + "/v1/chat/completions", json.dumps({**c, "stream": True, "stream_options": {"include_usage": True}}).encode(), {"Content-Type": "application/json"}), timeout=120); t0 = time.time(); p = {"content": "", "reasoning_content": "", "ped": 0, "fim": None, "uso": None, "t1": None}
    for l in r:
        l = l.decode().strip()
        if not l.startswith("data: "): continue
        if l == "data: [DONE]": p["done"] = True; break
        o = json.loads(l[6:]); p["uso"] = o.get("usage") or p["uso"]
        for c_ in o["choices"]:
            for k in ("content", "reasoning_content"): p[k] += c_["delta"].get(k) or ""
            p["fim"] = c_["finish_reason"] or p["fim"]
            if c_["delta"].get("content") or c_["delta"].get("reasoning_content"): p["ped"] += 1; p["t1"] = p["t1"] or time.time() - t0
        if parar and p["ped"] >= parar: r.close(); return p
    p["t"] = time.time() - t0; return p
f = fluxo({"messages": [{"role": "user", "content": "Escreva uma redação longa sobre a história do café no Brasil."}], "max_tokens": 1500, **Q}); u = f["uso"]["completion_tokens"]; ok("ao vivo", f.get("done") and f["ped"] > 50, f"{u} tokens em {f['t']:.2f} s = {u / f['t']:.0f} tok/s de ponta a ponta, primeiro em {f['t1'] * 1e3:.0f} ms, fim={f['fim']}")
f = fluxo({"messages": [{"role": "user", "content": "Quanto é 12*12? Só o número."}], "temperature": 0}); ok("ao vivo com raciocínio separado", f["reasoning_content"] and f["content"].strip() == "144" and "think" not in f["content"], repr(f["content"]))
fluxo({"messages": [{"role": "user", "content": "Conte de 1 a 5000, um por linha."}], "max_tokens": 8000, **Q}, parar=20); t = time.time(); r = pede({"messages": [{"role": "user", "content": "Diga oi."}], "max_tokens": 10, **Q}); e = est(); ok("cancelar libera a placa", time.time() - t < 2 and any(x["motivo"] == "cancelado" for x in e["pedidos"][:3]), f"{time.time() - t:.2f} s")
s = socket.create_connection(("127.0.0.1", int(U.split(":")[2]))); b = json.dumps({"messages": [{"role": "user", "content": "Conte de 1 a 5000, um por linha."}], "max_tokens": 8000, **Q}).encode(); s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n" % len(b) + b); time.sleep(1); s.close(); time.sleep(.5); e = est(); ok("cancelar sem fluxo", e["rodando"] == 0 and e["pedidos"][0]["motivo"] == "cancelado", str(e["pedidos"][0]["output_tokens"]) + " tokens")
R = {}; th = [threading.Thread(target=lambda i=i: R.__setitem__(i, pede({"messages": [{"role": "user", "content": f"Quanto é {i} + 100? Só o número."}], "max_tokens": 10, **Q}))) for i in range(6)]; [x.start() for x in th]; [x.join() for x in th]; ok("6 pedidos juntos (em fila)", all(str(i + 100) in txt(R[i]) for i in range(6)), [txt(R[i]) for i in range(6)])
r = pede({"messages": [{"role": "user", "content": "Conte de 1 a 20 separado por vírgula."}], "stop": ["7"], "max_tokens": 100, **Q}); ok("palavra de parada", txt(r).rstrip().endswith("6,"), repr(txt(r))); r = pede({"messages": [{"role": "user", "content": "Conte de 1 a 200."}], "max_tokens": 13, **Q}); ok("limite de tokens", r[1]["choices"][0]["finish_reason"] == "length" and r[1]["usage"]["completion_tokens"] == 13, r[1]["usage"]["completion_tokens"])
a, b, c = (txt(pede({"messages": [{"role": "user", "content": "Invente um nome de gato e uma frase sobre ele."}], "temperature": 1, "seed": z, "max_tokens": 60, "reasoning_effort": "none"})) for z in (1, 1, 2)); ok("sorteio: mesma semente igual, outra diferente", a == b != c, repr(a[:50]) + " / " + repr(c[:50]))
for n_, c_ in (("sem mensagens", {}), ("imagem", {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]}), ("temperatura errada", {"messages": D, "temperature": "a"})): r = pede(c_); ok("erro claro: " + n_, r[0] == 400 and r[1]["error"]["message"], r[1]["error"]["message"])
print("RUINS:", ruins); e = est(); print("memória de conversas:", e["conversas_guardadas"], "guardadas,", e["ram_mb"], "MB de RAM")
q1, q2 = "Quick conceptual question: what does HTTP status 418 mean? One sentence.", "E o código 451, o que significa? Responde em português, em uma frase."
S = [{"role": "system", "content": "You are a coding assistant. " + "Be brief. " * 150}, {"role": "user", "content": q1}]; a = pede({"messages": S, "temperature": 0}); b = pede({"messages": S + [{"role": "assistant", "content": txt(a)}, {"role": "user", "content": q2}], "temperature": 0})
ok("segunda pergunta sem o cliente devolver o raciocínio", "451" in txt(b), f"{txt(b)[:80]!r} reaproveitou {cache(b)} de {b[1]['usage']['prompt_tokens']}")
b = pede({"messages": S + [{"role": "assistant", "content": "418 means the server is a teapot (texto que o servidor nunca viu)."}, {"role": "user", "content": q2}], "temperature": 0}); ok("histórico desconhecido: não responde vazio", len(txt(b)) > 20, repr(txt(b)[:80]))
f = fluxo({"messages": S + [{"role": "assistant", "content": "418 means the server is a teapot (outro texto)."}, {"role": "user", "content": q2}], "temperature": 0}); ok("idem ao vivo", len(f["content"]) > 20 and f["fim"] == "stop", repr(f["content"][:80])); print("RUINS NO TOTAL:", ruins)
L = "Plan a 12-day trip to Italy for professionals in finance, including Rome, Florence, and Venice. Make it in a format of a list with at least one placeholder, such as [address]. The response must be in English and all lowercase letters."
a = pede({"messages": [{"role": "user", "content": L}], "temperature": 0, "max_tokens": 6000}); ok("raciocínio em laço: corta e responde inteiro", len(txt(a)) > 600, f"{len(txt(a))} letras, {a[1]['usage']['completion_tokens']} tokens, {txt(a)[-60:]!r}")
f = fluxo({"messages": [{"role": "user", "content": L}], "temperature": 0, "max_tokens": 6000}); ok("idem ao vivo", len(f["content"]) > 600 and f["fim"] == "stop", f"{len(f['content'])} letras"); print("RUINS NO TOTAL:", ruins)
F = [{"type": "function", "function": {"name": n, "description": d, "parameters": {"type": "object", "properties": {p: {"type": "string"}}, "required": [p]}}} for n, d, p in (("clima", "Previsão do tempo", "cidade"), ("anota", "Grava uma anotação", "texto"))]; Q = {"messages": [{"role": "user", "content": "Oi! Tudo bem? Hoje choveu em Recife."}], "tools": F, "temperature": 0}
def ch(r):
    m = r[1]["choices"][0]; return [(x["function"]["name"], json.loads(x["function"]["arguments"])) for x in m["message"].get("tool_calls") or []], m["finish_reason"]
a, m = ch(pede({**Q, "tool_choice": "required"})); ok("ferramenta obrigatória", len(a) == 1 and m == "tool_calls" and list(a[0][1]), a)
a, m = ch(pede({**Q, "tool_choice": {"type": "function", "function": {"name": "anota"}}})); ok("ferramenta escolhida pelo nome", a and a[0][0] == "anota" and a[0][1].get("texto"), a)
a, m = ch(pede({**Q, "tool_choice": {"type": "function", "function": {"name": "anota"}}, "reasoning_effort": "none"})); ok("idem sem raciocínio", a and a[0][0] == "anota" and a[0][1].get("texto"), a)
a, m = ch(pede({"messages": [{"role": "user", "content": "Use a ferramenta anota para gravar um texto de 300 palavras sobre o mar."}], "tools": F, "tool_choice": {"type": "function", "function": {"name": "anota"}}, "reasoning_effort": "none", "temperature": 0, "max_tokens": 60})); ok("chamada cortada no meio não vira chamada", not a and m == "length", m)
print("RUINS NO TOTAL:", ruins)
