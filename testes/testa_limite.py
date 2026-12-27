"""Limite de raciocinio com um motor de mentira, sem placa: o "modelo" pensa sem parar ate alguem fechar. Uso: python testa_limite.py [pasta do tokenizador]"""
import collections, importlib.util, os, sys, types
B = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); MOD = sys.argv[1] if len(sys.argv) > 1 else B + "/modelo"; ruins = 0
sp = importlib.util.spec_from_file_location("servidor", B + "/servidor/servidor.py"); S = importlib.util.module_from_spec(sp); sp.loader.exec_module(S)
S.A = types.SimpleNamespace(raciocinio=0, nome="x"); S.X = S.Texto(MOD); S.LEMBRA = S.Memoria()


class Falso:
    def __init__(s, teimoso=0): s.tot = collections.Counter(); s.pedidos = []; s.teimoso = teimoso
    def gera(s, ids, p, vivo):
        s.pedidos.append(ids); n = len(ids); r = p["r"] = dict(prompt_tokens=n, output_tokens=0, motivo="stop", reused=0); g = 0
        aberto = ids[-1] != S.X.fecha; volta = not aberto and len(s.pedidos) <= 1 + s.teimoso
        fala = S.X.ids("Wait, let me check number %d again.\n") if aberto else (S.X.ids("<think>\nhmm ") + S.X.ids("more.\n") * 5000 if volta else S.X.ids("A resposta é 42."))
        i = 0
        while True:
            if aberto: v = (S.X.ids("Wait, let me check number %d again.\n" % (i * 7919)))[:8]
            else: v = fala[i * 8:i * 8 + 8]
            i += 1
            if not v: return
            v = v[:p["max"] - g]; g += len(v); r["output_tokens"] = g; yield v
            if p.get("parar"): return
            if g >= p["max"]: r["motivo"] = "length"; return


def roda(c, teimoso=0):
    S.M = Falso(teimoso); saida = {}
    h = types.SimpleNamespace(vivo=lambda: True, _json=lambda cod, o: saida.update(o)); h._uso = types.MethodType(S.Atende._uso, h); S.Atende._chat(h, {"messages": [{"role": "user", "content": "oi"}], "loop_guard": False, **c}); e = saida["choices"][0]; return e["message"], e["finish_reason"], saida["usage"], S.M


def bom(n, x, d=""):
    global ruins; ruins += not x; print(("ok   " if x else "RUIM ") + n, d)


m, f, u, M = roda({"max_tokens": 5000}); bom("sem limite: pensa até o fim", f == "length" and not m["content"], u)
for k in ("reasoning_budget_tokens", "thinking_token_budget", "thinking_budget"):
    m, f, u, M = roda({"max_tokens": 5000, k: 1000}); r = u["completion_tokens_details"]["reasoning_tokens"]; bom(k, f == "stop" and m["content"] == "A resposta é 42." and 1000 <= r <= 1136 and m["reasoning_content"].endswith("already have."), (r, len(M.pedidos)))
S.A.raciocinio = 500; m, f, u, M = roda({"max_tokens": 5000}); bom("limite do servidor", m["content"] == "A resposta é 42.", u["completion_tokens_details"]); m, f, u, M = roda({"max_tokens": 3000, "reasoning_budget_tokens": 0}); bom("pedido com 0 desliga", f == "length"); S.A.raciocinio = 0
m, f, u, M = roda({"max_tokens": 5000, "reasoning_budget_tokens": 1000}, teimoso=2); bom("volta a pensar: fecha de novo", m["content"].strip().endswith("42."), (repr(m["content"]), len(M.pedidos)))
m, f, u, M = roda({"max_tokens": 50000, "reasoning_budget_tokens": 1000}, teimoso=99); bom("nunca responde: desiste, não fica preso", len(M.pedidos) <= 5, (f, u["completion_tokens"], len(M.pedidos)))
m, f, u, M = roda({"max_tokens": 5000, "reasoning_effort": "none", "reasoning_budget_tokens": 10}); bom("sem raciocínio: limite não atrapalha", m["content"] == "A resposta é 42.", m["content"])
print("RUINS:", ruins); sys.exit(ruins > 0)
