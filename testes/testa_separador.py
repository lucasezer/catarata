"""Separador de raciocinio, texto e ferramentas, sem placa. Uso: python testa_separador.py [pasta do tokenizador]"""
import sys, os, importlib.util, random, json
B = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); MOD = sys.argv[1] if len(sys.argv) > 1 else B + "/modelo"
sys.argv = ["x"]; s = importlib.util.spec_from_file_location("srv", B + "/servidor/servidor.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
TL = [{"type": "function", "function": {"name": "ler", "parameters": {"properties": {"caminho": {"type": "string"}, "n": {"type": "integer"}, "op": {"type": "object"}}}}}]
F = "<tool_call>\n<function=ler>\n<parameter=caminho>\n/a/123\n</parameter>\n<parameter=n>\n5\n</parameter>\n<parameter=op>\n{\"x\": [1]}\n</parameter>\n</function>\n</tool_call>"
casos = [(True, TL, [], "penso <b></think>\n\nOlá <tool> x\n" + F + "\n" + F, ("penso <b>", "Olá <tool> x", 2)), (False, None, ["FIM"], "abc <tool_call> FI FIM resto", ("", "abc <tool_call> FI ", 0)), (True, None, [], "sem fechar", ("sem fechar", "", 0)), (False, TL, [], F, ("", "", 1)), (False, TL, [], "linha\n\n\nfim\n", ("", "linha\n\n\nfim\n", 0))]
n = 0
for pens, tl, par, txt, esp in casos:
    for sem in range(200):
        random.seed(sem); p = m.Separador(pens, tl, par); r = []; i = 0
        while i < len(txt): k = random.randint(1, 9); r += p.poe(txt[i:i + k]); i += k
        r += p.poe("", True); a = "".join(d for t, d in r if t == "raciocinio"), "".join(d for t, d in r if t == "texto"), [c for t, d in r if t == "ferramentas" for c in d]
        assert (a[0], a[1], len(a[2])) == esp, (sem, a, esp); n += 1
        for c in a[2]: assert json.loads(c["function"]["arguments"]) == {"caminho": "/a/123", "n": 5, "op": {"x": [1]}}, c
x = m.Texto(MOD); tx = "ação 🎉 日本 família 👨‍👩‍👧 fim"; ids = x.ids(tx)
for k in (1, 2, 3): p = m.Pedacos(x.t); o = "".join(p.poe(ids[i:i + k]) for i in range(0, len(ids), k)) + p.poe([], True); assert o == tx, (k, o)
print("separador e acentos ok:", n, "casos")
