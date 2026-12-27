# pede.py porta saida.jsonl cenario:semente[:limite] ... : pedido publico da pagoda (discussao 10 da pagina do modelo), um por vez
import json, sys, time, urllib.request
PEDIDO = "i want you to create a single html fle with the most technically and visually impressive voxel pagoda you can"
def f(nome, desc, **p): return {"type": "function", "function": {"name": nome, "description": desc, "parameters": {"type": "object", "properties": {k: {"type": "string", "description": v} for k, v in p.items()}, "required": list(p)}}}
TOOLS = [f("read", "Read a file", path="File path"), f("write", "Create or overwrite a file", path="File path", content="Whole content of the file"), f("edit", "Replace exact text in a file", path="File path", oldText="Exact text to find", newText="Replacement"), f("bash", "Run a shell command", command="Command")]
SIS = "You are an expert coding assistant working in the user's terminal. You help by reading files, running commands, editing code and writing new files. Use the tools to do the work. Be concise in your replies. Current working directory: /work (empty)."
porta, saida = sys.argv[1:3]
for caso in sys.argv[3:]:
    cen, sem, *lim = caso.split(":"); c = {"messages": ([{"role": "system", "content": SIS}] if cen == "agente" else []) + [{"role": "user", "content": PEDIDO}], "temperature": 1.0, "top_p": 0.95, "seed": int(sem), "max_tokens": 65536, "stream": True, "stream_options": {"include_usage": True}}
    if cen == "agente": c["tools"] = TOOLS
    if lim: c["reasoning_budget_tokens"] = int(lim[0])
    t0 = time.time(); r = {"caso": caso, "rac": "", "txt": "", "fer": [], "fim": None, "t_resposta": None}
    for l in urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{porta}/v1/chat/completions", json.dumps(c).encode(), {"Content-Type": "application/json"}), timeout=900):
        l = l.decode().strip()
        if not l.startswith("data: ") or l == "data: [DONE]": continue
        o = json.loads(l[6:]); r["uso"] = o.get("usage") or r.get("uso"); r["erro"] = o.get("error") or r.get("erro")
        for x in o.get("choices", []):
            d = x["delta"]; r["rac"] += d.get("reasoning_content") or ""; r["txt"] += d.get("content") or ""; r["fer"] += d.get("tool_calls") or []; r["fim"] = x.get("finish_reason") or r["fim"]
            if (d.get("content") or d.get("tool_calls")) and r["t_resposta"] is None: r["t_resposta"] = round(time.time() - t0, 1)
    r["t"] = round(time.time() - t0, 1); open(saida, "a", encoding="utf-8").write(json.dumps(r, ensure_ascii=False) + "\n")
    print(caso, "|", r["uso"] and r["uso"]["completion_tokens"], "tokens em", r["t"], "s | resposta começou em", r["t_resposta"], "| letras: raciocínio", len(r["rac"]), "texto", len(r["txt"]), "| ferramentas", [(x["function"]["name"], len(x["function"]["arguments"])) for x in r["fer"]], "| fim", r["fim"], r["erro"] or "", flush=True)
