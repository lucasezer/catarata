"""Servidor do Catarata (Cascade 3), no formato da API da OpenAI. So biblioteca padrao + tokenizers + jinja2.
Uso: python servidor.py --placa <uuid> [--porta 18070] [--contexto 1048576] [--pesos pasta] [--variante oito] [--dll arquivo] [--ram 6]
Um pedido por vez (os outros esperam em fila). A conversa fica na memoria: so o que mudou e relido."""
import argparse, collections, ctypes, datetime, json, os, random, re, select, socket, sys, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer
B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument("--placa", required=True); ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--porta", type=int, default=18070); ap.add_argument("--contexto", type=int, default=1048576)
ap.add_argument("--pesos", default=B + "/pesos/catarata-q4"); ap.add_argument("--variante", default="oito"); ap.add_argument("--dll", default=B + "/motor/catarata.dll"); ap.add_argument("--modelo", default=B + "/modelo"); ap.add_argument("--nome", default="cascade-3"); ap.add_argument("--ram", type=float, default=6.0); ap.add_argument("--lote", type=int, default=8); ap.add_argument("--raciocinio", type=int, default=8192, help="maximo de tokens de raciocinio por resposta (0 = sem limite); cada pedido pode mudar com reasoning_budget_tokens")
A = ap.parse_args() if __name__ == "__main__" else None
FIM = {2, 11}; INVALIDO = -1


class Erro(Exception):
    def __init__(s, msg, codigo=400): super().__init__(msg); s.codigo = codigo


# ------------------------------------------------------------------ texto <-> tokens
def _falha(m): raise Erro(m)


class Texto:
    def __init__(s, pasta):
        s.t = Tokenizer.from_file(pasta + "/tokenizer.json"); e = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
        e.filters["tojson"] = lambda x, ensure_ascii=False, **k: json.dumps(x, ensure_ascii=ensure_ascii, **k); e.globals.update(raise_exception=_falha, strftime_now=lambda f: datetime.datetime.now().strftime(f))
        s.fecha = s.t.token_to_id("</think>"); assert s.fecha is not None
        s.molde = e.from_string(open(pasta + "/chat_template.jinja", encoding="utf-8").read())

    def pedido(s, msgs, tools, pensar, extra): return s.molde.render(messages=msgs, tools=tools or None, add_generation_prompt=True, enable_thinking=pensar, **extra)
    def ids(s, txt): return s.t.encode(txt, add_special_tokens=False).ids


class Laco:
    """Percebe quando o raciocinio virou a mesma passagem repetida palavra por palavra (o modelo faz isso sozinho em temperatura 0 e nunca responde).
    So acusa com tres copias exatas seguidas e pelo menos 64 tokens repetidos. Nao olha a resposta, onde repetir pode ser o pedido."""
    def __init__(s, k=16): s.k = k; s.i = []; s.d = {}; s.p = 0; s.run = 0
    def poe(s, v):
        for z in v:
            s.i.append(z); n = len(s.i)
            if s.p and z == s.i[n - 1 - s.p]: s.run += 1
            else: s.p = s.run = 0
            if n >= s.k:
                c = tuple(s.i[-s.k:]); a = s.d.get(c); s.d[c] = n
                if not s.p and a: s.p = n - a; s.run = s.k
            if s.p and s.run >= max(2 * s.p, 64): return True
        return False


class Memoria:
    """Raciocinio das respostas que este servidor ja deu. O modelo foi treinado para ve-lo no historico, mas quase nenhum programa devolve; sem ele o modelo
    imita o vazio e encerra sem responder. Recolocar tambem deixa a conversa igual a que esta na placa (nada para reler)."""
    def __init__(s, n=4000): s.d = collections.OrderedDict(); s.n = n; s.l = threading.Lock()
    def chave(s, m, ant): return (ant and (ant["role"], ant["content"].strip()), (m.get("content") or "").strip(), tuple((c["function"]["name"], json.dumps(c["function"]["arguments"], sort_keys=True, ensure_ascii=False)) for c in m.get("tool_calls") or []))
    def guarda(s, m, rac, ant):
        if not rac.strip(): return
        m = arruma([m])[0]
        with s.l:
            k = s.chave(m, ant); s.d.pop(k, None); s.d[k] = rac.strip()
            while len(s.d) > s.n: s.d.popitem(last=False)
    def devolve(s, msgs):
        for ant, m in zip([None] + msgs[:-1], msgs):
            if m["role"] == "assistant" and not (m.get("reasoning_content") or "").strip() and "</think>" not in m["content"]:
                with s.l: r = s.d.get(s.chave(m, ant))
                if r: m["reasoning_content"] = r
        return msgs


LEMBRA = Memoria()


def arruma(msgs):
    """Mensagens da API -> o que o molde do modelo espera: conteudo em texto, argumentos de ferramenta como objeto."""
    if not isinstance(msgs, list) or not msgs: raise Erro("'messages' precisa ser uma lista com pelo menos uma mensagem")
    r = []
    for m in msgs:
        if not isinstance(m, dict) or not isinstance(m.get("role"), str): raise Erro("mensagem sem 'role'")
        m = dict(m); c = m.get("content")
        if isinstance(c, list):
            p = []
            for x in c:
                if isinstance(x, str): p.append(x)
                elif isinstance(x, dict) and x.get("type") in ("text", "input_text", "output_text"): p.append(str(x.get("text") or ""))
                else: raise Erro("este modelo só aceita texto (sem imagem, áudio ou arquivo)")
            c = "\n".join(p)
        m["content"] = "" if c is None else str(c)
        if m["role"] == "developer": m["role"] = "system"
        if m["role"] == "function": m["role"] = "tool"
        if m.get("reasoning") and not m.get("reasoning_content"): m["reasoning_content"] = m["reasoning"]
        if not isinstance(m.get("reasoning_content"), str): m.pop("reasoning_content", None)
        if m.get("tool_calls"):
            t = []
            for x in m["tool_calls"]:
                f = dict((x or {}).get("function") or {}); a = f.get("arguments")
                if isinstance(a, str):
                    try: a = json.loads(a) if a.strip() else {}
                    except ValueError: a = {"arguments": a}
                f["arguments"] = a if isinstance(a, dict) else {}; f["name"] = str(f.get("name") or ""); t.append({"function": f})
            m["tool_calls"] = t
        else: m.pop("tool_calls", None)
        r.append(m)
    # o molde so trata como instrucao a primeira mensagem de sistema: junta as que vierem coladas nela
    while len(r) > 1 and r[0]["role"] == r[1]["role"] == "system": r[0]["content"] += "\n\n" + r.pop(1)["content"]
    return r


# ------------------------------------------------------------------ saida: raciocinio, texto e ferramentas
def valor(txt, esquema):
    t = (esquema or {}).get("type"); t = t if isinstance(t, list) else [t]
    if t == ["string"] or (t == [None] and not esquema): return txt
    try: v = json.loads(txt)
    except ValueError: return {"true": True, "false": False, "none": None, "null": None}.get(txt.strip().lower(), txt) if t != ["string"] else txt
    return txt if "string" in t and not isinstance(v, (dict, list)) and t[0] == "string" else v


def chamadas(bloco, tools):
    esq = {}
    for t in tools or []: f = t.get("function", t); esq[f.get("name")] = ((f.get("parameters") or {}).get("properties") or {})
    r = []
    for nome, corpo in re.findall(r"<function=([^>\n]+)>(.*?)(?:</function>|\Z)", bloco, re.S):
        args = {}
        for k, v in re.findall(r"<parameter=([^>\n]+)>\n?(.*?)(?:\n?</parameter>|(?=\n<parameter=)|\Z)", corpo, re.S): args[k.strip()] = valor(v, esq.get(nome.strip(), {}).get(k.strip()))
        r.append({"id": "call_" + uuid.uuid4().hex[:24], "type": "function", "function": {"name": nome.strip(), "arguments": json.dumps(args, ensure_ascii=False)}})
    return r


class Separador:
    """Recebe texto aos pedacos e devolve [(tipo, dado)], tipo = raciocinio | texto | ferramentas. Segura o que pode ser comeco de marca."""
    def __init__(s, pensando, tools, paradas): s.modo = "raciocinio" if pensando else "texto"; s.b = ""; s.tools = tools; s.paradas = paradas; s.acabou = False; s.inicio = True

    def _marcas(s): return (["</think>"] if s.modo == "raciocinio" else ["<tool_call>"] if s.tools else []) + (["<think>"] if s.modo == "texto" and s.inicio else []) + (s.paradas if s.modo == "texto" else [])

    def poe(s, txt, fim=False):
        s.b += txt; r = []
        while not s.acabou:
            if s.modo == "ferramenta":
                i = s.b.find("</tool_call>")
                if i < 0 and not fim: break
                c = chamadas(s.b[:i] if i >= 0 else s.b if "</function>" in s.b else "", s.tools)      # cortada no meio nao vira chamada
                if c: r.append(("ferramentas", c))
                elif s.b.strip(): r.append(("texto", "<tool_call>" + s.b[:i if i >= 0 else None]))
                s.b = "" if i < 0 else s.b[i + 12:].lstrip("\n"); s.modo = "texto"
                if i < 0: break
                continue
            ms = s._marcas(); ach = min(((s.b.find(m), m) for m in ms if s.b.find(m) >= 0), default=None)
            if ach:
                i, m = ach; antes = s.b[:i]; s.b = s.b[i + len(m):]
                if m == "</think>": s._solta(r, antes); s.modo = "texto"; s.inicio = True; s.b = s.b.lstrip("\n"); continue
                if m == "<think>": s._solta(r, antes); s.modo = "raciocinio"; continue
                if m in s.paradas: s._solta(r, antes); s.acabou = True; s.b = ""; break
                s._solta(r, antes.rstrip("\n") if m == "<tool_call>" else antes); s.modo = "ferramenta"; continue
            pres = 0 if fim else max((k for m in ms for k in range(1, min(len(m), len(s.b)) + 1) if s.b.endswith(m[:k])), default=0)
            if not fim and s.modo == "texto" and s.tools: q = s.b[:len(s.b) - pres]; pres += len(q) - len(q.rstrip("\n"))      # quebra de linha antes de uma chamada
            n = len(s.b) - pres; s._solta(r, s.b[:n]); s.b = s.b[n:]; break
        return r

    def _solta(s, r, t):
        if s.modo == "texto" and s.inicio: t = t.lstrip("\n")
        if t:
            if s.modo == "texto": s.inicio = False
            r.append((s.modo, t))


class Pedacos:
    """Tokens -> texto novo, sem cortar letras acentuadas nem emoji no meio."""
    def __init__(s, t): s.t = t; s.ids = []; s.a = 0; s.b = 0
    def poe(s, ids, fim=False):
        s.ids += ids; ja = s.t.decode(s.ids[s.a:s.b], skip_special_tokens=False); tudo = s.t.decode(s.ids[s.a:], skip_special_tokens=False)
        if tudo.endswith("\ufffd") and not fim: return ""
        s.a, s.b = s.b, len(s.ids); return tudo[len(ja):]


# ------------------------------------------------------------------ motor
class Motor:
    def __init__(s, a):
        s.d = ctypes.CDLL(a.dll); d = s.d; d.cm_abre.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_longlong, ctypes.c_char_p, ctypes.c_double]; d.cm_prompt.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        d.cm_comeca.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_float, ctypes.c_uint]; d.cm_gera.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]; d.cm_info.restype = ctypes.c_longlong
        s.mb = d.cm_abre(a.pesos.encode(), a.variante.encode(), a.contexto, a.placa.encode(), a.ram); s.ctx = int(d.cm_info(3)); s.lote = a.lote; s.vez = threading.Lock(); s.esperando = 0; s.rodando = 0; s.feitos = collections.deque(maxlen=200); s.tot = collections.Counter(); s.agora = {}

    def gera(s, ids, p, vivo):
        """Gera e devolve listas de tokens; ('lendo', n, total) enquanto le. `vivo()` falso cancela."""
        n = len(ids); mx = min(p["max"], s.ctx - n - 24); r = dict(inicio=time.time(), prompt_tokens=n, output_tokens=0, motivo="stop"); p["r"] = r
        if mx < 1: raise Erro(f"a conversa tem {n} tokens e não cabe no contexto de {s.ctx}", 400)
        s.esperando += 1; pegou = False
        try:
            while not pegou:
                pegou = s.vez.acquire(timeout=1.0)
                if not pegou and not vivo(): r["motivo"] = "cancelado"; return
        finally: s.esperando -= 1
        s.rodando = 1; s.agora = r; g = 0; comecou = False
        try:
            t0 = time.perf_counter(); r["reused"] = s.d.cm_prompt((ctypes.c_int * n)(*ids), n); x = r["reused"]
            while x < n - 1:
                x = s.d.cm_le(); r["lido"] = x
                if not vivo(): r["motivo"] = "cancelado"; return
                if x < n - 1: yield ("lendo", x, n)
            t1 = time.perf_counter(); r["prompt_ms"] = (t1 - t0) * 1e3; r["prompt_read"] = n - 1 - r["reused"]; s.d.cm_comeca(p["temp"], p["top_p"], p["top_k"], p["min_p"], p["semente"]); comecou = True; b = (ctypes.c_int * 64)(); t2 = None
            while True:
                k = s.d.cm_gera(b, s.lote, mx - g)
                if not k: r["motivo"] = "length"; break
                v = b[:min(k, mx - g)]; t2 = t2 or time.perf_counter(); f = next((i for i, z in enumerate(v) if z in FIM), None); v = v if f is None else v[:f]
                if INVALIDO in v: r["motivo"] = "invalido"; raise Erro("o motor produziu números inválidos; confira os pesos e a placa", 500)
                g += len(v) + (f is not None); r["output_tokens"] = g; r["decode_ms"] = (time.perf_counter() - t1) * 1e3; r["ttft_ms"] = (t2 - t0) * 1e3
                if v: yield v
                if f is not None: r["motivo"] = "stop"; break
                if p.get("parar"): break
                if g >= mx: r["motivo"] = "length"; break
                if not vivo(): r["motivo"] = "cancelado"; break
        finally:
            if comecou: s.d.cm_fim(g)
            s.rodando = 0; s.agora = {}; s.vez.release(); s.tot["requests"] += 1; s.tot["prompt_tokens"] += n; s.tot["output_tokens"] += g; d = r.get("decode_ms") or 0; r["decode_tok_s"] = g / d * 1e3 if d and g > 1 else None; r["prefill_tok_s"] = r.get("prompt_read", 0) / r["prompt_ms"] * 1e3 if r.get("prompt_ms") else None; s.feitos.appendleft(r)
            print(f"[pedido] {n} tokens, {r.get('reused', 0)} reaproveitados, leitura {r.get('prompt_ms', 0) / 1e3:.2f} s ({r['prefill_tok_s'] or 0:.0f} tok/s), {g} gerados a {r['decode_tok_s'] or 0:.1f} tok/s, {r['motivo']}", flush=True)


def num(c, k, pad, lo, hi, tipo=float):
    v = c.get(k)
    if v is None: return pad
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v: raise Erro(f"'{k}' precisa ser um número")
    return tipo(min(max(v, lo), hi))


def opcoes(c):
    pr = c.get("stop"); pr = [pr] if isinstance(pr, str) else pr or []
    if not isinstance(pr, list) or not all(isinstance(x, str) for x in pr): raise Erro("'stop' precisa ser texto ou lista de textos")
    mx = c.get("max_completion_tokens") if c.get("max_completion_tokens") is not None else c.get("max_tokens"); mx = 1 << 30 if mx is None or (isinstance(mx, int) and mx < 0) else num({"max_tokens": mx}, "max_tokens", 0, 1, 1 << 30, int)
    sm = c.get("seed"); return dict(max=mx, temp=num(c, "temperature", 1.0, 0, 5), top_p=num(c, "top_p", 0.95, 0.001, 1), top_k=max(0, num(c, "top_k", 0, -1, VOCAB, int)), min_p=num(c, "min_p", 0.0, 0, 1), raciocinio=next((num(c, k, 0, 0, 1 << 30, int) for k in LIMITE if c.get(k) is not None), A.raciocinio), semente=(int(sm) if isinstance(sm, int) else random.getrandbits(32)) & 0xffffffff, paradas=[x for x in pr if x])


LIMITE = ("reasoning_budget_tokens", "thinking_token_budget", "thinking_budget_tokens", "thinking_budget")      # nomes usados por outros servidores
CHEGA = "\n\nI have thought about this long enough. I will stop here and give my final answer now, using what I already have.\n"
VOCAB = 131072
DESLIGA = {"off", "none", "false", "disabled", "0", "minimal"}


class Atende(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"; server_version = "catarata"; sys_version = ""
    def log_message(s, *a): pass

    def _json(s, cod, o):
        b = json.dumps(o, ensure_ascii=False).encode(); s.send_response(cod); s.send_header("Content-Type", "application/json; charset=utf-8"); s.send_header("Content-Length", str(len(b))); s.end_headers(); s.wfile.write(b)

    def _erro(s, e): s._json(getattr(e, "codigo", 500), {"error": {"message": str(e), "type": "invalid_request_error" if getattr(e, "codigo", 500) < 500 else "server_error"}})

    def vivo(s):
        try:
            if select.select([s.connection], [], [], 0)[0]: return s.connection.recv(1, socket.MSG_PEEK) != b""
            return True
        except OSError: return False

    def do_GET(s):
        c = s.path.split("?")[0].rstrip("/")
        if c == "/health": return s._json(200, {"status": "ok"})
        if c in ("/v1/models", "/models"): return s._json(200, {"object": "list", "data": [{"id": A.nome, "object": "model", "created": INICIO, "owned_by": "local", "context_length": M.ctx, "max_model_len": M.ctx}]})
        if c == "/estado": return s._json(200, {"modelo": A.nome, "contexto": M.ctx, "vram_mb": M.mb, "rodando": M.rodando, "esperando": M.esperando, "agora": M.agora, "totais": dict(M.tot), "conversa_tokens": M.d.cm_info(0), "conversas_guardadas": M.d.cm_info(1), "ram_mb": M.d.cm_info(2), "pedidos": list(M.feitos)[:60]})
        s._json(404, {"error": {"message": "não encontrado"}})

    def do_POST(s):
        try:
            n = int(s.headers.get("Content-Length") or 0); c = s.path.split("?")[0].rstrip("/")
            if n > 64 << 20: raise Erro("pedido grande demais", 413)
            try: corpo = json.loads(s.rfile.read(n) or b"{}")
            except ValueError: raise Erro("JSON inválido")
            if not isinstance(corpo, dict): raise Erro("JSON inválido")
            if c in ("/v1/chat/completions", "/chat/completions"): return s._chat(corpo)
            if c == "/v1/completions": return s._cru(corpo)
            s._json(404, {"error": {"message": "não encontrado"}})
        except Erro as e: s._erro(e)
        except (BrokenPipeError, ConnectionError): s.close_connection = True

    def _cru(s, c):
        t = c.get("prompt")
        if isinstance(t, list) and t and all(isinstance(x, int) and 0 <= x < VOCAB for x in t): ids = t
        elif isinstance(t, str) and t: ids = X.ids(t)
        else: raise Erro("'prompt' precisa ser texto")
        if c.get("stream"): raise Erro("use /v1/chat/completions para receber aos poucos")
        p = opcoes(c); saida = []
        for v in M.gera(ids, p, s.vivo):
            if not isinstance(v, tuple): saida += v
        s._json(200, {"id": "cmpl-" + uuid.uuid4().hex, "object": "text_completion", "created": int(time.time()), "model": A.nome, "choices": [{"index": 0, "text": X.t.decode(saida, skip_special_tokens=False), "finish_reason": "length" if p["r"]["motivo"] == "length" else "stop"}], "usage": s._uso(p["r"])})

    def _uso(s, r): return {"prompt_tokens": r["prompt_tokens"], "completion_tokens": r["output_tokens"], "total_tokens": r["prompt_tokens"] + r["output_tokens"], "prompt_tokens_details": {"cached_tokens": r.get("reused", 0)}, "completion_tokens_details": {"reasoning_tokens": r.get("reasoning_tokens", 0)}}

    def _chat(s, c):
        kw = dict(c.get("chat_template_kwargs") or {}) if isinstance(c.get("chat_template_kwargs"), dict) else {}; pensar = kw.pop("enable_thinking", None); ef = c.get("reasoning_effort") or kw.pop("reasoning_effort", None)
        if pensar is None: pensar = not (isinstance(ef, str) and ef.strip().lower() in DESLIGA)
        tools = c.get("tools") if c.get("tool_choice") != "none" else None
        if tools is not None and not (isinstance(tools, list) and all(isinstance(t, dict) for t in tools)): raise Erro("'tools' precisa ser uma lista")
        tc = c.get("tool_choice"); nome = ((tc.get("function") or {}).get("name") or tc.get("name")) if isinstance(tc, dict) else None; obriga = None
        if nome or tc == "required":
            if not tools: raise Erro("'tool_choice' pede uma ferramenta, mas 'tools' veio vazio")
            if nome and nome not in [(t.get("function") or t).get("name") for t in tools]: raise Erro(f"a ferramenta '{nome}' pedida em 'tool_choice' não está em 'tools'")
            obriga = "<tool_call>\n<function=" + (nome + ">\n" if nome else "")
        extra = {k: v for k, v in kw.items() if k in ("truncate_history_thinking", "render_tool_as_user")}; msgs = LEMBRA.devolve(arruma(c.get("messages")))
        try: txt = X.pedido(msgs, tools, bool(pensar), extra)
        except Erro: raise
        except Exception as e: raise Erro(f"não consegui montar a conversa: {e}")
        ids = X.ids(txt); p = opcoes(c); sep = Separador(bool(pensar), tools, p["paradas"]); g = M.gera(ids, p, s.vivo); rid, t0 = "chatcmpl-" + uuid.uuid4().hex, int(time.time()); teve = False

        def passos():
            """Gera em etapas: normalmente uma so. Continua quando o raciocinio acabou sem resposta (vazio ou laco) ou quando uma ferramenta e obrigatoria."""
            nonlocal g
            laco = Laco() if c.get("loop_guard", True) else None; atual, q, usados, forcar, primeiro = ids, p, 0, obriga, None; teto = p["raciocinio"]; pensou = fechos = 0
            if forcar and sep.modo == "texto":
                atual = ids + X.ids(forcar); g = M.gera(atual, q, s.vivo)
                for x in sep.poe(forcar): yield x
                forcar = None
            while True:
                ped = Pedacos(X.t); tudo = []; corta = cheio = False
                for v in g:
                    if isinstance(v, tuple):
                        if primeiro is None: yield ("lendo", v)
                        continue
                    if forcar and sep.modo == "raciocinio" and X.fecha in v: v = v[:v.index(X.fecha) + 1]; corta = True
                    tudo += v; novo = ped.poe(v); pensou += len(v) if sep.modo == "raciocinio" else 0
                    for x in sep.poe(novo): yield x
                    if sep.acabou or corta: q["parar"] = True
                    elif teto and pensou >= teto and sep.modo == "raciocinio":
                        if "\n" in novo or pensou >= teto + 128: q["parar"] = cheio = True      # termina a linha antes de fechar
                    elif laco and sep.modo == "raciocinio" and laco.poe(v): q["parar"] = True; laco = None; M.tot["loops_cut"] = M.tot.get("loops_cut", 0) + 1; print(f"[laço] raciocínio repetido, fechado em {len(tudo)} tokens", flush=True)
                r = q["r"]; usados += r["output_tokens"]; primeiro = primeiro or r; pensando = sep.modo == "raciocinio"
                fechos += cheio
                if sep.acabou or r["motivo"] != "stop" or usados + 16 >= p["max"] or not (pensando or corta) or fechos > 3: break
                if cheio: M.tot["budget_cut"] += 1; print(f"[limite] raciocínio fechado em {pensou} tokens", flush=True)
                for x in sep.poe(ped.poe([], True)): yield x
                resto = "\n" + forcar if forcar else ""; chega = CHEGA if cheio and pensando else ""; mais = X.ids(chega) + ([X.fecha] if pensando else []) + (X.ids(resto) if resto else [])
                for x in sep.poe(chega + ("</think>" if pensando else "") + resto): yield x
                atual = atual + tudo + mais; usados += len(mais); forcar = None; q = {**p, "max": p["max"] - usados, "parar": False}; g = M.gera(atual, q, s.vivo)
            p["r"] = {**r, "prompt_tokens": primeiro["prompt_tokens"], "reused": primeiro.get("reused", 0), "output_tokens": usados, "reasoning_tokens": min(pensou, usados)}
            for x in sep.poe(ped.poe([], True), True): yield x

        def motivo(): return "tool_calls" if teve else "length" if p["r"]["motivo"] == "length" and not sep.acabou else "stop"
        if not c.get("stream"):
            rac, tx, fer = "", "", []
            for tipo, d in passos():
                if tipo == "raciocinio": rac += d
                elif tipo == "texto": tx += d
                elif tipo == "ferramentas": fer += d
            teve = bool(fer); m = {"role": "assistant", "content": tx if tx or not fer else None}
            if rac: m["reasoning_content"] = rac.strip()
            if fer: m["tool_calls"] = fer
            LEMBRA.guarda(m, rac, msgs[-1])
            return s._json(200, {"id": rid, "object": "chat.completion", "created": t0, "model": A.nome, "choices": [{"index": 0, "message": m, "finish_reason": motivo()}], "usage": s._uso(p["r"])})
        base = {"id": rid, "object": "chat.completion.chunk", "created": t0, "model": A.nome}; aberto = False

        def manda(o):
            b = ("data: " + (o if isinstance(o, str) else json.dumps(o, ensure_ascii=False)) + "\n\n").encode(); s.wfile.write(b"%x\r\n%s\r\n" % (len(b), b)); s.wfile.flush()

        def abre():
            s.send_response(200); s.send_header("Content-Type", "text/event-stream; charset=utf-8"); s.send_header("Cache-Control", "no-cache"); s.send_header("Transfer-Encoding", "chunked"); s.end_headers(); manda({**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]})
        nf = 0; rac, tx, fer = [], [], []
        try:
            for tipo, d in passos():
                if not aberto: abre(); aberto = True
                if tipo == "lendo": b = b": lendo %d de %d\n\n" % (d[1], d[2]); s.wfile.write(b"%x\r\n%s\r\n" % (len(b), b)); s.wfile.flush(); continue
                (rac if tipo == "raciocinio" else tx).append(d) if tipo != "ferramentas" else fer.extend(d)
                if tipo == "ferramentas": teve = True; delta = {"tool_calls": [{"index": nf + i, **x} for i, x in enumerate(d)]}; nf += len(d)
                else: delta = {"reasoning_content" if tipo == "raciocinio" else "content": d}
                manda({**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]})
            if not aberto: abre()
            LEMBRA.guarda({"role": "assistant", "content": "".join(tx), "tool_calls": fer}, "".join(rac), msgs[-1])
            manda({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": motivo()}]})
            if (c.get("stream_options") or {}).get("include_usage"): manda({**base, "choices": [], "usage": s._uso(p["r"])})
            manda("[DONE]"); s.wfile.write(b"0\r\n\r\n"); s.wfile.flush()
        except Erro as e:
            if not aberto: raise
            manda({"error": {"message": str(e), "type": "server_error"}}); s.wfile.write(b"0\r\n\r\n"); s.wfile.flush()
        except (BrokenPipeError, ConnectionError, OSError): s.close_connection = True
        finally: g.close()


class Servidor(ThreadingHTTPServer):
    daemon_threads = True; request_queue_size = 64; allow_reuse_address = False


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); INICIO = int(time.time()); t = time.time(); srv = Servidor((A.host, A.porta), Atende, bind_and_activate=False); srv.server_bind()      # porta ocupada falha antes de carregar
    X = Texto(A.modelo); M = Motor(A); srv.server_activate(); print(f"[pronto] {A.nome} em http://{A.host}:{A.porta}/v1, contexto {M.ctx}, {M.mb} MB na placa, {time.time() - t:.1f} s", flush=True); srv.serve_forever()
