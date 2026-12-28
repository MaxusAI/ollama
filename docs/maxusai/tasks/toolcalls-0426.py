"""The two tool-call fixes of v0.40.26, asked of a running server: a replayed call with blank arguments
(ollama/ollama#20595), and a whole number above 2^53 in a generated call (ollama/ollama#20855).
usage: toolcalls-0426.py <base url> <model> [<model> ...]
Prints one line per case. It judges nothing: run it on both builds and compare. A model that does not call the tool,
or that writes another number, is "no call" or "other", which says nothing about the server."""
import json
import re
import sys
import urllib.error
import urllib.request

BIG = "9007199254740993"  # 2^53 + 1, which a float64 turns into ...992


def tool(kind):
    return [{"type": "function", "function": {"name": "get_order", "description": "Look up one order by its id.", "parameters": {
        "type": "object", "required": ["id"], "properties": {"id": {"type": kind, "description": "the order id"}}}}}]


def post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=1500) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def number(text):  # from the raw reply, since json.loads is not what is being tested
    m = re.search(r'\bid\\*"\s*:\s*\\*"?(-?[0-9][0-9.eE+]*)', text)
    got = m.group(1) if m else None
    return "no call" if got is None else "exact" if got == BIG else "ROUNDED" if got == "9007199254740992" else f"other ({got})"


def main():
    base, models = sys.argv[1].rstrip("/"), sys.argv[2:]
    version = json.loads(urllib.request.urlopen(base + "/api/version", timeout=10).read())["version"]
    for m in models:
        for label, args in (("empty", ""), ("spaces", " \n")):
            code, text = post(base + "/v1/chat/completions", {"model": m, "max_tokens": 16, "temperature": 0, "messages": [
                {"role": "user", "content": "List my items."},
                {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "list_items", "arguments": args}}]},
                {"role": "tool", "tool_call_id": "call_1", "content": "[]"}]})
            print(f"### {version} {m} blank arguments ({label}): HTTP {code}{'' if code == 200 else ' ' + text[:120]}", flush=True)
        ask = [{"role": "user", "content": f"Look up order {BIG} with the tool."}]
        for kind in ("integer", "number"):
            common = {"model": m, "messages": ask, "tools": tool(kind), "stream": False}
            code, text = post(base + "/api/chat", {**common, "think": False, "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 512}})
            print(f"### {version} {m} {kind} via /api/chat: HTTP {code}, {number(text)}", flush=True)
            code, text = post(base + "/v1/chat/completions", {**common, "reasoning_effort": "none", "temperature": 0, "max_tokens": 512})
            print(f"### {version} {m} {kind} via /v1/chat/completions: HTTP {code}, {number(text)}", flush=True)


main()
