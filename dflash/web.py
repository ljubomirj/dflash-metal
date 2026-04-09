from __future__ import annotations

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .runtime import ChatRuntime, stats_to_dict


HTML = """<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>DFlash Metal Chat</title>
  <style>
    body { font-family: ui-monospace, Menlo, monospace; margin: 2rem; background: #f6f3ea; color: #1a1a1a; }
    textarea, input, select, button { font: inherit; }
    textarea { width: 100%; min-height: 7rem; }
    pre { white-space: pre-wrap; background: #fffdf7; border: 1px solid #d9d0be; padding: 1rem; }
    .row { display: flex; gap: 1rem; margin: 1rem 0; flex-wrap: wrap; }
    .card { flex: 1 1 18rem; }
  </style>
</head>
<body>
  <h1>DFlash Metal Chat</h1>
  <div class="row">
    <div class="card">
      <label>Mode</label>
      <select id="mode">
        <option value="dflash">dflash</option>
        <option value="ar">ar</option>
        <option value="compare">compare</option>
      </select>
    </div>
    <div class="card">
      <label>Max new tokens</label>
      <input id="max_new_tokens" type="number" value="128">
    </div>
    <div class="card">
      <label>Temperature</label>
      <input id="temperature" type="number" step="0.1" value="0.0">
    </div>
  </div>
  <textarea id="prompt" placeholder="Ask something..."></textarea>
  <div class="row">
    <button onclick="send()">Send</button>
    <button onclick="resetConversation()">Reset</button>
  </div>
  <h2>Answer</h2>
  <pre id="answer"></pre>
  <h2>Stats</h2>
  <pre id="stats"></pre>
  <script>
    async function send() {
      const body = {
        prompt: document.getElementById('prompt').value,
        mode: document.getElementById('mode').value,
        max_new_tokens: Number(document.getElementById('max_new_tokens').value),
        temperature: Number(document.getElementById('temperature').value),
      };
      const res = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      const data = await res.json();
      document.getElementById('answer').textContent = data.answer || data.error;
      document.getElementById('stats').textContent = JSON.stringify(data.stats, null, 2);
    }
    async function resetConversation() {
      await fetch('/api/reset', { method: 'POST' });
      document.getElementById('answer').textContent = '';
      document.getElementById('stats').textContent = '';
      document.getElementById('prompt').value = '';
    }
  </script>
</body>
</html>
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local web chat UI for DFlash on Apple Silicon.")
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--draft-model", default="z-lab/Qwen3-8B-DFlash-b16")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    parser.add_argument("--attn-implementation", choices=["eager", "sdpa"], default="eager")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    runtime = ChatRuntime(
        args.model,
        args.draft_model,
        device_name=args.device,
        dtype_name=args.dtype,
        attn_implementation=args.attn_implementation,
    )
    state = {"messages": []}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path != "/":
                self._send(404, b"not found", "text/plain; charset=utf-8")
                return
            self._send(200, HTML.encode("utf-8"), "text/html; charset=utf-8")

        def do_POST(self) -> None:  # noqa: N802
            if self.path == "/api/reset":
                with lock:
                    state["messages"] = []
                self._send(200, b"{}", "application/json")
                return

            if self.path != "/api/chat":
                self._send(404, b'{"error":"not found"}', "application/json")
                return

            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
            prompt = str(payload.get("prompt", "")).strip()
            mode = str(payload.get("mode", "dflash")).strip()
            max_new_tokens = int(payload.get("max_new_tokens", 128))
            temperature = float(payload.get("temperature", 0.0))

            if not prompt:
                self._send(400, b'{"error":"prompt is required"}', "application/json")
                return

            with lock:
                messages = list(state["messages"])
                messages.append({"role": "user", "content": prompt})
                if mode == "compare":
                    results = runtime.compare(
                        messages,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                    )
                    answer = results["dflash"].text
                    stats = {
                        "ar": stats_to_dict(results["ar"].stats),
                        "dflash": stats_to_dict(results["dflash"].stats),
                    }
                else:
                    result = runtime.generate(
                        messages,
                        mode=mode,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                    )
                    answer = result.text
                    stats = {mode: stats_to_dict(result.stats)}

                state["messages"] = messages + [{"role": "assistant", "content": answer}]

            body = json.dumps({"answer": answer, "stats": stats}).encode("utf-8")
            self._send(200, body, "application/json")

        def log_message(self, format: str, *args) -> None:  # noqa: A003
            return

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"serving http://{args.host}:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
