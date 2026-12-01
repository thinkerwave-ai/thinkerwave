"""A local page for turning drafts into labelled cases. Log text is untrusted, so the server is locked down.

* Bound to 127.0.0.1 only. A random 32-byte token is required on every request: in the query string for
  the page (``?t=``), in the ``X-Metis-Token`` header for everything else.
* Requests whose Host is not 127.0.0.1:<port> or localhost:<port> are refused (DNS rebinding), as is any
  request whose Origin is present and is not one of those two origins.
* Case text never goes into HTML: the page is a fixed template and the text arrives as JSON that the
  page script writes with ``textContent``. A strict Content-Security-Policy backs this up.
* Only a person's decisions are saved. A suggestion from ``--draft-with`` is shown as "suggested,
  unconfirmed" and is saved only if the person confirms it (label_source "confirmed-draft").
"""

from __future__ import annotations

import hmac
import json
import os
import secrets
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Literal
from urllib.parse import parse_qs, urlsplit

from metis import providers
from metis.cases import Case, CaseFileError, load_cases
from metis.errors import UsageError
from metis.importers import REDACTED, Draft
from metis.prices import PRICES, cost_usd, price_key
from metis.providers import ModelReply, ProviderError, call_model

Existing = Literal["refuse", "append", "force"]
MAX_BODY = 1_000_000
MAX_TEXT = 20_000
_TEMPLATE = Path(__file__).parent / "templates" / "label.html"
SUGGEST_SYSTEM = ("You suggest an answer to one case for a human reviewer, who will confirm or correct it. "
                  "Reply with the answer only, no explanation.")


# ---------- --draft-with ----------

@dataclass
class SuggestReport:
    suggested: int = 0
    errors: int = 0
    spent: float = 0.0
    stopped: str | None = None  # why suggesting stopped early, if it did
    first_error: str | None = None  # first provider error message (never holds a key)


_CONFIG_ERRORS = ("environment variable", "provider prefix", "unknown provider", "check your API key",
                  "needs boto3", "contains a URL")


async def suggest_answers(drafts: list[Draft], model: str, *, max_spend: float | None = None,
                          task: str = "", prices: dict[str, tuple[float, float]] | None = None) -> SuggestReport:
    """Ask ``model`` for a suggested answer per draft (sets ``Draft.suggested``). A failed call gives none."""
    providers.check_provider_env(model)  # a missing key stops here, before any call
    table = {**PRICES, **(prices or {})}
    if max_spend is not None and price_key(model) not in table:
        raise UsageError(f"no price known for {model}, so --max-spend cannot be enforced; "
                         "add it under `prices:` in agent.yaml or drop --max-spend")
    system = SUGGEST_SYSTEM + (f"\n\nWhat the agent is for: {task}" if task else "")
    rep = SuggestReport()
    for d in drafts:
        if d.expected is not None:
            continue
        if max_spend is not None and rep.spent >= max_spend:
            rep.stopped = f"spend limit ${max_spend:g} reached"
            break
        try:
            reply: ModelReply = await call_model(model, system, d.input[:8000], 300)
        except Exception as exc:  # noqa: BLE001  any provider failure means "no suggestion for this case"
            rep.errors += 1
            msg = str(exc) if isinstance(exc, ProviderError) else type(exc).__name__
            rep.first_error = rep.first_error or msg
            if isinstance(exc, ProviderError) and any(m in msg for m in _CONFIG_ERRORS):
                rep.stopped = f"configuration problem, not retrying: {msg}"
                break
            continue
        c = cost_usd(reply, table)
        if max_spend is not None:
            if c is None:
                rep.stopped = "spend could not be measured (no token counts); stopped to respect --max-spend"
            else:
                rep.spent += c
        text = reply.text.strip()
        if reply.stop == "max_tokens" or not text:
            rep.errors += 1
        else:
            d.suggested = text[:MAX_TEXT]
            rep.suggested += 1
        if rep.stopped:
            break
    return rep


# ---------- saving ----------

class _Refused(Exception):
    pass


def _candidate(d: Draft) -> tuple[str, str, str] | None:
    """(kind, text, label_source) that key 1 would confirm, or None."""
    if d.expected == REDACTED:
        return None
    if d.expected:
        return "expected", d.expected, d.label_source if d.label_source in ("human", "correction") else "human"
    if d.suggested:
        return "suggested", d.suggested, "confirmed-draft"
    if d.agent_answer:
        return "agent_answer", d.agent_answer, "human"
    return None


def _write_atomic(path: Path, cases: list[Case]) -> None:
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    try:
        with open(tmp, "wb") as f:
            for c in cases:
                f.write((json.dumps(c.model_dump(), ensure_ascii=False) + "\n").encode("utf-8"))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _json(obj: object) -> bytes:
    # Escape <, > and & so the bytes are inert even if someone ever embeds them in HTML.
    s = json.dumps(obj)
    return s.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026").encode("ascii")


# ---------- server ----------

class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    def __init__(self, port: int, drafts: list[Draft], out_path: Path, existing: Existing,
                 decisions_path: Path | None = None) -> None:
        self.drafts = {d.id: d for d in drafts}
        self.order = [d.id for d in drafts]
        self.out_path = out_path
        self.existing = existing
        self.token = secrets.token_urlsafe(32)
        self.decisions: dict[str, dict] = {}
        self.decisions_path = decisions_path
        # Drafts that already carry an expected answer (a correction, a promptfoo assert) start confirmed.
        self.prelabelled = 0
        for d in drafts:
            if d.expected and d.expected != REDACTED:  # a redacted label needs a human
                self.prelabelled += 1
                self.decisions[d.id] = {"action": "confirm", "text": d.expected,
                                        "label_source": d.label_source if d.label_source in ("human", "correction")
                                        else "human"}
        self._restore()
        self.lock = threading.Lock()
        self.done = threading.Event()
        self.result: dict | None = None
        super().__init__(("127.0.0.1", port), _Handler)
        p = self.server_address[1]
        self.allowed_hosts = {f"127.0.0.1:{p}", f"localhost:{p}"}
        self.allowed_origins = {f"http://127.0.0.1:{p}", f"http://localhost:{p}"}

    def _restore(self) -> None:
        """Reload decisions saved by an earlier session on the same drafts (later lines win)."""
        if not self.decisions_path or not self.decisions_path.exists():
            return
        for line in self.decisions_path.read_bytes().split(b"\n"):
            try:
                row = json.loads(line.decode("utf-8"))
                i, dec = row["id"], row["decision"]
                ok = (i in self.drafts and isinstance(dec, dict) and (
                    dec["action"] == "skip"
                    or (dec["action"] in ("confirm", "correct") and isinstance(dec["text"], str) and dec["text"].strip()
                        and dec["label_source"] in ("human", "correction", "confirmed-draft"))))
            except (ValueError, KeyError, TypeError):
                continue
            if ok:
                self.decisions[i] = {k: dec[k] for k in ("action", "text", "label_source") if k in dec}

    def _persist(self, id: str, dec: dict) -> None:
        if not self.decisions_path:
            return
        try:
            self.decisions_path.parent.mkdir(exist_ok=True, parents=True)
            with open(self.decisions_path, "ab") as f:
                f.write((json.dumps({"id": id, "decision": dec}, ensure_ascii=False) + "\n").encode("utf-8"))
                f.flush()
                os.fsync(f.fileno())
        except OSError:
            raise _Refused("could not save your progress to disk") from None

    def state(self) -> dict:
        cases = []
        for i in self.order:
            d = self.drafts[i]
            cand = _candidate(d)
            cases.append({"id": d.id, "input": d.input, "agent_answer": d.agent_answer, "suggested": d.suggested,
                          "expected": d.expected, "label_source": d.label_source,
                          "candidate": cand[0] if cand else None})
        return {"cases": cases, "decisions": self.decisions, "prelabelled": self.prelabelled}

    def decide(self, body: object) -> dict:
        if not isinstance(body, dict):
            raise _Refused("body must be an object")
        d = self.drafts.get(body.get("id")) if isinstance(body.get("id"), str) else None
        if d is None:
            raise _Refused("unknown case id")
        action = body.get("action")
        if action == "skip":
            dec = {"action": "skip"}
        elif action == "confirm":
            cand = _candidate(d)
            if cand is None:
                raise _Refused("this case has nothing to confirm; type an answer")
            dec = {"action": "confirm", "text": cand[1], "label_source": cand[2]}
        elif action == "correct":
            text = body.get("text")
            if not isinstance(text, str) or not text.strip():
                raise _Refused("an answer is required")
            if len(text) > MAX_TEXT:
                raise _Refused(f"answer is longer than {MAX_TEXT} characters")
            dec = {"action": "correct", "text": text, "label_source": "human"}
        else:
            raise _Refused("unknown action")
        with self.lock:
            self._persist(d.id, dec)
            self.decisions[d.id] = dec
        return dec

    def finish(self) -> dict:
        with self.lock:
            new = [Case(id=i, input=self.drafts[i].input, expected=dec["text"], label_source=dec["label_source"])
                   for i in self.order if (dec := self.decisions.get(i)) and dec["action"] != "skip"]
            if not new:
                raise _Refused("nothing is labelled yet: confirm or type an answer for at least one case")
            out, kept = self.out_path, 0
            merged = new
            added = len(new)
            if out.exists():
                if self.existing == "refuse":
                    raise _Refused(f"{out} already exists; restart with --append or --force")
                if self.existing == "append":
                    try:
                        old = load_cases(out)
                    except CaseFileError as exc:
                        raise _Refused(f"existing {out.name} is not readable ({exc}); nothing was changed") from None
                    have = {c.id for c in old}
                    kept = sum(c.id in have for c in new)
                    merged = old + [c for c in new if c.id not in have]
                    added = len(merged) - len(old)
            _write_atomic(out, merged)
            self.result = {"saved": len(merged) if self.existing == "append" else len(new),
                           "path": str(out), "kept_existing_duplicates": kept, "added": added}
        self.done.set()
        return self.result


class _Handler(BaseHTTPRequestHandler):
    server: _Server
    server_version = "metis"
    sys_version = ""

    def log_message(self, *args: object) -> None:  # request lines contain the token: log nothing
        return

    def _send(self, status: int, body: bytes, ctype: str = "application/json", nonce: str | None = None) -> None:
        nonce = nonce or secrets.token_urlsafe(16)
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; "
                         f"script-src 'nonce-{nonce}'; connect-src 'self'")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _err(self, status: int, msg: str) -> None:
        self._send(status, _json({"error": msg}))

    def _authorised(self, path: str, query: str) -> bool:
        s = self.server
        if self.headers.get("Host", "").lower() not in s.allowed_hosts:
            self._err(403, "forbidden")
            return False
        origin = self.headers.get("Origin")
        if origin is not None and origin not in s.allowed_origins:
            self._err(403, "forbidden")
            return False
        tok = self.headers.get("X-Metis-Token")
        if tok is None and self.command == "GET" and path == "/":
            tok = (parse_qs(query).get("t") or [""])[0]
        if tok is None or not hmac.compare_digest(tok.encode("utf-8", "replace"), s.token.encode()):
            self._err(403, "forbidden")
            return False
        return True

    def do_GET(self) -> None:
        u = urlsplit(self.path)
        if not self._authorised(u.path, u.query):
            return
        if u.path == "/":
            nonce = secrets.token_urlsafe(16)
            page = _TEMPLATE.read_text(encoding="utf-8").replace("__NONCE__", nonce)
            self._send(200, page.encode("utf-8"), "text/html; charset=utf-8", nonce)
        elif u.path == "/api/state":
            with self.server.lock:
                body = _json(self.server.state())
            self._send(200, body)
        else:
            self._err(404, "not found")

    def do_POST(self) -> None:
        u = urlsplit(self.path)
        if not self._authorised(u.path, u.query):
            return
        if u.path not in ("/api/decision", "/api/finish"):
            self._err(404, "not found")
            return
        try:
            n = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self._err(400, "Content-Length required")
            return
        if n < 0 or n > MAX_BODY:
            self._err(413, "request too large")
            return
        try:
            body = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
        except (UnicodeDecodeError, ValueError):
            self._err(400, "body is not valid JSON")
            return
        try:
            if u.path == "/api/decision":
                self._send(200, _json({"decision": self.server.decide(body)}))
            else:
                self._send(200, _json(self.server.finish()))
        except _Refused as exc:
            self._err(400 if u.path == "/api/decision" else 409, str(exc))

    def _method_not_allowed(self) -> None:
        self._err(405, "method not allowed")

    do_PUT = do_DELETE = do_PATCH = do_OPTIONS = do_HEAD = _method_not_allowed


class LabelerHandle:
    def __init__(self, server: _Server) -> None:
        self._server = server
        self.port: int = server.server_address[1]
        self.server_address: tuple = server.server_address
        self.token = server.token
        self.url = f"http://127.0.0.1:{self.port}/?t={self.token}"
        self.done = server.done
        self._thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)

    @property
    def result(self) -> dict | None:
        return self._server.result

    def wait(self, timeout: float | None = None) -> bool:
        return self.done.wait(timeout)

    def shutdown(self) -> None:
        if self._thread.is_alive():
            self._server.shutdown()
            self._thread.join(timeout=5)
        self._server.server_close()


def start_labeler(drafts: list[Draft], out_path: Path, *, port: int = 0, existing: Existing = "refuse",
                  decisions_path: Path | None = None) -> LabelerHandle:
    """Start the page on 127.0.0.1 in a background thread. ``port=0`` picks a free port.

    With ``decisions_path`` each decision is appended there (fsync) as it is made and reloaded on the next
    start, so Ctrl-C does not lose work. Suggestions are never written unless a person confirmed them."""
    out_path = Path(out_path)
    if existing not in ("refuse", "append", "force"):
        raise UsageError("existing must be refuse, append or force")
    if existing == "refuse" and out_path.exists():
        raise UsageError(f"{out_path} already exists; use --append to add to it or --force to replace it")
    ids = [d.id for d in drafts]
    if len(set(ids)) != len(ids):
        raise UsageError("drafts have duplicate ids")
    handle = LabelerHandle(_Server(port, drafts, out_path, existing, Path(decisions_path) if decisions_path else None))
    handle._thread.start()
    return handle
