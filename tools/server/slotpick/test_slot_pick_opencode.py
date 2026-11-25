"""End-to-end OpenCode-shaped slot-pick suite (TODO #112, plan slot-pick-robust section 1.4).

Drives a CPU llama-server (`-np 2 -kvu`, `LLAMA_SLOT_PICK_EXTEND=1`) with token-array `/completion` requests and
judges every response against SlotOracle, a slot model built from the requests and responses only (never from the
server's pick lines). Stdlib plus pytest only.

Env:
  SLOTPICK_SERVER_BIN   llama-server to launch
  SLOTPICK_MODEL        non-hybrid GGUF (strict and RAM arms)
  SLOTPICK_HYBRID_MODEL hybrid GGUF (optional; the hybrid arm is skipped without it)
  SLOTPICK_URL          an already running server: nothing is launched, S11, the sps sweep and the launched arms skip
  SLOTPICK_HYBRID       1: rule 2 becomes "cache_n at most the LCP, reported" (set by hand for the rig's 27B)
  SLOTPICK_SCALE        float, multiplies every token size of section 1.4 (default 1.0)
  SLOTPICK_LOG_DIR      server logs and per-request JSONL (default <tmp>/slotpick)

Desktop runs: the i7-2600K reads ~10 prompt tokens/s on the 3B (measured 2026-11-23, CPU shared with other load), so
run with SLOTPICK_SCALE=0.1: every arm, hybrid included, took ~57 min wall-clock; at 1.0 the reads are ~10x. The shapes
whose outcome depends on a ratio (S3, S7: f_sim against -sps) size their user text from the shared prefix so the
ratio holds at any scale, and raise ShapeError if it does not.

Known-bad scenarios carry xfail(strict=True, raises=RuleViolation): a timeout or a crash is never counted as the
expected failure, and a scenario that starts passing fails the run until it leaves KNOWN_BAD.

Pass rule (section 1.3): rule 1, a request that is not the live main conversation and is served on the main's slot is
an eviction; a main turn that extends the previous one must reuse at least prev prompt + reply - n_tail - 1. Rule 2,
cache_n equals the LCP with the chosen slot's cached tokens (capped at prompt - 1). Each scenario also asserts the
oracle's acceptable slots (predict), which carries the per-scenario "what must hold" of the table.
"""

import http.client
import json
import os
import random
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

import pytest

SERVER_BIN = os.environ.get("SLOTPICK_SERVER_BIN", "")
MODEL = os.environ.get("SLOTPICK_MODEL", "")
HYBRID_MODEL = os.environ.get("SLOTPICK_HYBRID_MODEL", "")
URL = os.environ.get("SLOTPICK_URL", "").rstrip("/")
HYBRID_ENV = os.environ.get("SLOTPICK_HYBRID", "") == "1"
SCALE = float(os.environ.get("SLOTPICK_SCALE", "1.0"))
LOG_DIR = os.environ.get("SLOTPICK_LOG_DIR") or os.path.join(tempfile.gettempdir(), "slotpick")

N_SLOTS = 2
N_TAIL = 1  # LLAMA_SLOT_PICK_EXTEND
CTX = 16384
# the chat template's first few tokens (<|im_start|>system\n): the only tokens a review shares with the main
TEMPLATE = [151644, 8948, 198]

REQ_TIMEOUT = 3600
HEALTH_TIMEOUT = 600


def sz(n):
    return max(1, int(round(n * SCALE)))


class RuleViolation(AssertionError):
    """A wrong pick or a wrong reuse: the only failure a known-bad xfail may absorb."""


class OracleDrift(Exception):
    """The oracle's model of the server disagrees with a fact that is not about the pick (cached length)."""


class ShapeError(Exception):
    """A scenario's token shape does not hold (for example f_sim on the wrong side of -sps at this scale)."""


def lcp(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


# ---------------------------------------------------------------------------------------------------------------
# oracle
# ---------------------------------------------------------------------------------------------------------------


class SlotOracle:
    """Slot model from requests and responses only.

    Each slot holds the tokens it caches (prompt + reply minus the last sampled token, which is never decoded) and the
    conversation that wrote it. Live conversations (the main, plus any added with add_live) own their slot; every other
    conversation (a review, a title, a stale pinned prompt) is dead once answered and may be overwritten.
    """

    def __init__(self, n_slots=N_SLOTS, n_tail=N_TAIL, hybrid=False, ram=False):
        self.n_slots = n_slots
        self.n_tail = n_tail
        self.hybrid = hybrid
        self.ram = ram
        self.main = None
        self.live = set()
        self.reset()

    def reset(self):
        """Server restart: every slot is empty, and the main's next turn may read in full once."""
        self.tokens = [[] for _ in range(self.n_slots)]
        self.owner = [None] * self.n_slots
        self.partial = [False] * self.n_slots
        self.prev_main = None

    def set_main(self, conv_id):
        """A new main conversation (first one, or a compaction): the old main is dead."""
        if self.main is not None:
            self.live.discard(self.main)
        self.main = conv_id
        self.live.add(conv_id)
        self.prev_main = None

    def add_live(self, conv_id):
        self.live.add(conv_id)

    def main_slot(self):
        if self.main is None:
            return None
        for i, o in enumerate(self.owner):
            if o == self.main:
                return i
        return None

    def _own(self, conv_id):
        if conv_id not in self.live:
            return None
        for i, o in enumerate(self.owner):
            if o == conv_id:
                return i
        return None

    def predict(self, conv_id, prompt_tokens, busy=(), id_slot=None):
        """The acceptable slots for this request, given the slots busy when it was sent."""
        if id_slot is not None:
            return {id_slot % self.n_slots}
        idle = [i for i in range(self.n_slots) if i not in busy]
        own = self._own(conv_id)
        if own is not None and own in idle:
            return {own}
        # a slot no live conversation owns: empty, a dead review or title, a stale prompt
        free = [i for i in idle if self.owner[i] is None or self.owner[i] not in self.live]
        if free:
            return set(free)
        ms = self.main_slot()
        others = [i for i in idle if i != ms]
        if others:
            return set(others)
        # every idle slot holds the live main: the request must wait for a busy one
        waits = {i for i in busy if i != ms}
        return waits or set(range(self.n_slots))

    def cache_bounds(self, slot, prompt_tokens):
        """(lo, hi, exact) for cache_n on `slot`. Exact is the LCP capped at prompt - 1 (at least one token is
        evaluated). A RAM restore may raise it (hi = prompt - 1); a hybrid model may lower it (lo = 0); an aborted
        read left an unknown prefix (lo = 0)."""
        exact = min(lcp(self.tokens[slot], prompt_tokens), len(prompt_tokens) - 1)
        lo, hi = exact, exact
        if self.ram:
            hi = len(prompt_tokens) - 1
        if self.hybrid or self.partial[slot]:
            lo = 0
        return lo, hi, exact

    def expected_cache_n(self, slot, prompt_tokens):
        return self.cache_bounds(slot, prompt_tokens)[2]

    def _evicts(self, conv_id, slot):
        ms = self.main_slot()
        return conv_id != self.main and ms is not None and slot == ms

    def observe(self, conv_id, slot, prompt_tokens, reply_tokens, cache_n, label=""):
        """Judge one answered request (rules 1 and 2), then record what the slot now caches. Returns the problems."""
        tag = f"{label or conv_id}: slot {slot}, cache_n {cache_n}"
        problems = []
        if self._evicts(conv_id, slot):
            problems.append(f"{tag}: rule 1, evicts the live main ({self.main}) from slot {slot}")
        if conv_id == self.main and self.prev_main is not None:
            pp, pr = self.prev_main
            prev = pp + pr
            if prompt_tokens[: len(prev)] == prev:
                floor = len(pp) + len(pr) - self.n_tail - 1
                if cache_n < floor:
                    problems.append(f"{tag}: rule 1, main turn reused {cache_n} < {floor} (prev prompt {len(pp)} "
                                    f"+ reply {len(pr)} - n_tail - 1)")
        lo, hi, exact = self.cache_bounds(slot, prompt_tokens)
        if not lo <= cache_n <= hi:
            problems.append(f"{tag}: rule 2, expected cache_n in [{lo}, {hi}] (LCP {exact}) on slot {slot}")
        self.tokens[slot] = list(prompt_tokens) + list(reply_tokens[:-1])
        self.owner[slot] = conv_id
        self.partial[slot] = False
        if conv_id == self.main:
            self.prev_main = (list(prompt_tokens), list(reply_tokens))
        return problems

    def evict(self, slot):
        """The slot's cells were cleared to make room in the unified pool (allowed once a deferred newcomer runs
        beside an idle main, user decision Q4): it holds nothing, and the main's next turn may re-read once."""
        self.tokens[slot] = []
        self.partial[slot] = False
        if self.owner[slot] == self.main:
            self.prev_main = None

    def abort(self, conv_id, slot, prompt_tokens, label=""):
        """A request the client closed mid-prompt: the slot now holds an unknown prefix of it."""
        problems = []
        if self._evicts(conv_id, slot):
            problems.append(f"{label or conv_id}: slot {slot} (aborted): rule 1, evicts the live main ({self.main})")
        self.tokens[slot] = list(prompt_tokens)
        self.owner[slot] = conv_id
        self.partial[slot] = True
        return problems


def test_oracle_self_check():
    """Section 4.2: a known 4-request sequence, no server."""
    o = SlotOracle(n_slots=2, n_tail=1)
    o.set_main("main")
    m1 = TEMPLATE + list(range(1000, 1010))
    # 1. the first main turn: both slots empty, either is fine, nothing to reuse
    assert o.predict("main", m1) == {0, 1}
    assert o.expected_cache_n(0, m1) == 0
    assert o.observe("main", 0, m1, [7, 8, 9, 10], 0) == []
    assert o.main_slot() == 0
    # 2. a review: never the main's slot
    r1 = TEMPLATE + list(range(5000, 5005))
    assert o.predict("rev1", r1) == {1}
    assert o.observe("rev1", 1, r1, [11, 12], 0) == []
    # 3. the main's next turn extends its slot: cached = m1 + reply minus its last token
    m2 = m1 + [7, 8, 9, 10] + list(range(2000, 2005))
    assert o.predict("main", m2) == {0}
    assert o.expected_cache_n(0, m2) == len(m1) + 3
    assert o.observe("main", 0, m2, [13], len(m1) + 3) == []
    # an identical retry reuses all but the last token
    assert o.expected_cache_n(0, m2) == len(m2) - 1
    # 4. a review served on the main's slot is red under rule 1, whatever its cache_n
    r2 = TEMPLATE + list(range(6000, 6010))
    assert o.predict("rev2", r2) == {1}
    p = o.observe("rev2", 0, r2, [14], 3)
    assert len(p) == 1 and "rule 1" in p[0]
    assert o.main_slot() is None
    # the main's next turn then re-reads: red under rule 1's second check
    m3 = m2 + [13] + [99]
    p = o.observe("main", 1, m3, [15], 3)
    assert any("reused 3" in x for x in p)
    # concurrency: the main idle on 0, a review busy on 1 -> the next review must wait for 1
    o2 = SlotOracle()
    o2.set_main("main")
    o2.observe("main", 0, m1, [7], 0)
    o2.observe("rev1", 1, r1, [8], 0)
    assert o2.predict("rev2", r2, busy={1}) == {1}
    # a second live conversation keeps its own slot; a stale pinned prompt is the one to overwrite
    o3 = SlotOracle()
    o3.set_main("A")
    o3.add_live("B")
    assert o3.observe("K", 0, TEMPLATE + [1] * 5, [2], 0) == []
    o3.observe("A", 1, m1, [7], 0)
    assert o3.predict("B", m1[:5] + [42]) == {0}
    # rule 2 bounds: a RAM restore may raise cache_n, a hybrid may lower it
    o4 = SlotOracle(ram=True)
    assert o4.cache_bounds(0, m1) == (0, len(m1) - 1, 0)
    o5 = SlotOracle(hybrid=True)
    o5.observe("x", 0, m1, [7, 8], 0)
    assert o5.cache_bounds(0, m1 + [7, 8, 9]) == (0, len(m1) + 1, len(m1) + 1)


# ---------------------------------------------------------------------------------------------------------------
# server harness
# ---------------------------------------------------------------------------------------------------------------


def _free_port():
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
    finally:
        s.close()


def _http(method, url, body=None, timeout=REQ_TIMEOUT):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


class Server:
    """A llama-server this suite launched (or, with SLOTPICK_URL, one it only talks to)."""

    def __init__(self, name, model=None, sps=0.1, cache_ram=0, ctx=CTX):
        self.name = name
        self.model = model
        self.sps = sps
        self.cache_ram = cache_ram
        self.ctx = ctx
        self.proc = None
        self.log = None
        self.n_starts = 0
        self.url = URL
        self.log_paths = []

    @property
    def launched(self):
        return not URL

    def start(self):
        if not self.launched:
            return
        os.makedirs(LOG_DIR, exist_ok=True)
        port = _free_port()
        self.url = f"http://127.0.0.1:{port}"
        suffix = "" if self.n_starts == 0 else f"-r{self.n_starts}"
        path = os.path.join(LOG_DIR, f"{self.name}{suffix}.log")
        self.log_paths.append(path)
        self.n_starts += 1
        self.log = open(path, "w", encoding="utf-8", errors="replace")
        env = dict(os.environ, LLAMA_SLOT_PICK_EXTEND=str(N_TAIL))
        args = [SERVER_BIN, "-m", self.model, "-np", str(N_SLOTS), "-kvu", "--no-cache-idle-slots", "-c", str(self.ctx),
                "--cache-ram", str(self.cache_ram), "--ctx-checkpoints", "8", "-sps", str(self.sps),
                "--port", str(port), "--host", "127.0.0.1", "-lv", "3"]
        self.proc = subprocess.Popen(args, stdout=self.log, stderr=subprocess.STDOUT, env=env)
        t0 = time.time()
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited with {self.proc.returncode} during load, see {path}")
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=5) as r:
                    if r.status == 200:
                        return
            except (urllib.error.URLError, OSError, http.client.HTTPException):
                pass
            if time.time() - t0 > HEALTH_TIMEOUT:
                raise RuntimeError(f"llama-server not healthy after {HEALTH_TIMEOUT} s, see {path}")
            time.sleep(0.5)

    def stop(self):
        """Never raises: teardown must always reach the kill."""
        p, self.proc = self.proc, None
        if p is not None:
            try:
                p.terminate()
                p.wait(30)
            except Exception:
                try:
                    p.kill()
                    p.wait(30)
                except Exception:
                    pass
        if self.log is not None:
            try:
                self.log.close()
            except Exception:
                pass
            self.log = None

    def restart(self):
        self.stop()
        self.start()

    def log_text(self):
        out = []
        for path in self.log_paths:
            try:
                with open(path, encoding="utf-8", errors="replace") as f:
                    out.append(f.read())
            except OSError:
                pass
        return "\n".join(out)


class Run:
    """One scenario against one server: sends requests, judges each against the oracle, writes JSONL."""

    def __init__(self, scenario, server, oracle, seed):
        self.scenario = scenario
        self.server = server
        self.oracle = oracle
        self.rng = random.Random(seed)
        self.problems = []
        self.drift = []
        self.waits = []
        self.n_req = 0
        os.makedirs(LOG_DIR, exist_ok=True)
        self.jsonl = open(os.path.join(LOG_DIR, f"{scenario}.jsonl"), "w", encoding="utf-8")

    # -- tokens ----------------------------------------------------------------------------------------------------

    def toks(self, n):
        return [self.rng.randrange(1000, 20000) for _ in range(n)]

    def rand(self, lo, hi):
        return sz(self.rng.randint(lo, hi))

    # -- requests --------------------------------------------------------------------------------------------------

    def _body(self, prompt, id_slot=None, stream=False):
        body = {"prompt": prompt, "n_predict": 4, "temperature": 0, "cache_prompt": True, "return_tokens": True}
        if id_slot is not None:
            body["id_slot"] = id_slot
        if stream:
            body["stream"] = True
        return body

    def post(self, prompt, id_slot=None, extra=None):
        t_sent = time.time()
        resp = _http("POST", self.server.url + "/completion", dict(self._body(prompt, id_slot), **(extra or {})))
        resp["_t"] = (t_sent, time.time())  # for wait_s
        return resp

    def post_any(self, prompt, extra=None):
        """POST that returns (status, body) instead of raising on an HTTP error (S15: a request may fail)."""
        body = dict(self._body(prompt), **(extra or {}))
        t_sent = time.time()
        try:
            resp = _http("POST", self.server.url + "/completion", body)
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode("utf-8", "replace")[:300]
        resp["_t"] = (t_sent, time.time())
        return 200, resp

    def post_stream(self, prompt, extra, generating):
        """Streamed POST: sets `generating` at the first sampled token, returns (status, resp) with the tokens joined
        and the final chunk's id_slot and timings, or (status, error text)."""
        host, port = self.server.url.split("//", 1)[1].rsplit(":", 1)
        c = http.client.HTTPConnection(host, int(port), timeout=REQ_TIMEOUT)
        t_sent = time.time()
        try:
            c.request("POST", "/completion", body=json.dumps(dict(self._body(prompt, stream=True), **extra)),
                      headers={"Content-Type": "application/json"})
            r = c.getresponse()
            if r.status != 200:
                return r.status, r.read().decode("utf-8", "replace")[:300]
            tokens, last = [], None
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith(("data:", "error:")):
                    continue
                payload = line.split(":", 1)[1].strip()
                if line.startswith("error:") or '"error"' in payload[:20]:
                    return 500, payload[:300]
                d = json.loads(payload)
                tokens += d.get("tokens") or []
                if tokens:
                    generating.set()
                last = d
                if d.get("stop"):
                    break
            if last is None:
                return 500, "empty stream"
            return 200, {"id_slot": last.get("id_slot"), "tokens": tokens, "timings": last.get("timings") or {},
                         "tokens_cached": last.get("tokens_cached"), "_t": (t_sent, time.time())}
        except (OSError, http.client.HTTPException, ValueError) as e:
            return 599, repr(e)[:300]
        finally:
            generating.set()
            c.close()

    def slots_busy(self):
        return {s["id"] for s in _http("GET", self.server.url + "/slots", timeout=30) if s.get("is_processing")}

    def wait_busy(self, exclude=(), timeout=600):
        t0 = time.time()
        while time.time() - t0 < timeout:
            busy = self.slots_busy() - set(exclude)
            if busy:
                return busy
            time.sleep(0.02)
        raise RuntimeError("no slot started processing")

    def wait_idle(self, timeout=REQ_TIMEOUT):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if not self.slots_busy():
                return
            time.sleep(0.2)
        raise RuntimeError("slots still busy")

    def judge(self, conv, label, prompt, resp, busy=(), id_slot=None):
        slot = resp["id_slot"]
        reply = resp.get("tokens") or []
        tm = resp.get("timings") or {}
        cache_n = tm.get("cache_n", -1)
        acceptable = self.oracle.predict(conv, prompt, busy=busy, id_slot=id_slot)
        lo, hi, exact = self.oracle.cache_bounds(slot, prompt)
        main_before = self.oracle.main_slot()
        problems = []
        if slot not in acceptable:
            problems.append(f"{label}: slot {slot}, cache_n {cache_n}: pick, acceptable {sorted(acceptable)} "
                            f"(main {self.oracle.main} on {main_before}, busy {sorted(busy)})")
        problems += self.oracle.observe(conv, slot, prompt, reply, cache_n, label=label)
        cached = resp.get("tokens_cached")
        want = len(prompt) + len(reply) - 1
        if cached is not None and cached != want:
            self.drift.append(f"{label}: tokens_cached {cached} != prompt {len(prompt)} + reply {len(reply)} - 1")
        if cache_n > exact:
            problems_info = f"restore: cache_n {cache_n} > LCP {exact} (src {tm.get('cache_src')})"
        else:
            problems_info = ""
        # wait_s: the time the request spent outside its own prompt read and generation (queued, deferred by the hold)
        t = resp.get("_t")
        wait_s = None
        if t is not None:
            wait_s = round((t[1] - t[0]) - ((tm.get("prompt_ms") or 0) + (tm.get("predicted_ms") or 0)) / 1000, 3)
            self.waits.append((label, wait_s))
        self.problems += problems
        self.n_req += 1
        rec = {"scenario": self.scenario, "label": label, "conv": conv, "slot": slot, "prompt_len": len(prompt),
               "reply_len": len(reply), "cache_n": cache_n, "prompt_n": tm.get("prompt_n"),
               "cache_src": tm.get("cache_src"), "acceptable": sorted(acceptable), "main_slot_before": main_before,
               "expected_cache_n": exact, "bounds": [lo, hi], "busy": sorted(busy), "problems": problems,
               "info": problems_info, "wait_s": wait_s, "t": round(time.time(), 3)}
        self.jsonl.write(json.dumps(rec) + "\n")
        self.jsonl.flush()
        return resp

    def send(self, conv, label, prompt, id_slot=None):
        return self.judge(conv, label, prompt, self.post(prompt, id_slot), id_slot=id_slot)

    def send_pair(self, first, second):
        """Concurrency: `second` is sent once `first`'s prompt processing has started. Each is (conv, label, prompt).
        Judged in dispatch order; the second sees the first's slot as busy."""
        return self.send_concurrent([first, second])

    def send_concurrent(self, reqs, gap_s=0.3, held=False):
        """The first of `reqs` is sent, then once its prompt processing has started the others, `gap_s` apart (so
        their arrival order is known). Judged in arrival order; each later one sees the first's slot as busy, or with
        `held` as idle (it must wait for the first and is judged as served after it, S17). An optional fourth item
        is extra request fields (S17: the first generates for a while)."""
        out = [None] * len(reqs)
        errs = []

        def worker(i, prompt, extra):
            try:
                out[i] = self.post(prompt, extra=extra)
            except Exception as e:  # surfaced below
                errs.append(e)

        before = self.slots_busy()
        threads = [threading.Thread(target=worker, args=(i, r[2], r[3] if len(r) > 3 else None))
                   for i, r in enumerate(reqs)]
        threads[0].start()
        self.wait_busy(exclude=before)
        for th in threads[1:]:
            th.start()
            time.sleep(gap_s)
        for th in threads:
            th.join()
        if errs:
            raise errs[0]
        self.judge(reqs[0][0], reqs[0][1], reqs[0][2], out[0])
        for r, resp in zip(reqs[1:], out[1:]):
            self.judge(r[0], r[1], r[2], resp, busy=() if held else {out[0]["id_slot"]})
        return out

    def send_aborted(self, conv, label, prompt, after_s=0.5):
        """Stream the request, close the connection 0.5 s into prompt processing; the slot is read from /slots."""
        before = self.slots_busy()
        host, port = self.server.url.split("//", 1)[1].rsplit(":", 1)
        c = http.client.HTTPConnection(host, int(port), timeout=REQ_TIMEOUT)
        c.request("POST", "/completion", body=json.dumps(self._body(prompt, stream=True)),
                  headers={"Content-Type": "application/json"})
        busy = self.wait_busy(exclude=before)
        time.sleep(after_s)
        try:
            c.sock.close()
        finally:
            c.close()
        slot = min(busy)
        self.wait_idle()
        problems = self.oracle.abort(conv, slot, prompt, label=label)
        self.problems += problems
        self.jsonl.write(json.dumps({"scenario": self.scenario, "label": label, "conv": conv, "slot": slot,
                                     "prompt_len": len(prompt), "aborted": True, "problems": problems}) + "\n")
        self.jsonl.flush()
        return slot

    def note(self, rec):
        self.jsonl.write(json.dumps(dict({"scenario": self.scenario}, **rec)) + "\n")
        self.jsonl.flush()

    def finish(self):
        # wait_s per arm: one summary line in the JSONL and in <LOG_DIR>/wait_s.tsv (and on stdout, shown with -s)
        if self.waits:
            ws = [w for _, w in self.waits]
            top = sorted(self.waits, key=lambda x: -x[1])[:3]
            self.note({"label": "wait_s", "n": len(ws), "max": max(ws), "total": round(sum(ws), 3), "top": top})
            line = (f"{self.scenario}\tn {len(ws)}\tmax {max(ws):.3f}\ttotal {sum(ws):.3f}\t"
                    + " ".join(f"{lb}={w:.3f}" for lb, w in top))
            print("wait_s " + line)
            with open(os.path.join(LOG_DIR, "wait_s.tsv"), "a", encoding="utf-8") as f:
                f.write(line + "\n")
        self.jsonl.close()
        if self.drift:
            raise OracleDrift("\n".join(self.drift))
        if self.problems:
            raise RuleViolation(f"{self.scenario}: {len(self.problems)} problems in {self.n_req} requests\n"
                                + "\n".join(self.problems))


class Conv:
    """A conversation that grows turn by turn: each turn appends the previous reply exactly, then new tokens."""

    def __init__(self, run, conv_id, head):
        self.run = run
        self.id = conv_id
        self.prompt = list(head)  # everything sent so far plus the last reply
        self.bounds = []  # (start, end) of each turn's added tokens

    def next_prompt(self, add):
        return self.prompt + list(add)

    def turn(self, label, add):
        prompt = self.next_prompt(add)
        self.bounds.append((len(self.prompt), len(prompt)))
        resp = self.run.send(self.id, label, prompt)
        self.prompt = prompt + (resp.get("tokens") or [])
        return resp

    def resend(self, label, prompt):
        """A turn whose prompt is not an extension (an edit, a prune); the conversation continues from it."""
        resp = self.run.send(self.id, label, prompt)
        self.prompt = prompt + (resp.get("tokens") or [])
        return resp


def shape(cond, msg):
    if not cond:
        raise ShapeError(msg)


# ---------------------------------------------------------------------------------------------------------------
# token shapes (section 1.4 defaults at SLOTPICK_SCALE 1.0)
# ---------------------------------------------------------------------------------------------------------------


def sys_main(run):
    return TEMPLATE + run.toks(sz(600))


def sys_rev(run):
    return TEMPLATE + run.toks(sz(200))


def sys_title(run):
    return TEMPLATE + run.toks(sz(100))


def user_len_for(shared, f_sim):
    """User text length so that shared / (shared + n) is about f_sim."""
    return max(1, int(round(shared / f_sim)) - shared)


def s2_traffic(run, main, rev_sys, rounds, tag=""):
    for i in range(rounds):
        main.turn(f"{tag}main+{i}", run.toks(run.rand(150, 400)))
        run.send(f"{tag}rev{i}", f"{tag}rev{i}", rev_sys + run.toks(run.rand(150, 2000)))


def new_main(run, conv_id="main", first=None):
    run.oracle.set_main(conv_id)
    m = Conv(run, conv_id, sys_main(run))
    m.turn(f"{conv_id}1", run.toks(first if first is not None else run.rand(150, 400)))
    return m


# ---------------------------------------------------------------------------------------------------------------
# scenarios: each takes a Run and drives it; the test wrappers pick the server arm
# ---------------------------------------------------------------------------------------------------------------


def sc_s1(run):
    """Main alone, 20 turns: every turn after the first on one slot, reuse per rule 2."""
    m = new_main(run)
    for i in range(2, 21):
        m.turn(f"main{i}", run.toks(run.rand(150, 400)))


def sc_s2(run):
    """Main turn then one fresh review, 10 times."""
    run.oracle.set_main("main")
    m = Conv(run, "main", sys_main(run))
    s2_traffic(run, m, sys_rev(run), 10)


def sc_s3(run):
    """Two fresh reviews back to back after one main turn; R2's f_sim against R1 between 0.1 and 0.5 (0.118)."""
    new_main(run, first=sz(400))
    rs = sys_rev(run)
    run.send("rev1", "rev1", rs + run.toks(sz(300)))
    n2 = user_len_for(len(rs), 0.118)
    f = len(rs) / (len(rs) + n2)
    shape(0.1 < f < 0.5, f"S3 R2 f_sim {f:.3f} not in (0.1, 0.5)")
    run.send("rev2", "rev2", rs + run.toks(n2))


# The server picks a slot for a new task only between batches: a request whose prompt is one batch and whose reply
# is a token or two is released before a task that arrived during its read is ever picked, so a hold is never reached
# (seen 2026-11-23 in S4b and S17). The first request of a concurrency scenario that tests a hold generates for a while
GEN = {"n_predict": 24, "ignore_eos": True}


def sc_s4(run):
    """Two fresh reviews sent concurrently while the main is idle: R2 must not take the main's slot."""
    new_main(run, first=sz(400))
    rs = sys_rev(run)
    r1 = rs + run.toks(sz(600))
    r2 = rs + run.toks(sz(600) + 7)  # the same length gives the same prompt_n on a hybrid (full re-read, no checkpoint below the shared prefix)
    out = run.send_pair(("rev1", "rev1", r1, GEN), ("rev2", "rev2", r2))
    _check_held(run, "rev2", out[1])


def sc_s4b(run):
    """Three fresh reviews: R2 and R3 sent while R1 is busy and the main idle. Neither may take the main's slot; both
    wait for R1's slot (the hold) and are served in arrival order (a release requeues every deferred task in FIFO
    order: R2 runs, R3 is held again until R2's release). The three differ in length (+0, +7, +14), so each has its own prompt_n
    on a hybrid and its log lines can be told apart."""
    new_main(run, first=sz(400))
    rs = sys_rev(run)
    revs = [(f"rev{i}", f"rev{i}", rs + run.toks(sz(600) + 7 * (i - 1))) for i in (1, 2, 3)]
    out = run.send_concurrent([revs[0] + (GEN,)] + revs[1:])
    _check_held(run, "rev2", out[1])
    _check_held(run, "rev3", out[2])
    done = [r["_t"][1] for r in out[1:]]
    if done != sorted(done):
        run.problems.append(f"S4b: the held reviews finished out of arrival order (rev2 {done[0]:.3f}, rev3 "
                            f"{done[1]:.3f})")


def sc_s5(run):
    """Title call concurrent with the main's first turn, then S2 traffic."""
    run.oracle.set_main("main")
    m = Conv(run, "main", sys_main(run))
    m1 = m.next_prompt(run.toks(run.rand(150, 400)))
    title = sys_title(run) + run.toks(sz(50))
    main_resp, _ = run.send_pair(("main", "main1", m1), ("title", "title", title))
    m.bounds.append((len(m.prompt), len(m1)))
    m.prompt = m1 + (main_resp.get("tokens") or [])
    s2_traffic(run, m, sys_rev(run), 4)


def sc_s6(run):
    """The #112 smoke: slot 0 holds a stale 400-token prompt (pinned by id_slot 0), then ABAB of two conversations
    sharing a 3000-token system prompt. A and B each keep their own slot; the stale slot is the one overwritten."""
    run.send("K", "K0", TEMPLATE + run.toks(sz(400)), id_slot=0)
    shared = TEMPLATE + run.toks(sz(3000))
    run.oracle.set_main("A")
    run.oracle.add_live("B")
    a = Conv(run, "A", shared)
    b = Conv(run, "B", shared)
    a.turn("A1", run.toks(sz(1377)))
    b.turn("B1", run.toks(sz(1487)))
    a.turn("A2", run.toks(sz(300)))
    b.turn("B2", run.toks(sz(300)))


def sc_s7(run):
    """Main ~5k on the older slot, previous review ~1.2k; a new review with 2000 tokens of user text, f_sim 0.09."""
    new_main(run, first=sz(4400))
    rs = sys_rev(run)
    run.send("rev1", "rev1", rs + run.toks(sz(1000)))
    n2 = max(sz(2000), user_len_for(len(rs), 0.09))
    f = len(rs) / (len(rs) + n2)
    shape(f < 0.1, f"S7 R2 f_sim {f:.3f} not under 0.1")
    run.send("rev2", "rev2", rs + run.toks(n2))


def sc_s8(run):
    """Partial prefix: the main's last user message edited (retry), then an older tool output pruned."""
    m = new_main(run, first=sz(2000))
    for i in range(2, 5):
        m.turn(f"main{i}", run.toks(run.rand(300, 600)))
    run.send("rev1", "rev1", sys_rev(run) + run.toks(sz(600)))
    # edit: drop the last turn's user text, send a different one
    start, _ = m.bounds[-1]
    m.resend("main-edit", m.prompt[:start] + run.toks(sz(200)))
    # prune: the second turn's tool output replaced by a short placeholder
    s2, e2 = m.bounds[1]
    shape(s2 > 0 and e2 < len(m.prompt), "S8 prune range")
    m.resend("main-prune", m.prompt[:s2] + run.toks(sz(20)) + m.prompt[e2:] + run.toks(sz(150)))


def sc_s8b(run):
    """S8's edited retry with the other slot still empty (no review yet): the main must stay on its own slot."""
    m = new_main(run, first=sz(2000))
    m.turn("main2", run.toks(run.rand(300, 600)))
    start, _ = m.bounds[-1]
    m.resend("main-edit", m.prompt[:start] + run.toks(sz(200)))


def sc_s9(run):
    """As S3, but the reviews share the MAIN system prompt."""
    run.oracle.set_main("main")
    sm = sys_main(run)
    m = Conv(run, "main", sm)
    m.turn("main1", run.toks(sz(400)))
    run.send("rev1", "rev1", sm + run.toks(sz(300)))
    run.send("rev2", "rev2", sm + run.toks(sz(1500)))


def sc_s11(run):
    """Server restart after main turn 5, then S2 traffic: one full main re-read allowed."""
    m = new_main(run)
    for i in range(2, 6):
        m.turn(f"main{i}", run.toks(run.rand(150, 400)))
    run.server.restart()
    run.oracle.reset()
    s2_traffic(run, m, sys_rev(run), 4)


def sc_s12(run):
    """Compaction: the main replaced by SYS_MAIN + a 300-token summary (a new conversation), then S2 traffic. The new
    main is never evicted; the dead old main may be."""
    run.oracle.set_main("main")
    sm = sys_main(run)
    m = Conv(run, "main", sm)
    m.turn("main1", run.toks(sz(2000)))
    for i in range(2, 4):
        m.turn(f"main{i}", run.toks(run.rand(150, 400)))
    rs = sys_rev(run)
    run.send("rev0", "rev0", rs + run.toks(run.rand(150, 2000)))
    run.oracle.set_main("main2")
    m2 = Conv(run, "main2", sm)
    m2.turn("main2-1", run.toks(sz(300)))
    s2_traffic(run, m2, rs, 4, tag="c")


def sc_s13(run):
    """A review aborted by the client mid-prompt, then the identical retry; the main is never evicted."""
    m = new_main(run, first=sz(400))
    rs = sys_rev(run)
    run.send("rev0", "rev0", rs + run.toks(sz(300)))
    r1 = rs + run.toks(sz(1000))
    run.send_aborted("rev1", "rev1-aborted", r1)
    run.send("rev1", "rev1-retry", r1)
    m.turn("main2", run.toks(run.rand(150, 400)))


S15_CTX = max(1024, 256 * int(round(sz(10240) / 256)))


S15_DEFER = re.compile(r"select: deferred: pool \d+ < \d+ \+ \d+, task (\d+)")


def _wait_log(run, pattern, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        hit = pattern.search(run.server.log_text())
        if hit:
            return hit
        time.sleep(0.1)
    return None


# every deferral line ends with the held task's id: select()'s holds ("deferred: busy shares", "deferred: would lose")
# and admit_defer's "deferred: pool"
DEFER_ANY = re.compile(r"deferred: [^\n]*, task (\d+)")


def _task_of(run, resp):
    """The server's task id for an answered request: the one print_timing line on its slot with its prompt_n (task
    ids are not request ordinals, /slots polls take ids too). None if no line, or more than one: an ambiguous tie
    never passes, so a request that must be tied needs a prompt length no other request on its slot shares."""
    pn = (resp.get("timings") or {}).get("prompt_n")
    pat = re.compile(rf"id +{resp['id_slot']} \| task (\d+) \| prompt eval time = +[\d.]+ ms / +{pn} tokens")
    ids = [int(x) for x in pat.findall(run.server.log_text())]
    return ids[0] if len(ids) == 1 else None


def _no_log(run, what, label=""):
    """Under SLOTPICK_URL the suite launched no server and has no log: say so, never fail on it."""
    if run.server.launched:
        return False
    run.note({"label": what, "info": f"{what} {label} not checked: no server log under SLOTPICK_URL"})
    return True


def _check_held(run, label, resp, pattern=DEFER_ANY):
    """Review L6: the request was deferred, and a deferral line names its task (not just any deferral in the log)."""
    if _no_log(run, "L6", label):
        return None
    held = sorted({int(x) for x in pattern.findall(run.server.log_text())})
    tid = _task_of(run, resp)
    if tid is None:
        run.problems.append(f"{label}: no unique prompt eval line on slot {resp['id_slot']} for prompt_n "
                            f"{(resp.get('timings') or {}).get('prompt_n')}: cannot tie it to a task")
    elif tid not in held:
        run.problems.append(f"{label}: no deferral line names its task {tid} (tasks deferred: {held})")
    return tid


def _check_no_pick_before_defer(run, tag):
    """Review L2: a pick line is logged only for a task that launches; a pool-deferred task leaves none."""
    if _no_log(run, "L2"):
        return
    seq = re.findall(r"selected slot by|launch_slot_: |deferred: pool", run.server.log_text())
    bad = sum(1 for i, x in enumerate(seq)
              if x == "selected slot by" and (i + 1 == len(seq) or seq[i + 1] != "launch_slot_: "))
    if bad:
        run.problems.append(f"{tag}: {bad} 'selected slot' line(s) not followed by a launch (a deferred task's pick)")


def sc_s15(run, mode="strict"):
    """Pool overflow, the rig shape of 2026-11-23 19:2x (35B layer 1): the main on one slot fills most of the unified
    pool and is generating; a prompt of the same size with a different system prompt (it shares only the template
    plus a few tokens with the main) arrives while it generates, and cannot fit beside it even with the main idle.
    Pass (fix-pool, (a1) admission at dispatch): the main's turn completes on its cells, the newcomer is deferred
    (the server logs "select: deferred: pool") and starts only after the main's turn ended, never refused. Running it
    then evicts the idle main as before the fix (user decision Q4): strict (--cache-ram 0) the main's next turn
    re-reads once; "ram" (--cache-ram 256) the eviction saves the main to the RAM cache and the next turn restores
    it. "disconnect": the newcomer's client goes away while it is deferred; the task is dropped (cancel_tasks ->
    cleanup_pending_task erases it from the deferred queue), so it never runs and the main keeps its cells.
    Before this, the pool-overflow case was out of scope (spec 1.3 rule 4); the director added it after the live log."""
    ctx = run.server.ctx
    head = len(TEMPLATE) + sz(600)
    m = new_main(run, first=max(1, int(0.70 * ctx) - head))
    m2 = m.next_prompt(run.toks(int(0.06 * ctx)))
    n_gen = int(0.06 * ctx)
    n_share = len(TEMPLATE) + sz(40)
    other = m2[:n_share] + run.toks(len(m2) - n_share)
    shape(len(m2) + n_gen + len(other) > ctx, "S15 newcomer fits beside the generating main")
    shape(len(m2) + n_gen - 1 + len(other) + 4 > ctx, "S15 newcomer fits beside the idle main")
    main_slot = run.oracle.main_slot()
    res = {}
    generating = threading.Event()

    def worker():
        res["main2"] = run.post_stream(m2, {"n_predict": n_gen, "ignore_eos": True}, generating)

    t = threading.Thread(target=worker)
    t.start()
    generating.wait(REQ_TIMEOUT)
    if not t.is_alive():
        run.problems.append("S15: the main's turn ended before the newcomer was sent (shape too small)")
    if mode == "disconnect":
        host, port = run.server.url.split("//", 1)[1].rsplit(":", 1)
        c = http.client.HTTPConnection(host, int(port), timeout=REQ_TIMEOUT)
        c.request("POST", "/completion", body=json.dumps(run._body(other, stream=True)),
                  headers={"Content-Type": "application/json"})
        hit = _wait_log(run, S15_DEFER)
        try:
            c.sock.close()
        finally:
            c.close()
        # the cancel must land while the main still generates: after its release the task would launch, and a
        # cancel mid-prefill would also pass the checks below
        cancel = re.compile(rf"cancel task, id_task = {hit.group(1)}\b") if hit else None
        cancelled = cancel is not None and _wait_log(run, cancel, timeout=30) is not None
        closed_alive = t.is_alive()
    else:
        res["new"] = run.post_any(other)
        hit = S15_DEFER.search(run.server.log_text())
    t.join()
    if hit is None:
        run.problems.append("S15: no 'select: deferred: pool' line: the newcomer was not deferred")
    st, r = res["main2"]
    if st == 200:
        run.judge("main", "main2", m2, r)
        m.prompt = m2 + r["tokens"]
    else:
        run.problems.append(f"main2: the main's in-flight turn failed with {st}: {r}")
        run.oracle.abort("main", main_slot, m2, label="main2")
        m.prompt = m2
        run.note({"label": "main2", "status": st, "error": r})
    if mode == "disconnect":
        if not cancelled:
            run.problems.append("S15d: no 'cancel task' line for the deferred task")
        elif not closed_alive:
            run.problems.append("S15d: the main's turn ended before the deferred task's cancel (shape too small)")
        run.wait_idle()
        if "evicting slot" in run.server.log_text():
            run.problems.append("S15d: a slot was evicted: the dropped task ran")
        m.turn("main3", run.toks(sz(20)))  # the oracle wants the main's full reuse
        return
    st, r = res["new"]
    if st != 200:
        run.problems.append(f"new: status {st}, {r}: the newcomer must wait, never be refused")
        return
    run.judge("new", "new", other, r)
    # review L6: the pool line must name the newcomer's task, not be any line in the log
    _check_held(run, "new", r, S15_DEFER)
    _check_no_pick_before_defer(run, "S15")
    if res["main2"][0] == 200:
        tm = r.get("timings") or {}
        started = r["_t"][1] - ((tm.get("prompt_ms") or 0) + (tm.get("predicted_ms") or 0)) / 1000
        main_end = res["main2"][1]["_t"][1]
        run.note({"label": "new-start", "started": round(started, 3), "main2_end": round(main_end, 3)})
        if started < main_end - 0.25:
            run.problems.append(f"new: started {main_end - started:.2f} s before the main's turn ended: it "
                                "prefilled beside the generating main")
    evicted = re.search(rf"evicting slot {main_slot} with \d+ tokens to make room \(([^,]+),", run.server.log_text())
    run.note({"label": "evict", "line": evicted.group(0) if evicted else None})
    if evicted:
        run.oracle.evict(main_slot)
    if mode == "ram" and (evicted is None or evicted.group(1) != "saved to the prompt cache"):
        run.problems.append(f"S15r: the idle main was not saved to the RAM cache ({evicted and evicted.group(0)})")
    resp = m.turn("main3", run.toks(sz(20)))
    if mode == "ram" and resp["timings"].get("cache_n", -1) < len(m2):
        run.problems.append(f"main3: cache_n {resp['timings'].get('cache_n')}: the main did not come back from "
                            f"the RAM cache (at least {len(m2)} expected)")


def sc_s16(run):
    """Correctness guard, not a reproduction of real traffic: an extension of a small slot must not beat a materially
    larger LCP on another slot. The main on slot A, a small leftover on slot B whose cells are an exact prefix of the
    main's next prompt, and the main's next prompt re-templates its tail, so it extends B only but shares a long LCP
    with A. Pass: it goes to A. (Prompted by a rig pick "by ext 230/230/108198" that turned out correct: slot 0 shared
    only ~386 tokens with that prompt.)"""
    m = new_main(run, first=sz(2000))
    for i in range(2, 4):
        m.turn(f"main{i}", run.toks(run.rand(300, 600)))
    side = m.prompt[: sz(230)]
    # n_predict 1: the reply's only token is never decoded, so B caches exactly the side prompt
    st, r = run.post_any(side, {"n_predict": 1})
    shape(st == 200, f"S16 side request failed: {r}")
    run.judge("side", "side", side, r)
    cut = len(m.prompt) - sz(100)
    nxt = m.prompt[:cut] + run.toks(sz(50))
    shape(len(nxt) < len(m.prompt) and lcp(nxt, m.prompt) == cut, "S16 next prompt shape")
    m.resend("main-retemplated", nxt)


def sc_s17(run, tiny=True):
    """Concurrent continuation (real traffic, 35B layer 1, 2026-11-23 20:21): the main's next turn is busy on its slot
    and a second request of the same conversation (the main's history plus other new text) arrives. The other slot
    holds a tiny dead prompt (S17) or is empty (S17e). Pass: the second waits for the main's slot and reuses its cells
    instead of re-reading the whole history beside it."""
    m = new_main(run, first=sz(2000))
    m.turn("main2", run.toks(run.rand(300, 600)))
    if tiny:
        run.send("tiny", "tiny", TEMPLATE + run.toks(sz(360)))
    first = m.next_prompt(run.toks(sz(2000)))  # a long read, so the second arrives while it runs
    second = m.prompt + run.toks(sz(300))
    out = run.send_concurrent([("main", "main3", first, GEN), ("main", "main3b", second)], held=True)
    if tiny:
        # the busy hold (S17e takes the empty slot, its known limit, so no deferral there)
        _check_held(run, "main3b", out[1])
    m.prompt = second + (out[1].get("tokens") or [])
    m.turn("main4", run.toks(run.rand(150, 400)))


def sc_s18(run):
    """Wake chain (review M2, 2026-11-24): the main generates on its slot, review R1 is busy on the other, and the
    deferred queue gets A (too large to fit in the pool beside the generating main) then B (a small review). R1's
    release wakes the deferred queue: A is deferred again by the pool check, and B must still run at once on R1's
    idle slot. Before the fix a release woke ONE deferred task: A spent the wake and B waited for the main's whole
    generation beside an idle slot. Pass: B launches before the main's release (log) and starts before the main's
    turn ends (timing); A's pool line names A's task; no pick line for A while it is deferred (review L2). A then
    runs after the main's turn and may evict the idle main, as S15's newcomer does (user decision Q4)."""
    ctx = run.server.ctx
    head = len(TEMPLATE) + sz(600)
    m = new_main(run, first=max(1, int(0.25 * ctx) - head))
    main_slot = run.oracle.main_slot()
    m2 = m.next_prompt(run.toks(int(0.02 * ctx)))
    n_gen = int(0.15 * ctx)
    rs = sys_rev(run)
    r1 = rs + run.toks(int(0.05 * ctx))
    a = rs + run.toks(int(0.65 * ctx))
    b = rs + run.toks(int(0.05 * ctx) + 5)
    held_main = len(m2) + n_gen
    shape(len(a) + 4 + held_main > ctx, "S18 A fits beside the generating main")
    shape(len(a) + 4 <= ctx, "S18 A does not fit in the pool alone")
    shape(len(b) + 4 + held_main + len(r1) + GEN["n_predict"] <= ctx, "S18 B does not fit beside the main")
    res = {}
    generating = threading.Event()

    def main_worker():
        res["main2"] = run.post_stream(m2, {"n_predict": n_gen, "ignore_eos": True}, generating)

    def worker(key, prompt, extra=None):
        try:
            res[key] = run.post(prompt, extra=extra)
        except Exception as e:  # surfaced below
            res[key] = e

    tm = threading.Thread(target=main_worker)
    tm.start()
    generating.wait(REQ_TIMEOUT)
    before = run.slots_busy()
    threads = [threading.Thread(target=worker, args=("r1", r1, GEN))]
    threads[0].start()
    run.wait_busy(exclude=before)
    threads.append(threading.Thread(target=worker, args=("a", a)))
    threads[-1].start()
    time.sleep(0.5)
    threads.append(threading.Thread(target=worker, args=("b", b)))
    threads[-1].start()
    for th in threads + [tm]:
        th.join()
    for k in ("r1", "a", "b"):
        if isinstance(res[k], Exception):
            raise res[k]
    st, r_main = res["main2"]
    shape(st == 200, f"S18 main2 failed with {st}: {r_main}")
    r_r1, r_a, r_b = res["r1"], res["a"], res["b"]
    shape(r_r1["_t"][1] > r_b["_t"][0], "S18 R1 ended before B was sent (shape too small)")
    shape(r_main["_t"][1] > r_r1["_t"][1], "S18 the main's turn ended before R1's (shape too small)")
    other = {1 - main_slot}
    run.judge("rev1", "rev1", r1, r_r1, busy={main_slot})
    run.judge("B", "B", b, r_b, busy={main_slot} | other)
    run.judge("main", "main2", m2, r_main)
    m.prompt = m2 + r_main["tokens"]
    run.judge("A", "A", a, r_a, busy={main_slot} | other)
    evicted = re.search(rf"evicting slot {main_slot} with \d+ tokens", run.server.log_text())
    run.note({"label": "evict", "line": evicted.group(0) if evicted else None})
    if evicted:
        run.oracle.evict(main_slot)

    log = run.server.log_text()
    _check_held(run, "A", r_a, S15_DEFER)
    _check_no_pick_before_defer(run, "S18")
    t_main, t_b = _task_of(run, r_main), _task_of(run, r_b)
    launch_b = re.search(rf"launch_slot_: id +\d+ \| task {t_b} \| processing task", log) if t_b is not None else None
    rel_main = re.search(rf"release: id +\d+ \| task {t_main} \| stop processing", log) if t_main is not None else None
    if launch_b is None or rel_main is None:
        run.problems.append(f"S18: cannot find B's launch (task {t_b}) or the main's release (task {t_main})")
    elif launch_b.start() > rel_main.start():
        run.problems.append(f"S18: B (task {t_b}) launched only after the main's release (task {t_main}): it waited "
                            "beside an idle slot, A spent the release's wake")
    tmb = r_b.get("timings") or {}
    started_b = r_b["_t"][1] - ((tmb.get("prompt_ms") or 0) + (tmb.get("predicted_ms") or 0)) / 1000
    main_end = r_main["_t"][1]
    run.note({"label": "b-start", "started": round(started_b, 3), "main2_end": round(main_end, 3)})
    if started_b >= main_end:
        run.problems.append(f"S18: B started {started_b - main_end:.2f} s after the main's turn ended")


SCENARIOS = {"S1": sc_s1, "S2": sc_s2, "S3": sc_s3, "S4": sc_s4, "S4b": sc_s4b, "S5": sc_s5, "S6": sc_s6, "S7": sc_s7,
             "S8": sc_s8, "S8b": sc_s8b, "S9": sc_s9, "S11": sc_s11, "S12": sc_s12, "S13": sc_s13, "S16": sc_s16,
             "S17": sc_s17, "S17e": lambda run: sc_s17(run, tiny=False)}


# ---------------------------------------------------------------------------------------------------------------
# known-bad: scenarios red on the unchanged rule (59672c775's select()), from the real run. The fix removes them.
# ---------------------------------------------------------------------------------------------------------------

_STALE = ("accepted limit (user decision Q1): two live conversations share a system prompt, so B1's best f_sim is "
          "A's slot and C4 takes it over the stale one; telling them apart needs per-slot history (u1 U-S6)")
# run 1, 2026-11-23, build-spr-u1-cpu (59672c775's select()), SLOTPICK_SCALE 0.1, red: S4, S6, S7, S8b, S9, S10 (S3,
# S7 at sps 0.0 and 0.5), S14 (S6, S7), H-S6, S15, S16. The fix (C4 plus the release-driven hold, the ext guard)
# turned S4, S7, S9, S10 and S14-S7 green and S16 with the guard; what is left are known limits or the fix-pool sub.
# S17/S17e (added with the busy hold) come from real traffic, not from run 1
KNOWN_BAD = {
    "S6": _STALE,
    "S8b": "known limit: an edited main turn with the other slot empty goes to the empty slot and re-reads in full; "
           "is_own_slot needs another non-empty slot ('Re-review L-1' in select()), and C4 runs only with no empty slot",
    "S17e": "known limit beside S8b: a concurrent continuation of the busy main with the other slot empty takes the "
            "empty slot and re-reads the history; a hold would not help, after the release it would still go to the "
            "empty slot ('Re-review L-1' in select()); a relaxed own rule would flip this (u1 U-S17 empty)",
    "S14-S6": "S6 with --cache-ram 256: " + _STALE + "; the RAM restore hides the re-read (cache_n above the LCP)",
    "H-S6": "S6 on the hybrid model: " + _STALE + "; B1 re-reads in full (no checkpoint below the shared prefix)",
    # S15 left KNOWN_BAD with fix-pool's (a1) admission at dispatch. Before it (probe 2026-11-23 at -c 1024): "Context
    # size has been exceeded", both tasks cancelled (the main's in flight), both slots left with no cells
}


def _marks(key, *extra):
    marks = list(extra)
    if key in KNOWN_BAD:
        marks.append(pytest.mark.xfail(strict=True, raises=RuleViolation, reason=KNOWN_BAD[key]))
    return marks


def _run(key, scenario, model, sps=0.1, cache_ram=0, hybrid=False, ram=False, seed=None, ctx=CTX):
    if not URL:
        if not SERVER_BIN or not os.path.isfile(SERVER_BIN):
            pytest.skip("SLOTPICK_SERVER_BIN not set or missing")
        if not model or not os.path.isfile(model):
            pytest.skip("model not set or missing")
    server = Server(key, model=model, sps=sps, cache_ram=cache_ram, ctx=ctx)
    # with SLOTPICK_URL the server's RAM cache size is unknown: a restore may raise cache_n (reported)
    oracle = SlotOracle(hybrid=hybrid or HYBRID_ENV, ram=ram or bool(URL))
    run = Run(key, server, oracle, seed if seed is not None else sum(map(ord, key)))
    try:
        server.start()
        if not server.launched:
            # a running server's slots hold unknown prompts: pin a dead filler on each so the oracle knows them
            for i in range(N_SLOTS):
                run.send(f"fill{i}", f"fill{i}", TEMPLATE + run.toks(8), id_slot=i)
        scenario(run)
    finally:
        server.stop()
    run.finish()
    return server


# strict arm: --cache-ram 0, so a wrong pick shows as a re-read

STRICT_IDS = ["S1", "S2", "S3", "S4", "S4b", "S5", "S6", "S7", "S8", "S8b", "S9", "S12", "S13", "S16", "S17",
              "S17e"]
RIG_IDS = {"S2", "S3", "S4", "S6", "S7", "S8"}


@pytest.mark.strict
@pytest.mark.parametrize("sid", [pytest.param(s, marks=_marks(s, *([pytest.mark.rig] if s in RIG_IDS else [])),
                                              id=s) for s in STRICT_IDS])
def test_scenario(sid):
    _run(sid, SCENARIOS[sid], MODEL)


# S15 (strict), S15d (the deferred newcomer's client disconnects), S15r (--cache-ram 256: the idle main the newcomer
# evicts goes to the RAM cache and comes back). Same seed, so the three share their token shapes
S15_ARMS = {"S15": ("strict", 0), "S15d": ("disconnect", 0), "S15r": ("ram", 256)}


@pytest.mark.parametrize("sid", [pytest.param(s, marks=_marks(s, pytest.mark.ram if s == "S15r" else pytest.mark.strict),
                                              id=s) for s in S15_ARMS])
def test_pool_overflow(sid):
    if URL:
        pytest.skip("S15 needs a small -c: not with SLOTPICK_URL")
    mode, cache_ram = S15_ARMS[sid]
    _run(sid, lambda run: sc_s15(run, mode), MODEL, ctx=S15_CTX, cache_ram=cache_ram, ram=cache_ram > 0,
         seed=sum(map(ord, "S15")))


# S18: the wake chain (review M2), at S15's small -c so that A cannot fit beside the generating main


@pytest.mark.strict
@pytest.mark.parametrize("sid", [pytest.param("S18", marks=_marks("S18"), id="S18")])
def test_wake_chain(sid):
    if URL:
        pytest.skip("S18 needs a small -c: not with SLOTPICK_URL")
    _run(sid, sc_s18, MODEL, ctx=S15_CTX)


@pytest.mark.strict
@pytest.mark.parametrize("sid", [pytest.param("S11", marks=_marks("S11"), id="S11")])
def test_restart(sid):
    if URL:
        pytest.skip("S11 restarts the server: not with SLOTPICK_URL")
    _run(sid, SCENARIOS[sid], MODEL)


# S10: -sps sweep over S2, S3, S7. The 0.1 arm is the default of test_scenario's S2, S3, S7 (same shapes, same seeds),
# so only 0.0 and 0.5 launch here. S12 at 0.0: with the similarity pass off the fix's fallback (max LCP, then the
# older slot) must still leave the new main alone
SWEEP = [(s, v) for s in ("S2", "S3", "S7") for v in (0.0, 0.5)] + [("S12", 0.0)]


@pytest.mark.strict
@pytest.mark.parametrize("sid,sps", [pytest.param(s, v, marks=_marks(f"S10-{s}-sps{v}"), id=f"S10-{s}-sps{v}")
                                     for s, v in SWEEP])
def test_sps_sweep(sid, sps):
    if URL:
        pytest.skip("the sps sweep launches its own servers: not with SLOTPICK_URL")
    _run(f"S10-{sid}-sps{sps}", SCENARIOS[sid], MODEL, sps=sps, seed=sum(map(ord, sid)))


# S14: RAM-cache arm, --cache-ram 256; any restore is reported in the JSONL (it hides wrong picks at small sizes)


@pytest.mark.ram
@pytest.mark.parametrize("sid", [pytest.param(s, marks=_marks(f"S14-{s}"), id=f"S14-{s}") for s in ("S2", "S6", "S7")])
def test_ram_cache(sid):
    if URL:
        pytest.skip("the RAM arm launches its own server: not with SLOTPICK_URL")
    _run(f"S14-{sid}", SCENARIOS[sid], MODEL, cache_ram=256, ram=True, seed=sum(map(ord, sid)))


# hybrid arm: S1, S2, S6, S8 on a recurrent/hybrid model; rule 2 relaxed to "at most the LCP"

HYBRID_ARCHS = ("qwen35", "qwen35moe", "qwen3next", "mamba", "mamba2", "jamba", "lfm2", "granitehybrid", "falcon-h1",
                "nemotron_h", "rwkv6", "rwkv7")


@pytest.mark.hybrid
@pytest.mark.parametrize("sid", [pytest.param(s, marks=_marks(f"H-{s}"), id=f"H-{s}") for s in ("S1", "S2", "S6", "S8")])
def test_hybrid(sid):
    if URL:
        pytest.skip("the hybrid arm launches its own server: set SLOTPICK_HYBRID=1 with SLOTPICK_URL instead")
    if not HYBRID_MODEL or not os.path.isfile(HYBRID_MODEL):
        pytest.skip("SLOTPICK_HYBRID_MODEL not set or missing: hybrid arm skipped")
    arch = gguf_arch(HYBRID_MODEL)
    if arch not in HYBRID_ARCHS:
        pytest.skip(f"SLOTPICK_HYBRID_MODEL arch {arch} is not recurrent/hybrid: hybrid arm skipped")
    _run(f"H-{sid}", SCENARIOS[sid], HYBRID_MODEL, hybrid=True, seed=sum(map(ord, sid)))


def gguf_arch(path):
    """general.architecture from a GGUF header (the server log at -lv 3 does not print it)."""
    fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    with open(path, "rb") as f:
        def u(n):
            return int.from_bytes(f.read(n), "little")

        def string():
            return f.read(u(8)).decode("utf-8", "replace")

        def skip(t):
            if t in fixed:
                f.seek(fixed[t], 1)
            elif t == 8:
                f.seek(u(8), 1)
            elif t == 9:
                et, n = u(4), u(8)
                for _ in range(n):
                    skip(et)
            else:
                raise ValueError(f"gguf value type {t}")

        if f.read(4) != b"GGUF":
            return None
        u(4)  # version
        u(8)  # tensor count
        for _ in range(u(8)):
            key, t = string(), u(4)
            if key == "general.architecture" and t == 8:
                return string()
            skip(t)
    return None


# ---------------------------------------------------------------------------------------------------------------
# offline checks of the log-tie helpers (no server), from the failed rig run of 830e797bb
# ---------------------------------------------------------------------------------------------------------------


class _StubServer:
    def __init__(self, log, launched=True):
        self.log = log
        self.launched = launched

    def log_text(self):
        return self.log


class _StubRun:
    def __init__(self, log, launched=True):
        self.server = _StubServer(log, launched)
        self.problems = []
        self.notes = []

    def note(self, rec):
        self.notes.append(rec)


# the S4 region of the 2026-11-24 rig log (TODO #130), wrapped lines rejoined as the server prints them: rev1 is task
# 156 and rev2 task 159, both prompt_n 4003 on slot 1; task 322 (a later scenario) also had 4003 on slot 1
_S4_RIG_LOG = """\
6.03.959.108 I slot       select: id  0 | task -1 | deferred: would lose 5000, busy 4003, task 159
6.08.379.876 I slot print_timing: id  1 | task 156 | prompt eval time =    7100.27 ms /  4003 tokens (    1.77 ms per token,   563.78 tokens per second)
6.16.773.547 I slot print_timing: id  1 | task 159 | prompt eval time =    7008.65 ms /  4003 tokens (    1.75 ms per token,   571.15 tokens per second)
11.08.279.231 I slot print_timing: id  1 | task 322 | prompt eval time =    8897.57 ms /  4003 tokens (    2.22 ms per token,   449.90 tokens per second)
"""


def test_check_held_three_4003_lines_is_a_problem():
    """Three lines share slot and prompt_n (tasks 156, 159, 322): the response cannot be tied, which must fail."""
    run = _StubRun(_S4_RIG_LOG)
    tid = _check_held(run, "rev2", {"id_slot": 1, "timings": {"prompt_n": 4003}})
    assert tid is None
    assert len(run.problems) == 1 and "no unique prompt eval line" in run.problems[0]


def test_check_held_unique_prompt_n_ties_to_task_159():
    """rev2 at a distinct length (prompt_n 4010): its one line is task 159, which a deferral line names."""
    log = _S4_RIG_LOG.replace("task 159 | prompt eval time =    7008.65 ms /  4003", "task 159 | prompt eval time =    7008.65 ms /  4010")
    run = _StubRun(log)
    tid = _check_held(run, "rev2", {"id_slot": 1, "timings": {"prompt_n": 4010}})
    assert tid == 159
    assert run.problems == []


def test_check_held_wrong_deferral_is_a_problem():
    """The response's own task (156) was never deferred; another task (159) was: L6 must not pass."""
    log = _S4_RIG_LOG.replace("task 159 | prompt eval time =    7008.65 ms /  4003", "task 159 | prompt eval time =    7008.65 ms /  4010")
    run = _StubRun(log)
    tid = _check_held(run, "rev2", {"id_slot": 1, "timings": {"prompt_n": 4003}, "id": "x"})
    # prompt_n 4003 on slot 1 is now tasks 156 and 322: ambiguous, a problem either way
    assert tid is None and run.problems
    log2 = "\n".join(l for l in _S4_RIG_LOG.splitlines() if "task 322" not in l and "task 159 | prompt" not in l) + "\n"
    run = _StubRun(log2)
    tid = _check_held(run, "rev2", {"id_slot": 1, "timings": {"prompt_n": 4003}})
    assert tid == 156
    assert len(run.problems) == 1 and "no deferral line names its task 156" in run.problems[0]


def test_task_of_exactly_one_match_else_none():
    run = _StubRun(_S4_RIG_LOG)
    assert _task_of(run, {"id_slot": 1, "timings": {"prompt_n": 4003}}) is None
    assert _task_of(run, {"id_slot": 0, "timings": {"prompt_n": 4003}}) is None


def test_no_log_note_carries_the_label():
    run = _StubRun("", launched=False)
    _check_held(run, "rev2", {"id_slot": 1, "timings": {"prompt_n": 1}})
    _check_held(run, "rev3", {"id_slot": 1, "timings": {"prompt_n": 1}})
    assert "rev2" in run.notes[0]["info"] and "rev3" in run.notes[1]["info"]


def test_s4b_reviews_have_distinct_lengths(monkeypatch):
    """Three concurrent reviews, three prompt_n: a hybrid re-reads each in full, so equal lengths tie to nothing."""
    sent = {}
    run = _StubRun("")
    run.toks = lambda n: [7] * n
    run.send_concurrent = lambda reqs, **k: sent.update(reqs=reqs) or [{"_t": (0, 1)}] * 3
    monkeypatch.setattr(sys.modules[__name__], "new_main", lambda *a, **k: None)
    monkeypatch.setattr(sys.modules[__name__], "sys_rev", lambda r: [1, 2, 3])
    monkeypatch.setattr(sys.modules[__name__], "_check_held", lambda *a, **k: None)
    sc_s4b(run)
    lens = [len(r[2]) for r in sent["reqs"]]
    assert len(set(lens)) == 3


def test_s17_requests_have_distinct_lengths(monkeypatch):
    """S17's two concurrent main requests and the tiny one differ in length."""
    sent = {}
    run = _StubRun("")
    run.rng = random.Random(1)
    run.rand = lambda lo, hi: lo
    run.toks = lambda n: [7] * n
    run.send = lambda label, tag, prompt, *a, **k: sent.setdefault("tiny", prompt) and {}
    run.send_concurrent = lambda reqs, **k: sent.update(reqs=reqs) or [{}, {"tokens": []}]
    fake = Conv(run, "main", [1] * 50)
    fake.turn = lambda label, add: None
    monkeypatch.setattr(sys.modules[__name__], "new_main", lambda *a, **k: fake)
    monkeypatch.setattr(sys.modules[__name__], "_check_held", lambda *a, **k: None)
    sc_s17(run)
    lens = [len(r[2]) for r in sent["reqs"]] + [len(sent["tiny"])]
    assert len(set(lens)) == 3


def test_check_held_url_mode_has_no_log():
    """SLOTPICK_URL: no server log, so L6 cannot be checked; that is a note, never a problem."""
    run = _StubRun("", launched=False)
    resp = {"id_slot": 1, "timings": {"prompt_n": 4003}}
    assert _check_held(run, "rev2", resp) is None
    _check_no_pick_before_defer(run, "S4")
    assert run.problems == []
    assert run.notes and all("not checked" in n["info"] for n in run.notes)


def test_s4_reviews_have_distinct_lengths(monkeypatch):
    """Both S4 reviews at the same length gave the same prompt_n on the hybrid, so their log lines were alike."""
    sent = {}
    run = _StubRun("")
    run.rng = random.Random(1)
    run.toks = lambda n: [7] * n
    run.send_pair = lambda a, b: sent.update(a=a, b=b) or [{}, {}]
    monkeypatch.setattr(sys.modules[__name__], "new_main", lambda *a, **k: None)
    monkeypatch.setattr(sys.modules[__name__], "sys_rev", lambda r: [1, 2, 3])
    monkeypatch.setattr(sys.modules[__name__], "_check_held", lambda *a, **k: None)
    sc_s4(run)
    assert len(sent["a"][2]) != len(sent["b"][2])
