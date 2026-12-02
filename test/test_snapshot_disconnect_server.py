#!/usr/bin/env python3
"""End-to-end handler regression tests for committing saved KV snapshots on disconnect.

Exercises all three generation handlers in src/server/main.c:
  1. OpenAI Chat Completions streaming (/v1/chat/completions, stream=true)
  2. Anthropic Messages streaming (/v1/messages, stream=true)
  3. Non-streaming (/v1/chat/completions, stream=false)

For each handler, verifies:
  - Disconnecting mid-prefill AFTER the ladder rung is saved commits the ladder
    anchor so the immediate retry restores from the anchor (> 0 tokens, not 0%).
  - Disconnecting AFTER the full prompt snapshot is saved commits the full
    prompt so the next retry achieves a 100% cache hit.
"""

import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request


RE_KV_REUSE = re.compile(
    r"\[ember\] kv reuse: prompt=(\d+) restored=(\d+) \((\d+)%\) slot=(-?\d+) snap_cut=(-?\d+)"
)
RE_KV_LADDER = re.compile(
    r"\[ember\] kv ladder: anchor=(\d+) slot=(\d+) (committed|not saved \(released\))"
)
RE_STUB_LADDER = re.compile(r"\[stub\] snap ladder_ready slot=(\d+) pos=(\d+)")
RE_STUB_PROMPT = re.compile(r"\[stub\] snap prompt_ready slot=(\d+) pos=(\d+)")
RE_STUB_CANCELLED = re.compile(r"\[stub\] snap cancelled ladder=(\d+) prompt=(\d+)")
RE_STUB_RESTORE = re.compile(
    r"\[stub\] snap restore slot=(-?\d+) pos=(\d+) remaining=(\d+)"
)


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class LogWatcher:
    def __init__(self, stream):
        self._stream = stream
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._lines = []
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        for raw in self._stream:
            line = raw.rstrip("\r\n")
            with self._cv:
                self._lines.append(line)
                self._cv.notify_all()

    def cursor(self):
        with self._lock:
            return len(self._lines)

    def wait_for(self, pattern, start_idx=0, timeout=5.0):
        deadline = time.monotonic() + timeout
        with self._cv:
            idx = start_idx
            while True:
                while idx < len(self._lines):
                    m = pattern.search(self._lines[idx])
                    if m:
                        return idx + 1, m, self._lines[idx]
                    idx += 1
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    tail = "\n".join(self._lines[start_idx:])
                    raise AssertionError(
                        f"Timed out waiting for {pattern.pattern}; logs:\n{tail}"
                    )
                self._cv.wait(timeout=remaining)

    def dump(self):
        with self._lock:
            return "\n".join(self._lines)


def wait_server_ready(proc, port, watcher):
    base = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 8.0
    while True:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early:\n{watcher.dump()}")
        try:
            with urllib.request.urlopen(base + "/status", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            if time.monotonic() >= deadline:
                raise RuntimeError(f"server did not become ready:\n{watcher.dump()}")
            time.sleep(0.03)


def wait_server_idle(port, timeout=5.0):
    base = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + timeout
    while True:
        with urllib.request.urlopen(base + "/status", timeout=2) as r:
            st = json.loads(r.read())
            if st.get("busy", 0) == 0:
                return
        if time.monotonic() >= deadline:
            raise AssertionError("server remained busy")
        time.sleep(0.02)


def send_raw_http_and_disconnect(port, path, payload, watcher, wait_pattern):
    body = json.dumps(payload).encode("utf-8")
    req = (
        f"POST {path} HTTP/1.1\r\n"
        f"Host: 127.0.0.1:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("utf-8") + body

    start_idx = watcher.cursor()
    sock = socket.create_connection(("127.0.0.1", port), timeout=5.0)
    try:
        sock.sendall(req)
        next_idx, match, _ = watcher.wait_for(wait_pattern, start_idx=start_idx, timeout=5.0)
    finally:
        sock.close()
    wait_server_idle(port)
    return start_idx, next_idx, match


def send_complete_http(port, path, payload, watcher):
    start_idx = watcher.cursor()
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=10) as r:
        assert r.status == 200, f"unexpected status {r.status}"
        r.read()
    wait_server_idle(port)
    return start_idx


def make_openai_payload(tag, stream):
    # System prompt > 512 bytes so anchor_min=512 produces a valid System+Tools anchor.
    sys_prompt = f"System rules for {tag}: " + ("S" * 640)
    return {
        "model": "stub",
        "stream": stream,
        "max_tokens": 8,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": f"first question {tag}"},
            {"role": "assistant", "content": f"first answer {tag}"},
            {"role": "user", "content": f"second question {tag} " + ("Q" * 160)},
        ],
    }


def make_anthropic_payload(tag):
    sys_prompt = f"Anthropic rules for {tag}: " + ("A" * 640)
    return {
        "model": "stub",
        "stream": True,
        "max_tokens": 8,
        "system": sys_prompt,
        "messages": [
            {"role": "user", "content": f"first question {tag}"},
            {"role": "assistant", "content": f"first answer {tag}"},
            {"role": "user", "content": f"second question {tag} " + ("Q" * 160)},
        ],
    }


def verify_handler_cycle(port, watcher, label, path, payload):
    # 1) Cold request disconnects right after ladder rung is saved (before prompt snapshot).
    c1, _, m_lad = send_raw_http_and_disconnect(
        port, path, payload, watcher, RE_STUB_LADDER
    )
    _, m_reuse1, _ = watcher.wait_for(RE_KV_REUSE, start_idx=c1, timeout=5.0)
    prompt_len1 = int(m_reuse1.group(1))
    _, m_be1, _ = watcher.wait_for(RE_STUB_RESTORE, start_idx=c1, timeout=5.0)
    assert (int(m_be1.group(1)), int(m_be1.group(2)), int(m_be1.group(3))) == (
        -1, 0, prompt_len1
    ), f"[{label}] cold request expected backend restore (-1, 0, {prompt_len1}), got {m_be1.group(0)}"
    ladder_slot = int(m_lad.group(1))
    ladder_pos = int(m_lad.group(2))
    _, m_can1, _ = watcher.wait_for(RE_STUB_CANCELLED, start_idx=c1, timeout=5.0)
    assert m_can1.group(1) == "1" and m_can1.group(2) == "0", (
        f"[{label}] expected cancel after ladder save only, got {m_can1.group(0)}"
    )
    _, m_commit, _ = watcher.wait_for(RE_KV_LADDER, start_idx=c1, timeout=5.0)
    assert m_commit.group(3) == "committed", (
        f"[{label}] expected ladder committed on disconnect, got: {m_commit.group(0)}"
    )
    assert int(m_commit.group(1)) == ladder_pos
    assert int(m_commit.group(2)) == ladder_slot

    # 2) Immediate retry must restore the committed ladder anchor, then disconnect
    #    right after the full prompt snapshot is saved.
    c2, _, m_prompt = send_raw_http_and_disconnect(
        port, path, payload, watcher, RE_STUB_PROMPT
    )
    _, m_reuse2, _ = watcher.wait_for(RE_KV_REUSE, start_idx=c2, timeout=5.0)
    prompt_len = int(m_reuse2.group(1))
    restored2 = int(m_reuse2.group(2))
    restored_slot2 = int(m_reuse2.group(4))
    assert restored2 == ladder_pos and restored_slot2 == ladder_slot, (
        f"[{label}] retry after ladder disconnect should restore anchor={ladder_pos} "
        f"slot={ladder_slot}, got {m_reuse2.group(0)}"
    )
    _, m_be2, _ = watcher.wait_for(RE_STUB_RESTORE, start_idx=c2, timeout=5.0)
    expected_rem2 = prompt_len - ladder_pos
    assert (int(m_be2.group(1)), int(m_be2.group(2)), int(m_be2.group(3))) == (
        ladder_slot, ladder_pos, expected_rem2
    ), (
        f"[{label}] backend did not receive ladder restore_slot={ladder_slot} "
        f"pos={ladder_pos} rem={expected_rem2}: got {m_be2.group(0)}"
    )
    prompt_slot = int(m_prompt.group(1))
    prompt_pos = int(m_prompt.group(2))
    assert prompt_pos == prompt_len, (
        f"[{label}] expected full prompt snapshot pos={prompt_len}, got {prompt_pos}"
    )
    _, m_can2, _ = watcher.wait_for(RE_STUB_CANCELLED, start_idx=c2, timeout=5.0)
    assert m_can2.group(1) == "0" and m_can2.group(2) == "1", (
        f"[{label}] expected cancel after full prompt save, got {m_can2.group(0)}"
    )

    # 3) Third request completes normally and must restore 100% from the full prompt
    #    snapshot committed during disconnected request #2.
    c3 = send_complete_http(port, path, payload, watcher)
    _, m_reuse3, _ = watcher.wait_for(RE_KV_REUSE, start_idx=c3, timeout=5.0)
    restored3 = int(m_reuse3.group(2))
    pct3 = int(m_reuse3.group(3))
    restored_slot3 = int(m_reuse3.group(4))
    assert restored3 == prompt_len and pct3 == 100 and restored_slot3 == prompt_slot, (
        f"[{label}] retry after full-prompt disconnect should hit 100% "
        f"slot={prompt_slot}, got {m_reuse3.group(0)}"
    )
    _, m_be3, _ = watcher.wait_for(RE_STUB_RESTORE, start_idx=c3, timeout=5.0)
    assert (int(m_be3.group(1)), int(m_be3.group(2)), int(m_be3.group(3))) == (
        prompt_slot, prompt_len, 0
    ), (
        f"[{label}] backend did not receive full prompt restore_slot={prompt_slot} "
        f"pos={prompt_len} rem=0: got {m_be3.group(0)}"
    )


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: test_snapshot_disconnect_server.py EMBER_SERVER")
    port = free_port()
    env = os.environ.copy()
    env["EMBER_STUB_SIMULATE_SNAPSHOTS"] = "1"
    env["EMBER_STUB_PREFILL_TICK_DELAY_US"] = "500000"
    env["EMBER_STUB_REPLY"] = "ok"
    proc = subprocess.Popen(
        [
            sys.argv[1], "-m", "stub", "--port", str(port),
            "--max-ctx", "8192", "--prefix-cache-slots", "8",
        ],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    watcher = LogWatcher(proc.stderr)
    try:
        wait_server_ready(proc, port, watcher)
        verify_handler_cycle(
            port, watcher, "chat-stream",
            "/v1/chat/completions", make_openai_payload("chat-stream", True),
        )
        verify_handler_cycle(
            port, watcher, "anthropic-stream",
            "/v1/messages", make_anthropic_payload("anthropic-stream"),
        )
        verify_handler_cycle(
            port, watcher, "non-stream",
            "/v1/chat/completions", make_openai_payload("non-stream", False),
        )
        print("snapshot disconnect server tests: 3 handler cycles passed")
    except Exception:
        print("=== SERVER STDERR ===\n" + watcher.dump(), file=sys.stderr)
        raise
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


if __name__ == "__main__":
    main()
