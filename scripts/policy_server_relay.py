#!/usr/bin/env python3
"""Local relay: Colosseum Policy Server -> a remote colosseum_server.py.

Colosseum Policy Server only accepts loopback model endpoints (http://127.0.0.1:<port>).
Run this on the Policy Server machine and set the model's `endpoint` to
http://127.0.0.1:<port>. It forwards GET /healthz and POST /act to the remote model and
reuses connections between requests when the remote allows it. Python 3 standard
library only.

Requests are independent of each other. When the network drops a new connection, POST /act tries
again with another one for up to --connect-timeout seconds: nothing was sent yet, so the model
cannot run twice. Once connected, a request that times out is never sent again, and it is dropped
as soon as the Policy Server hangs up, so it cannot delay the next one. When the relay itself
fails, it answers {"error", "code", "timing", "sent", "total"}, with one of these codes:

    MODEL_SERVER_UNREACHABLE  no connection to the remote model server
    MODEL_UPLOAD_TIMEOUT      the request was still being sent when time ran out
    MODEL_RESPONSE_TIMEOUT    the request arrived, but no answer came in time
    MODEL_CONNECTION_LOST     the connection dropped part-way

The optional request header X-Timeout-S is the total time the caller will wait. --timeout limits each
wait without progress. Each request prints one line with its time, X-Request-Id and stage times.

    # Tailscale (private tailnet, no credential):
    python3 policy_server_relay.py --remote http://colosseum-so101:9101 --port 9201
    # ngrok (public, basic auth required):
    export COLOSSEUM_TUNNEL_AUTH='user:password'     # credential from the model host
    python3 policy_server_relay.py --remote https://<name>.ngrok-free.dev --port 9201
"""

from __future__ import annotations

import argparse
import base64
import errno
import http.client
import json
import os
import select
import socket
import struct
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit


CHUNK = 64 * 1024
POLL_S = 0.05
CONNECT_ATTEMPT_S = 5.0  # one connection attempt; a working link needs well under 2 s
CONNECT_PAUSE_S = 0.5


class RelayError(Exception):
    def __init__(self, status, code, message):
        self.status, self.code = status, code
        super().__init__(message)


class ClientGone(Exception):
    """The Policy Server closed its connection: nobody is waiting for this answer."""


def is_network_drop(exc):
    """Whether a failed connection may work a moment later. A refused connection or a bad
    certificate is an answer from the remote host, so those are reported at once."""
    if isinstance(exc, socket.gaierror):
        return exc.errno == socket.EAI_AGAIN
    return isinstance(exc, socket.timeout) or exc.errno in (
        errno.ETIMEDOUT, errno.ENETUNREACH, errno.EHOSTUNREACH, errno.ENETDOWN)


def unsent_bytes(sock):
    """Bytes the remote host has not acknowledged yet (0 where the system cannot tell).

    A whole request can fit in the socket's send buffer, so a finished send() does not mean
    that it arrived. Without this, a slow upload would look like a slow model."""
    try:
        if sys.platform == "darwin":
            return sock.getsockopt(socket.SOL_SOCKET, 0x1024)  # SO_NWRITE
        import fcntl
        import termios

        return struct.unpack("i", fcntl.ioctl(sock.fileno(), termios.TIOCOUTQ, b"\0" * 4))[0]
    except (ImportError, AttributeError, OSError):
        return 0


class Exchange:
    """One request to the remote server, with the time spent in each stage."""

    def __init__(self, server, client, method, path, headers, body, budget):
        self.server, self.client = server, client
        self.method, self.path, self.headers, self.body = method, path, headers, body
        self.start = self.stage_start = self.progress = time.perf_counter()
        self.deadline = self.start + budget if budget else None
        self.stage, self.timing, self.sent, self.connects = "connect", {}, 0, 0

    def next_stage(self, name):
        now = time.perf_counter()
        self.timing[self.stage] = round(now - self.stage_start, 2)
        self.stage, self.stage_start, self.progress = name, now, now

    def remaining(self):
        """Seconds left before the stall limit or the caller's deadline."""
        now = time.perf_counter()
        left = self.progress + self.server.remote_timeout - now
        return left if self.deadline is None else min(left, self.deadline - now)

    def wait(self, sock, writable):
        """Wait until the remote socket is ready, for at most POLL_S."""
        left = self.remaining()
        if left <= 0:
            raise socket.timeout("timed out")
        watch = [] if writable else [sock]
        ready, can_write, _ = select.select(watch + [self.client], [sock] if writable else [], [],
                                            min(POLL_S, left))
        if self.client in ready:
            if self.client.recv(1, socket.MSG_PEEK) == b"":
                raise ClientGone
            if not can_write and sock not in ready:
                time.sleep(POLL_S)  # unexpected extra bytes from the client: do not spin on them
        return bool(can_write) or sock in ready

    def connect(self):
        """Open a new connection. Only POST /act tries again: a health check reports what it finds."""
        retry = self.method == "POST"
        window = self.server.connect_timeout if retry else self.server.remote_timeout
        give_up = time.perf_counter() + window
        if self.deadline is not None:
            give_up = min(give_up, self.deadline)
        while True:
            left = give_up - time.perf_counter()
            conn = self.server.conn_class(
                self.server.host, timeout=max(0.01, min(CONNECT_ATTEMPT_S, left) if retry else left))
            self.connects += 1
            try:
                conn.connect()
                return conn
            except OSError as exc:
                conn.close()
                if (not retry or not is_network_drop(exc)
                        or time.perf_counter() + CONNECT_PAUSE_S >= give_up):
                    raise
            self.pause(CONNECT_PAUSE_S)

    def pause(self, seconds):
        """Wait before the next attempt, unless the caller hangs up."""
        end = time.perf_counter() + seconds
        if select.select([self.client], [], [], seconds)[0]:
            if self.client.recv(1, socket.MSG_PEEK) == b"":
                raise ClientGone
            time.sleep(max(0, end - time.perf_counter()))  # unexpected extra bytes: still wait

    def run(self):
        reused = self.server.take_idle()
        if reused is not None:
            try:
                return self.attempt(reused)
            except (http.client.HTTPException, ConnectionError):
                # The remote had closed the idle connection. Only this case is sent again, once.
                self.stage, self.stage_start, self.timing, self.sent = "connect", time.perf_counter(), {}, 0
        return self.attempt(None)

    def attempt(self, conn):
        reused = conn is not None
        try:
            if conn is None:
                conn = self.connect()
            self.next_stage("upload")
            conn.sock.settimeout(max(0.01, self.remaining()))
            result = self.exchange(conn)
        except BaseException as exc:
            if conn is not None:
                conn.close()
            if isinstance(exc, ClientGone) or not isinstance(exc, (http.client.HTTPException, OSError)):
                raise
            timed_out = isinstance(exc, socket.timeout)
            if reused and not timed_out:
                raise
            self.timing[self.stage] = round(time.perf_counter() - self.stage_start, 2)
            detail = f"{type(exc).__name__} during {self.stage}: {exc}"
            if self.stage == "connect":
                if self.connects > 1:
                    detail += f" ({self.connects} attempts)"
                raise RelayError(502, "MODEL_SERVER_UNREACHABLE", detail) from exc
            if not timed_out:
                raise RelayError(502, "MODEL_CONNECTION_LOST", detail) from exc
            code = "MODEL_UPLOAD_TIMEOUT" if self.stage == "upload" else "MODEL_RESPONSE_TIMEOUT"
            raise RelayError(504, code, detail) from exc
        return result

    def exchange(self, conn):
        body = memoryview(self.body or b"")
        conn.putrequest(self.method, self.path)
        for name, value in self.headers.items():
            conn.putheader(name, value)
        if self.body is not None:
            conn.putheader("Content-Length", str(len(body)))
        conn.endheaders()
        sock, queued = conn.sock, 0
        while queued < len(body):
            if self.wait(sock, writable=True):
                queued += sock.send(body[queued:queued + CHUNK])
            self.acknowledged(sock, queued)
        # The upload ends when the remote host has everything, or when it answers.
        answered = False
        while not answered and self.sent < len(body):
            answered = self.wait(sock, writable=False)
            self.acknowledged(sock, queued)
        self.sent = len(body)
        self.next_stage("response")
        while not answered:
            answered = self.wait(sock, writable=False)
        sock.settimeout(max(0.01, self.remaining()))
        response = conn.getresponse()
        data = response.read()
        self.next_stage("done")
        if response.will_close:
            conn.close()
        else:
            sock.settimeout(self.server.remote_timeout)
            self.server.keep_idle(conn)
        return response.status, data, response.getheader("X-Act-Timing", "")

    def acknowledged(self, sock, queued):
        sent = max(self.sent, queued - unsent_bytes(sock))
        if sent > self.sent:
            self.sent, self.progress = sent, time.perf_counter()


class RelayServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, host, conn_class, timeout, auth="", connect_timeout=60.0):
        super().__init__(address, Relay)
        self.host, self.conn_class, self.remote_timeout, self.auth = host, conn_class, timeout, auth
        self.connect_timeout = connect_timeout
        self.idle, self.idle_lock = [], threading.Lock()

    def take_idle(self):
        with self.idle_lock:
            return self.idle.pop() if self.idle else None

    def keep_idle(self, conn):
        with self.idle_lock:
            self.idle.append(conn)


class Relay(BaseHTTPRequestHandler):
    def relay(self, method, path):
        if self.path != path:
            return self.reply(404, json.dumps({"error": "not found"}).encode())
        request_id = self.headers.get("X-Request-Id", "-")
        headers = {"Authorization": self.server.auth} if self.server.auth else {}
        if request_id != "-":
            headers["X-Request-Id"] = request_id
        body = None
        if method == "POST":
            headers["Content-Type"] = self.headers.get("Content-Type", "application/json")
            body = self.rfile.read(int(self.headers["Content-Length"]))
        try:
            budget = max(0.01, float(self.headers["X-Timeout-S"]))
        except (KeyError, TypeError, ValueError):
            budget = None
        exchange = Exchange(self.server, self.connection, method, path, headers, body, budget)
        note = ""
        try:
            status, data, note = exchange.run()
        except ClientGone:
            self.close_connection = True
            return self.log(method, path, request_id, exchange,
                            f"dropped during {exchange.stage}: the Policy Server stopped waiting")
        except RelayError as exc:
            status, note = exc.status, f"{exc.code}: {exc}"
            data = json.dumps({"error": f"relay: {exc}", "code": exc.code, "timing": exchange.timing,
                               "sent": exchange.sent, "total": len(body or b"")}).encode()
        except Exception as exc:
            status, note = 502, f"{type(exc).__name__}: {exc}"
            data = json.dumps({"error": f"relay: {note}"}).encode()
        if status >= 400 and not note:
            note = data[:300].decode("utf-8", "replace")
        self.log(method, path, request_id, exchange, status, note)
        self.reply(status, data)

    def log(self, method, path, request_id, exchange, outcome, note=""):
        stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        stages = ", ".join(f"{name} {seconds:.2f}s" for name, seconds in exchange.timing.items())
        if exchange.connects > 1:
            stages += f"; {exchange.connects} connection attempts"
        print(f"{stamp} {method} {path} id={request_id} -> {outcome} in "
              f"{time.perf_counter() - exchange.start:.3f}s ({stages}; sent {exchange.sent} of "
              f"{len(exchange.body or b'')} bytes){' ' + note if note else ''}", file=sys.stderr, flush=True)

    def reply(self, status, data):
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except ConnectionError:  # the Policy Server left while the answer was being written
            self.close_connection = True

    def do_GET(self):
        self.relay("GET", "/healthz")

    def do_POST(self):
        self.relay("POST", "/act")

    def log_message(self, *args):  # one timing line per request is printed instead
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--remote", required=True,
                        help="model URL: http://<tailnet-host>:<port> or https://<name>.ngrok-free.dev")
    parser.add_argument("--port", type=int, default=9201, help="local port on 127.0.0.1 (default 9201)")
    parser.add_argument("--timeout", type=float, default=30.0,
                        help="give up after this many seconds without progress (default 30)")
    parser.add_argument("--connect-timeout", type=float, default=60.0,
                        help="keep trying to connect for this many seconds per /act request (default 60)")
    args = parser.parse_args()
    remote = urlsplit(args.remote)
    if remote.scheme not in ("http", "https") or not remote.hostname or remote.path.strip("/"):
        sys.exit("--remote must be a bare URL, e.g. http://colosseum-so101:9101")
    credential = os.environ.get("COLOSSEUM_TUNNEL_AUTH", "")
    if remote.scheme == "https" and ":" not in credential:
        sys.exit("https (ngrok) needs COLOSSEUM_TUNNEL_AUTH='user:password' from the model host")

    conn_class = http.client.HTTPSConnection if remote.scheme == "https" else http.client.HTTPConnection
    auth = "Basic " + base64.b64encode(credential.encode()).decode() if credential else ""
    server = RelayServer(("127.0.0.1", args.port), remote.netloc, conn_class, args.timeout, auth,
                         args.connect_timeout)
    print(f"Relaying http://127.0.0.1:{args.port} -> {args.remote}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
