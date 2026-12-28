"""The server of transfer learning: it collects the runs of its clients, and hands out the pooled model.

    python -m atfpm.agent.server --folder data                                        only for this computer
    python -m atfpm.agent.server --folder data --host 0.0.0.0 --tls-cert cert.pem --tls-key key.pem     for a group
    python -m atfpm.agent.server --folder data --public --behind-proxy                for everyone, behind a proxy with https
    python -m atfpm.agent.server --folder data --export model                         only write the model to a file

A group shares a token: the server and the clients read it from the environment variable ATFPM_SERVER_TOKEN. It is
compulsory if other computers can reach the server, except with ``--public``, which limits the uploads of each address.

The runs are encrypted in the file ``pool.sqlite``. The secret key comes from ATFPM_SERVER_KEY or from ``--key-file``, which is
made at the first start. Keep a copy of the key in another place than the data: without it, nobody can read them again.
"""

import argparse
import contextlib
import hashlib
import hmac
import ipaddress
import json
import os
import sqlite3
import ssl
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from atfpm.agent.sharing import key, pack, valid, writeSafely

TOKEN, SECRET = "ATFPM_SERVER_TOKEN", "ATFPM_SERVER_KEY"
MOST, LONGEST = 2000, 16 * 2**20                     # runs and bytes of one upload


def isLocal(host: str) -> bool:
    """Whether an address means this computer."""
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


def secretKey(path, folder) -> bytes:
    """The key of the stored runs, from the environment or from a file, which is made if it does not exist."""
    from cryptography.fernet import Fernet
    if text := os.environ.get(SECRET):
        return text.strip().encode()
    path = Path(path).expanduser().resolve()
    if path.is_relative_to(Path(folder).resolve()):
        raise ValueError("keep the key in another folder than the data that it protects")
    if not path.exists():
        if (Path(folder) / "pool.sqlite").exists():
            raise ValueError(f"the key {path} of the stored runs is missing")
        writeSafely(path, Fernet.generate_key())
        print(f"made the key {path}; keep a copy of it in a safe place", file=sys.stderr)
    return path.read_bytes().strip()


class Pool:
    """The runs of all clients in an SQLite file, each encrypted (AES with a check of integrity). Equal records are kept once.

    capacity : no more runs than this are stored.
    newest : the model holds this many runs, the newest ones, since every client trains with all of them.
    """

    def __init__(self, folder, secret: bytes, capacity: int = 1_000_000, newest: int = 20_000):
        from cryptography.fernet import Fernet, InvalidToken
        self.capacity, self.newest, self._secret = capacity, newest, secret
        try:
            self._cipher = Fernet(secret)
        except ValueError as error:
            raise ValueError("this is no key of a server") from error
        self.path = Path(folder) / "pool.sqlite"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock, self._state, self._model = threading.Lock(), None, (b"", "")
        with self._open() as connection:
            connection.execute("CREATE TABLE IF NOT EXISTS runs (id INTEGER PRIMARY KEY, key TEXT UNIQUE, record BLOB)")
            connection.execute("CREATE TABLE IF NOT EXISTS proof (value BLOB)")
            proof = connection.execute("SELECT value FROM proof").fetchone()
            if proof is None:
                connection.execute("INSERT INTO proof VALUES (?)", [self._cipher.encrypt(b"atfpm")])
        os.chmod(self.path, 0o600)
        try:
            self._cipher.decrypt(proof[0] if proof else self._cipher.encrypt(b""))
        except InvalidToken as error:
            raise ValueError("the stored runs were encrypted with another key") from error

    def _name(self, record: dict) -> str:
        """Finds an equal record, but tells nothing without the key."""
        return hmac.new(self._secret, key(record).encode(), hashlib.sha256).hexdigest()

    @contextlib.contextmanager
    def _open(self):
        connection = sqlite3.connect(self.path, timeout=30)
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def add(self, records: list) -> dict:
        """Store the valid records, and count them."""
        good = [record for record in records if valid(record)]
        with self._open() as connection:
            free = max(0, self.capacity - connection.execute("SELECT count(*) FROM runs").fetchone()[0])
            rejected, good, full = len(records) - len(good), good[:free], len(good[free:])
            before = connection.total_changes
            connection.executemany("INSERT OR IGNORE INTO runs (key, record) VALUES (?, ?)",
                                   [
                                       (self._name(record), self._cipher.encrypt(json.dumps(record, sort_keys=True).encode()))
                                       for record in good])
            stored = connection.total_changes - before
        return {"stored": stored, "known": len(good) - stored, "rejected": rejected} | ({"full": full} if full else {})

    def model(self) -> tuple[bytes, str]:
        """The packed records and their version; packed again only after a change."""
        with self._lock:
            with self._open() as connection:
                state = connection.execute("SELECT count(*), max(id) FROM runs").fetchone()
                if state != self._state:
                    rows = connection.execute("SELECT record FROM runs ORDER BY id DESC LIMIT ?", [self.newest])
                    data = pack(sorted(self._cipher.decrypt(text).decode() for text, in rows))
                    self._state, self._model = state, (data, hashlib.sha256(data).hexdigest()[:16])
            return self._model

    def size(self) -> int:
        """The number of runs."""
        with self._open() as connection:
            return connection.execute("SELECT count(*) FROM runs").fetchone()[0]


class Handler(BaseHTTPRequestHandler):
    """``GET /status``, ``GET /model`` and ``POST /runs``."""

    timeout = 30
    server_version, sys_version = "atfpm", ""

    def _answer(self, code: int, body: bytes = b"", kind: str = "application/json", **headers):
        self.send_response(code)
        for name, value in headers.items():
            self.send_header(name, value)
        if code != 304:
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, value: dict):
        self._answer(code, json.dumps(value).encode())

    def _address(self) -> str:
        if self.server.behindProxy:                  # the last entry is the one that the proxy itself has added
            return self.headers.get("X-Forwarded-For", "").rpartition(",")[2].strip() or self.client_address[0]
        return self.client_address[0]

    def log_message(self, *_):
        """Keep no log, since it would hold the addresses of the clients."""

    def _allowed(self) -> bool:
        token = self.server.token
        if not token or hmac.compare_digest(self.headers.get("Authorization", "").encode(), f"Bearer {token}".encode()):
            return True
        self._json(401, {"error": "the token is missing or wrong"})
        return False

    def do_GET(self):
        """Hand out the model, or a summary of it."""
        if not self._allowed():
            return
        if self.path not in ("/model", "/status"):
            return self._json(404, {"error": "unknown address"})
        data, version = self.server.pool.model()
        if self.path == "/status":
            self._json(200, {"runs": self.server.pool.size(), "model": version, "uploads": self.server.uploads})
        elif self.headers.get("If-None-Match") == f'"{version}"':
            self._answer(304, ETag=f'"{version}"')
        else:
            self._answer(200, data, "application/gzip", ETag=f'"{version}"')

    def do_POST(self):
        """Accept runs, if the server takes uploads."""
        if not self._allowed():
            return
        if self.path != "/runs":
            return self._json(404, {"error": "unknown address"})
        if not self.server.uploads:
            return self._json(403, {"error": "this server accepts no uploads"})
        if not self.server.limiter(self._address()):
            return self._json(429, {"error": "too many uploads from this address; try again in an hour"})
        length = self.headers.get("Content-Length", "")
        if not length.isdecimal() or int(length) > LONGEST:
            return self._json(413, {"error": f"an upload needs a length of at most {LONGEST} bytes"})
        try:
            runs = json.loads(self.rfile.read(int(length)))["runs"]
            if not isinstance(runs, list) or len(runs) > MOST:
                raise ValueError
        except (ValueError, KeyError, TypeError, RecursionError):
            return self._json(400, {"error": f"expected at most {MOST} runs"})
        self._json(200, self.server.pool.add(runs))


class Limiter:
    """At most ``most`` uploads per hour from one address. The addresses are only kept in memory."""

    def __init__(self, most: int):
        self.most, self._hour, self._seen, self._lock = most, 0, {}, threading.Lock()

    def __call__(self, address: str) -> bool:
        """Count an upload, and return whether it is still allowed."""
        with self._lock:
            hour = int(time.time() // 3600)
            if hour != self._hour:
                self._hour, self._seen = hour, {}
            self._seen[address] = self._seen.get(address, 0) + 1
            return self._seen[address] <= self.most


class Server(ThreadingHTTPServer):
    """``Server(Pool(folder, secret)).serve_forever()``; port 0 takes a free one."""

    daemon_threads = True

    def __init__(self, pool: Pool, host: str = "127.0.0.1", port: int = 8765, token: str | None = None, uploads: bool = True,
                 cert=None, key=None, public: bool = False, behindProxy: bool = False, hourly: int = 120):
        if not isLocal(host) and not token and not public:
            raise ValueError(f"other computers can reach {host}: set a token in {TOKEN}, or use --public")
        self.pool, self.token, self.uploads = pool, None if public else token, uploads
        self.behindProxy, self.limiter = behindProxy, Limiter(hourly)
        super().__init__((host, port), Handler)
        if cert:
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.load_cert_chain(cert, key)       # the handshake waits for the thread of the request
            self.socket = context.wrap_socket(self.socket, server_side=True, do_handshake_on_connect=False)

    def handle_error(self, request, client_address):
        """Report an error without the address of the client; a broken connection is not worth a report."""
        error = sys.exc_info()[1]
        if not isinstance(error, OSError):
            print(f"error: {type(error).__name__}: {error}", file=sys.stderr, flush=True)


def main(arguments=None) -> int:
    """Run the command line and return its exit status."""
    parser = argparse.ArgumentParser(prog="python -m atfpm.agent.server", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folder", default="atfpm-server", help="where the runs are kept (default: %(default)s)")
    parser.add_argument("--host", default="127.0.0.1", help="address to listen to; 0.0.0.0 for all (default: %(default)s)")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-uploads", action="store_true", help="hand out the model, but accept no runs")
    parser.add_argument("--public", action="store_true", help="everyone may take part, without a token")
    parser.add_argument("--behind-proxy", action="store_true", help="a proxy names the client in X-Forwarded-For")
    parser.add_argument("--key-file", default="~/.config/atfpm/server.key", help="key of the stored runs (default: %(default)s)")
    parser.add_argument("--tls-cert", metavar="FILE", help="certificate, for https")
    parser.add_argument("--tls-key", metavar="FILE", help="private key of the certificate")
    parser.add_argument("--export", metavar="FILE", help="write the model to a file and end, e.g. for a static website")
    options = parser.parse_args(arguments)
    try:
        pool = Pool(options.folder, secretKey(options.key_file, options.folder))
        if options.export:
            writeSafely(Path(options.export), pool.model()[0], 0o644)
            print(f"wrote the model to {options.export}")
            return 0
        server = Server(pool, options.host, options.port, os.environ.get(TOKEN), not options.no_uploads, options.tls_cert,
                        options.tls_key, options.public, options.behind_proxy)
    except ImportError:
        print('error: the server needs: pip install "atfpm[server]"', file=sys.stderr)
        return 1
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"{'https' if options.tls_cert else 'http'}://{options.host}:{server.server_port} with {server.pool.size()} runs; uploads "
          f"{'on' if server.uploads else 'off'}; token {'needed' if server.token else 'not needed'}; stop with Ctrl+C", flush=True)
    if not options.tls_cert and not isLocal(options.host):
        print("warning: without --tls-cert the token and the runs travel unencrypted, unless a proxy adds https", file=sys.stderr)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
