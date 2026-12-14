"""Pure-Python standard-library Source RCON client for Factorio 2.1.25.

Supports:
- Factorio auth handshake (skipping dummy pre-auth SERVERDATA_RESPONSE_VALUE packets)
- Large multi-packet payloads (>4KB) with JSON completeness awareness
- Explicit timeouts, reconnect, and context manager lifecycle
"""

from __future__ import annotations

import json
import socket
import struct
import threading
import time
from typing import Any

SERVERDATA_RESPONSE_VALUE = 0
SERVERDATA_EXECCOMMAND = 2
SERVERDATA_AUTH_RESPONSE = 2
SERVERDATA_AUTH = 3


class RconError(RuntimeError):
    """Raised on Source RCON protocol, connection, or authentication errors."""


class FactorioRconClient:
    """Robust Source RCON client tailored for Factorio headless servers."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 27015,
        password: str = "",
        timeout: float = 10.0,
        multipacket_drain_timeout: float = 0.03,
    ) -> None:
        self.host = host
        self.port = port
        self.password = password
        self.timeout = timeout
        # Kept for callers of the original API. Framing no longer depends on idle gaps.
        self.multipacket_drain_timeout = multipacket_drain_timeout
        self._sock: socket.socket | None = None
        self._next_id = 1
        self._lock = threading.RLock()

    @property
    def connected(self) -> bool:
        return self._sock is not None

    def __enter__(self) -> "FactorioRconClient":
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def connect(self) -> None:
        self.close()
        sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
        self._sock = sock
        try:
            sock.settimeout(self.timeout)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            auth_id = self._alloc_id()
            self._send_packet(auth_id, SERVERDATA_AUTH, self.password)

            deadline = time.monotonic() + self.timeout
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RconError("Timed out waiting for RCON auth response")
                self._sock.settimeout(remaining)
                pkt_id, pkt_type, _ = self._recv_packet(deadline)
                if pkt_type == SERVERDATA_AUTH_RESPONSE:
                    if pkt_id == -1:
                        raise RconError("RCON authentication failed (id == -1)")
                    if pkt_id != auth_id:
                        raise RconError(
                            f"Unexpected RCON auth response id={pkt_id}, expected={auth_id}"
                        )
                    self._sock.settimeout(self.timeout)
                    return
        except Exception:
            self.close()
            raise

    def reconnect(self) -> None:
        self.connect()

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            finally:
                self._sock = None

    def _alloc_id(self) -> int:
        req_id = self._next_id
        self._next_id = (self._next_id % 0x7FFFFFF0) + 1
        return req_id

    def _ensure_connected(self) -> socket.socket:
        if self._sock is None:
            self.connect()
        assert self._sock is not None
        return self._sock

    def _send_packet(self, req_id: int, pkt_type: int, body: str) -> None:
        sock = self._ensure_connected()
        if "\x00" in body:
            raise ValueError("NUL is not allowed in RCON commands")
        payload = body.encode("utf-8") + b"\x00\x00"
        header = struct.pack("<iii", 4 + 4 + len(payload), req_id, pkt_type)
        sock.sendall(header + payload)

    def _recv_exact(self, n: int, deadline: float) -> bytes:
        sock = self._ensure_connected()
        buf = bytearray()
        while len(buf) < n:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RconError("Timed out reading RCON packet")
            sock.settimeout(remaining)
            chunk = sock.recv(n - len(buf))
            if not chunk:
                raise RconError("RCON connection closed unexpectedly by server")
            buf.extend(chunk)
        return bytes(buf)

    def _recv_packet(self, deadline: float) -> tuple[int, int, bytes]:
        raw_len = self._recv_exact(4, deadline)
        (size,) = struct.unpack("<i", raw_len)
        if size < 10 or size > 16 * 1024 * 1024:
            raise RconError(f"Invalid RCON packet size: {size}")
        data = self._recv_exact(size, deadline)
        pkt_id, pkt_type = struct.unpack("<ii", data[:8])
        if not data.endswith(b"\x00\x00"):
            raise RconError("Invalid RCON packet terminator")
        return pkt_id, pkt_type, data[8:-2]

    def _request(self, cmd: str, *, expect_json: bool, retry: bool) -> str:
        # A dropped response does not imply a failed action. Replay only by opt-in.
        with self._lock:
            for attempt in range(2):
                try:
                    return self._command_once(cmd, expect_json=expect_json)
                except (RconError, OSError) as exc:
                    self.close()
                    if not retry or attempt:
                        if isinstance(exc, TimeoutError):
                            raise RconError("Timed out waiting for RCON response") from exc
                        raise
        raise AssertionError("unreachable")

    def command(self, cmd: str, *, retry_on_disconnect: bool = False) -> str:
        """Use a separate, read-only Factorio /version request as an end marker."""
        return self._request(cmd, expect_json=False, retry=retry_on_disconnect)

    def command_json(
        self, cmd: str, *, retry_on_disconnect: bool = False
    ) -> dict[str, Any]:
        """Read one complete JSON object, even if split inside a UTF-8 code point."""
        raw = self._request(cmd, expect_json=True, retry=retry_on_disconnect)
        text = raw.strip()
        if not text:
            raise RconError(f"Empty JSON response for command: {cmd[:120]!r}")
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise RconError(
                f"Failed to parse RCON JSON response ({exc}): {text[:300]!r}"
            ) from exc
        if not isinstance(parsed, dict):
            raise RconError(f"Expected JSON object from RCON, got {type(parsed).__name__}")
        return parsed

    def _command_once(self, cmd: str, *, expect_json: bool) -> str:
        sock = self._ensure_connected()
        req_id = self._alloc_id()
        sock.settimeout(self.timeout)
        deadline = time.monotonic() + self.timeout
        self._send_packet(req_id, SERVERDATA_EXECCOMMAND, cmd)
        marker = None
        if not expect_json:
            marker = self._alloc_id()
            self._send_packet(marker, SERVERDATA_EXECCOMMAND, "/version")

        buf = bytearray()
        while True:
            pkt_id, kind, body = self._recv_packet(deadline)
            if pkt_id == marker:
                break
            if pkt_id != req_id:
                continue
            if kind != SERVERDATA_RESPONSE_VALUE:
                raise RconError(f"Unexpected RCON response type {kind}")
            buf.extend(body)
            if len(buf) > 16 * 1024 * 1024:
                raise RconError("RCON response exceeds 16 MiB")
            if expect_json:
                if not body:
                    break
                # A closing brace can also terminate a nested object.
                if body.rstrip().endswith((b"}", b"]")):
                    try:
                        json.loads(buf)
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        continue
                    break

        sock.settimeout(self.timeout)
        try:
            return buf.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise RconError("Invalid UTF-8 in RCON response") from exc

    def clef2(self, payload: dict[str, Any], *, retry_on_disconnect: bool = False) -> dict[str, Any]:
        """Invoke the `clef2_agent` mod's `/clef2` command with a JSON payload."""
        compact = json.dumps(payload, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        return self.command_json(f"/clef2 {compact}", retry_on_disconnect=retry_on_disconnect)
