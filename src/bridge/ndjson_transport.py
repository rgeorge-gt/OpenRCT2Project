"""Process-local UTF-8 framing fix for the pinned pyrct2 0.10.0 client.

TCP chunks are not character or message boundaries. Decode only a complete
NDJSON frame, retaining any subsequent bytes for the next read. No request
retry, replacement characters, or gameplay changes.
"""
from importlib.metadata import version


def recv_line_utf8(self):
    """Read one complete LF-delimited UTF-8 frame; caller owns send lock."""
    pending = self._buffer
    # pyrct2 0.10.0 initializes its buffer as an empty string.
    if isinstance(pending, str):
        pending = bytearray(pending.encode('utf-8'))
    elif not isinstance(pending, bytearray):
        pending = bytearray(pending)
    self._buffer = pending
    while True:
        end = pending.find(b'\n')
        if end >= 0:
            line = bytes(pending[:end])
            # Strict decoding: do not hide actual invalid UTF-8.
            decoded = line.decode('utf-8')
            del pending[:end + 1]
            return decoded
        chunk = self._socket.recv(65536)
        if not chunk:
            raise ConnectionError('Bridge closed the connection before a complete NDJSON frame')
        pending.extend(chunk)


def install_utf8_transport():
    """Install before launching any integrated instance; no site-packages edit."""
    from pyrct2.connection import Connection
    if Connection._recv_line is recv_line_utf8:
        return
    if version('pyrct2') != '0.10.0':
        raise RuntimeError('UTF-8 transport hotfix expects pyrct2 0.10.0; verify compatibility before running')
    Connection._recv_line = recv_line_utf8
    print('Bridge transport: strict UTF-8 decoding after complete NDJSON frame (v0.5.4)', flush=True)
