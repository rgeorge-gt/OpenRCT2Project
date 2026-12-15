import json
import sys
import types
import threading
import pytest
from bridge import ndjson_transport as transport


class Socket:
    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.sent = []
    def recv(self, n):
        return self.chunks.pop(0) if self.chunks else b''
    def sendall(self, value):
        self.sent.append(value)


class Connection:
    def __init__(self, chunks):
        self._socket = Socket(chunks)
        self._buffer = ''
        self._lock = threading.Lock()
    _recv_line = transport.recv_line_utf8


def frame(value):
    return json.dumps(value, ensure_ascii=False).encode('utf-8') + b'\n'


def test_exact_4096_boundary():
    # 3-byte character beginning at byte 4094 (matches the reported traceback).
    raw = b'{"name":"' + b'a' * (4094 - len(b'{"name":"')) + '€'.encode() + b'"}\n'
    with pytest.raises(UnicodeDecodeError):
        raw[:4096].decode()
    c = Connection([raw[:4096], raw[4096:]])
    assert json.loads(c._recv_line())['name'].endswith('€')


@pytest.mark.parametrize('name', ['Café', '遊園地', '🎢'])
def test_every_byte_fragmented(name):
    raw = frame({'name': name})
    c = Connection([bytes([b]) for b in raw])
    assert json.loads(c._recv_line()) == {'name': name}


def test_multiple_frames_and_heartbeat_preserve_leftovers():
    first = frame({'type':'progress'})
    second = frame({'success': True, 'payload':'🎢'})
    third = frame({'success': True, 'payload':'Café'})
    c = Connection([first + second + third[:5], third[5:]])
    assert json.loads(c._recv_line())['type'] == 'progress'
    assert json.loads(c._recv_line())['payload'] == '🎢'
    assert json.loads(c._recv_line())['payload'] == 'Café'


def test_invalid_utf8_is_not_replaced():
    c = Connection([b'{"x":"\xff"}\n'])
    with pytest.raises(UnicodeDecodeError):
        c._recv_line()


def test_partial_frame_at_eof_fails():
    c = Connection([b'{"x":'])
    with pytest.raises(ConnectionError):
        c._recv_line()


def test_large_message():
    raw = frame({'payload': 'é' * 600_000})
    c = Connection([raw[i:i+4096] for i in range(0,len(raw),4096)])
    assert len(json.loads(c._recv_line())['payload']) == 600_000


def test_install_idempotent_and_version_guard(monkeypatch):
    class Fake:
        def _recv_line(self): pass
    pkg = types.ModuleType('pyrct2')
    mod = types.ModuleType('pyrct2.connection'); mod.Connection = Fake
    monkeypatch.setitem(sys.modules, 'pyrct2', pkg)
    monkeypatch.setitem(sys.modules, 'pyrct2.connection', mod)
    monkeypatch.setattr(transport, 'version', lambda _: '0.11.0')
    with pytest.raises(RuntimeError): transport.install_utf8_transport()
    monkeypatch.setattr(transport, 'version', lambda _: '0.10.0')
    transport.install_utf8_transport(); transport.install_utf8_transport()
    assert Fake._recv_line is transport.recv_line_utf8
