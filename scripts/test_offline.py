"""Run every offline test with external socket access disabled."""

import os
import socket
import sys
import threading
from pathlib import Path

import pytest


def main():
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    sys.path.insert(0, str(root))
    original_connect = socket.socket.connect
    original_socketpair = socket.socketpair
    local = threading.local()

    def socketpair(*args, **kwargs):
        local.socketpair = True
        try:
            return original_socketpair(*args, **kwargs)
        finally:
            local.socketpair = False

    def connect(sock, address):
        # Windows asyncio uses socketpair's loopback connection for its wakeup pipe.
        if getattr(local, "socketpair", False) and address[0] in ("127.0.0.1", "::1"):
            return original_connect(sock, address)
        raise AssertionError("offline tests must not open network sockets")

    def blocked(*args, **kwargs):
        raise AssertionError("offline tests must not open network sockets")

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("QT_QPA_PLATFORM", "offscreen")
        for name in list(os.environ):
            if name.startswith(("OPENAI_", "WHISPER_", "DEEPLX_", "VIDEOCAPTIONER_", "ORCA_")):
                patch.delenv(name)
        if sys.platform == "win32":
            patch.setattr(socket, "socketpair", socketpair)
        patch.setattr(socket.socket, "connect", connect)
        patch.setattr(socket.socket, "connect_ex", blocked)
        patch.setattr(socket.socket, "sendto", blocked)
        patch.setattr(socket, "create_connection", blocked)
        patch.setattr(socket, "getaddrinfo", blocked)
        return pytest.main(["tests", "-m", "not integration and not slow", "-q", "-rs", *sys.argv[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
