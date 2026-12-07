import ipaddress
import socket

import pytest

REAL_CONNECT = socket.socket.connect
REAL_CONNECT_EX = socket.socket.connect_ex


def is_loopback(address) -> bool:
    """Checks whether a socket address is on this machine (a Unix socket always is)"""
    if not isinstance(address, tuple):
        return True

    try:
        return address[0] == "localhost" or ipaddress.ip_address(address[0]).is_loopback
    except ValueError:
        return False


def local_only(connect):
    """Wraps a socket connect method so it refuses any address off this machine"""

    def guarded(sock, address):
        """Connects only to this machine"""
        if not is_loopback(address):
            raise RuntimeError(f"Tests never reach the network (tried {address[0]}): use a small file in tmp_path.")

        return connect(sock, address)

    return guarded


@pytest.fixture(autouse=True)
def no_downloads(monkeypatch):
    """Fails a test that reaches the network, so no test downloads data or weights"""
    monkeypatch.setattr(socket.socket, "connect", local_only(REAL_CONNECT))
    monkeypatch.setattr(socket.socket, "connect_ex", local_only(REAL_CONNECT_EX))
