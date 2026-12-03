"""Shared test setup: tests must never reach the real internet.

A missing mock used to turn one assertion into a 25-minute run, because every
fallback provider waited for its own timeout. Blocking non-loopback sockets
makes that mistake fail in milliseconds instead.
"""

from __future__ import annotations

import socket

import pytest

_LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost", "testserver", ""}


@pytest.fixture(autouse=True)
def _block_network(monkeypatch):
    real_connect = socket.socket.connect
    real_getaddrinfo = socket.getaddrinfo

    def guarded_connect(self, address):
        host = address[0] if isinstance(address, tuple) else str(address)
        if str(host) not in _LOCAL_HOSTS and not str(host).startswith("127."):
            raise OSError(f"network access blocked in tests: {host}")
        return real_connect(self, address)

    def guarded_getaddrinfo(host, *args, **kwargs):
        if host is not None and str(host) not in _LOCAL_HOSTS and not str(host).startswith("127."):
            raise socket.gaierror(f"network access blocked in tests: {host}")
        return real_getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)
