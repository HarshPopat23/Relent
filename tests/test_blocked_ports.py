"""Windows can reserve the ports that Python needs. Relent then takes other ones."""

import socket

import pytest

import server


def blocked() -> OSError:
    error = PermissionError("not allowed")
    error.winerror = server.PORTS_ARE_BLOCKED
    return error


def test_a_blocked_port_is_tried_again(monkeypatch):
    tries = []

    def pair():
        tries.append(1)
        if len(tries) < 5:
            raise blocked()
        return "two sockets"

    monkeypatch.setattr(socket, "socketpair", pair)
    server._try_other_ports()
    assert socket.socketpair() == "two sockets" and len(tries) == 5


def test_other_errors_are_not_hidden(monkeypatch):
    def pair():
        raise OSError("no memory")

    monkeypatch.setattr(socket, "socketpair", pair)
    server._try_other_ports()
    with pytest.raises(OSError, match="no memory"):
        socket.socketpair()


def test_the_user_reads_what_to_do(monkeypatch):
    import uvicorn

    def run(*_, **__):
        raise blocked()

    monkeypatch.setattr(uvicorn, "run", run)
    with pytest.raises(SystemExit, match="Restart the computer"):
        server.main()
