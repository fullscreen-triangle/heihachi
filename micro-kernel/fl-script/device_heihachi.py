# name=heihachi
# url=https://github.com/fullscreen-triangle/heihachi
#
# heihachi FL MIDI Controller Script
#
# The `# name=` line above must stay the first line of this file: it is how
# FL finds the script and what it lists under "Controller type". Without it
# the script is never offered, and nothing reports why.
#
# The only real two-way channel into FL Studio: FL's scripting sandbox
# exposes transport, mixer track volume/pan, and pattern/channel selection.
# It does not expose plugin insertion, piano-roll editing, automation
# curves, or rendering -- nothing in this script or the daemon it talks to
# changes that.
#
# Install: copy this file into
#   Documents/Image-Line/FL Studio/Settings/Hardware/heihachi/device_heihachi.py
# (FL creates Documents/Image-Line on its first launch). A controller script
# runs only when attached to a MIDI input port, so a machine with no MIDI
# hardware needs a virtual port first (loopMIDI on Windows). Then in
# Options > MIDI Settings, enable that port as an input and set its
# Controller type to "heihachi".
#
# Requires FL Studio 2026 or later: its scripting runtime is CPython 3.12
# with `_socket` and `select`. Earlier versions shipped a restricted 3.9
# interpreter, which may not have them.
#
# Protocol: line-delimited JSON over a loopback TCP socket, daemon-side
# listener at the address printed in the `heihachi serve` banner as
# `fl-link` (default 127.0.0.1:7750). The daemon is the server; this script
# is the client, matching FL's scripting model where a device script is
# initialised once and then polled from `OnIdle`, never given control of
# its own thread.
#
# Command frames (daemon -> script), one JSON object per line:
#   {"cmd":"transport","action":"start"}
#   {"cmd":"transport","action":"stop"}
#   {"cmd":"transport","action":"record"}
#   {"cmd":"mixer_set","track":3,"param":"volume","value":0.8}
#   {"cmd":"mixer_set","track":3,"param":"pan","value":-0.2}
#   {"cmd":"pattern_jump","index":5}

import json
import select
import socket
import time

import transport
import mixer
import patterns

HOST = "127.0.0.1"
PORT = 7750
# Seconds between connection attempts while the daemon is not listening.
# OnIdle runs many times a second; retrying on every call would open a
# socket per call for as long as FL stays open with no daemon running.
RETRY_SECONDS = 2.0

_sock = None
_connected = False
_buffer = b""
_next_attempt = 0.0


def OnInit():
    _connect()


def _drop():
    global _sock, _connected, _buffer, _next_attempt
    if _sock is not None:
        try:
            _sock.close()
        except OSError:
            pass
    _sock = None
    _connected = False
    _buffer = b""
    _next_attempt = time.monotonic() + RETRY_SECONDS


def _connect():
    global _sock, _connected
    _drop()
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setblocking(False)
        s.connect_ex((HOST, PORT))
    except OSError:
        return
    _sock = s
    _connected = False


def _settle():
    """Finish a non-blocking connect. True once the socket is usable.

    A pending connect is neither connected nor failed, and on Windows a
    recv() during that window raises "not connected" -- indistinguishable
    from a refused connection by recv alone. So the outcome is read from
    select() and SO_ERROR instead.
    """
    global _connected
    try:
        _, writable, failed = select.select([], [_sock], [_sock], 0)
    except (OSError, ValueError):
        _drop()
        return False
    if failed:
        _drop()
        return False
    if not writable:
        return False  # still connecting
    if _sock.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR) != 0:
        _drop()
        return False
    _connected = True
    return True


def OnIdle():
    # FL scripts have no free-running loop; OnIdle is polled frequently
    # enough that a small non-blocking read here is effectively a socket
    # event loop without owning a thread.
    global _buffer
    if _sock is None:
        if time.monotonic() >= _next_attempt:
            _connect()
        return
    if not _connected and not _settle():
        return

    try:
        chunk = _sock.recv(4096)
    except BlockingIOError:
        return
    except OSError:
        # peer dropped; the daemon's FlLink already treats this as
        # "not connected" on its next send, so just try to reconnect
        _drop()
        return

    if not chunk:
        _drop()
        return

    _buffer += chunk
    while b"\n" in _buffer:
        line, _buffer = _buffer.split(b"\n", 1)
        if line.strip():
            _dispatch(line)


def _dispatch(line):
    try:
        cmd = json.loads(line)
    except ValueError:
        return

    kind = cmd.get("cmd")
    if kind == "transport":
        _do_transport(cmd.get("action"))
    elif kind == "mixer_set":
        _do_mixer_set(cmd.get("track"), cmd.get("param"), cmd.get("value"))
    elif kind == "pattern_jump":
        _do_pattern_jump(cmd.get("index"))
    # An unrecognised command is simply not dispatched -- FL's API has no
    # concept of a command failing that the daemon needs to hear back, and
    # the daemon's own act already recorded what it requested regardless of
    # whether this script understood it.


def _do_transport(action):
    if action == "start":
        transport.start()
    elif action == "stop":
        transport.stop()
    elif action == "record":
        transport.record()


def _do_mixer_set(track, param, value):
    if track is None or value is None:
        return
    if param == "volume":
        mixer.setTrackVolume(track, value)
    elif param == "pan":
        mixer.setTrackPan(track, value)


def _do_pattern_jump(index):
    if index is None:
        return
    patterns.jumpToPattern(index)


def OnDeInit():
    _drop()
