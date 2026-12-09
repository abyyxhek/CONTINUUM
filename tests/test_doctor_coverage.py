"""Pin the ``_ServerProbe._read_chunk.reader`` arms (#2381).

``_read_chunk`` reads one chunk off the server child's stdout on a worker
thread. The success path (``os.read`` returns bytes) already ran inside
the live-handshake tests, but the two lines inside ``reader`` that turn a
failed read into EOF -- the ``except OSError`` arm (line 282) and the
``put(None)`` fallback (line 284) -- had no direct test. This module pins
them, plus the boundary inputs around them, with real pipes instead of a
spawned server: the probe is built with ``object.__new__`` so no child
process is started, and only the ``stdout`` file descriptor the reader
reads from is faked.
"""

from __future__ import annotations

import os
import time
from types import SimpleNamespace

from continuum.mcp.doctor import _ServerProbe


def _probe(read_fd: int) -> _ServerProbe:
    """A probe whose stdout is the given pipe read end; no child is spawned."""
    probe = object.__new__(_ServerProbe)
    probe.proc = SimpleNamespace(stdout=SimpleNamespace(fileno=lambda: read_fd))
    return probe


def test_read_chunk_returns_bytes_written_to_the_pipe() -> None:
    """Success path: bytes already in the pipe come back verbatim."""
    read_fd, write_fd = os.pipe()
    try:
        os.write(write_fd, b'{"jsonrpc": "2.0"}\n')
        assert _probe(read_fd)._read_chunk(time.monotonic() + 5) == b'{"jsonrpc": "2.0"}\n'
    finally:
        os.close(read_fd)
        os.close(write_fd)


def test_read_chunk_closed_pipe_reads_as_empty_bytes() -> None:
    """Boundary: a pipe whose write end is closed with nothing written is EOF.

    ``os.read`` returns ``b""`` rather than raising, so the chunk comes
    back empty instead of ``None`` -- the caller treats both as "no frame".
    """
    read_fd, write_fd = os.pipe()
    os.close(write_fd)
    try:
        assert _probe(read_fd)._read_chunk(time.monotonic() + 5) == b""
    finally:
        os.close(read_fd)


def test_read_chunk_oserror_is_treated_as_eof() -> None:
    """Refusal path (lines 282, 284): a failed read is EOF, not a crash.

    The read end is closed before the read, so ``os.read`` raises
    ``OSError`` (bad file descriptor) -- the closed-pipe race the
    ``except OSError`` arm exists for -- and ``_read_chunk`` returns
    ``None`` the same way it does at the deadline.
    """
    read_fd, write_fd = os.pipe()
    os.close(read_fd)
    try:
        assert _probe(read_fd)._read_chunk(time.monotonic() + 5) is None
    finally:
        os.close(write_fd)


def test_read_chunk_deadline_already_passed_returns_none() -> None:
    """Boundary: a deadline in the past returns ``None`` without waiting.

    No bytes are in the pipe, so the reader thread stays blocked on
    ``os.read``; the ``queue.Empty`` arm answers at once. Closing the
    write end afterwards unblocks the abandoned daemon thread.
    """
    read_fd, write_fd = os.pipe()
    try:
        assert _probe(read_fd)._read_chunk(time.monotonic() - 1) is None
    finally:
        os.close(write_fd)
        os.close(read_fd)
