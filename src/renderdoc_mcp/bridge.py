"""Process management and RPC for the qrenderdoc replay worker."""

import asyncio
import contextlib
import itertools
import json
import os
import shutil
import tempfile
from pathlib import Path

WORKER_SCRIPT = Path(__file__).with_name("worker.py")
STARTUP_TIMEOUT = 60
MAX_MESSAGE = 256 * 1024 * 1024


class WorkerError(Exception):
    pass


class Worker:
    """A headless qrenderdoc process holding the open capture.

    Requests are serialised: the replay controller is single-threaded. If the
    process dies (a GPU fault during replay is the usual cause) the next request
    starts a fresh one and reopens the capture that was open.
    """

    def __init__(self):
        self.capture_path = None
        self._proc = None
        self._reader = None
        self._writer = None
        self._tmp = None
        self._log = None
        self._lock = asyncio.Lock()
        self._ids = itertools.count(1)

    async def call(self, method, timeout=None, **params):
        async with self._lock:
            if self._proc is None:
                await self._start()
                if self.capture_path is not None and method != "open_capture":
                    await self._request("open_capture", None, {"path": self.capture_path})
            result = await self._request(method, timeout, params)
        if method == "open_capture":
            self.capture_path = result["path"]
        elif method == "close_capture":
            self.capture_path = None
        return result

    async def stop(self):
        if self._proc is None:
            return
        self._writer.close()
        try:
            await asyncio.wait_for(self._proc.wait(), 5)
        except TimeoutError:
            self._proc.kill()
            await self._proc.wait()
        self._cleanup()

    async def _start(self):
        qrenderdoc = os.environ.get("RENDERDOC_QRENDERDOC") or shutil.which("qrenderdoc")
        if qrenderdoc is None:
            raise WorkerError("qrenderdoc not found; install RenderDoc or set RENDERDOC_QRENDERDOC")

        self._tmp = tempfile.TemporaryDirectory(prefix="renderdoc-mcp-")
        socket_path = os.path.join(self._tmp.name, "worker.sock")
        self._log = os.path.join(self._tmp.name, "qrenderdoc.log")
        connected = asyncio.get_running_loop().create_future()

        def on_connect(reader, writer):
            if not connected.done():
                connected.set_result((reader, writer))

        server = await asyncio.start_unix_server(on_connect, socket_path, limit=MAX_MESSAGE)
        env = {**os.environ, "RENDERDOC_MCP_SOCKET": socket_path, "QT_QPA_PLATFORM": "offscreen"}
        with open(self._log, "wb") as log:
            self._proc = await asyncio.create_subprocess_exec(
                qrenderdoc, "--python", str(WORKER_SCRIPT),
                stdin=asyncio.subprocess.DEVNULL, stdout=log, stderr=asyncio.subprocess.STDOUT, env=env,
            )
        exited = asyncio.ensure_future(self._proc.wait())
        try:
            done, _ = await asyncio.wait({connected, exited}, timeout=STARTUP_TIMEOUT,
                                         return_when=asyncio.FIRST_COMPLETED)
            if connected not in done:
                reason = "exited" if exited in done else "did not connect"
                tail = self.log_tail()
                await self._abort()
                raise WorkerError("\n".join(filter(None, (f"qrenderdoc {reason} during startup", tail))))
            self._reader, self._writer = connected.result()
            await self._reader.readline()
        finally:
            exited.cancel()
            server.close()

    async def _request(self, method, timeout, params):
        request = {"id": next(self._ids), "method": method, "params": params}
        try:
            self._writer.write(json.dumps(request).encode() + b"\n")
            await self._writer.drain()
            line = await asyncio.wait_for(self._reader.readline(), timeout)
        except TimeoutError:
            await self._abort()
            raise WorkerError(f"{method} timed out after {timeout}s; the replay was restarted") from None
        except ConnectionError:
            line = b""
        if not line:
            tail = self.log_tail()
            await self._abort()
            raise WorkerError("\n".join(filter(None, (f"qrenderdoc exited while running {method}", tail))))
        reply = json.loads(line)
        if "error" in reply:
            raise WorkerError("\n".join(filter(None, (reply["error"], reply.get("traceback")))))
        return reply["result"]

    def log_tail(self, lines=20):
        """Last lines of qrenderdoc's output, which includes launched programs' output."""
        with contextlib.suppress(OSError), open(self._log, errors="replace") as log:
            return "".join(log.readlines()[-lines:]).strip()
        return ""

    async def _abort(self):
        if self._proc.returncode is None:
            self._proc.kill()
        await self._proc.wait()
        self._cleanup()

    def _cleanup(self):
        self._proc = self._reader = self._writer = None
        self._tmp.cleanup()
        self._tmp = None
