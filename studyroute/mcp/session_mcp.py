import asyncio
import atexit
import logging
import tempfile
from contextlib import suppress
from pathlib import Path
from threading import Event, Lock, Thread

from anyio import BrokenResourceError, ClosedResourceError, EndOfStream
from mcp.shared.exceptions import McpError
from mcp.types import CONNECTION_CLOSED

from studyroute.mcp.mcp_client import open_mcp_session
from studyroute.performance import capture_timings, measure


logger = logging.getLogger(__name__)
MCP_TIMEOUT = 120
READ_ONLY_TOOLS = {"topic_detect", "doc_search", "file_read"}


def is_connection_error(error):
    if isinstance(error, BaseExceptionGroup):
        return any(is_connection_error(item) for item in error.exceptions)
    if isinstance(error, McpError):
        return error.error.code in (CONNECTION_CLOSED, 408)
    return isinstance(error, (
        OSError, TimeoutError, BrokenResourceError, ClosedResourceError, EndOfStream
    ))


class PersistentMCP:
    """Bir kullanıcı oturumunun MCP bağlantısı ve asyncio döngüsü."""

    def __init__(self):
        self._ready = Event()
        self._state_lock = Lock()
        self._closed = False
        self._startup_error = None
        self._server_task = None
        self._session = None
        self._active_request = None
        self._thread = Thread(target=self._thread_main, name="studyroute-mcp", daemon=True)
        self._thread.start()
        self._ready.wait()
        if self._startup_error is not None:
            raise self._startup_error
        atexit.register(self.close)

    def _thread_main(self):
        try:
            with tempfile.TemporaryDirectory(prefix="studyroute-session-") as directory:
                root = Path(directory)
                self.upload_dir = root / "uploads"
                self.upload_dir.mkdir()
                self._timing_file = root / "server.jsonl"
                asyncio.run(self._serve())
        except Exception as error:
            self._startup_error = error
            logger.warning("StudyRoute MCP worker stopped (%s).", type(error).__name__)
        finally:
            with self._state_lock:
                self._closed = True
            self._ready.set()

    async def _serve(self):
        self._loop = asyncio.get_running_loop()
        self._stop = asyncio.Event()
        self._request_lock = asyncio.Lock()
        self._ready.set()
        try:
            await self._stop.wait()
        finally:
            # Tarayıcı kapanırsa sürmekte olan istek de iptal edilir.
            active = self._active_request
            if active is not None:
                active.cancel()
                await asyncio.gather(active, return_exceptions=True)
            async with self._request_lock:
                await self._disconnect()

    def run(self, operation, timings):
        # Streamlit rerun sırasında yeni döngü açmadan bu oturuma işi gönderiyoruz.
        with self._state_lock:
            if self._closed:
                raise RuntimeError("MCP session is closed.")
            future = asyncio.run_coroutine_threadsafe(
                self._run(operation, timings), self._loop
            )
        return future.result()

    def is_open(self):
        with self._state_lock:
            return not self._closed

    async def _run(self, operation, timings):
        async with self._request_lock:
            if self._closed:
                raise RuntimeError("MCP session is closed.")
            self._active_request = asyncio.current_task()
            profile = None
            try:
                with capture_timings(self._timing_file) as profile, measure("request.total"):
                    return await operation(self)
            finally:
                self._active_request = None
                if profile is not None:
                    timings.extend(profile.events)

    async def _own_connection(self, ready, stop):
        # AnyIO bağlamı aynı asyncio task içinde açılır ve kapatılır.
        try:
            async with open_mcp_session(self.upload_dir, self._timing_file) as session:
                ready.set_result(session)
                await stop.wait()
        except asyncio.CancelledError:
            ready.cancel()
            raise
        except Exception as error:
            if not ready.done():
                ready.set_exception(error)
            else:
                logger.warning("MCP transport disconnected (%s).", type(error).__name__)

    async def _connect(self):
        ready = self._loop.create_future()
        self._connection_stop = asyncio.Event()
        self._server_task = asyncio.create_task(
            self._own_connection(ready, self._connection_stop)
        )
        try:
            self._session = await asyncio.wait_for(asyncio.shield(ready), MCP_TIMEOUT)
            return self._session
        except BaseException:
            ready.cancel()
            await self._disconnect()
            raise

    async def _disconnect(self):
        task = self._server_task
        self._server_task = None
        if task is None:
            return
        if self._session is None and not task.done():
            task.cancel()
        else:
            self._connection_stop.set()
        self._session = None
        await asyncio.gather(task, return_exceptions=True)

    async def _get_session(self):
        if self._server_task is None:
            return await self._connect()
        if self._server_task.done():
            with measure("mcp.reconnect"):
                await self._disconnect()
                return await self._connect()
        return self._session

    async def _invoke(self, method, *args, retry=True, **kwargs):
        try:
            session = await self._get_session()
            return await asyncio.wait_for(
                getattr(session, method)(*args, **kwargs), MCP_TIMEOUT
            )
        except Exception as error:
            if not is_connection_error(error):
                raise
            with measure("mcp.reconnect"):
                await self._disconnect()
                if not retry:
                    raise
                session = await self._connect()
            # Yalnızca salt okunur MCP çağrısı bir kez tekrarlanır.
            try:
                return await asyncio.wait_for(
                    getattr(session, method)(*args, **kwargs), MCP_TIMEOUT
                )
            except Exception as retry_error:
                if is_connection_error(retry_error):
                    await self._disconnect()
                raise

    async def list_tools(self):
        return await self._invoke("list_tools")

    async def call_tool(self, name, arguments):
        return await self._invoke("call_tool", name, arguments, retry=name in READ_ONLY_TOOLS)

    def close(self):
        atexit.unregister(self.close)
        with self._state_lock:
            if not self._closed:
                self._closed = True
                with suppress(RuntimeError):
                    self._loop.call_soon_threadsafe(self._stop.set)
        self._thread.join(timeout=10)
        if self._thread.is_alive():
            logger.warning("StudyRoute MCP worker is still shutting down.")
