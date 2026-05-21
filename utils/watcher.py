import asyncio
import threading
from pathlib import Path
from typing import Callable, Dict, Optional, Set

from utils.logger import get_logger

logger = get_logger(__name__)

_DEBOUNCE = 3.0
_WATCHED_EXTS = {
    ".py", ".ts", ".tsx", ".js", ".jsx", ".java", ".go", ".rs", ".cs",
    ".php", ".rb", ".kt", ".swift", ".cpp", ".c", ".vue", ".svelte",
    ".html", ".css", ".scss", ".sql", ".yaml", ".yml", ".json", ".toml",
}


class _ChangeHandler:
    def __init__(self, callback: Callable[[Set[str]], None], debounce: float = _DEBOUNCE):
        self._callback = callback
        self._debounce = debounce
        self._pending: Set[str] = set()
        self._timer: Optional[threading.Timer] = None
        self._lock = threading.Lock()

    def on_any_event(self, event):
        if not event.is_directory and Path(event.src_path).suffix.lower() in _WATCHED_EXTS:
            self._schedule(event.src_path)

    def _schedule(self, path: str):
        with self._lock:
            self._pending.add(path)
            if self._timer:
                self._timer.cancel()
            self._timer = threading.Timer(self._debounce, self._fire)
            self._timer.daemon = True
            self._timer.start()

    def _fire(self):
        with self._lock:
            changed = self._pending.copy()
            self._pending.clear()
        if changed:
            self._callback(changed)


class RepoWatcher:
    def __init__(self, repo_id: str, repo_path: str, pipeline_factory: Callable):
        self._repo_id = repo_id
        self._repo_path = repo_path
        self._factory = pipeline_factory
        self._observer = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def start(self, loop: asyncio.AbstractEventLoop):
        try:
            from watchdog.observers import Observer
            from watchdog.events import FileSystemEventHandler

            self._loop = loop
            handler_obj = _ChangeHandler(self._on_changed)

            class _Handler(FileSystemEventHandler):
                def on_any_event(self_, event):
                    handler_obj.on_any_event(event)

            self._observer = Observer()
            self._observer.schedule(_Handler(), self._repo_path, recursive=True)
            self._observer.daemon = True
            self._observer.start()
            logger.info(f"Watching {self._repo_path} for changes (repo: {self._repo_id})")
        except ImportError:
            raise RuntimeError("watchdog not installed. Run: pip install watchdog>=3.0.0")

    def stop(self):
        if self._observer:
            self._observer.stop()
            self._observer.join(timeout=5)
        logger.info(f"Stopped watching repo: {self._repo_id}")

    def _on_changed(self, changed: Set[str]):
        logger.info(f"[{self._repo_id}] {len(changed)} files changed, triggering re-index")
        if self._loop and not self._loop.is_closed():
            asyncio.run_coroutine_threadsafe(self._reindex(), self._loop)

    async def _reindex(self):
        try:
            pipeline = self._factory()
            await pipeline.run(incremental=True)
            logger.info(f"[{self._repo_id}] Auto re-index complete")
        except Exception as e:
            logger.error(f"[{self._repo_id}] Auto re-index failed: {e}")


# Global registry
_watchers: Dict[str, RepoWatcher] = {}


def get_watcher(repo_id: str) -> Optional[RepoWatcher]:
    return _watchers.get(repo_id)


def register_watcher(repo_id: str, watcher: RepoWatcher):
    _watchers[repo_id] = watcher


def stop_watcher(repo_id: str):
    w = _watchers.pop(repo_id, None)
    if w:
        w.stop()


def list_watching() -> list:
    return list(_watchers.keys())


def stop_all():
    for w in list(_watchers.values()):
        w.stop()
    _watchers.clear()
