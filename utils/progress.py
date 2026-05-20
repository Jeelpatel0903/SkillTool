from contextlib import contextmanager
from typing import Optional
from rich.progress import (
    Progress,
    SpinnerColumn,
    BarColumn,
    TextColumn,
    TimeRemainingColumn,
    MofNCompleteColumn,
    TaskID,
)
from rich.console import Console

console = Console()


class ProgressTracker:
    def __init__(self, total: int, description: str = "Processing"):
        self._total = total
        self._description = description
        self._progress: Optional[Progress] = None
        self._task: Optional[TaskID] = None

    def __enter__(self):
        self._progress = Progress(
            SpinnerColumn(),
            TextColumn("[bold blue]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeRemainingColumn(),
            console=console,
        )
        self._progress.__enter__()
        self._task = self._progress.add_task(self._description, total=self._total)
        return self

    def __exit__(self, *args):
        if self._progress:
            self._progress.__exit__(*args)

    def advance(self, n: int = 1, description: Optional[str] = None):
        if self._progress and self._task is not None:
            kwargs = {"advance": n}
            if description:
                kwargs["description"] = description
            self._progress.update(self._task, **kwargs)

    def update_total(self, total: int):
        if self._progress and self._task is not None:
            self._progress.update(self._task, total=total)
