from abc import ABC, abstractmethod
from pathlib import Path
from typing import List

from ingestion.models import CodeChunk


class BaseParser(ABC):
    @abstractmethod
    def parse(self, file_path: Path) -> List[CodeChunk]:
        """Parse a file and return a list of code chunks."""
        ...

    def _read_file(self, file_path: Path) -> str:
        for encoding in ("utf-8", "utf-8-sig", "latin-1"):
            try:
                return file_path.read_text(encoding=encoding)
            except (UnicodeDecodeError, PermissionError):
                continue
        return ""
