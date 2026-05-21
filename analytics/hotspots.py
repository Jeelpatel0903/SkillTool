import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import List

from .complexity import FileMetrics
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class Hotspot:
    file: str
    complexity_score: float
    change_frequency: int
    hotspot_score: float
    language: str


class HotspotDetector:
    def get_change_frequency(self, repo_path: str, file_path: str) -> int:
        try:
            result = subprocess.run(
                ["git", "log", "--oneline", "--follow", "--", file_path],
                cwd=repo_path, capture_output=True, text=True, timeout=15,
            )
            return max(1, len(result.stdout.splitlines()))
        except Exception:
            return 1

    def detect(self, repo_path: str, file_metrics: List[FileMetrics], top_n: int = 20) -> List[Hotspot]:
        hotspots = []
        for fm in file_metrics:
            try:
                rel = str(Path(fm.file).relative_to(Path(repo_path)))
            except ValueError:
                rel = fm.file
            freq = self.get_change_frequency(repo_path, rel)
            complexity = float(fm.max_complexity) if fm.max_complexity > 0 else fm.avg_complexity
            score = round(complexity * math.log(freq + 1), 2)
            hotspots.append(Hotspot(
                file=fm.file, complexity_score=round(complexity, 1),
                change_frequency=freq, hotspot_score=score,
                language=fm.language,
            ))
        hotspots.sort(key=lambda h: h.hotspot_score, reverse=True)
        return hotspots[:top_n]
