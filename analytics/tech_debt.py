import re
from dataclasses import dataclass
from pathlib import Path
from typing import List

from .complexity import FileMetrics

_TODO_RE = re.compile(r"\b(TODO|FIXME|HACK|XXX|DEBT|NOSONAR)\b", re.I)
_LONG_FUNC_LINES = 50
_HIGH_CC_THRESHOLD = 10
_LARGE_FILE_LINES = 500


@dataclass
class TechDebtItem:
    file: str
    category: str
    symbol: str
    line: int
    severity: str
    description: str


@dataclass
class TechDebtReport:
    repo_id: str
    total_debt_score: float
    items: List[TechDebtItem]
    summary: dict


class TechDebtScorer:
    def score_file(self, file_path: Path, metrics: FileMetrics) -> List[TechDebtItem]:
        items: List[TechDebtItem] = []
        try:
            source = file_path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            return items

        for m in _TODO_RE.finditer(source):
            lineno = source[:m.start()].count("\n") + 1
            items.append(TechDebtItem(
                file=str(file_path), category="todo",
                symbol=m.group(0), line=lineno,
                severity="low",
                description=f"{m.group(0)} comment at line {lineno}",
            ))

        for fn in metrics.functions:
            if fn.line_count > _LONG_FUNC_LINES:
                sev = "high" if fn.line_count > 100 else "medium"
                items.append(TechDebtItem(
                    file=str(file_path), category="long_function",
                    symbol=fn.name, line=fn.start_line,
                    severity=sev,
                    description=f"Function '{fn.name}' has {fn.line_count} lines",
                ))
            if fn.cyclomatic_complexity > _HIGH_CC_THRESHOLD:
                sev = "high" if fn.cyclomatic_complexity > 20 else "medium"
                items.append(TechDebtItem(
                    file=str(file_path), category="high_complexity",
                    symbol=fn.name, line=fn.start_line,
                    severity=sev,
                    description=f"Cyclomatic complexity {fn.cyclomatic_complexity} in '{fn.name}'",
                ))

        if metrics.total_lines > _LARGE_FILE_LINES:
            sev = "high" if metrics.total_lines > 1000 else "medium"
            items.append(TechDebtItem(
                file=str(file_path), category="large_file",
                symbol=file_path.name, line=1,
                severity=sev,
                description=f"File has {metrics.total_lines} lines (threshold {_LARGE_FILE_LINES})",
            ))

        return items

    def score_repo(self, repo_id: str, file_metrics: List[FileMetrics], repo_path: str) -> TechDebtReport:
        all_items: List[TechDebtItem] = []
        for fm in file_metrics:
            all_items.extend(self.score_file(Path(fm.file), fm))

        high = sum(1 for i in all_items if i.severity == "high")
        medium = sum(1 for i in all_items if i.severity == "medium")
        low = sum(1 for i in all_items if i.severity == "low")
        raw = high * 10 + medium * 3 + low
        score = min(100.0, raw / max(1, len(file_metrics)) * 5)

        return TechDebtReport(
            repo_id=repo_id, total_debt_score=round(score, 1),
            items=all_items,
            summary={"high": high, "medium": medium, "low": low, "total": len(all_items)},
        )
