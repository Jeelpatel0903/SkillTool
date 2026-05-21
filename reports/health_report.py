import json
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from utils.logger import get_logger

logger = get_logger(__name__)

_SUPPORTED_EXTS = {
    ".py", ".ts", ".tsx", ".js", ".jsx", ".java", ".go", ".rs", ".cs",
    ".php", ".rb", ".kt", ".swift", ".cpp", ".c", ".vue", ".svelte",
}


@dataclass
class HealthReport:
    repo_id: str
    generated_at: str
    overview: dict = field(default_factory=dict)
    quality: dict = field(default_factory=dict)
    dependencies: dict = field(default_factory=dict)
    hotspots: dict = field(default_factory=dict)
    recommendations: List[str] = field(default_factory=list)

    def to_markdown(self) -> str:
        lines = [
            f"# Codebase Health Report: `{self.repo_id}`",
            f"*Generated: {self.generated_at}*\n",
            "## Overview",
            self.overview.get("content", "_No data_"),
            "",
            "## Quality Metrics",
            self.quality.get("content", "_No data_"),
            "",
            "## Dependencies",
            self.dependencies.get("content", "_No data_"),
            "",
            "## Hotspots",
            self.hotspots.get("content", "_No data_"),
            "",
            "## Recommendations",
        ]
        for rec in self.recommendations:
            lines.append(rec)
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return asdict(self)


class HealthReportGenerator:
    def __init__(self, graph_store=None, vector_store=None):
        self._graph = graph_store
        self._store = vector_store

    async def generate(self, repo_id: str, repo_path: str) -> HealthReport:
        logger.info(f"Generating health report for {repo_id}")
        now = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")

        overview = self._build_overview(repo_id, repo_path)
        quality = self._build_quality(repo_id, repo_path)
        deps = self._build_dependencies(repo_id)
        hotspots = self._build_hotspots(repo_id, repo_path)
        recs = self._build_recommendations(quality, hotspots)

        return HealthReport(
            repo_id=repo_id, generated_at=now,
            overview=overview, quality=quality,
            dependencies=deps, hotspots=hotspots,
            recommendations=recs,
        )

    def _build_overview(self, repo_id: str, repo_path: str) -> dict:
        root = Path(repo_path)
        stats: Dict = {"files": 0, "total_lines": 0, "languages": {}}
        for f in root.rglob("*"):
            if f.is_file() and f.suffix.lower() in _SUPPORTED_EXTS:
                stats["files"] += 1
                lang = f.suffix.lower().lstrip(".")
                stats["languages"][lang] = stats["languages"].get(lang, 0) + 1
                try:
                    stats["total_lines"] += len(
                        f.read_text(encoding="utf-8", errors="ignore").splitlines()
                    )
                except Exception:
                    pass

        langs_str = ", ".join(
            f"{k}: {v}" for k, v in sorted(stats["languages"].items(), key=lambda x: -x[1])
        )
        content = (
            f"- **Source files**: {stats['files']}\n"
            f"- **Total lines of code**: {stats['total_lines']:,}\n"
            f"- **Languages**: {langs_str or 'none'}\n"
        )
        return {"content": content, "data": stats}

    def _build_quality(self, repo_id: str, repo_path: str) -> dict:
        try:
            from analytics.complexity import ComplexityAnalyzer
            from analytics.tech_debt import TechDebtScorer
            analyzer = ComplexityAnalyzer()
            scorer = TechDebtScorer()
            file_metrics = analyzer.analyze_repo(repo_path)
            if not file_metrics:
                return {"content": "No analyzable source files found.", "data": {}}
            debt = scorer.score_repo(repo_id, file_metrics, repo_path)
            high_cc = [f for f in file_metrics if f.max_complexity > 10]
            avg_cc = sum(f.avg_complexity for f in file_metrics) / len(file_metrics)
            content = (
                f"- **Files analyzed**: {len(file_metrics)}\n"
                f"- **Avg cyclomatic complexity**: {avg_cc:.1f}\n"
                f"- **High-complexity files** (CC > 10): {len(high_cc)}\n"
                f"- **Tech debt score**: {debt.total_debt_score:.1f} / 100\n"
                f"- **Debt items**: {debt.summary['total']} "
                f"({debt.summary['high']} high, {debt.summary['medium']} medium, "
                f"{debt.summary['low']} low)\n"
            )
            return {
                "content": content,
                "data": {
                    "debt_score": debt.total_debt_score,
                    "debt_summary": debt.summary,
                    "high_cc_files": [f.file for f in high_cc[:5]],
                    "avg_cc": round(avg_cc, 2),
                },
            }
        except Exception as e:
            logger.warning(f"Quality metrics failed: {e}")
            return {"content": f"Analytics unavailable: {e}", "data": {}}

    def _build_dependencies(self, repo_id: str) -> dict:
        if not self._graph:
            return {"content": "Graph store not initialized.", "data": {}}
        try:
            rows = self._graph._conn.execute(
                "SELECT COUNT(*) FROM code_edges WHERE repo_id=?", (repo_id,)
            ).fetchone()
            edge_count = rows[0] if rows else 0
            top = self._graph._conn.execute(
                "SELECT target_name, COUNT(*) c FROM code_edges WHERE repo_id=? "
                "GROUP BY target_name ORDER BY c DESC LIMIT 10",
                (repo_id,),
            ).fetchall()
            content = f"- **Total dependency edges**: {edge_count}\n"
            if top:
                content += "\n**Most referenced symbols**:\n"
                for name, cnt in top:
                    content += f"  - `{name}`: {cnt} callers\n"
            return {"content": content, "data": {"edges": edge_count, "top_symbols": list(top)}}
        except Exception as e:
            return {"content": f"Dependency data unavailable: {e}", "data": {}}

    def _build_hotspots(self, repo_id: str, repo_path: str) -> dict:
        try:
            from analytics.complexity import ComplexityAnalyzer
            from analytics.hotspots import HotspotDetector
            analyzer = ComplexityAnalyzer()
            detector = HotspotDetector()
            file_metrics = analyzer.analyze_repo(repo_path)
            hotspots = detector.detect(repo_path, file_metrics, top_n=10)
            if not hotspots:
                return {"content": "No hotspots detected.", "data": {}}
            rows = ["| File | Complexity | Changes | Score |",
                    "|------|-----------|---------|-------|"]
            for h in hotspots:
                rows.append(
                    f"| `{Path(h.file).name}` | {h.complexity_score:.1f} | "
                    f"{h.change_frequency} | {h.hotspot_score:.1f} |"
                )
            return {"content": "\n".join(rows), "data": {"hotspots": [asdict(h) for h in hotspots]}}
        except Exception as e:
            logger.warning(f"Hotspot detection failed: {e}")
            return {"content": f"Hotspot detection unavailable: {e}", "data": {}}

    def _build_recommendations(self, quality: dict, hotspots: dict) -> List[str]:
        recs = []
        debt_score = quality.get("data", {}).get("debt_score", 0)
        if debt_score > 50:
            recs.append("- **Critical**: Debt score > 50. Prioritize refactoring high-severity items immediately.")
        elif debt_score > 20:
            recs.append("- **Moderate debt**: Address medium-severity items in the next sprint.")
        hc = quality.get("data", {}).get("high_cc_files", [])
        if hc:
            names = ", ".join(f"`{Path(f).name}`" for f in hc[:3])
            recs.append(f"- **Refactor high-complexity files**: {names}")
        hs_data = hotspots.get("data", {}).get("hotspots", [])
        if hs_data:
            top = Path(hs_data[0]["file"]).name
            recs.append(
                f"- **Top hotspot** `{top}`: high complexity + frequent changes. "
                "Add tests before refactoring."
            )
        if not recs:
            recs.append("- No critical issues detected. Keep maintaining code quality standards.")
        return recs


def _asdict_helper(obj):
    try:
        from dataclasses import asdict
        return asdict(obj)
    except Exception:
        return {}


# Patch missing import at module level
try:
    from dataclasses import asdict
except ImportError:
    pass
