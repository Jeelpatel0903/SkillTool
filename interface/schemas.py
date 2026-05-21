from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class ChunkResult(BaseModel):
    file: str
    name: str
    type: str
    layer: str
    language: str
    score: float
    start_line: int
    end_line: int
    content: str


class QueryRequest(BaseModel):
    query: str
    repo_id: Optional[str] = None
    layer_filter: Optional[str] = None
    language_filter: Optional[str] = None
    technology_filter: Optional[str] = None
    include_tests: bool = False
    top_k: int = Field(default=10, ge=1, le=50)
    context_max_tokens: int = Field(default=3000, ge=100, le=8000)
    expand_query: bool = Field(default=False, description="Use Claude to expand query with semantic variations")


class QueryResponse(BaseModel):
    query: str
    context: str
    chunks: List[ChunkResult]
    tokens_used: int
    query_type: str = "code"
    expanded_queries: List[str] = Field(default_factory=list)


class IngestRequest(BaseModel):
    repo_id: str
    repo_path: str
    incremental: bool = True
    extract_knowledge: bool = False


class IngestResponse(BaseModel):
    message: str
    status: Literal["started", "completed", "failed"]
    stats: Optional[dict] = None


class StatusResponse(BaseModel):
    status: Literal["idle", "running", "completed", "failed"]
    collections: Dict[str, int] = Field(default_factory=dict)
    repos: List[str] = Field(default_factory=list)
    ingestion_progress: Optional[dict] = None


# Analytics
class FunctionMetricsSchema(BaseModel):
    name: str
    start_line: int
    end_line: int
    cyclomatic_complexity: int
    nesting_depth: int
    line_count: int
    cognitive_complexity: int


class FileMetricsSchema(BaseModel):
    file: str
    language: str
    total_lines: int
    function_count: int
    avg_complexity: float
    max_complexity: int
    functions: List[FunctionMetricsSchema] = Field(default_factory=list)


class TechDebtItemSchema(BaseModel):
    file: str
    category: str
    symbol: str
    line: int
    severity: str
    description: str


class AnalyticsResponse(BaseModel):
    repo_id: str
    files_analyzed: int
    debt_score: float
    debt_summary: dict
    hotspots: List[dict]
    top_complex_files: List[FileMetricsSchema]
    debt_items: List[TechDebtItemSchema]


# Diagram
class DiagramResponse(BaseModel):
    repo_id: str
    diagram_type: str
    mermaid: str


# Code Review
class ReviewRequest(BaseModel):
    file_path: str = "unknown"
    code_content: str
    repo_id: Optional[str] = None
    language: Optional[str] = None


class ReviewResponse(BaseModel):
    file: str
    language: str
    review: str
    repo_id: Optional[str] = None


# Watch mode
class WatchRequest(BaseModel):
    repo_id: str
    repo_path: str


class WatchStatusResponse(BaseModel):
    watching: List[str]


# Health report
class HealthReportResponse(BaseModel):
    repo_id: str
    generated_at: str
    format: str
    content: str
