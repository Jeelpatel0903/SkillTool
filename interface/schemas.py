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


class QueryResponse(BaseModel):
    query: str
    context: str
    chunks: List[ChunkResult]
    tokens_used: int
    query_type: str = "code"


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
