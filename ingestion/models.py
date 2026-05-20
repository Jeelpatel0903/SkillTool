from typing import List, Optional
from pydantic import BaseModel, Field


class CodeChunk(BaseModel):
    file: str
    language: str
    type: str  # function | class | interface | module | block
    name: str
    content: str
    start_line: int
    end_line: int
    dependencies: List[str] = Field(default_factory=list)
    docstring: Optional[str] = None


class ChunkMetadata(BaseModel):
    repo_id: str
    file: str
    language: str
    layer: str = "unknown"  # controller | service | repository | model | test | config | util
    technology: str = "generic"  # dotnet | react | python | generic
    pattern: str = ""  # repository | factory | singleton | decorator | etc.
    type: str
    name: str
    content: str
    is_interface: bool = False
    is_test: bool = False
    start_line: int
    end_line: int
    file_hash: str
    dependencies: List[str] = Field(default_factory=list)


class IndexedChunk(BaseModel):
    id: str
    metadata: ChunkMetadata
    embedding: Optional[List[float]] = None
