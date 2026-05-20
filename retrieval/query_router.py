import re
from enum import Enum
from typing import Optional


class QueryType(str, Enum):
    ARCHITECTURE = "architecture"
    CONVENTION = "convention"
    PATTERN = "pattern"
    CODE = "code"
    HOWTO = "howto"


_RULES = [
    (QueryType.ARCHITECTURE, re.compile(
        r"architect|overview|structure|how.+work|system design|layers|flow|diagram", re.I
    )),
    (QueryType.CONVENTION, re.compile(
        r"naming|convention|style|format|rule|standard|guideline|how.+named|how.+structured", re.I
    )),
    (QueryType.PATTERN, re.compile(
        r"pattern|factory|repository|singleton|decorator|observer|how.+implement|example of", re.I
    )),
    (QueryType.HOWTO, re.compile(
        r"how (do|to|can|should)|add.+new|create.+new|implement|steps|tutorial|guide", re.I
    )),
]

_LAYER_MAP = {
    "controller": "controller",
    "endpoint": "controller",
    "api": "controller",
    "route": "controller",
    "service": "service",
    "business": "service",
    "logic": "service",
    "repository": "repository",
    "database": "repository",
    "data access": "repository",
    "model": "model",
    "entity": "model",
    "schema": "schema",
    "middleware": "middleware",
    "auth": "middleware",
    "test": "test",
}


class QueryRouter:
    def classify(self, query: str) -> QueryType:
        for qtype, pattern in _RULES:
            if pattern.search(query):
                return qtype
        return QueryType.CODE

    def extract_layer_filter(self, query: str) -> Optional[str]:
        q_lower = query.lower()
        for keyword, layer in _LAYER_MAP.items():
            if keyword in q_lower:
                return layer
        return None

    def get_collections(self, query_type: QueryType) -> list[str]:
        if query_type == QueryType.ARCHITECTURE:
            return ["knowledge_base", "code_chunks"]
        elif query_type == QueryType.CONVENTION:
            return ["knowledge_base"]
        elif query_type == QueryType.PATTERN:
            return ["pattern_catalog", "code_chunks"]
        else:
            return ["code_chunks"]
