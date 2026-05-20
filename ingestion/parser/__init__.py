from .base_parser import BaseParser
from .python_parser import PythonParser
from .csharp_parser import CSharpParser
from .typescript_parser import TypeScriptParser
from .fallback_parser import FallbackParser

LANGUAGE_MAP = {
    ".py": PythonParser,
    ".cs": CSharpParser,
    ".ts": TypeScriptParser,
    ".tsx": TypeScriptParser,
    ".js": TypeScriptParser,
    ".jsx": TypeScriptParser,
}


def get_parser(file_extension: str) -> BaseParser:
    cls = LANGUAGE_MAP.get(file_extension.lower(), FallbackParser)
    return cls()
