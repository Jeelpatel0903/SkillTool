from .base_parser import BaseParser
from .python_parser import PythonParser
from .csharp_parser import CSharpParser
from .typescript_parser import TypeScriptParser
from .fallback_parser import FallbackParser
from .javascript_parser import JavaScriptParser
from .java_parser import JavaParser
from .go_parser import GoParser
from .rust_parser import RustParser
from .html_parser import HtmlParser
from .css_parser import CssParser
from .json_parser import JsonParser
from .vue_parser import VueParser
from .react_parser import ReactParser
from .angular_parser import AngularParser
from .svelte_parser import SvelteParser
from .php_parser import PhpParser
from .ruby_parser import RubyParser
from .kotlin_parser import KotlinParser
from .swift_parser import SwiftParser
from .cpp_parser import CppParser
from .yaml_toml_parser import YamlTomlParser
from .sql_parser import SqlParser
from .shell_parser import ShellParser

LANGUAGE_MAP = {
    # Python
    ".py": PythonParser,
    # C#
    ".cs": CSharpParser,
    # TypeScript
    ".ts": TypeScriptParser,
    ".tsx": ReactParser,
    # JavaScript / React
    ".js": JavaScriptParser,
    ".jsx": ReactParser,
    ".mjs": JavaScriptParser,
    ".cjs": JavaScriptParser,
    # Java
    ".java": JavaParser,
    # Go
    ".go": GoParser,
    # Rust
    ".rs": RustParser,
    # HTML
    ".html": HtmlParser,
    ".htm": HtmlParser,
    ".jinja": HtmlParser,
    ".jinja2": HtmlParser,
    ".j2": HtmlParser,
    # CSS / SCSS / LESS
    ".css": CssParser,
    ".scss": CssParser,
    ".sass": CssParser,
    ".less": CssParser,
    # JSON / TOML
    ".json": JsonParser,
    ".toml": YamlTomlParser,
    # Vue
    ".vue": VueParser,
    # Svelte
    ".svelte": SvelteParser,
    # Angular (explicit .component.ts handled via ReactParser override)
    # PHP
    ".php": PhpParser,
    # Ruby
    ".rb": RubyParser,
    ".rake": RubyParser,
    ".gemspec": RubyParser,
    # Kotlin
    ".kt": KotlinParser,
    ".kts": KotlinParser,
    # Swift
    ".swift": SwiftParser,
    # C / C++
    ".c": CppParser,
    ".cpp": CppParser,
    ".cc": CppParser,
    ".cxx": CppParser,
    ".h": CppParser,
    ".hpp": CppParser,
    # YAML
    ".yml": YamlTomlParser,
    ".yaml": YamlTomlParser,
    # SQL
    ".sql": SqlParser,
    # Shell
    ".sh": ShellParser,
    ".bash": ShellParser,
    ".zsh": ShellParser,
    ".fish": ShellParser,
}


def get_parser(file_extension: str) -> BaseParser:
    cls = LANGUAGE_MAP.get(file_extension.lower(), FallbackParser)
    return cls()


def get_angular_parser(file_path: str) -> BaseParser:
    """Returns AngularParser for .component.ts / .service.ts / .module.ts files."""
    fname = file_path.lower()
    if any(fname.endswith(s) for s in (".component.ts", ".service.ts", ".module.ts",
                                        ".directive.ts", ".pipe.ts", ".guard.ts")):
        return AngularParser()
    return get_parser(".ts")
