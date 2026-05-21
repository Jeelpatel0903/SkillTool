import re
from pathlib import Path

from ingestion.models import CodeChunk, ChunkMetadata

# Layer detection: path/name patterns → layer label
_LAYER_PATTERNS = [
    (re.compile(r"controller", re.I), "controller"),
    (re.compile(r"service", re.I), "service"),
    (re.compile(r"repositor|repo\b", re.I), "repository"),
    (re.compile(r"middleware", re.I), "middleware"),
    (re.compile(r"\bmodel\b|entity|domain", re.I), "model"),
    (re.compile(r"schema|dto|viewmodel|request|response", re.I), "schema"),
    (re.compile(r"test|spec\b", re.I), "test"),
    (re.compile(r"config|settings|options", re.I), "config"),
    (re.compile(r"util|helper|common|shared", re.I), "util"),
    (re.compile(r"migration|seed", re.I), "migration"),
    (re.compile(r"component", re.I), "component"),
    (re.compile(r"hook\b", re.I), "hook"),
]

# Technology detection: path/extension patterns
_TECH_PATTERNS = [
    # Extension-based detection takes priority — order matters
    (re.compile(r"\.py$"), "python"),
    (re.compile(r"\.tsx?$|\.jsx?$|\.mjs$|\.cjs$"), "typescript"),
    (re.compile(r"\.cs$|\.csproj$"), "dotnet"),
    (re.compile(r"\.java$"), "java"),
    (re.compile(r"\.go$"), "go"),
    (re.compile(r"\.rs$"), "rust"),
    (re.compile(r"\.vue$"), "vue"),
    (re.compile(r"\.svelte$"), "svelte"),
    (re.compile(r"\.kt$|\.kts$"), "kotlin"),
    (re.compile(r"\.swift$"), "swift"),
    (re.compile(r"\.php$"), "php"),
    (re.compile(r"\.rb$|\.rake$|\.gemspec$"), "ruby"),
    (re.compile(r"\.cpp$|\.cc$|\.cxx$|\.c$|\.hpp$|\.h$"), "cpp"),
    (re.compile(r"\.html?$|\.jinja2?$|\.j2$"), "html"),
    (re.compile(r"\.css$|\.scss$|\.sass$|\.less$"), "css"),
    (re.compile(r"\.sql$"), "sql"),
    (re.compile(r"\.ya?ml$|\.toml$"), "config"),
    (re.compile(r"\.json$"), "json"),
    (re.compile(r"\.sh$|\.bash$|\.zsh$|\.fish$"), "shell"),
    # Framework hints (only applied if no extension matched)
    (re.compile(r"aspnet|dotnet", re.I), "dotnet"),
    (re.compile(r"django|flask|fastapi", re.I), "python"),
    (re.compile(r"angular", re.I), "angular"),
    (re.compile(r"react|next\.config|nextjs", re.I), "react"),
    (re.compile(r"vue|nuxt", re.I), "vue"),
    (re.compile(r"svelte|sveltekit", re.I), "svelte"),
    (re.compile(r"spring|maven|gradle", re.I), "java"),
]

# Framework-specific layer detection from content
_FRAMEWORK_LAYER_PATTERNS = [
    # Angular decorators
    (re.compile(r"@Component\s*\("), "component", "angular"),
    (re.compile(r"@Injectable\s*\("), "service", "angular"),
    (re.compile(r"@NgModule\s*\("), "module", "angular"),
    (re.compile(r"@Directive\s*\("), "component", "angular"),
    (re.compile(r"@Pipe\s*\("), "util", "angular"),
    (re.compile(r"@Guard\s*\(|CanActivate|CanDeactivate"), "middleware", "angular"),
    # React patterns
    (re.compile(r"React\.FC|React\.Component|JSX\.Element"), "component", "react"),
    (re.compile(r"^export default function [A-Z]|^const [A-Z]\w+ = \(", re.MULTILINE), "component", "react"),
    (re.compile(r"^export function use[A-Z]", re.MULTILINE), "hook", "react"),
    (re.compile(r"createContext|useContext"), "service", "react"),
    # Spring/Java
    (re.compile(r"@RestController|@Controller"), "controller", "java"),
    (re.compile(r"@Service"), "service", "java"),
    (re.compile(r"@Repository|JpaRepository|CrudRepository"), "repository", "java"),
    (re.compile(r"@Entity|@Table"), "model", "java"),
    # Django/Flask/FastAPI Python
    (re.compile(r"class \w+View\(|@app\.route|@router\.|APIView"), "controller", "python"),
    (re.compile(r"class \w+Serializer\(|class \w+Schema\("), "schema", "python"),
    (re.compile(r"class \w+Model\(|models\.Model"), "model", "python"),
    # Express/Node
    (re.compile(r"router\.(get|post|put|delete|patch)\s*\(|app\.(get|post|put|delete)\s*\("), "controller", "typescript"),
    (re.compile(r"middleware|app\.use\s*\("), "middleware", "typescript"),
]

# Design pattern detection: content keywords
_PATTERN_KEYWORDS = [
    ({"repository", "findbyid", "findall", "save", "delete", "irepository"}, "repository"),
    ({"factory", "create", "builder", "build"}, "factory"),
    ({"singleton", "instance", "getinstance"}, "singleton"),
    ({"decorator", "wrapper", "@"}, "decorator"),
    ({"observer", "subscriber", "publish", "subscribe", "event"}, "observer"),
    ({"command", "execute", "undo", "redo"}, "command"),
    ({"strategy", "algorithm"}, "strategy"),
    ({"adapter", "wrapper", "convert"}, "adapter"),
]


def _detect_layer(file_path: str, name: str) -> str:
    combined = f"{file_path}/{name}".lower()
    for pattern, layer in _LAYER_PATTERNS:
        if pattern.search(combined):
            return layer
    return "unknown"


def _detect_technology(file_path: str) -> str:
    for pattern, tech in _TECH_PATTERNS:
        if pattern.search(file_path):
            return tech
    ext = Path(file_path).suffix.lower()
    return {
        ".cs": "dotnet", ".py": "python", ".ts": "typescript",
        ".tsx": "react", ".jsx": "react", ".js": "javascript",
        ".java": "java", ".go": "go", ".rs": "rust",
        ".kt": "kotlin", ".swift": "swift", ".php": "php",
        ".rb": "ruby", ".vue": "vue", ".svelte": "svelte",
        ".cpp": "cpp", ".c": "cpp", ".h": "cpp",
        ".sh": "shell", ".sql": "sql",
    }.get(ext, "generic")


def _detect_framework_layer(content: str, technology: str) -> str:
    for pattern, layer, tech_hint in _FRAMEWORK_LAYER_PATTERNS:
        if tech_hint and tech_hint not in technology:
            continue
        if pattern.search(content):
            return layer
    return ""


def _detect_pattern(content: str, name: str) -> str:
    words = set(re.findall(r"\w+", (content + " " + name).lower()))
    for keywords, pattern_name in _PATTERN_KEYWORDS:
        if len(words & keywords) >= 2:
            return pattern_name
    return ""


def extract_metadata(chunk: CodeChunk, repo_id: str, file_hash: str) -> ChunkMetadata:
    layer = _detect_layer(chunk.file, chunk.name)
    technology = _detect_technology(chunk.file)
    # Refine layer using framework-specific content patterns
    if layer == "unknown":
        framework_layer = _detect_framework_layer(chunk.content, technology)
        if framework_layer:
            layer = framework_layer
    pattern = _detect_pattern(chunk.content, chunk.name)
    is_interface = chunk.type == "interface" or chunk.name.startswith("I") and chunk.name[1:2].isupper()
    is_test = layer == "test" or "test" in chunk.file.lower() or "spec" in chunk.file.lower()

    return ChunkMetadata(
        repo_id=repo_id,
        file=chunk.file,
        language=chunk.language,
        layer=layer,
        technology=technology,
        pattern=pattern,
        type=chunk.type,
        name=chunk.name,
        content=chunk.content,
        is_interface=is_interface,
        is_test=is_test,
        start_line=chunk.start_line,
        end_line=chunk.end_line,
        file_hash=file_hash,
        dependencies=chunk.dependencies,
    )
