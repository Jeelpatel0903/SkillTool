"""Tests for metadata extraction."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ingestion.models import CodeChunk
from ingestion.metadata_extractor import extract_metadata


def _make_chunk(file: str, name: str, type: str = "class", content: str = "code") -> CodeChunk:
    return CodeChunk(
        file=file,
        language="python",
        type=type,
        name=name,
        content=content,
        start_line=1,
        end_line=10,
    )


class TestLayerDetection:
    def test_controller_from_path(self):
        chunk = _make_chunk("src/controllers/UserController.py", "UserController")
        meta = extract_metadata(chunk, "repo1", "abc123")
        assert meta.layer == "controller"

    def test_service_from_path(self):
        chunk = _make_chunk("src/services/UserService.py", "UserService")
        meta = extract_metadata(chunk, "repo1", "abc123")
        assert meta.layer == "service"

    def test_repository_from_name(self):
        chunk = _make_chunk("src/data/UserRepository.py", "UserRepository")
        meta = extract_metadata(chunk, "repo1", "abc123")
        assert meta.layer == "repository"

    def test_test_from_path(self):
        chunk = _make_chunk("tests/test_user.py", "TestUser")
        meta = extract_metadata(chunk, "repo1", "abc123")
        assert meta.is_test is True

    def test_interface_detection(self):
        chunk = _make_chunk("src/IUserService.py", "IUserService")
        meta = extract_metadata(chunk, "repo1", "abc123")
        assert meta.is_interface is True


class TestTechnologyDetection:
    def test_dotnet_from_extension(self):
        chunk = _make_chunk("src/Services/UserService.cs", "UserService")
        meta = extract_metadata(chunk, "repo1", "abc123")
        assert meta.technology == "dotnet"

    def test_python_from_extension(self):
        chunk = _make_chunk("app/services/user_service.py", "UserService")
        meta = extract_metadata(chunk, "repo1", "abc123")
        assert meta.technology == "python"

    def test_typescript_from_extension(self):
        chunk = _make_chunk("src/services/userService.ts", "UserService")
        meta = extract_metadata(chunk, "repo1", "abc123")
        assert meta.technology == "typescript"


class TestPatternDetection:
    def test_repository_pattern(self):
        content = "def find_by_id(): pass\ndef save(): pass\ndef delete(): pass\ndef find_all(): pass"
        chunk = _make_chunk("src/repo/UserRepository.py", "UserRepository", content=content)
        meta = extract_metadata(chunk, "repo1", "abc123")
        assert meta.pattern == "repository"
