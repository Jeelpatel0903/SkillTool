from typing import List

from ingestion.models import CodeChunk
from utils.token_counter import count_tokens


def split_chunk(chunk: CodeChunk, max_tokens: int, overlap_tokens: int = 200) -> List[CodeChunk]:
    """Split an oversized chunk into smaller pieces with token overlap."""
    if count_tokens(chunk.content) <= max_tokens:
        return [chunk]

    lines = chunk.content.splitlines()
    result = []
    current_lines = []
    current_tokens = 0
    part = 1
    start_line = chunk.start_line

    for i, line in enumerate(lines):
        line_tokens = count_tokens(line)
        if current_tokens + line_tokens > max_tokens and current_lines:
            content = "\n".join(current_lines)
            result.append(CodeChunk(
                file=chunk.file,
                language=chunk.language,
                type=chunk.type,
                name=f"{chunk.name}_part{part}",
                content=content,
                start_line=start_line,
                end_line=start_line + len(current_lines) - 1,
                dependencies=chunk.dependencies,
                docstring=chunk.docstring if part == 1 else None,
            ))
            # overlap: keep last N tokens worth of lines
            overlap_lines = []
            overlap_count = 0
            for prev_line in reversed(current_lines):
                t = count_tokens(prev_line)
                if overlap_count + t > overlap_tokens:
                    break
                overlap_lines.insert(0, prev_line)
                overlap_count += t
            start_line = start_line + len(current_lines) - len(overlap_lines)
            current_lines = overlap_lines
            current_tokens = overlap_count
            part += 1

        current_lines.append(line)
        current_tokens += line_tokens

    if current_lines:
        result.append(CodeChunk(
            file=chunk.file,
            language=chunk.language,
            type=chunk.type,
            name=f"{chunk.name}_part{part}" if part > 1 else chunk.name,
            content="\n".join(current_lines),
            start_line=start_line,
            end_line=start_line + len(current_lines) - 1,
            dependencies=chunk.dependencies,
            docstring=chunk.docstring if part == 1 else None,
        ))
    return result


def chunk_file_output(chunks: List[CodeChunk], max_tokens: int, overlap_tokens: int = 200) -> List[CodeChunk]:
    result = []
    for chunk in chunks:
        result.extend(split_chunk(chunk, max_tokens, overlap_tokens))
    return result
