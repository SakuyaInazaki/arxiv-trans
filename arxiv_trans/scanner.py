from __future__ import annotations

import bisect
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Set

from .inspector import detect_main_tex, list_tex_files, resolve_include, strip_comments
from .models import Segment, SourceSpan, relativize

COMMAND_SEGMENTS = {
    "title": "title",
    "section": "section",
    "section*": "section",
    "subsection": "subsection",
    "subsection*": "subsection",
    "subsubsection": "subsubsection",
    "subsubsection*": "subsubsection",
    "paragraph": "paragraph_heading",
    "paragraph*": "paragraph_heading",
    "subparagraph": "paragraph_heading",
    "subparagraph*": "paragraph_heading",
    "caption": "caption",
    "caption*": "caption",
    "chapter": "chapter",
    "part": "part",
}

BLACKLIST_ENVIRONMENTS = {
    "equation",
    "equation*",
    "align",
    "align*",
    "gather",
    "gather*",
    "multline",
    "multline*",
    "tikzpicture",
    "verbatim",
    "verbatim*",
    "lstlisting",
    "minted",
    "thebibliography",
    "bibliography",
    "displaymath",
}

LIST_ENVIRONMENTS = {"itemize", "enumerate", "description"}
TEXT_ENVIRONMENTS = {"abstract"}
NON_TEXT_COMMANDS = {
    "addbibresource",
    "bibliography",
    "begin",
    "clearpage",
    "documentclass",
    "end",
    "hspace",
    "include",
    "includegraphics",
    "input",
    "label",
    "maketitle",
    "newcommand",
    "newpage",
    "noindent",
    "pagestyle",
    "setcounter",
    "subfile",
    "tableofcontents",
    "usepackage",
    "vspace",
}
STRUCTURAL_BREAK_COMMANDS = set(COMMAND_SEGMENTS.keys()) | NON_TEXT_COMMANDS | {"chapter", "part"}
HIDDEN_TEXT_COMMANDS = {"hide", "hidearxiv"}
EDITOR_TEXT_COMMANDS = {"liron", "neta", "todo", "stefan"}


@dataclass
class PositionMap:
    line_offsets: Sequence[int]

    def span(self, start: int, end: int) -> tuple[SourceSpan, SourceSpan]:
        return self.at(start), self.at(max(start, end - 1))

    def at(self, offset: int) -> SourceSpan:
        line_index = bisect.bisect_right(self.line_offsets, offset) - 1
        line_start = self.line_offsets[line_index]
        return SourceSpan(start=offset, end=offset, line=line_index + 1, column=offset - line_start + 1)


def _build_position_map(source: str) -> PositionMap:
    offsets = [0]
    for match in re.finditer(r"\n", source):
        offsets.append(match.end())
    return PositionMap(offsets)


def _parse_command_name(source: str, index: int) -> tuple[str, int]:
    if index >= len(source) or source[index] != "\\":
        return "", index
    probe = index + 1
    if probe < len(source) and source[probe].isalpha():
        while probe < len(source) and source[probe].isalpha():
            probe += 1
    elif probe < len(source):
        probe += 1
    if probe < len(source) and source[probe] == "*":
        probe += 1
    return source[index + 1 : probe], probe


def _skip_whitespace(source: str, index: int) -> int:
    while index < len(source) and source[index].isspace():
        index += 1
    return index


def _find_matching_brace(source: str, open_index: int) -> int:
    depth = 0
    index = open_index
    while index < len(source):
        char = source[index]
        if char == "%":
            while index < len(source) and source[index] != "\n":
                index += 1
            continue
        if char == "\\":
            index += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index
        index += 1
    return -1


def _find_matching_bracket(source: str, open_index: int) -> int:
    depth = 0
    index = open_index
    while index < len(source):
        char = source[index]
        if char == "%":
            while index < len(source) and source[index] != "\n":
                index += 1
            continue
        if char == "\\":
            index += 2
            continue
        if char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
            if depth == 0:
                return index
        index += 1
    return -1


def _skip_command_arguments(source: str, index: int) -> int:
    probe = _skip_whitespace(source, index)
    while probe < len(source):
        if source[probe] == "[":
            bracket_end = _find_matching_bracket(source, probe)
            if bracket_end == -1:
                return len(source)
            probe = _skip_whitespace(source, bracket_end + 1)
            continue
        if source[probe] == "{":
            brace_end = _find_matching_brace(source, probe)
            if brace_end == -1:
                return len(source)
            probe = _skip_whitespace(source, brace_end + 1)
            continue
        break
    return probe


def _skip_comment(source: str, index: int) -> int:
    while index < len(source) and source[index] != "\n":
        index += 1
    return index


def _skip_math(source: str, index: int) -> int:
    if source.startswith("\\[", index):
        end = source.find("\\]", index + 2)
        return len(source) if end == -1 else end + 2
    if source.startswith("\\(", index):
        end = source.find("\\)", index + 2)
        return len(source) if end == -1 else end + 2
    if source.startswith("$$", index):
        end = source.find("$$", index + 2)
        return len(source) if end == -1 else end + 2
    if source[index] == "$":
        probe = index + 1
        while probe < len(source):
            if source[probe] == "\\":
                probe += 2
                continue
            if source[probe] == "$":
                return probe + 1
            probe += 1
        return len(source)
    return index + 1


def _looks_translatable(text: str) -> bool:
    collapsed = re.sub(r"\\[a-zA-Z@]+(\*?)", " ", text)
    collapsed = re.sub(r"[$^_{}~]", " ", collapsed)
    return bool(re.search(r"[A-Za-z]{3,}", collapsed))


def _normalize_text(text: str) -> str:
    text = strip_comments(text)
    return text.strip()


def _blank_except_newlines(chars: List[str], start: int, end: int) -> None:
    for index in range(start, end):
        if chars[index] != "\n":
            chars[index] = " "


def _prepare_scan_source(source: str) -> str:
    chars = list(source)
    index = 0
    while index < len(source):
        if source[index] != "\\":
            index += 1
            continue
        command_name, command_end = _parse_command_name(source, index)
        if command_name not in HIDDEN_TEXT_COMMANDS | EDITOR_TEXT_COMMANDS:
            index += 1
            continue
        probe = _skip_whitespace(source, command_end)
        if probe >= len(source) or source[probe] != "{":
            index += 1
            continue
        brace_end = _find_matching_brace(source, probe)
        if brace_end == -1:
            index += 1
            continue
        if command_name in HIDDEN_TEXT_COMMANDS:
            _blank_except_newlines(chars, index, brace_end + 1)
        else:
            _blank_except_newlines(chars, index, probe + 1)
            if chars[brace_end] != "\n":
                chars[brace_end] = " "
        index = brace_end + 1
    return "".join(chars)


def _make_segment(
    kind: str,
    root: Path,
    file_path: Path,
    source: str,
    positions: PositionMap,
    start: int,
    end: int,
    command: Optional[str] = None,
    environment: Optional[str] = None,
) -> Optional[Segment]:
    if end <= start:
        return None
    text = _normalize_text(source[start:end])
    if not text or not _looks_translatable(text):
        return None
    start_span, end_span = positions.span(start, end)
    return Segment(
        kind=kind,
        file=relativize(file_path, root),
        text=text,
        start=start_span,
        end=end_span,
        command=command,
        environment=environment,
    )


def _can_collect_paragraph(document_started: bool, env_stack: Sequence[str]) -> bool:
    return document_started or any(env in TEXT_ENVIRONMENTS for env in env_stack)


def _extract_segments_from_source(
    root: Path,
    file_path: Path,
    source: str,
    document_started: bool = False,
    scan_source: Optional[str] = None,
) -> List[Segment]:
    scan_source = scan_source or source
    positions = _build_position_map(source)
    segments: List[Segment] = []
    env_stack: List[str] = []
    index = 0
    paragraph_start: Optional[int] = None
    brace_depth = 0

    def current_environment() -> Optional[str]:
        return env_stack[-1] if env_stack else None

    def flush_paragraph(until: int) -> None:
        nonlocal paragraph_start
        if paragraph_start is None:
            return
        segment = _make_segment(
            "paragraph",
            root,
            file_path,
            source,
            positions,
            paragraph_start,
            until,
            environment=current_environment(),
        )
        if segment:
            segments.append(segment)
        paragraph_start = None

    while index < len(scan_source):
        if scan_source[index] == "%":
            backslashes = 0
            probe = index - 1
            while probe >= 0 and scan_source[probe] == "\\":
                backslashes += 1
                probe -= 1
            if backslashes % 2 == 0:
                index = _skip_comment(scan_source, index)
                continue

        if scan_source.startswith("\\begin{document}", index):
            document_started = True
            index += len("\\begin{document}")
            continue

        if scan_source.startswith("\\end{document}", index):
            flush_paragraph(index)
            break

        if scan_source[index] == "\\":
            command_name, command_end = _parse_command_name(scan_source, index)

            if command_name in {"begin", "end"}:
                brace_start = _skip_whitespace(scan_source, command_end)
                if brace_start < len(scan_source) and scan_source[brace_start] == "{":
                    brace_end = _find_matching_brace(scan_source, brace_start)
                    if brace_end != -1:
                        environment = scan_source[brace_start + 1 : brace_end].strip()
                        if command_name == "begin":
                            if environment not in TEXT_ENVIRONMENTS:
                                flush_paragraph(index)
                            if environment in BLACKLIST_ENVIRONMENTS:
                                flush_paragraph(index)
                            env_stack.append(environment)
                        elif env_stack and env_stack[-1] == environment:
                            flush_paragraph(index)
                            env_stack.pop()
                        index = _skip_command_arguments(scan_source, brace_end + 1)
                        continue

            if command_name in HIDDEN_TEXT_COMMANDS | EDITOR_TEXT_COMMANDS:
                probe = _skip_whitespace(scan_source, command_end)
                if probe < len(scan_source) and scan_source[probe] == "{":
                    brace_end = _find_matching_brace(scan_source, probe)
                    if brace_end != -1:
                        if command_name in HIDDEN_TEXT_COMMANDS:
                            flush_paragraph(index)
                            index = brace_end + 1
                            continue
                        index = probe + 1
                        continue

            if not _can_collect_paragraph(document_started, env_stack) and command_name not in COMMAND_SEGMENTS:
                index = _skip_command_arguments(scan_source, command_end)
                continue

            if env_stack and env_stack[-1] in BLACKLIST_ENVIRONMENTS:
                index = _skip_command_arguments(scan_source, command_end)
                continue

            if command_name in COMMAND_SEGMENTS:
                flush_paragraph(index)
                probe = _skip_whitespace(scan_source, command_end)
                if probe < len(scan_source) and scan_source[probe] == "[":
                    bracket_end = _find_matching_bracket(scan_source, probe)
                    if bracket_end != -1:
                        probe = _skip_whitespace(scan_source, bracket_end + 1)
                if probe < len(scan_source) and scan_source[probe] == "{":
                    brace_end = _find_matching_brace(scan_source, probe)
                    if brace_end != -1:
                        segment = _make_segment(
                            COMMAND_SEGMENTS[command_name],
                            root,
                            file_path,
                            source,
                            positions,
                            probe + 1,
                            brace_end,
                            command=command_name,
                            environment=current_environment(),
                        )
                        if segment:
                            segments.append(segment)
                        index = brace_end + 1
                        continue

            if command_name == "item":
                flush_paragraph(index)
                paragraph_start = command_end
                index = command_end
                continue

            if command_name in NON_TEXT_COMMANDS:
                flush_paragraph(index)
                index = _skip_command_arguments(scan_source, command_end)
                continue

            if command_name in STRUCTURAL_BREAK_COMMANDS:
                flush_paragraph(index)
            else:
                if paragraph_start is None and _can_collect_paragraph(document_started, env_stack):
                    paragraph_start = index
            index = command_end
            continue

        if not _can_collect_paragraph(document_started, env_stack):
            index += 1
            continue

        if scan_source.startswith("\\[", index) or scan_source.startswith("\\(", index) or scan_source.startswith("$$", index) or scan_source[index] == "$":
            if paragraph_start is None:
                paragraph_start = index
            index = _skip_math(scan_source, index)
            continue

        if env_stack and env_stack[-1] in BLACKLIST_ENVIRONMENTS:
            index += 1
            continue

        if scan_source[index] == "{":
            brace_depth += 1
            if paragraph_start is None:
                paragraph_start = index
            index += 1
            continue

        if scan_source[index] == "}":
            brace_depth = max(0, brace_depth - 1)
            if paragraph_start is None:
                paragraph_start = index
            index += 1
            continue

        if scan_source[index] == "\n":
            if brace_depth == 0 and re.match(r"\n[ \t\r]*\n", scan_source[index:]):
                flush_paragraph(index)
            index += 1
            continue

        if paragraph_start is None and not scan_source[index].isspace():
            paragraph_start = index
        index += 1

    flush_paragraph(len(source))
    return segments


def _ordered_tex_files(root: Path, main_tex: Path) -> List[Path]:
    ordered: List[Path] = []
    seen: Set[Path] = set()

    def walk(path: Path) -> None:
        resolved = path.resolve()
        if resolved in seen or not resolved.exists():
            return
        seen.add(resolved)
        ordered.append(resolved)
        source = resolved.read_text(encoding="utf-8", errors="ignore")
        for match in re.finditer(r"\\(?:input|include|subfile)\s*\{([^}]+)\}", source):
            target = match.group(1).strip()
            child = resolve_include(resolved, target)
            if child and child.suffix == ".tex":
                walk(child)

    walk(main_tex)

    for path in list_tex_files(root):
        resolved = path.resolve()
        if resolved not in seen:
            ordered.append(resolved)
    return ordered


def extract_project_segments(project_dir: Path) -> List[Segment]:
    root = project_dir.resolve()
    tex_files = list_tex_files(root)
    main_tex = detect_main_tex(root, tex_files)
    if main_tex is None:
        return []

    segments: List[Segment] = []
    for path in _ordered_tex_files(root, main_tex):
        source = path.read_text(encoding="utf-8", errors="ignore")
        scan_source = _prepare_scan_source(source)
        segments.extend(
            _extract_segments_from_source(
                root,
                path,
                source,
                document_started=path.resolve() != main_tex.resolve(),
                scan_source=scan_source,
            )
        )
    return segments
