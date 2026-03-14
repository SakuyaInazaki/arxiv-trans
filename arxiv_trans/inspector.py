from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from .models import TexFileInfo, relativize

INPUT_COMMANDS = ("input", "include", "subfile")
INPUT_PATTERN = re.compile(
    r"\\(?P<command>input|include|subfile)\s*\{(?P<target>[^}]+)\}",
    flags=re.IGNORECASE,
)


def list_tex_files(root: Path) -> List[Path]:
    return sorted(path for path in root.rglob("*.tex") if path.is_file())


def strip_comments(source: str) -> str:
    pieces: List[str] = []
    index = 0
    length = len(source)
    while index < length:
        char = source[index]
        if char == "%":
            backslashes = 0
            probe = index - 1
            while probe >= 0 and source[probe] == "\\":
                backslashes += 1
                probe -= 1
            if backslashes % 2 == 0:
                while index < length and source[index] != "\n":
                    index += 1
                continue
        pieces.append(char)
        index += 1
    return "".join(pieces)


def parse_includes(source: str) -> List[str]:
    includes: List[str] = []
    stripped = strip_comments(source)
    for match in INPUT_PATTERN.finditer(stripped):
        target = match.group("target").strip()
        if target:
            includes.append(target)
    return includes


def resolve_include(base_file: Path, target: str) -> Optional[Path]:
    candidate = (base_file.parent / target).resolve()
    if candidate.suffix:
        return candidate if candidate.exists() else None
    tex_candidate = candidate.with_suffix(".tex")
    if tex_candidate.exists():
        return tex_candidate
    return candidate if candidate.exists() else None


def analyze_tex_file(path: Path) -> TexFileInfo:
    source = path.read_text(encoding="utf-8", errors="ignore")
    has_documentclass = "\\documentclass" in source
    has_begin_document = "\\begin{document}" in source
    includes = parse_includes(source)

    score = 0
    if has_documentclass:
        score += 100
    if has_begin_document:
        score += 80
    score += min(source.count("\\section"), 20)
    score += min(len(includes), 20)
    if path.name.lower().startswith("main"):
        score += 10
    if "supp" in path.name.lower():
        score -= 5

    return TexFileInfo(
        path=str(path),
        has_documentclass=has_documentclass,
        has_begin_document=has_begin_document,
        includes=includes,
        score=score,
    )


def detect_main_tex(root: Path, tex_files: Optional[Iterable[Path]] = None) -> Optional[Path]:
    candidates = []
    files = list(tex_files) if tex_files is not None else list_tex_files(root)
    for path in files:
        info = analyze_tex_file(path)
        candidates.append((info.score, path))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (-item[0], len(item[1].parts), len(item[1].name)))
    best_score, best_path = candidates[0]
    return best_path if best_score > 0 else None


def build_dependency_graph(root: Path, main_tex: Path) -> Dict[str, List[str]]:
    graph: Dict[str, List[str]] = {}
    pending = [main_tex.resolve()]
    seen = set()

    while pending:
        current = pending.pop()
        if current in seen or not current.exists():
            continue
        seen.add(current)
        source = current.read_text(encoding="utf-8", errors="ignore")
        includes = []
        for target in parse_includes(source):
            resolved = resolve_include(current, target)
            if resolved is None:
                includes.append(target)
                continue
            includes.append(relativize(resolved, root))
            if resolved.suffix == ".tex":
                pending.append(resolved)
        graph[relativize(current, root)] = includes
    return graph


def inspect_project(project_dir: Path) -> Dict[str, object]:
    root = project_dir.resolve()
    tex_files = list_tex_files(root)
    infos = [analyze_tex_file(path) for path in tex_files]
    main_tex = detect_main_tex(root, tex_files)
    dependency_graph = build_dependency_graph(root, main_tex) if main_tex else {}

    return {
        "project_dir": str(root),
        "tex_files": [relativize(path, root) for path in tex_files],
        "candidates": [
            {
                **info.to_dict(),
                "path": relativize(Path(info.path), root),
            }
            for info in sorted(infos, key=lambda item: item.score, reverse=True)
        ],
        "main_tex": relativize(main_tex, root) if main_tex else None,
        "dependency_graph": dependency_graph,
    }
