from __future__ import annotations

import json
import re
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .inspector import detect_main_tex, list_tex_files
from .models import RewriteReport


def _segment_path(item: Dict[str, object]) -> str:
    return str(item["prepared"]["segment"]["file"])


def _segment_offsets(item: Dict[str, object]) -> Tuple[int, int]:
    start_offset = int(item["prepared"]["segment"]["start"]["start"])
    end_offset = int(item["prepared"]["segment"]["end"]["start"]) + 1
    return start_offset, end_offset


def _segment_text(item: Dict[str, object]) -> str:
    return str(item["restored_text"])


def _fit_replacement(raw_slice: str, translated_text: str) -> str:
    leading_match = re.match(r"^\s*", raw_slice, flags=re.DOTALL)
    trailing_match = re.search(r"\s*$", raw_slice, flags=re.DOTALL)
    leading = leading_match.group(0) if leading_match else ""
    trailing = trailing_match.group(0) if trailing_match else ""
    return f"{leading}{translated_text}{trailing}"


WRAPFIGURE_PATTERN = re.compile(
    r"\\begin\{wrapfigure\}\{[^}]+\}\{[^}]+\}(.*?)\\end\{wrapfigure\}",
    flags=re.DOTALL,
)
CJK_PATTERN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")
STANDALONE_CLOSING_BRACE_PATTERN = re.compile(r"(?m)^[ \t]*\}[ \t]*$")
LATEX_COMMAND_OPEN_BRACE_PATTERN = re.compile(r"\\[A-Za-z@]+(?:\*?)\s*(?:\[[^\]]*\]\s*)*\{")


def _convert_wrapfigures(source: str) -> str:
    def replacer(match: re.Match[str]) -> str:
        body = match.group(1)
        body = re.sub(r"(?m)^[ \t]*\\vspace\{[^}]*\}[ \t]*\n?", "", body)
        body = body.strip("\n")
        return "\\begin{figure}[H]\n" + body + "\n\\end{figure}"

    return WRAPFIGURE_PATTERN.sub(replacer, source)


def _tighten_figure_placements(source: str) -> str:
    source = re.sub(r"\\begin\{figure\*\}(?:\[[^\]]*\])?", r"\\begin{figure*}[tp]", source)
    source = re.sub(r"\\begin\{figure\}(?:\[[^\]]*\])?", r"\\begin{figure}[H]", source)
    return source


def _inject_float_policy(source: str) -> str:
    injections = [
        r"\usepackage{float}",
        r"\usepackage[section]{placeins}",
        r"\setcounter{topnumber}{2}",
        r"\setcounter{bottomnumber}{1}",
        r"\setcounter{totalnumber}{3}",
        r"\renewcommand{\topfraction}{0.9}",
        r"\renewcommand{\bottomfraction}{0.8}",
        r"\renewcommand{\textfraction}{0.08}",
        r"\renewcommand{\floatpagefraction}{0.8}",
    ]
    for line in injections:
        if line in source:
            continue
        source = source.replace(r"\begin{document}", line + "\n" + r"\begin{document}", 1)
    return source


def _contains_cjk_text(text: str) -> bool:
    return bool(CJK_PATTERN.search(text))


def _inject_cjk_support(source: str) -> str:
    if r"\usepackage{CJKutf8}" not in source and r"\usepackage{ctex}" not in source:
        documentclass_pattern = re.compile(r"(?m)^([ \t]*\\documentclass(?:\[[^\]]*\])?\{[^}]+\})")
        if documentclass_pattern.search(source):
            source = documentclass_pattern.sub(r"\1\n\\usepackage{CJKutf8}", source, count=1)
        else:
            source = source.replace(r"\begin{document}", r"\usepackage{CJKutf8}" + "\n" + r"\begin{document}", 1)
    if r"\begin{CJK*}{UTF8}{gbsn}" not in source and r"\begin{CJK}" not in source:
        source = source.replace(r"\begin{document}", r"\begin{document}" + "\n\n" + r"\begin{CJK*}{UTF8}{gbsn}", 1)
    if r"\end{CJK*}" not in source and r"\end{CJK}" not in source:
        source = source.replace(r"\end{document}", r"\end{CJK*}" + "\n" + r"\end{document}", 1)
    return source


def _crosses_structural_brace_boundary(raw_slice: str) -> bool:
    return (
        raw_slice.strip() != "}"
        and bool(STANDALONE_CLOSING_BRACE_PATTERN.search(raw_slice))
        and bool(LATEX_COMMAND_OPEN_BRACE_PATTERN.search(raw_slice))
    )


def _build_casefolded_tex_path_map(root: Path) -> Dict[str, str]:
    path_map: Dict[str, str] = {}
    for file_path in root.rglob("*.tex"):
        relative_path = str(file_path.relative_to(root))
        path_map.setdefault(relative_path.casefold(), relative_path)
    return path_map


def enforce_strict_float_policy(
    output_dir: Path,
    main_tex_relative: Optional[str] = None,
    enable_cjk: bool = False,
) -> List[str]:
    touched_files: List[str] = []
    for file_path in sorted(output_dir.rglob("*.tex")):
        original = file_path.read_text(encoding="utf-8", errors="ignore")
        updated = _convert_wrapfigures(original)
        updated = _tighten_figure_placements(updated)
        relative_path = str(file_path.relative_to(output_dir))
        if relative_path == main_tex_relative:
            updated = _inject_float_policy(updated)
            if enable_cjk:
                updated = _inject_cjk_support(updated)
        if updated != original:
            file_path.write_text(updated, encoding="utf-8")
            touched_files.append(str(file_path.relative_to(output_dir)))
    return touched_files


def rewrite_project(
    source_dir: Path,
    translated_json_path: Path,
    output_dir: Path,
    include_invalid: bool = False,
) -> RewriteReport:
    source_dir = source_dir.resolve()
    output_dir = output_dir.resolve()
    if output_dir.exists():
        shutil.rmtree(output_dir)
    shutil.copytree(source_dir, output_dir)

    payload = json.loads(translated_json_path.read_text(encoding="utf-8"))
    translated_items: List[Dict[str, object]] = payload["translated_segments"]
    casefolded_paths = _build_casefolded_tex_path_map(output_dir)

    replacements_by_file: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    deduped_items_by_span: Dict[Tuple[str, int, int, str], Dict[str, object]] = {}
    skipped_invalid_segments = 0
    enable_cjk = False

    for item in translated_items:
        if not item.get("is_valid", True) and not include_invalid:
            skipped_invalid_segments += 1
            continue
        segment_path = _segment_path(item)
        canonical_segment_path = casefolded_paths.get(segment_path.casefold(), segment_path)
        start_offset, end_offset = _segment_offsets(item)
        segment_kind = str(item["prepared"]["segment"]["kind"])
        dedupe_key = (canonical_segment_path, start_offset, end_offset, segment_kind)
        existing = deduped_items_by_span.get(dedupe_key)
        if existing is None or (
            _segment_path(existing).casefold() != canonical_segment_path.casefold()
            and segment_path.casefold() == canonical_segment_path.casefold()
        ):
            deduped_items_by_span[dedupe_key] = item
        if _contains_cjk_text(_segment_text(item)):
            enable_cjk = True

    for (canonical_segment_path, _, _, _), item in deduped_items_by_span.items():
        replacements_by_file[canonical_segment_path].append(item)

    rewritten_files: List[str] = []
    applied_segments = 0
    main_tex = detect_main_tex(output_dir, list_tex_files(output_dir))
    main_tex_relative = str(main_tex.relative_to(output_dir)) if main_tex else None

    for relative_path, items in replacements_by_file.items():
        file_path = output_dir / relative_path
        source = file_path.read_text(encoding="utf-8", errors="ignore")
        replacements: List[Tuple[int, int, str]] = []
        for item in items:
            start_offset, end_offset = _segment_offsets(item)
            raw_slice = source[start_offset:end_offset]
            if _crosses_structural_brace_boundary(raw_slice):
                continue
            replacement_text = _fit_replacement(raw_slice, _segment_text(item))
            replacements.append((start_offset, end_offset, replacement_text))

        replacements.sort(key=lambda value: value[0], reverse=True)
        next_end = len(source)
        for start_offset, end_offset, replacement_text in replacements:
            if end_offset > next_end:
                raise ValueError(f"Overlapping segment replacements detected in {relative_path}")
            source = source[:start_offset] + replacement_text + source[end_offset:]
            next_end = start_offset
            applied_segments += 1

        file_path.write_text(source, encoding="utf-8")
        rewritten_files.append(relative_path)

    float_policy_files = enforce_strict_float_policy(
        output_dir,
        main_tex_relative=main_tex_relative,
        enable_cjk=enable_cjk,
    )
    rewritten_files.extend(path for path in float_policy_files if path not in rewritten_files)

    return RewriteReport(
        output_dir=str(output_dir),
        rewritten_files=sorted(rewritten_files),
        applied_segments=applied_segments,
        skipped_segments=len(translated_items) - applied_segments,
        skipped_invalid_segments=skipped_invalid_segments,
    )
