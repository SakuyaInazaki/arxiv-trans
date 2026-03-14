from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional

from .models import LayoutIssue, LayoutReport

ENGINE_MARKERS = [
    "This is pdfTeX",
    "This is XeTeX",
    "This is LuaHBTeX",
    "This is LuaTeX",
]
PROJECT_TEX_PATTERN = re.compile(r"\((?:\./)?(?P<path>[^\s()]+\.tex)")
OVERFULL_HBOX_PATTERN = re.compile(
    r"Overfull \\hbox \((?P<amount>[0-9.]+)pt too wide\) in paragraph at lines (?P<start>\d+)--(?P<end>\d+)"
)
OVERFULL_VBOX_PATTERN = re.compile(
    r"Overfull \\vbox \((?P<amount>[0-9.]+)pt too high\)(?: .*?)? at lines (?P<start>\d+)--(?P<end>\d+)"
)
UNDERFULL_HBOX_PATTERN = re.compile(
    r"Underfull \\hbox \(badness (?P<badness>\d+)\) in paragraph at lines (?P<start>\d+)--(?P<end>\d+)"
)
UNDERFULL_VBOX_PATTERN = re.compile(
    r"Underfull \\vbox \(badness (?P<badness>\d+)\)(?: .*?)? at lines (?P<start>\d+)--(?P<end>\d+)"
)
FLOAT_TOO_LARGE_PATTERN = re.compile(
    r"LaTeX Warning: Float too large for page by (?P<amount>[0-9.]+)pt"
)

LAYOUT_START_MARKER = "% arxiv-trans layout begin"
LAYOUT_END_MARKER = "% arxiv-trans layout end"


def _severity_for_overfull(amount_pt: float) -> str:
    if amount_pt >= 20:
        return "error"
    if amount_pt >= 5:
        return "warning"
    return "info"


def _severity_for_underfull(badness: int) -> str:
    if badness >= 10000:
        return "warning"
    return "info"


def _extract_last_engine_run(log_text: str) -> str:
    positions = [log_text.rfind(marker) for marker in ENGINE_MARKERS if log_text.rfind(marker) != -1]
    if not positions:
        return log_text
    return log_text[max(positions) :]


def _normalize_project_tex(path_value: str) -> str:
    return path_value[2:] if path_value.startswith("./") else path_value


def _normalize_tex_context(path_value: str, project_dir: Optional[Path]) -> Optional[str]:
    normalized = _normalize_project_tex(path_value)
    if project_dir is None:
        return normalized
    candidate = Path(normalized)
    if candidate.is_absolute():
        try:
            return str(candidate.resolve().relative_to(project_dir.resolve()))
        except ValueError:
            return None
    return normalized


def parse_layout_issues(log_text: str, project_dir: Optional[Path] = None) -> List[LayoutIssue]:
    issues: List[LayoutIssue] = []
    current_project_tex: Optional[str] = None
    active_log = _extract_last_engine_run(log_text)

    for line in active_log.splitlines():
        project_tex_matches = PROJECT_TEX_PATTERN.findall(line)
        if project_tex_matches:
            next_context = _normalize_tex_context(project_tex_matches[-1], project_dir)
            if next_context:
                current_project_tex = next_context

        overfull_hbox = OVERFULL_HBOX_PATTERN.search(line)
        if overfull_hbox:
            amount = float(overfull_hbox.group("amount"))
            issues.append(
                LayoutIssue(
                    kind="overfull_hbox",
                    severity=_severity_for_overfull(amount),
                    message=line.strip(),
                    file=current_project_tex,
                    line_start=int(overfull_hbox.group("start")),
                    line_end=int(overfull_hbox.group("end")),
                    amount_pt=amount,
                )
            )
            continue

        overfull_vbox = OVERFULL_VBOX_PATTERN.search(line)
        if overfull_vbox:
            amount = float(overfull_vbox.group("amount"))
            issues.append(
                LayoutIssue(
                    kind="overfull_vbox",
                    severity=_severity_for_overfull(amount),
                    message=line.strip(),
                    file=current_project_tex,
                    line_start=int(overfull_vbox.group("start")),
                    line_end=int(overfull_vbox.group("end")),
                    amount_pt=amount,
                )
            )
            continue

        underfull_hbox = UNDERFULL_HBOX_PATTERN.search(line)
        if underfull_hbox:
            badness = int(underfull_hbox.group("badness"))
            issues.append(
                LayoutIssue(
                    kind="underfull_hbox",
                    severity=_severity_for_underfull(badness),
                    message=line.strip(),
                    file=current_project_tex,
                    line_start=int(underfull_hbox.group("start")),
                    line_end=int(underfull_hbox.group("end")),
                    badness=badness,
                )
            )
            continue

        underfull_vbox = UNDERFULL_VBOX_PATTERN.search(line)
        if underfull_vbox:
            badness = int(underfull_vbox.group("badness"))
            issues.append(
                LayoutIssue(
                    kind="underfull_vbox",
                    severity=_severity_for_underfull(badness),
                    message=line.strip(),
                    file=current_project_tex,
                    line_start=int(underfull_vbox.group("start")),
                    line_end=int(underfull_vbox.group("end")),
                    badness=badness,
                )
            )
            continue

        float_too_large = FLOAT_TOO_LARGE_PATTERN.search(line)
        if float_too_large:
            amount = float(float_too_large.group("amount"))
            issues.append(
                LayoutIssue(
                    kind="float_too_large",
                    severity=_severity_for_overfull(amount),
                    message=line.strip(),
                    file=current_project_tex,
                    amount_pt=amount,
                )
            )

    return issues


def _dedupe_issues(issues: List[LayoutIssue]) -> List[LayoutIssue]:
    deduped: List[LayoutIssue] = []
    seen = set()
    for issue in issues:
        key = (
            issue.kind,
            issue.severity,
            issue.file,
            issue.line_start,
            issue.line_end,
            issue.amount_pt,
            issue.badness,
            issue.message,
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(issue)
    return deduped


def check_layout(project_dir: Path) -> LayoutReport:
    project_dir = project_dir.resolve()
    stdout_path = project_dir / "build.stdout.log"
    stderr_path = project_dir / "build.stderr.log"
    if not stdout_path.exists():
        return LayoutReport(
            project_dir=str(project_dir),
            stdout_path=str(stdout_path),
            stderr_path=str(stderr_path),
            issues=[],
            note="No build.stdout.log found. Compile the project first.",
        )

    stdout_text = stdout_path.read_text(encoding="utf-8", errors="ignore")
    issues = _dedupe_issues(parse_layout_issues(stdout_text, project_dir=project_dir))
    note: Optional[str] = None
    if not issues:
        note = "No layout overflow warnings found in build.stdout.log."

    return LayoutReport(
        project_dir=str(project_dir),
        stdout_path=str(stdout_path),
        stderr_path=str(stderr_path) if stderr_path.exists() else None,
        issues=issues,
        note=note,
    )


def _inject_global_linebreak_policy(main_tex_text: str) -> str:
    policy_lines = [
        "% arxiv-trans linebreak policy",
        r"\tolerance=2000",
        r"\pretolerance=1000",
        r"\emergencystretch=3em",
    ]
    updated = main_tex_text
    for line in policy_lines:
        if line in updated:
            continue
        updated = updated.replace(r"\begin{document}", line + "\n" + r"\begin{document}", 1)
    return updated


def _wrap_file_with_sloppy(file_path: Path) -> bool:
    source = file_path.read_text(encoding="utf-8", errors="ignore")
    if LAYOUT_START_MARKER in source:
        return False
    wrapped = f"{LAYOUT_START_MARKER}\n\\sloppy\n{source.rstrip()}\n\\fussy\n{LAYOUT_END_MARKER}\n"
    file_path.write_text(wrapped, encoding="utf-8")
    return True


def fix_layout(project_dir: Path, report: Optional[LayoutReport] = None) -> LayoutReport:
    project_dir = project_dir.resolve()
    report = report or check_layout(project_dir)
    if report.note and not report.issues:
        return report

    main_tex_path = project_dir / "main.tex"
    if main_tex_path.exists():
        original = main_tex_path.read_text(encoding="utf-8", errors="ignore")
        updated = _inject_global_linebreak_policy(original)
        if updated != original:
            main_tex_path.write_text(updated, encoding="utf-8")

    severe_by_file: Dict[str, bool] = {}
    for issue in report.issues:
        if issue.file and issue.kind.startswith("overfull") and issue.severity in {"warning", "error"}:
            severe_by_file[issue.file] = True

    for relative_path in sorted(severe_by_file):
        if relative_path == "main.tex":
            continue
        file_path = project_dir / relative_path
        if file_path.exists():
            _wrap_file_with_sloppy(file_path)

    return check_layout(project_dir)
