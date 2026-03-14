from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class TexFileInfo:
    path: str
    has_documentclass: bool = False
    has_begin_document: bool = False
    includes: List[str] = field(default_factory=list)
    score: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ProjectManifest:
    arxiv_id: str
    source_url: str
    archive_path: str
    unpack_dir: str
    tex_files: List[str]
    main_tex: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SourceSpan:
    start: int
    end: int
    line: int
    column: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Segment:
    kind: str
    file: str
    text: str
    start: SourceSpan
    end: SourceSpan
    command: Optional[str] = None
    environment: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        return payload


@dataclass
class PreparedSegment:
    segment: Segment
    protected_text: str
    placeholders: Dict[str, str]
    markups: Dict[str, str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "segment": self.segment.to_dict(),
            "protected_text": self.protected_text,
            "placeholders": dict(self.placeholders),
            "markups": dict(self.markups),
        }


@dataclass
class GlossaryEntry:
    source: str
    target: str
    domain: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TranslatedSegment:
    prepared: PreparedSegment
    glossary_hits: List[GlossaryEntry]
    translated_protected_text: str
    restored_text: str
    is_valid: bool = True
    validation_issues: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prepared": self.prepared.to_dict(),
            "glossary_hits": [entry.to_dict() for entry in self.glossary_hits],
            "translated_protected_text": self.translated_protected_text,
            "restored_text": self.restored_text,
            "is_valid": self.is_valid,
            "validation_issues": list(self.validation_issues),
        }


@dataclass
class RewriteReport:
    output_dir: str
    rewritten_files: List[str]
    applied_segments: int
    skipped_segments: int
    skipped_invalid_segments: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CompileReport:
    project_dir: str
    main_tex: Optional[str]
    engine: Optional[str]
    command: List[str]
    success: bool
    returncode: Optional[int]
    stdout_path: Optional[str]
    stderr_path: Optional[str]
    note: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class LayoutIssue:
    kind: str
    severity: str
    message: str
    file: Optional[str] = None
    line_start: Optional[int] = None
    line_end: Optional[int] = None
    amount_pt: Optional[float] = None
    badness: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class LayoutReport:
    project_dir: str
    stdout_path: Optional[str]
    stderr_path: Optional[str]
    issues: List[LayoutIssue]
    note: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "project_dir": self.project_dir,
            "stdout_path": self.stdout_path,
            "stderr_path": self.stderr_path,
            "issues": [issue.to_dict() for issue in self.issues],
            "note": self.note,
            "summary": {
                "issue_count": len(self.issues),
                "by_kind": _count_attr(self.issues, "kind"),
                "by_severity": _count_attr(self.issues, "severity"),
            },
        }


def _count_attr(items: List[LayoutIssue], attr: str) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for item in items:
        value = getattr(item, attr)
        counts[value] = counts.get(value, 0) + 1
    return counts


def relativize(path: Path, root: Path) -> str:
    return str(path.resolve().relative_to(root.resolve()))
