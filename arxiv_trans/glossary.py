from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from .models import GlossaryEntry

AI_GLOSSARY_URL = "https://raw.githubusercontent.com/eugenesiow/ai-glossary-mandarin/master/README.md"


def _strip_markdown(text: str) -> str:
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    return text.strip()


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def parse_ai_glossary_markdown(markdown: str) -> List[GlossaryEntry]:
    entries: List[GlossaryEntry] = []
    seen = set()
    current_domain: Optional[str] = None
    lines = markdown.splitlines()
    index = 0

    while index < len(lines):
        line = lines[index]
        if line.startswith("## "):
            current_domain = _strip_markdown(line[3:])
            index += 1
            continue

        if not line.startswith("|"):
            index += 1
            continue

        if index + 1 >= len(lines) or not re.match(r"^\|[-:\s|]+\|?$", lines[index + 1]):
            index += 1
            continue

        headers = [_strip_markdown(cell) for cell in line.strip().strip("|").split("|")]
        english_idx = next((i for i, value in enumerate(headers) if value.lower() == "english"), None)
        mandarin_idx = next((i for i, value in enumerate(headers) if value.lower() == "mandarin"), None)
        index += 2

        if english_idx is None or mandarin_idx is None:
            while index < len(lines) and lines[index].startswith("|"):
                index += 1
            continue

        while index < len(lines) and lines[index].startswith("|"):
            row = [_strip_markdown(cell) for cell in lines[index].strip().strip("|").split("|")]
            if len(row) <= max(english_idx, mandarin_idx):
                index += 1
                continue

            source = row[english_idx].strip()
            target = row[mandarin_idx].strip()
            if source and target:
                key = (_normalize(source), target)
                if key not in seen:
                    seen.add(key)
                    entries.append(GlossaryEntry(source=source, target=target, domain=current_domain))
            index += 1

    return entries


def download_ai_glossary_markdown() -> str:
    return urllib.request.urlopen(AI_GLOSSARY_URL, timeout=30).read().decode("utf-8", "ignore")


def load_ai_glossary(cache_path: Optional[Path] = None) -> List[GlossaryEntry]:
    if cache_path and cache_path.exists():
        return load_glossary_file(cache_path)

    markdown = download_ai_glossary_markdown()
    entries = parse_ai_glossary_markdown(markdown)

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps([entry.to_dict() for entry in entries], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    return entries


def load_glossary_file(path: Path) -> List[GlossaryEntry]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [GlossaryEntry(**item) for item in payload]


def match_glossary(text: str, glossary: Iterable[GlossaryEntry], limit: int = 20) -> List[GlossaryEntry]:
    normalized_text = _normalize(text)
    matches: List[GlossaryEntry] = []
    seen = set()

    for entry in sorted(glossary, key=lambda item: len(item.source), reverse=True):
        source_key = _normalize(entry.source)
        if not source_key or source_key in seen:
            continue
        if source_key in normalized_text:
            matches.append(entry)
            seen.add(source_key)
        if len(matches) >= limit:
            break

    return matches
