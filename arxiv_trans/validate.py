from __future__ import annotations

import re
from collections import Counter
from typing import List

from .models import TranslatedSegment

COMMAND_PATTERN = re.compile(r"\\[A-Za-z@]+(?:\*?)|\\.")
TOKEN_PATTERN = re.compile(r"\[\[[A-Z0-9_]+\]\]")


def extract_command_counts(text: str) -> Counter[str]:
    return Counter(COMMAND_PATTERN.findall(text))


def find_bracket_issues(text: str) -> List[str]:
    pairs = {"(": ")", "[": "]", "{": "}"}
    closing = {value: key for key, value in pairs.items()}
    stack: List[tuple[str, int]] = []
    issues: List[str] = []
    index = 0

    while index < len(text):
        char = text[index]
        if char == "\\":
            index += 2
            continue
        if char in pairs:
            stack.append((char, index))
        elif char in closing:
            if not stack:
                issues.append(f"extra closing bracket '{char}' at {index}")
            else:
                open_char, open_index = stack.pop()
                if closing[char] != open_char:
                    issues.append(
                        f"mismatched brackets '{open_char}' at {open_index} and '{char}' at {index}"
                    )
        index += 1

    for open_char, open_index in stack:
        issues.append(f"unclosed bracket '{open_char}' at {open_index}")

    return issues


def validate_translated_segment(segment: TranslatedSegment) -> List[str]:
    issues: List[str] = []

    remaining_tokens = TOKEN_PATTERN.findall(segment.restored_text)
    if remaining_tokens:
        issues.append(f"unrestored tokens remain: {remaining_tokens}")

    source_commands = extract_command_counts(segment.prepared.segment.text)
    translated_commands = extract_command_counts(segment.restored_text)
    missing = []
    for command, count in source_commands.items():
        if translated_commands.get(command, 0) < count:
            missing.append(f"{command} expected {count}, found {translated_commands.get(command, 0)}")
    if missing:
        issues.append("missing LaTeX commands: " + "; ".join(missing))

    extra_commands = []
    for command, count in translated_commands.items():
        if source_commands.get(command, 0) < count:
            extra_commands.append(f"{command} expected {source_commands.get(command, 0)}, found {count}")
    if extra_commands:
        issues.append("extra LaTeX commands: " + "; ".join(extra_commands))

    issues.extend(find_bracket_issues(segment.restored_text))
    return issues
