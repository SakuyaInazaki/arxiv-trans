from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .models import PreparedSegment, Segment

PROTECTED_COMMANDS = (
    "cite",
    "citep",
    "citet",
    "citealt",
    "citeauthor",
    "citeyear",
    "Citep",
    "Citet",
    "ref",
    "eqref",
    "pageref",
    "label",
    "url",
    "path",
    "footnotemark",
)

TEXT_MACRO_ARG_POSITION = {
    "emph": 1,
    "enquote": 1,
    "footnote": 1,
    "footnotetext": 1,
    "mbox": 1,
    "paragraph": 1,
    "subparagraph": 1,
    "text": 1,
    "textbf": 1,
    "textit": 1,
    "textrm": 1,
    "textsc": 1,
    "textsf": 1,
    "textsl": 1,
    "texttt": 1,
    "textup": 1,
    "underline": 1,
    "colorbox": 2,
    "href": 2,
    "textcolor": 2,
}

MATH_OPENERS = ("\\[", "\\(", "$$", "$")


@dataclass
class _PrepareState:
    placeholders: Dict[str, str]
    markups: Dict[str, str]
    placeholder_index: int = 0
    markup_index: int = 0

    def next_placeholder(self, value: str) -> str:
        self.placeholder_index += 1
        token = f"[[P{self.placeholder_index}]]"
        self.placeholders[token] = value
        return token

    def next_markup_pair(self, prefix: str, suffix: str) -> Tuple[str, str]:
        self.markup_index += 1
        start_token = f"[[M{self.markup_index}_START]]"
        end_token = f"[[M{self.markup_index}_END]]"
        self.markups[start_token] = prefix
        self.markups[end_token] = suffix
        return start_token, end_token


def _parse_command_name(text: str, index: int) -> Tuple[str, int]:
    probe = index + 1
    if probe < len(text) and text[probe].isalpha():
        while probe < len(text) and text[probe].isalpha():
            probe += 1
    elif probe < len(text):
        probe += 1
    if probe < len(text) and text[probe] == "*":
        probe += 1
    return text[index + 1 : probe], probe


def _skip_whitespace(text: str, index: int) -> int:
    while index < len(text) and text[index].isspace():
        index += 1
    return index


def _find_matching(text: str, index: int, opener: str, closer: str) -> int:
    depth = 0
    probe = index
    while probe < len(text):
        char = text[probe]
        if char == "\\":
            probe += 2
            continue
        if text.startswith(opener, probe):
            depth += 1
            probe += len(opener)
            continue
        if text.startswith(closer, probe):
            depth -= 1
            if depth == 0:
                return probe
            probe += len(closer)
            continue
        probe += 1
    return -1


def _skip_optional_args(text: str, index: int) -> int:
    probe = _skip_whitespace(text, index)
    while probe < len(text) and text[probe] == "[":
        bracket_end = _find_matching(text, probe, "[", "]")
        if bracket_end == -1:
            return len(text)
        probe = _skip_whitespace(text, bracket_end + 1)
    return probe


def _collect_braced_args(text: str, index: int) -> Tuple[List[Tuple[int, int]], int]:
    args: List[Tuple[int, int]] = []
    probe = _skip_optional_args(text, index)
    end_index = probe
    while probe < len(text) and text[probe] == "{":
        brace_end = _find_matching(text, probe, "{", "}")
        if brace_end == -1:
            return args, len(text)
        args.append((probe, brace_end))
        end_index = brace_end + 1
        probe = _skip_whitespace(text, brace_end + 1)
    return args, end_index


def _looks_translatable_arg(text: str) -> bool:
    collapsed = re.sub(r"\\[a-zA-Z@]+(\*?)", " ", text)
    collapsed = re.sub(r"[$^_{}~]", " ", collapsed)
    collapsed = re.sub(r"\s+", " ", collapsed).strip()
    if not re.search(r"[A-Za-z]{3,}", collapsed):
        return False
    if re.search(r"https?://|www\.|[/#]|\.tex\b|\.pdf\b|\.png\b|\.jpg\b", collapsed):
        return False
    words = re.findall(r"[A-Za-z][A-Za-z'-]*", collapsed)
    if len(words) >= 2:
        return True
    if any(punct in collapsed for punct in ".:,;!?()[]"):
        return True
    return len(collapsed) >= 20


def _looks_translatable_label(text: str) -> bool:
    collapsed = re.sub(r"\\[a-zA-Z@]+(\*?)", " ", text)
    collapsed = re.sub(r"\s+", " ", collapsed).strip()
    if not collapsed or len(collapsed) > 40:
        return False
    if re.search(r"https?://|www\.|[/#]|\.tex\b|\.pdf\b|\.png\b|\.jpg\b", collapsed):
        return False
    words = re.findall(r"[A-Za-z][A-Za-z'-]*", collapsed)
    if not words or len(words) > 3:
        return False
    return all(word[:1].isupper() for word in words)


def _consume_math(text: str, index: int) -> Optional[Tuple[str, int]]:
    if text.startswith("\\[", index):
        end = text.find("\\]", index + 2)
        if end != -1:
            return text[index : end + 2], end + 2
    if text.startswith("\\(", index):
        end = text.find("\\)", index + 2)
        if end != -1:
            return text[index : end + 2], end + 2
    if text.startswith("$$", index):
        end = text.find("$$", index + 2)
        if end != -1:
            return text[index : end + 2], end + 2
    if text[index] == "$":
        probe = index + 1
        while probe < len(text):
            if text[probe] == "\\":
                probe += 2
                continue
            if text[probe] == "$":
                return text[index : probe + 1], probe + 1
            probe += 1
    return None


def _consume_text_macro(text: str, index: int, state: _PrepareState) -> Optional[Tuple[str, int]]:
    command_name, command_end = _parse_command_name(text, index)
    arg_position = TEXT_MACRO_ARG_POSITION.get(command_name)
    if arg_position is None:
        return None

    args, end_index = _collect_braced_args(text, command_end)
    if len(args) < arg_position:
        return None

    target_open, target_close = args[arg_position - 1]
    prefix = text[index : target_open + 1]
    suffix = "}"
    start_token, end_token = state.next_markup_pair(prefix, suffix)
    inner = _prepare_fragment(text[target_open + 1 : target_close], state)
    return f"{start_token}{inner}{end_token}", target_close + 1


def _consume_generic_text_macro(text: str, index: int, state: _PrepareState) -> Optional[Tuple[str, int]]:
    command_name, command_end = _parse_command_name(text, index)
    if command_name in PROTECTED_COMMANDS:
        return None

    args, end_index = _collect_braced_args(text, command_end)
    if not args:
        return None

    textual_positions = {
        position
        for position, (arg_open, arg_close) in enumerate(args, start=1)
        if _looks_translatable_arg(text[arg_open + 1 : arg_close])
    }
    if not textual_positions:
        return None

    if len(args) >= 2:
        first_open, first_close = args[0]
        if _looks_translatable_label(text[first_open + 1 : first_close]):
            textual_positions.add(1)

    pieces: List[str] = []
    cursor = index
    changed = False
    for position, (arg_open, arg_close) in enumerate(args, start=1):
        if position not in textual_positions:
            continue
        changed = True
        pieces.append(text[cursor : arg_open + 1])
        start_token, end_token = state.next_markup_pair("", "}")
        pieces.append(start_token)
        pieces.append(_prepare_fragment(text[arg_open + 1 : arg_close], state))
        pieces.append(end_token)
        cursor = arg_close + 1

    if not changed:
        return None

    pieces.append(text[cursor:end_index])
    return "".join(pieces), end_index


def _consume_protected_command(text: str, index: int) -> Tuple[str, int]:
    command_name, command_end = _parse_command_name(text, index)
    if len(command_name) == 1 and not command_name.isalpha():
        return text[index:command_end], command_end

    _, end_index = _collect_braced_args(text, command_end)
    if end_index == command_end:
        end_index = _skip_optional_args(text, command_end)
    return text[index:end_index], end_index


def _prepare_fragment(text: str, state: _PrepareState) -> str:
    pieces: List[str] = []
    index = 0

    while index < len(text):
        if text[index] in {"$", "\\"}:
            math_result = _consume_math(text, index)
            if math_result:
                raw, index = math_result
                pieces.append(state.next_placeholder(raw))
                continue

        if text[index] == "\\":
            text_macro = _consume_text_macro(text, index, state)
            if text_macro:
                prepared, index = text_macro
                pieces.append(prepared)
                continue

            generic_text_macro = _consume_generic_text_macro(text, index, state)
            if generic_text_macro:
                prepared, index = generic_text_macro
                pieces.append(prepared)
                continue

            protected, index = _consume_protected_command(text, index)
            command_name, _ = _parse_command_name(protected, 0)
            if command_name in PROTECTED_COMMANDS or command_name not in TEXT_MACRO_ARG_POSITION:
                pieces.append(state.next_placeholder(protected))
            else:
                pieces.append(protected)
            continue

        pieces.append(text[index])
        index += 1

    return "".join(pieces)


def protect_text(text: str) -> Tuple[str, Dict[str, str], Dict[str, str]]:
    state = _PrepareState(placeholders={}, markups={})
    prepared = _prepare_fragment(text, state)
    return prepared, state.placeholders, state.markups


def restore_text(text: str, placeholders: Dict[str, str], markups: Dict[str, str]) -> str:
    restored = text
    for token, value in sorted({**markups, **placeholders}.items(), key=lambda item: len(item[0]), reverse=True):
        restored = restored.replace(token, value)
    return restored


def prepare_segment(segment: Segment) -> PreparedSegment:
    protected_text, placeholders, markups = protect_text(segment.text)
    return PreparedSegment(
        segment=segment,
        protected_text=protected_text,
        placeholders=placeholders,
        markups=markups,
    )
