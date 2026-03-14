from __future__ import annotations

import concurrent.futures
import json
import os
import re
import urllib.request
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Protocol, Sequence, Tuple

from .glossary import load_ai_glossary, load_glossary_file, match_glossary
from .models import GlossaryEntry, PreparedSegment, Segment, SourceSpan, TranslatedSegment
from .protect import prepare_segment, restore_text
from .scanner import extract_project_segments
from .validate import validate_translated_segment

TOKEN_PATTERN = re.compile(r"\[\[[A-Z0-9_]+\]\]")
JSON_BLOCK_PATTERN = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


class TranslatorClient(Protocol):
    def translate(self, system_prompt: str, user_prompt: str, model: str) -> str:
        ...


PROVIDER_ALIASES = {
    "compat": "compatible",
    "custom": "compatible",
    "openai-compatible": "compatible",
}

PROVIDER_DEFAULTS: Dict[str, Dict[str, Optional[str]]] = {
    "deepseek": {
        "base_url": "https://api.deepseek.com",
        "api_key_env": "DEEPSEEK_API_KEY",
        "model": "deepseek-chat",
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "api_key_env": "OPENAI_API_KEY",
        "model": None,
    },
    "compatible": {
        "base_url": None,
        "api_key_env": "LLM_API_KEY",
        "model": None,
    },
}


def normalize_provider_name(provider: str) -> str:
    normalized = provider.strip().lower()
    normalized = PROVIDER_ALIASES.get(normalized, normalized)
    if normalized not in PROVIDER_DEFAULTS:
        supported = ", ".join(sorted(PROVIDER_DEFAULTS))
        raise ValueError(f"Unsupported provider '{provider}'. Supported providers: {supported}.")
    return normalized


def default_model_for_provider(provider: str) -> Optional[str]:
    normalized = normalize_provider_name(provider)
    return PROVIDER_DEFAULTS[normalized]["model"]


class OpenAICompatibleClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key_env: str = "LLM_API_KEY",
    ) -> None:
        self.base_url = (base_url or "").rstrip("/")
        self.api_key_env = api_key_env
        self.api_key = api_key or os.environ.get(api_key_env)
        if not self.base_url:
            raise ValueError("An API base URL is required for the translation client.")
        if not self.api_key:
            raise ValueError(f"{api_key_env} is required to call the translation API.")

    def translate(self, system_prompt: str, user_prompt: str, model: str) -> str:
        payload = {
            "model": model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            body = json.loads(response.read().decode("utf-8"))
        return body["choices"][0]["message"]["content"].strip()


class DeepSeekClient(OpenAICompatibleClient):
    def __init__(self, api_key: Optional[str] = None, base_url: str = "https://api.deepseek.com") -> None:
        super().__init__(api_key=api_key, base_url=base_url, api_key_env="DEEPSEEK_API_KEY")


def build_translator_client(
    provider: str = "deepseek",
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    api_key_env: Optional[str] = None,
) -> TranslatorClient:
    normalized = normalize_provider_name(provider)
    defaults = PROVIDER_DEFAULTS[normalized]
    resolved_base_url = base_url or defaults["base_url"]
    resolved_api_key_env = api_key_env or defaults["api_key_env"] or "LLM_API_KEY"
    if not resolved_base_url:
        raise ValueError(
            f"Provider '{normalized}' requires an API base URL. Pass --api-base or set a provider with a default base URL."
        )
    return OpenAICompatibleClient(
        api_key=api_key,
        base_url=resolved_base_url,
        api_key_env=resolved_api_key_env,
    )


def load_glossary(path: Optional[Path] = None, use_ai_glossary: bool = True) -> List[GlossaryEntry]:
    if path:
        return load_glossary_file(path)
    if use_ai_glossary:
        cache_path = Path.home() / ".cache" / "arxiv-trans" / "ai_glossary_mandarin.json"
        return load_ai_glossary(cache_path=cache_path)
    return []


def build_translation_prompts(prepared: PreparedSegment, glossary_hits: Iterable[GlossaryEntry]) -> tuple[str, str]:
    glossary_lines = "\n".join(
        f"- {entry.source} => {entry.target}"
        for entry in glossary_hits
    )
    if not glossary_lines:
        glossary_lines = "- (no glossary hits for this segment)"

    system_prompt = (
        "You translate academic LaTeX fragments from English to Simplified Chinese.\n"
        "Rules:\n"
        "1. Preserve every token like [[P1]], [[M1_START]], [[M1_END]] exactly.\n"
        "2. Do not add, remove, merge, or rename any token.\n"
        "3. Keep the academic meaning accurate and concise.\n"
        "4. Follow the glossary strictly when it applies.\n"
        "5. Return only the translated fragment text, with no explanation."
    )

    user_prompt = (
        "Glossary hits for this fragment:\n"
        f"{glossary_lines}\n\n"
        "Fragment to translate:\n"
        f"{prepared.protected_text}"
    )
    return system_prompt, user_prompt


def build_batch_translation_prompts(
    items: Sequence[Tuple[str, PreparedSegment, List[GlossaryEntry]]]
) -> tuple[str, str]:
    payload = []
    for segment_id, prepared, glossary_hits in items:
        payload.append(
            {
                "id": segment_id,
                "glossary": [f"{entry.source} => {entry.target}" for entry in glossary_hits],
                "text": prepared.protected_text,
            }
        )

    system_prompt = (
        "You translate academic LaTeX fragments from English to Simplified Chinese.\n"
        "Rules:\n"
        "1. Preserve every token like [[P1]], [[M1_START]], [[M1_END]] exactly.\n"
        "2. Do not add, remove, merge, or rename any token.\n"
        "3. Return strict JSON only.\n"
        "4. The output must be a JSON array of objects with keys: id, text.\n"
        "5. Each id must appear exactly once.\n"
        "6. Do not include any commentary, markdown, or extra keys."
    )
    user_prompt = (
        "Translate the following fragments.\n"
        "Return JSON only.\n\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
    )
    return system_prompt, user_prompt


def build_retry_user_prompt(
    prepared: PreparedSegment,
    glossary_hits: Iterable[GlossaryEntry],
    previous_output: str,
    expected_tokens: List[str],
) -> str:
    glossary_lines = "\n".join(
        f"- {entry.source} => {entry.target}"
        for entry in glossary_hits
    )
    if not glossary_lines:
        glossary_lines = "- (no glossary hits for this fragment)"

    return (
        "Your previous output changed token order or token identity.\n"
        f"Expected token sequence:\n{expected_tokens}\n\n"
        f"Previous output:\n{previous_output}\n\n"
        "Fix it and return only the corrected translated fragment.\n\n"
        "Glossary hits for this fragment:\n"
        f"{glossary_lines}\n\n"
        "Original fragment to translate:\n"
        f"{prepared.protected_text}"
    )


def build_locked_span_translation_prompts(
    prepared: PreparedSegment,
    glossary_hits: Iterable[GlossaryEntry],
    span_text: str,
) -> tuple[str, str]:
    glossary_lines = "\n".join(
        f"- {entry.source} => {entry.target}"
        for entry in glossary_hits
    )
    if not glossary_lines:
        glossary_lines = "- (no glossary hits for this fragment)"
    system_prompt = (
        "You translate one academic English text span from a protected LaTeX fragment to Simplified Chinese.\n"
        "Rules:\n"
        "1. Tokens like [[P1]] are fixed outside this span and must never appear in your output.\n"
        "2. Translate the span consistently with the full fragment context.\n"
        "3. Do not output LaTeX commands, placeholder tokens, or commentary.\n"
        "4. Return only the translated span text."
    )
    user_prompt = (
        "Glossary hits for this fragment:\n"
        f"{glossary_lines}\n\n"
        "Original LaTeX fragment for context:\n"
        f"{prepared.segment.text}\n\n"
        "Translate only this text span:\n"
        f"{span_text}"
    )
    return system_prompt, user_prompt


def build_validation_repair_prompts(
    prepared: PreparedSegment,
    glossary_hits: Iterable[GlossaryEntry],
    current_translation: str,
    validation_issues: Sequence[str],
) -> tuple[str, str]:
    glossary_lines = "\n".join(
        f"- {entry.source} => {entry.target}"
        for entry in glossary_hits
    )
    if not glossary_lines:
        glossary_lines = "- (no glossary hits for this fragment)"
    issue_lines = "\n".join(f"- {issue}" for issue in validation_issues) or "- (no issues provided)"
    system_prompt = (
        "You repair a Simplified Chinese translation of an academic LaTeX fragment.\n"
        "Rules:\n"
        "1. Preserve every token like [[P1]], [[M1_START]], [[M1_END]] exactly and in the same order.\n"
        "2. Make the minimal edit needed to fix the listed issues.\n"
        "3. Do not add or remove LaTeX commands unless the original fragment contains them.\n"
        "4. Keep the Chinese natural and faithful to the original meaning.\n"
        "5. Return only the corrected translated fragment."
    )
    user_prompt = (
        "Glossary hits for this fragment:\n"
        f"{glossary_lines}\n\n"
        "Original protected fragment:\n"
        f"{prepared.protected_text}\n\n"
        "Current translated fragment:\n"
        f"{current_translation}\n\n"
        "Validation issues to fix:\n"
        f"{issue_lines}"
    )
    return system_prompt, user_prompt


def _extract_json_block(response_text: str) -> str:
    fence_match = JSON_BLOCK_PATTERN.search(response_text)
    if fence_match:
        return fence_match.group(1).strip()

    array_start = response_text.find("[")
    array_end = response_text.rfind("]")
    if array_start != -1 and array_end != -1 and array_end > array_start:
        return response_text[array_start : array_end + 1]
    return response_text.strip()


def _chunk_prepared_segments(
    items: Sequence[Tuple[str, PreparedSegment, List[GlossaryEntry]]],
    max_segments: int = 12,
    max_chars: int = 9000,
) -> List[List[Tuple[str, PreparedSegment, List[GlossaryEntry]]]]:
    chunks: List[List[Tuple[str, PreparedSegment, List[GlossaryEntry]]]] = []
    current: List[Tuple[str, PreparedSegment, List[GlossaryEntry]]] = []
    current_chars = 0

    for item in items:
        text_len = len(item[1].protected_text)
        if current and (len(current) >= max_segments or current_chars + text_len > max_chars):
            chunks.append(current)
            current = []
            current_chars = 0
        current.append(item)
        current_chars += text_len

    if current:
        chunks.append(current)
    return chunks


def _batch_translate_chunk(
    chunk: Sequence[Tuple[str, PreparedSegment, List[GlossaryEntry]]],
    client: TranslatorClient,
    model: str,
) -> Dict[str, str]:
    system_prompt, user_prompt = build_batch_translation_prompts(chunk)
    response_text = client.translate(system_prompt, user_prompt, model=model)
    payload = json.loads(_extract_json_block(response_text))
    if not isinstance(payload, list):
        raise ValueError("Batch translation response is not a JSON array.")

    translated: Dict[str, str] = {}
    for item in payload:
        segment_id = item["id"]
        text = item["text"]
        translated[segment_id] = text
    expected_ids = {segment_id for segment_id, _, _ in chunk}
    if set(translated.keys()) != expected_ids:
        raise ValueError(f"Batch translation ids mismatch. expected={sorted(expected_ids)} actual={sorted(translated.keys())}")
    return translated


def _split_protected_text(protected_text: str) -> List[Tuple[str, str]]:
    parts: List[Tuple[str, str]] = []
    last_index = 0
    for match in TOKEN_PATTERN.finditer(protected_text):
        if match.start() > last_index:
            parts.append(("text", protected_text[last_index:match.start()]))
        parts.append(("token", match.group(0)))
        last_index = match.end()
    if last_index < len(protected_text):
        parts.append(("text", protected_text[last_index:]))
    return parts


def _translate_locked_spans(
    prepared: PreparedSegment,
    hits: Sequence[GlossaryEntry],
    client: TranslatorClient,
    model: str,
) -> TranslatedSegment:
    parts = _split_protected_text(prepared.protected_text)
    span_specs: List[Tuple[str, str, str, str]] = []
    translatable_spans: List[Tuple[str, str]] = []

    text_counter = 0
    for kind, value in parts:
        if kind != "text":
            continue
        text_counter += 1
        core = value.strip()
        if not core or not re.search(r"[A-Za-z]", core):
            continue
        leading = value[: len(value) - len(value.lstrip())]
        trailing = value[len(value.rstrip()) :]
        span_id = f"t{text_counter}"
        span_specs.append((span_id, leading, core, trailing))
        translatable_spans.append((span_id, core))

    if not translatable_spans:
        restored_text = restore_text(prepared.protected_text, prepared.placeholders, prepared.markups)
        translated = TranslatedSegment(
            prepared=prepared,
            glossary_hits=list(hits),
            translated_protected_text=prepared.protected_text,
            restored_text=restored_text,
        )
        translated.validation_issues = validate_translated_segment(translated)
        translated.is_valid = not translated.validation_issues
        return translated

    translated_spans: Dict[str, str] = {}
    for span_id, span_text in translatable_spans:
        system_prompt, user_prompt = build_locked_span_translation_prompts(prepared, hits, span_text)
        translated_span = client.translate(system_prompt, user_prompt, model=model).strip()
        translated_spans[span_id] = TOKEN_PATTERN.sub("", translated_span).strip()

    span_map = {
        span_id: f"{leading}{translated_spans[span_id]}{trailing}"
        for span_id, leading, _, trailing in span_specs
    }
    rebuilt_parts: List[str] = []
    text_index = 0
    for kind, value in parts:
        if kind == "token":
            rebuilt_parts.append(value)
            continue
        text_index += 1
        span_id = f"t{text_index}"
        rebuilt_parts.append(span_map.get(span_id, value))

    translated_protected_text = "".join(rebuilt_parts)
    validate_tokens(prepared.protected_text, translated_protected_text)
    restored_text = restore_text(translated_protected_text, prepared.placeholders, prepared.markups)
    translated = TranslatedSegment(
        prepared=prepared,
        glossary_hits=list(hits),
        translated_protected_text=translated_protected_text,
        restored_text=restored_text,
    )
    translated.validation_issues = validate_translated_segment(translated)
    translated.is_valid = not translated.validation_issues
    return translated


def validate_tokens(source_text: str, translated_text: str) -> None:
    source_tokens = TOKEN_PATTERN.findall(source_text)
    translated_tokens = TOKEN_PATTERN.findall(translated_text)
    if source_tokens != translated_tokens:
        raise ValueError(
            "Translated text changed placeholder tokens. "
            f"expected={source_tokens} actual={translated_tokens}"
        )


def _build_translated_segment(
    prepared: PreparedSegment,
    hits: Sequence[GlossaryEntry],
    translated_protected_text: str,
) -> TranslatedSegment:
    restored_text = restore_text(translated_protected_text, prepared.placeholders, prepared.markups)
    translated = TranslatedSegment(
        prepared=prepared,
        glossary_hits=list(hits),
        translated_protected_text=translated_protected_text,
        restored_text=restored_text,
    )
    translated.validation_issues = validate_translated_segment(translated)
    translated.is_valid = not translated.validation_issues
    return translated


def _repair_invalid_translation(
    prepared: PreparedSegment,
    hits: Sequence[GlossaryEntry],
    client: TranslatorClient,
    model: str,
    candidate: TranslatedSegment,
    max_attempts: int = 2,
) -> TranslatedSegment:
    current = candidate
    for _ in range(max_attempts):
        if current.is_valid:
            return current
        system_prompt, user_prompt = build_validation_repair_prompts(
            prepared,
            hits,
            current.translated_protected_text,
            current.validation_issues,
        )
        try:
            repaired_text = client.translate(system_prompt, user_prompt, model=model).strip()
            validate_tokens(prepared.protected_text, repaired_text)
            current = _build_translated_segment(prepared, hits, repaired_text)
        except Exception as exc:
            current.validation_issues = list(current.validation_issues) + [f"validation_repair_failed: {exc}"]
            current.is_valid = False
            return current
    return current


def translate_prepared_segment(
    prepared: PreparedSegment,
    glossary: Iterable[GlossaryEntry],
    client: TranslatorClient,
    model: str = "deepseek-chat",
    max_attempts: int = 3,
) -> TranslatedSegment:
    hits = match_glossary(prepared.segment.text, glossary)
    system_prompt, user_prompt = build_translation_prompts(prepared, hits)
    expected_tokens = TOKEN_PATTERN.findall(prepared.protected_text)
    last_error: Optional[str] = None
    last_output = prepared.protected_text

    for attempt in range(1, max_attempts + 1):
        try:
            translated_protected_text = client.translate(system_prompt, user_prompt, model=model)
            validate_tokens(prepared.protected_text, translated_protected_text)
            translated = _build_translated_segment(prepared, hits, translated_protected_text)
            if not translated.is_valid:
                translated = _repair_invalid_translation(prepared, hits, client=client, model=model, candidate=translated)
            return translated
        except Exception as exc:
            last_error = str(exc)
            last_output = translated_protected_text if "translated_protected_text" in locals() else last_output
            user_prompt = build_retry_user_prompt(prepared, hits, last_output, expected_tokens)

    fallback = TranslatedSegment(
        prepared=prepared,
        glossary_hits=hits,
        translated_protected_text=prepared.protected_text,
        restored_text=prepared.segment.text,
        is_valid=False,
        validation_issues=[f"translation_failed_after_retries: {last_error or 'unknown error'}"],
    )
    try:
        locked_span_result = _translate_locked_spans(prepared, hits, client=client, model=model)
        if not locked_span_result.is_valid:
            locked_span_result.validation_issues.insert(
                0,
                f"recovered_after_locked_span_translation: {last_error or 'unknown error'}",
            )
            locked_span_result = _repair_invalid_translation(
                prepared,
                hits,
                client=client,
                model=model,
                candidate=locked_span_result,
            )
        return locked_span_result
    except Exception as exc:
        fallback.validation_issues.append(f"locked_span_recovery_failed: {exc}")
        return fallback


def _translate_chunk(
    chunk: Sequence[Tuple[str, PreparedSegment, List[GlossaryEntry]]],
    glossary: Sequence[GlossaryEntry],
    client: TranslatorClient,
    model: str,
) -> Tuple[str, List[TranslatedSegment]]:
    try:
        batch_outputs = _batch_translate_chunk(chunk, client=client, model=model)
        translated_results: List[TranslatedSegment] = []
        for segment_id, prepared, hits in chunk:
            translated_protected_text = batch_outputs[segment_id]
            validate_tokens(prepared.protected_text, translated_protected_text)
            translated = _build_translated_segment(prepared, hits, translated_protected_text)
            if not translated.is_valid:
                translated = translate_prepared_segment(prepared, glossary=glossary, client=client, model=model)
            translated_results.append(translated)
        return "batch", translated_results
    except Exception:
        translated_results = []
        for _, prepared, _ in chunk:
            translated_results.append(
                translate_prepared_segment(prepared, glossary=glossary, client=client, model=model)
            )
        return "fallback", translated_results


def translated_segments_payload(translated_segments: Sequence[TranslatedSegment]) -> Dict[str, List[Dict[str, object]]]:
    return {"translated_segments": [item.to_dict() for item in translated_segments]}


def write_translated_segments(output_path: Path, translated_segments: Sequence[TranslatedSegment]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(translated_segments_payload(translated_segments), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _segment_identity(prepared: PreparedSegment) -> Tuple[str, int, int, str]:
    segment = prepared.segment
    return (segment.file, segment.start.start, segment.end.end, segment.text)


def dedupe_translated_segments(translated_segments: Sequence[TranslatedSegment]) -> List[TranslatedSegment]:
    deduped: Dict[Tuple[str, int, int, str], TranslatedSegment] = {}
    order: List[Tuple[str, int, int, str]] = []
    for item in translated_segments:
        identity = _segment_identity(item.prepared)
        if identity not in deduped:
            order.append(identity)
        deduped[identity] = item
    return [deduped[identity] for identity in order]


def _translated_segment_from_dict(item: Dict[str, object]) -> TranslatedSegment:
    prepared_dict = item["prepared"]
    segment_dict = prepared_dict["segment"]
    prepared = PreparedSegment(
        segment=Segment(
            kind=segment_dict["kind"],
            file=segment_dict["file"],
            text=segment_dict["text"],
            start=SourceSpan(
                start=segment_dict["start"]["start"],
                end=segment_dict["start"]["end"],
                line=segment_dict["start"]["line"],
                column=segment_dict["start"]["column"],
            ),
            end=SourceSpan(
                start=segment_dict["end"]["start"],
                end=segment_dict["end"]["end"],
                line=segment_dict["end"]["line"],
                column=segment_dict["end"]["column"],
            ),
            command=segment_dict.get("command"),
            environment=segment_dict.get("environment"),
        ),
        protected_text=prepared_dict["protected_text"],
        placeholders=dict(prepared_dict["placeholders"]),
        markups=dict(prepared_dict["markups"]),
    )
    glossary_hits = [
        GlossaryEntry(source=entry["source"], target=entry["target"], domain=entry.get("domain"))
        for entry in item.get("glossary_hits", [])
    ]
    return TranslatedSegment(
        prepared=prepared,
        glossary_hits=glossary_hits,
        translated_protected_text=item["translated_protected_text"],
        restored_text=item["restored_text"],
        is_valid=item.get("is_valid", True),
        validation_issues=list(item.get("validation_issues", [])),
    )


def load_translated_segments(output_path: Path) -> List[TranslatedSegment]:
    if not output_path.exists():
        return []
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    return [_translated_segment_from_dict(item) for item in payload.get("translated_segments", [])]


def translate_project(
    project_dir: Path,
    client: TranslatorClient,
    model: str = "deepseek-chat",
    glossary_path: Optional[Path] = None,
    limit: Optional[int] = None,
    progress_callback: Optional[Callable[[int, int, int, int, str], None]] = None,
    checkpoint_path: Optional[Path] = None,
    max_workers: int = 4,
) -> List[TranslatedSegment]:
    glossary = load_glossary(path=glossary_path)
    segments = extract_project_segments(project_dir)
    if limit is not None:
        segments = segments[:limit]
    prepared_segments = [prepare_segment(segment) for segment in segments]
    prepared_with_meta = [
        (f"s{index}", prepared, match_glossary(prepared.segment.text, glossary))
        for index, prepared in enumerate(prepared_segments, start=1)
    ]
    translated_results: List[TranslatedSegment] = []
    existing_count = 0
    if checkpoint_path and checkpoint_path.exists():
        checkpoint_segments = load_translated_segments(checkpoint_path)
        for translated, (_, prepared, _) in zip(checkpoint_segments, prepared_with_meta):
            if _segment_identity(translated.prepared) != _segment_identity(prepared):
                break
            translated_results.append(translated)
            existing_count += 1
    remaining_items = prepared_with_meta[existing_count:]
    chunks = _chunk_prepared_segments(remaining_items)

    total_segments = len(prepared_with_meta)
    total_chunks = len(chunks)
    if existing_count and progress_callback:
        progress_callback(0, total_chunks, existing_count, total_segments, "resume")
    if not chunks:
        if checkpoint_path:
            write_translated_segments(checkpoint_path, dedupe_translated_segments(translated_results))
        return translated_results

    max_workers = max(1, min(max_workers, total_chunks))
    completed_chunks: Dict[int, Tuple[str, List[TranslatedSegment]]] = {}
    next_chunk_to_flush = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_translate_chunk, chunk, glossary, client, model): chunk_index
            for chunk_index, chunk in enumerate(chunks)
        }
        for future in concurrent.futures.as_completed(futures):
            chunk_index = futures[future]
            completed_chunks[chunk_index] = future.result()
            while next_chunk_to_flush in completed_chunks:
                chunk_mode, chunk_results = completed_chunks.pop(next_chunk_to_flush)
                translated_results.extend(chunk_results)
                if checkpoint_path:
                    write_translated_segments(checkpoint_path, dedupe_translated_segments(translated_results))
                if progress_callback:
                    progress_callback(
                        next_chunk_to_flush + 1,
                        total_chunks,
                        len(dedupe_translated_segments(translated_results)),
                        total_segments,
                        chunk_mode,
                    )
                next_chunk_to_flush += 1
    return dedupe_translated_segments(translated_results)
