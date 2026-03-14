from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List

from .compile import compile_project
from .fetcher import fetch_source_project
from .inspector import inspect_project
from .layout import check_layout, fix_layout
from .protect import prepare_segment
from .rewrite import rewrite_project
from .scanner import extract_project_segments
from .translate import (
    build_translator_client,
    default_model_for_provider,
    translate_project,
    translated_segments_payload,
    write_translated_segments,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="arxiv-trans",
        description="Fetch and inspect arXiv LaTeX sources for translation workflows.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    fetch_parser = subparsers.add_parser("fetch", help="Download and unpack an arXiv source bundle.")
    fetch_parser.add_argument("arxiv_id", help="arXiv identifier, for example 2506.17188")
    fetch_parser.add_argument(
        "--workdir",
        default="workspace",
        help="Directory where the downloaded source project should be created.",
    )

    inspect_parser = subparsers.add_parser(
        "inspect",
        help="Detect the main TeX file and summarize the project structure.",
    )
    inspect_parser.add_argument("project_dir", help="Path to an unpacked source project.")

    extract_parser = subparsers.add_parser(
        "extract",
        help="Extract translatable LaTeX segments from a project.",
    )
    extract_parser.add_argument("project_dir", help="Path to an unpacked source project.")
    extract_parser.add_argument(
        "--output",
        help="Optional JSON file path. When omitted, prints JSON to stdout.",
    )

    prepare_parser = subparsers.add_parser(
        "prepare",
        help="Extract segments and replace math/references with placeholders for translation.",
    )
    prepare_parser.add_argument("project_dir", help="Path to an unpacked source project.")
    prepare_parser.add_argument(
        "--output",
        help="Optional JSON file path. When omitted, prints JSON to stdout.",
    )

    translate_parser = subparsers.add_parser(
        "translate",
        help="Translate extracted segments with a chat-completions API and restore LaTeX snippets.",
    )
    translate_parser.add_argument("project_dir", help="Path to an unpacked source project.")
    translate_parser.add_argument(
        "--output",
        required=True,
        help="JSON file path for translated segments.",
    )
    translate_parser.add_argument(
        "--provider",
        default="deepseek",
        help="Translation provider preset: deepseek, openai, or compatible. Defaults to deepseek.",
    )
    translate_parser.add_argument(
        "--model",
        help="Model name. Defaults to deepseek-chat for --provider deepseek, otherwise must be provided or set via ARXIV_TRANS_MODEL.",
    )
    translate_parser.add_argument(
        "--api-base",
        help="Override the chat-completions API base URL. Required for --provider compatible.",
    )
    translate_parser.add_argument(
        "--api-key-env",
        help="Environment variable name that stores the API key. Defaults depend on --provider.",
    )
    translate_parser.add_argument(
        "--glossary",
        help="Optional local glossary JSON file. Defaults to cached AI Glossary in Mandarin.",
    )
    translate_parser.add_argument(
        "--limit",
        type=int,
        help="Optional segment limit, useful for testing.",
    )
    translate_parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of concurrent translation chunk workers. Defaults to 4.",
    )

    rewrite_parser = subparsers.add_parser(
        "rewrite",
        help="Rewrite a copied TeX project using translated segment JSON.",
    )
    rewrite_parser.add_argument("project_dir", help="Path to the original unpacked source project.")
    rewrite_parser.add_argument("translated_json", help="Path to translated segment JSON.")
    rewrite_parser.add_argument("output_dir", help="Directory for the rewritten project copy.")
    rewrite_parser.add_argument(
        "--include-invalid",
        action="store_true",
        help="Apply segments even if validation marked them invalid.",
    )

    compile_parser = subparsers.add_parser(
        "compile",
        help="Compile a TeX project when a local TeX engine is available.",
    )
    compile_parser.add_argument("project_dir", help="Path to a TeX project directory.")
    compile_parser.add_argument(
        "--engine",
        help="Preferred engine: latexmk, xelatex, pdflatex, or lualatex.",
    )

    layout_parser = subparsers.add_parser(
        "check-layout",
        help="Parse LaTeX build logs and report overfull/underfull layout issues.",
    )
    layout_parser.add_argument("project_dir", help="Path to a compiled TeX project directory.")

    fix_layout_parser = subparsers.add_parser(
        "fix-layout",
        help="Apply conservative line-breaking fixes to files reported by check-layout.",
    )
    fix_layout_parser.add_argument("project_dir", help="Path to a compiled TeX project directory.")

    return parser


def _print_json(payload: Dict[str, Any]) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _translate_progress(
    current_chunk: int,
    total_chunks: int,
    translated_segments: int,
    total_segments: int,
    mode: str,
) -> None:
    print(
        f"[translate] chunk {current_chunk}/{total_chunks} ({mode}), "
        f"segments {translated_segments}/{total_segments}",
        flush=True,
    )


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "fetch":
        manifest = fetch_source_project(args.arxiv_id, Path(args.workdir))
        _print_json({"manifest": manifest.to_dict()})
        return

    if args.command == "inspect":
        report = inspect_project(Path(args.project_dir))
        _print_json(report)
        return

    if args.command == "extract":
        segments = extract_project_segments(Path(args.project_dir))
        payload: Dict[str, Any] = {"segments": [segment.to_dict() for segment in segments]}
        if args.output:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        else:
            _print_json(payload)
        return

    if args.command == "prepare":
        segments = extract_project_segments(Path(args.project_dir))
        prepared = [prepare_segment(segment) for segment in segments]
        payload = {"prepared_segments": [item.to_dict() for item in prepared]}
        if args.output:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        else:
            _print_json(payload)
        return

    if args.command == "translate":
        output_path = Path(args.output)
        resolved_model = args.model or os.environ.get("ARXIV_TRANS_MODEL") or default_model_for_provider(args.provider)
        if not resolved_model:
            parser.error(
                "No model specified. Pass --model or set ARXIV_TRANS_MODEL when using this provider."
            )
        client = build_translator_client(
            provider=args.provider,
            base_url=args.api_base,
            api_key_env=args.api_key_env,
        )
        translated = translate_project(
            Path(args.project_dir),
            client=client,
            model=resolved_model,
            glossary_path=Path(args.glossary) if args.glossary else None,
            limit=args.limit,
            progress_callback=_translate_progress,
            checkpoint_path=output_path,
            max_workers=args.workers,
        )
        write_translated_segments(output_path, translated)
        payload = translated_segments_payload(translated)
        print(
            f"[translate] completed {len(payload['translated_segments'])} segments -> {output_path}",
            flush=True,
        )
        return

    if args.command == "rewrite":
        report = rewrite_project(
            Path(args.project_dir),
            Path(args.translated_json),
            Path(args.output_dir),
            include_invalid=args.include_invalid,
        )
        _print_json({"rewrite_report": report.to_dict()})
        return

    if args.command == "compile":
        report = compile_project(Path(args.project_dir), preferred_engine=args.engine)
        _print_json({"compile_report": report.to_dict()})
        return

    if args.command == "check-layout":
        report = check_layout(Path(args.project_dir))
        _print_json({"layout_report": report.to_dict()})
        return

    if args.command == "fix-layout":
        report = fix_layout(Path(args.project_dir))
        _print_json({"layout_report": report.to_dict()})
        return

    parser.error(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
