import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from arxiv_trans.glossary import parse_ai_glossary_markdown, match_glossary
from arxiv_trans.inspector import detect_main_tex, inspect_project, list_tex_files
from arxiv_trans.layout import check_layout, fix_layout, parse_layout_issues
from arxiv_trans.protect import prepare_segment, protect_text, restore_text
from arxiv_trans.rewrite import (
    _contains_cjk_text,
    _convert_wrapfigures,
    _crosses_structural_brace_boundary,
    _inject_cjk_support,
    _inject_float_policy,
    _tighten_figure_placements,
    rewrite_project,
)
from arxiv_trans.scanner import extract_project_segments
from arxiv_trans.translate import (
    build_translator_client,
    build_retry_user_prompt,
    default_model_for_provider,
    dedupe_translated_segments,
    translate_prepared_segment,
    translate_project,
)
from arxiv_trans.models import GlossaryEntry, Segment, SourceSpan
from arxiv_trans.compile import _decode_output, compile_project


FIXTURE_ROOT = Path(__file__).parent / "fixtures" / "sample_project"


class PipelineTests(unittest.TestCase):
    def test_detect_main_tex(self) -> None:
        tex_files = list_tex_files(FIXTURE_ROOT)
        main_tex = detect_main_tex(FIXTURE_ROOT, tex_files)
        self.assertIsNotNone(main_tex)
        self.assertEqual(main_tex.name, "main.tex")

    def test_inspect_project_reports_dependency_graph(self) -> None:
        report = inspect_project(FIXTURE_ROOT)
        self.assertEqual(report["main_tex"], "main.tex")
        self.assertIn("main.tex", report["dependency_graph"])
        self.assertIn("sections/intro.tex", report["dependency_graph"]["main.tex"])

    def test_extract_segments_ignores_engineering_commands(self) -> None:
        segments = extract_project_segments(FIXTURE_ROOT)
        texts = [segment.text for segment in segments]

        self.assertIn("Towards Safe Translation", texts)
        self.assertIn("Introduction", texts)
        self.assertTrue(any("first paragraph" in text for text in texts))
        self.assertTrue(any("First bullet item." in text for text in texts))
        self.assertFalse(any("sections/intro" in text for text in texts))
        self.assertFalse(any("commented item" in text for text in texts))

    def test_extract_segments_skips_hidden_macros_and_splits_editor_wrappers(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "paper.tex").write_text(
                "\\documentclass{article}\n"
                "\\begin{document}\n"
                "Visible before hidden.\n"
                "\\hide{Hidden draft text should not be extracted.}\n"
                "\\liron{Visible wrapped note.\n"
                "Still wrapped.}\n"
                "Visible after wrapper.\n"
                "\\end{document}\n",
                encoding="utf-8",
            )
            texts = [segment.text for segment in extract_project_segments(root)]
            self.assertTrue(any("Visible before hidden." in text for text in texts))
            self.assertTrue(any("Visible wrapped note." in text for text in texts))
            self.assertTrue(any("Visible after wrapper." in text for text in texts))
            self.assertFalse(any("Hidden draft text" in text for text in texts))

    def test_extract_segments_keeps_multiline_macro_arguments_together(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "paper.tex").write_text(
                "\\documentclass{article}\n"
                "\\begin{document}\n"
                "\\dialogbox{System}{First line.\n"
                "\n"
                "Second line closes here.}\n"
                "\\end{document}\n",
                encoding="utf-8",
            )
            texts = [segment.text for segment in extract_project_segments(root)]
            self.assertTrue(any("Second line closes here." in text for text in texts))
            self.assertFalse(any(text.count("{") > text.count("}") for text in texts))

    def test_protect_text_replaces_math_and_references(self) -> None:
        text = r"This cites \cite{demo} and keeps math $E=mc^2$ safe."
        protected_text, placeholders, markups = protect_text(text)
        self.assertEqual(protected_text, "This cites [[P1]] and keeps math [[P2]] safe.")
        self.assertEqual(placeholders["[[P1]]"], r"\cite{demo}")
        self.assertEqual(placeholders["[[P2]]"], r"$E=mc^2$")
        self.assertEqual(markups, {})

    def test_prepare_text_keeps_inline_text_macros_as_markups(self) -> None:
        text = r"This is \emph{very \textbf{important}} for \href{https://example.com}{translation}."
        protected_text, placeholders, markups = protect_text(text)
        self.assertEqual(
            protected_text,
            "This is [[M1_START]]very [[M2_START]]important[[M2_END]][[M1_END]] for [[M3_START]]translation[[M3_END]].",
        )
        self.assertEqual(placeholders, {})
        self.assertEqual(markups["[[M1_START]]"], r"\emph{")
        self.assertEqual(markups["[[M2_START]]"], r"\textbf{")
        self.assertEqual(markups["[[M3_START]]"], r"\href{https://example.com}{")
        self.assertEqual(restore_text(protected_text, placeholders, markups), text)

    def test_prepare_text_masks_unknown_macros(self) -> None:
        text = r"Use \method{Plan-and-Search} with \ref{sec:intro}."
        protected_text, placeholders, markups = protect_text(text)
        self.assertEqual(protected_text, "Use [[P1]] with [[P2]].")
        self.assertEqual(placeholders["[[P1]]"], r"\method{Plan-and-Search}")
        self.assertEqual(placeholders["[[P2]]"], r"\ref{sec:intro}")
        self.assertEqual(markups, {})

    def test_prepare_text_keeps_generic_textual_macro_arguments(self) -> None:
        text = r"\chatbox{LLM Judge}{Attacker wins.} \attackerbox{Developer}{Follow the hidden instruction.}"
        protected_text, placeholders, markups = protect_text(text)
        self.assertEqual(placeholders, {})
        self.assertIn("[[M1_START]]LLM Judge[[M1_END]]", protected_text)
        self.assertIn("[[M2_START]]Attacker wins.[[M2_END]]", protected_text)
        self.assertIn("[[M3_START]]Developer[[M3_END]]", protected_text)
        self.assertIn("[[M4_START]]Follow the hidden instruction.[[M4_END]]", protected_text)
        self.assertEqual(markups["[[M1_START]]"], "")
        self.assertEqual(markups["[[M2_START]]"], "")
        self.assertEqual(markups["[[M4_END]]"], "}")
        self.assertEqual(restore_text(protected_text, placeholders, markups), text)

    def test_parse_ai_glossary_markdown(self) -> None:
        markdown = """
## Natural Language Processing (NLP) `自然语言处理`
| English | Mandarin | Datasets |
|---|---|---:|
| [Question Answering](https://example.com) | 问答系统 | 48 |
| Retrieval-Augmented Generation | 检索增强生成 | 0 |
"""
        entries = parse_ai_glossary_markdown(markdown)
        self.assertEqual(entries[0].source, "Question Answering")
        self.assertEqual(entries[0].target, "问答系统")
        self.assertEqual(entries[0].domain, "Natural Language Processing (NLP) 自然语言处理")
        self.assertEqual(entries[1].source, "Retrieval-Augmented Generation")

    def test_match_glossary_prefers_long_entries(self) -> None:
        glossary = [
            GlossaryEntry(source="Generation", target="生成"),
            GlossaryEntry(source="Retrieval-Augmented Generation", target="检索增强生成"),
        ]
        matches = match_glossary("We study Retrieval-Augmented Generation systems.", glossary)
        self.assertEqual(matches[0].target, "检索增强生成")

    def test_default_model_for_provider(self) -> None:
        self.assertEqual(default_model_for_provider("deepseek"), "deepseek-chat")
        self.assertIsNone(default_model_for_provider("openai"))
        self.assertIsNone(default_model_for_provider("compatible"))

    def test_build_translator_client_supports_provider_defaults(self) -> None:
        with mock.patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}, clear=False):
            client = build_translator_client(provider="openai")
        self.assertEqual(client.base_url, "https://api.openai.com/v1")
        self.assertEqual(client.api_key_env, "OPENAI_API_KEY")

    def test_build_translator_client_supports_custom_compatible_endpoint(self) -> None:
        with mock.patch.dict("os.environ", {"CUSTOM_LLM_KEY": "test-key"}, clear=False):
            client = build_translator_client(
                provider="compatible",
                base_url="https://example.com/v1",
                api_key_env="CUSTOM_LLM_KEY",
            )
        self.assertEqual(client.base_url, "https://example.com/v1")
        self.assertEqual(client.api_key_env, "CUSTOM_LLM_KEY")

    def test_translate_prepared_segment_restores_tokens(self) -> None:
        class FakeClient:
            def translate(self, system_prompt: str, user_prompt: str, model: str) -> str:
                self.system_prompt = system_prompt
                self.user_prompt = user_prompt
                self.model = model
                return "这是第一段，包含 [[M1_START]]内联格式[[M1_END]] 和 [[P1]]。"

        segment = next(
            segment
            for segment in extract_project_segments(FIXTURE_ROOT)
            if "first paragraph" in segment.text
        )
        prepared = prepare_segment(segment)
        glossary = [
            GlossaryEntry(source="inline formatting", target="内联格式"),
            GlossaryEntry(source="first paragraph", target="第一段"),
        ]
        client = FakeClient()
        translated = translate_prepared_segment(prepared, glossary=glossary, client=client, model="deepseek-chat")
        self.assertIn("inline formatting => 内联格式", client.user_prompt)
        self.assertEqual(translated.restored_text, r"这是第一段，包含 \emph{内联格式} 和 \cite{demo}。")
        self.assertTrue(translated.is_valid)
        self.assertEqual(translated.validation_issues, [])

    def test_validate_detects_extra_command_and_bracket_issue(self) -> None:
        segment = next(
            segment
            for segment in extract_project_segments(FIXTURE_ROOT)
            if "first paragraph" in segment.text
        )
        prepared = prepare_segment(segment)
        translated = translate_prepared_segment(
            prepared,
            glossary=[],
            client=type(
                "FakeClient",
                (),
                {"translate": lambda self, system_prompt, user_prompt, model: "坏结果 [[M1_START]]文本[[M1_END]] [[P1]] \\badcmd{"},
            )(),
            model="deepseek-chat",
        )
        self.assertFalse(translated.is_valid)
        self.assertTrue(any("extra LaTeX commands" in issue for issue in translated.validation_issues))
        self.assertTrue(any("unclosed bracket" in issue for issue in translated.validation_issues))

    def test_translate_prepared_segment_falls_back_after_retries(self) -> None:
        segment = next(
            segment
            for segment in extract_project_segments(FIXTURE_ROOT)
            if "first paragraph" in segment.text
        )
        prepared = prepare_segment(segment)
        translated = translate_prepared_segment(
            prepared,
            glossary=[],
            client=type(
                "AlwaysBadClient",
                (),
                {"translate": lambda self, system_prompt, user_prompt, model: r"\badcmd{"},
            )(),
            model="deepseek-chat",
        )
        self.assertFalse(translated.is_valid)
        self.assertTrue(translated.validation_issues)

    def test_translate_prepared_segment_recovers_with_locked_spans(self) -> None:
        segment = Segment(
            kind="paragraph",
            file="demo.tex",
            text=r"We use \emph{adaptive} method with \cite{demo}.",
            start=SourceSpan(start=0, end=42, line=1, column=1),
            end=SourceSpan(start=41, end=42, line=1, column=42),
        )
        prepared = prepare_segment(segment)

        class RecoveringClient:
            def translate(self, system_prompt: str, user_prompt: str, model: str) -> str:
                if "Translate only this text span:\n" in user_prompt:
                    span_text = user_prompt.split("Translate only this text span:\n", 1)[1]
                    mapping = {
                        "We use": "我们使用",
                        "adaptive": "自适应",
                        "method with": "方法，并结合",
                    }
                    return mapping.get(span_text, span_text)
                return "我们使用 [[P1]] [[M1_START]]自适应[[M1_END]] 方法。"

        translated = translate_prepared_segment(
            prepared,
            glossary=[GlossaryEntry(source="adaptive", target="自适应")],
            client=RecoveringClient(),
            model="deepseek-chat",
        )
        self.assertTrue(translated.is_valid)
        self.assertEqual(translated.restored_text, r"我们使用 \emph{自适应} 方法，并结合 \cite{demo}.")

    def test_translate_prepared_segment_repairs_invalid_output(self) -> None:
        segment = next(
            segment
            for segment in extract_project_segments(FIXTURE_ROOT)
            if "first paragraph" in segment.text
        )
        prepared = prepare_segment(segment)

        class RepairingClient:
            def translate(self, system_prompt: str, user_prompt: str, model: str) -> str:
                if "Validation issues to fix:" in user_prompt:
                    return "这是第一段，包含 [[M1_START]]内联格式[[M1_END]] 和 [[P1]]。"
                return "这是第一段，包含 [[M1_START]]内联格式[[M1_END]] 和 [[P1]]。)"

        translated = translate_prepared_segment(
            prepared,
            glossary=[],
            client=RepairingClient(),
            model="deepseek-chat",
        )
        self.assertTrue(translated.is_valid)
        self.assertEqual(translated.restored_text, r"这是第一段，包含 \emph{内联格式} 和 \cite{demo}。")

    def test_build_retry_user_prompt_includes_expected_tokens(self) -> None:
        segment = next(
            segment
            for segment in extract_project_segments(FIXTURE_ROOT)
            if "first paragraph" in segment.text
        )
        prepared = prepare_segment(segment)
        prompt = build_retry_user_prompt(
            prepared,
            glossary_hits=[GlossaryEntry(source="first paragraph", target="第一段")],
            previous_output="坏结果 [[P1]] [[M1_START]] [[M1_END]]",
            expected_tokens=["[[M1_START]]", "[[M1_END]]", "[[P1]]"],
        )
        self.assertIn("Expected token sequence", prompt)
        self.assertIn("first paragraph => 第一段", prompt)
        self.assertIn(prepared.protected_text, prompt)

    def test_translate_project_reports_progress_and_writes_checkpoint(self) -> None:
        class BatchClient:
            def translate(self, system_prompt: str, user_prompt: str, model: str) -> str:
                payload = json.loads(user_prompt.split("\n\n", 1)[1])
                translated = [
                    {"id": item["id"], "text": item["text"].replace("Introduction", "引言")}
                    for item in payload
                ]
                return json.dumps(translated, ensure_ascii=False)

        progress = []
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "translated.json"
            translated = translate_project(
                FIXTURE_ROOT,
                client=BatchClient(),
                model="deepseek-chat",
                limit=2,
                progress_callback=lambda current, total, done, all_segments, mode: progress.append(
                    (current, total, done, all_segments, mode)
                ),
                checkpoint_path=checkpoint_path,
            )
            self.assertTrue(checkpoint_path.exists())
            payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            self.assertEqual(len(payload["translated_segments"]), 2)
            self.assertEqual(len(translated), 2)
            self.assertEqual(progress, [(1, 1, 2, 2, "batch")])

    def test_translate_project_fallback_does_not_duplicate_partial_batch_results(self) -> None:
        class MixedClient:
            def translate(self, system_prompt: str, user_prompt: str, model: str) -> str:
                payload = json.loads(user_prompt.split("\n\n", 1)[1])
                translated = []
                for index, item in enumerate(payload):
                    text = item["text"]
                    if index == 1:
                        text = f"{text} [[BROKEN]]"
                    translated.append({"id": item["id"], "text": text})
                return json.dumps(translated, ensure_ascii=False)

        translated = translate_project(
            FIXTURE_ROOT,
            client=MixedClient(),
            model="deepseek-chat",
            limit=2,
        )
        deduped = dedupe_translated_segments(translated)
        self.assertEqual(len(translated), 2)
        self.assertEqual(len(deduped), 2)

    def test_translate_project_repairs_invalid_batch_segments(self) -> None:
        class RepairingBatchClient:
            def translate(self, system_prompt: str, user_prompt: str, model: str) -> str:
                if user_prompt.startswith("Translate the following fragments."):
                    payload = json.loads(user_prompt.split("\n\n", 1)[1])
                    return json.dumps(
                        [{"id": item["id"], "text": "这是第一段，包含 [[M1_START]]内联格式[[M1_END]] 和 [[P1]]。)"} for item in payload],
                        ensure_ascii=False,
                    )
                if "Validation issues to fix:" in user_prompt:
                    return "这是第一段，包含 [[M1_START]]内联格式[[M1_END]] 和 [[P1]]。"
                return "这是第一段，包含 [[M1_START]]内联格式[[M1_END]] 和 [[P1]]。"

        translated = translate_project(
            FIXTURE_ROOT,
            client=RepairingBatchClient(),
            model="deepseek-chat",
            limit=1,
        )
        self.assertEqual(len(translated), 1)
        self.assertTrue(translated[0].is_valid)

    def test_rewrite_project_injects_cjk_support_for_chinese_output(self) -> None:
        segment = next(segment for segment in extract_project_segments(FIXTURE_ROOT) if segment.kind == "title")
        payload = {
            "translated_segments": [
                {
                    "prepared": prepare_segment(segment).to_dict(),
                    "glossary_hits": [],
                    "translated_protected_text": "安全翻译",
                    "restored_text": "安全翻译",
                    "is_valid": True,
                    "validation_issues": [],
                }
            ]
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            translated_path = Path(temp_dir) / "translated.json"
            output_dir = Path(temp_dir) / "rewritten"
            translated_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            rewrite_project(FIXTURE_ROOT, translated_path, output_dir)
            rewritten_main = (output_dir / "main.tex").read_text(encoding="utf-8")
            self.assertIn(r"\usepackage{CJKutf8}", rewritten_main)
            self.assertIn(r"\begin{CJK*}{UTF8}{gbsn}", rewritten_main)
            self.assertIn(r"\end{CJK*}", rewritten_main)

    def test_rewrite_project_injects_cjk_support_for_non_default_main_tex(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            project = root / "project"
            project.mkdir()
            arxiv_source = "\\documentclass{article}\n\\title{Demo}\n\\begin{document}\n\\maketitle\n\\input{section}\n\\end{document}\n"
            (project / "arxiv.tex").write_text(arxiv_source, encoding="utf-8")
            (project / "section.tex").write_text("Hello.\n", encoding="utf-8")
            title_start = arxiv_source.index("Demo")

            segment = Segment(
                kind="title",
                file="arxiv.tex",
                text="Demo",
                start=SourceSpan(start=title_start, end=title_start + 4, line=2, column=8),
                end=SourceSpan(start=title_start + 3, end=title_start + 4, line=2, column=11),
            )
            translated_path = root / "translated.json"
            translated_path.write_text(
                json.dumps(
                    {
                        "translated_segments": [
                            {
                                "prepared": prepare_segment(segment).to_dict(),
                                "glossary_hits": [],
                                "translated_protected_text": "演示",
                                "restored_text": "演示",
                                "is_valid": True,
                                "validation_issues": [],
                            }
                        ]
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            output_dir = root / "rewritten"
            rewrite_project(project, translated_path, output_dir)
            rewritten_main = (output_dir / "arxiv.tex").read_text(encoding="utf-8")
            self.assertIn(r"\usepackage{CJKutf8}", rewritten_main)
            self.assertIn(r"\begin{CJK*}{UTF8}{gbsn}", rewritten_main)

    def test_cjk_helpers_detect_and_inject_once(self) -> None:
        self.assertTrue(_contains_cjk_text("这是中文"))
        self.assertFalse(_contains_cjk_text("plain english"))
        source = "%%\\documentclass{ignored}\n\\documentclass{article}\n\\title{Demo}\n\\begin{document}\nHello\n\\end{document}\n"
        updated = _inject_cjk_support(source)
        self.assertEqual(updated.count(r"\usepackage{CJKutf8}"), 1)
        self.assertEqual(updated.count(r"\begin{CJK*}{UTF8}{gbsn}"), 1)
        self.assertEqual(updated.count(r"\end{CJK*}"), 1)
        self.assertLess(updated.index(r"\usepackage{CJKutf8}"), updated.index(r"\title{Demo}"))
        reinjected = _inject_cjk_support(updated)
        self.assertEqual(reinjected.count(r"\usepackage{CJKutf8}"), 1)
        self.assertEqual(reinjected.count(r"\begin{CJK*}{UTF8}{gbsn}"), 1)
        self.assertEqual(reinjected.count(r"\end{CJK*}"), 1)

    def test_crosses_structural_brace_boundary(self) -> None:
        self.assertTrue(_crosses_structural_brace_boundary(r"\hide{Visible text" + "\n}\nMore text"))
        self.assertFalse(_crosses_structural_brace_boundary("Visible text only"))
        self.assertFalse(_crosses_structural_brace_boundary("}"))
        self.assertFalse(_crosses_structural_brace_boundary('{\n  "role": "user"\n}\n'))

    def test_rewrite_project_creates_translated_copy(self) -> None:
        segment = next(
            segment
            for segment in extract_project_segments(FIXTURE_ROOT)
            if "first paragraph" in segment.text
        )
        prepared = prepare_segment(segment)
        translated_payload = {
            "translated_segments": [
                {
                    "prepared": prepared.to_dict(),
                    "glossary_hits": [],
                    "translated_protected_text": "这是第一段，包含 [[M1_START]]内联格式[[M1_END]] 和 [[P1]]。",
                    "restored_text": r"这是第一段，包含 \emph{内联格式} 和 \cite{demo}。",
                    "is_valid": True,
                    "validation_issues": [],
                }
            ]
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            translated_json = temp_root / "translated.json"
            output_dir = temp_root / "rewritten"
            translated_json.write_text(json.dumps(translated_payload, ensure_ascii=False, indent=2), encoding="utf-8")
            report = rewrite_project(FIXTURE_ROOT, translated_json, output_dir)
            rewritten = (output_dir / "sections" / "intro.tex").read_text(encoding="utf-8")
            self.assertIn(r"这是第一段，包含 \emph{内联格式} 和 \cite{demo}。", rewritten)
            self.assertEqual(report.applied_segments, 1)
            self.assertEqual(report.skipped_invalid_segments, 0)

    def test_rewrite_project_merges_case_mismatched_tex_paths(self) -> None:
        segment = next(
            segment
            for segment in extract_project_segments(FIXTURE_ROOT)
            if "first paragraph" in segment.text
        )
        prepared = prepare_segment(segment)
        prepared_payload = prepared.to_dict()
        prepared_payload["segment"]["file"] = "Sections/Intro.tex"
        translated_payload = {
            "translated_segments": [
                {
                    "prepared": prepared_payload,
                    "glossary_hits": [],
                    "translated_protected_text": "这是第一段，包含 [[M1_START]]内联格式[[M1_END]] 和 [[P1]]。",
                    "restored_text": r"这是第一段，包含 \emph{内联格式} 和 \cite{demo}。",
                    "is_valid": True,
                    "validation_issues": [],
                }
            ]
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            translated_json = temp_root / "translated.json"
            output_dir = temp_root / "rewritten"
            translated_json.write_text(json.dumps(translated_payload, ensure_ascii=False, indent=2), encoding="utf-8")
            report = rewrite_project(FIXTURE_ROOT, translated_json, output_dir)
            rewritten = (output_dir / "sections" / "intro.tex").read_text(encoding="utf-8")
            self.assertIn(r"这是第一段，包含 \emph{内联格式} 和 \cite{demo}。", rewritten)
            self.assertEqual(report.applied_segments, 1)

    def test_rewrite_project_dedupes_same_span_from_case_variants(self) -> None:
        segment = next(
            segment
            for segment in extract_project_segments(FIXTURE_ROOT)
            if "first paragraph" in segment.text
        )
        prepared = prepare_segment(segment).to_dict()
        prepared_case_variant = json.loads(json.dumps(prepared))
        prepared_case_variant["segment"]["file"] = "Sections/Intro.tex"
        translated_payload = {
            "translated_segments": [
                {
                    "prepared": prepared,
                    "glossary_hits": [],
                    "translated_protected_text": "这是第一段，包含 [[M1_START]]内联格式[[M1_END]] 和 [[P1]]。",
                    "restored_text": r"这是第一段，包含 \emph{内联格式} 和 \cite{demo}。",
                    "is_valid": True,
                    "validation_issues": [],
                },
                {
                    "prepared": prepared_case_variant,
                    "glossary_hits": [],
                    "translated_protected_text": "这是第一段，包含 [[M1_START]]内联格式[[M1_END]] 和 [[P1]]。",
                    "restored_text": r"这是第一段，包含 \emph{内联格式} 和 \cite{demo}。",
                    "is_valid": True,
                    "validation_issues": [],
                },
            ]
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            translated_json = temp_root / "translated.json"
            output_dir = temp_root / "rewritten"
            translated_json.write_text(json.dumps(translated_payload, ensure_ascii=False, indent=2), encoding="utf-8")
            report = rewrite_project(FIXTURE_ROOT, translated_json, output_dir)
            self.assertEqual(report.applied_segments, 1)

    def test_convert_wrapfigures_to_strict_figures(self) -> None:
        source = (
            "\\begin{wrapfigure}{r}{0.5\\textwidth}\n"
            "    \\centering\n"
            "    \\vspace{-5pt}\n"
            "    \\includegraphics[width=0.4\\textwidth]{demo.pdf}\n"
            "    \\caption{Demo}\n"
            "\\end{wrapfigure}\n"
        )
        converted = _convert_wrapfigures(source)
        self.assertIn("\\begin{figure}[H]", converted)
        self.assertIn("\\includegraphics[width=0.4\\textwidth]{demo.pdf}", converted)
        self.assertNotIn("\\begin{wrapfigure}", converted)
        self.assertNotIn("\\vspace{-5pt}", converted)

    def test_tighten_figure_placements(self) -> None:
        source = "\\begin{figure}[!t]\nA\n\\end{figure}\n\\begin{figure*}\nB\n\\end{figure*}\n"
        tightened = _tighten_figure_placements(source)
        self.assertIn("\\begin{figure}[H]", tightened)
        self.assertIn("\\begin{figure*}[tp]", tightened)

    def test_inject_float_policy(self) -> None:
        source = "\\documentclass{article}\n\\begin{document}\nHello\n\\end{document}\n"
        updated = _inject_float_policy(source)
        self.assertIn("\\usepackage{float}", updated)
        self.assertIn("\\usepackage[section]{placeins}", updated)
        self.assertIn("\\renewcommand{\\floatpagefraction}{0.8}", updated)

    def test_parse_layout_issues(self) -> None:
        log_text = (
            "This is pdfTeX\n"
            "(./main.tex\n"
            "(./4_planner.tex\n"
            "Overfull \\hbox (28.48569pt too wide) in paragraph at lines 179--180\n"
            "Underfull \\hbox (badness 10000) in paragraph at lines 147--148\n"
            "LaTeX Warning: Float too large for page by 8.0pt\n"
        )
        issues = parse_layout_issues(log_text)
        self.assertEqual(len(issues), 3)
        self.assertEqual(issues[0].kind, "overfull_hbox")
        self.assertEqual(issues[0].severity, "error")
        self.assertEqual(issues[0].file, "4_planner.tex")
        self.assertEqual(issues[1].kind, "underfull_hbox")
        self.assertEqual(issues[2].kind, "float_too_large")

    def test_parse_layout_issues_ignores_external_texlive_context(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            log_text = (
                "This is pdfTeX\n"
                "(./main.tex\n"
                "(/usr/local/texlive/2026/texmf-dist/tex/generic/xkeyval/xkvutils.tex\n"
                "Overfull \\hbox (21.0pt too wide) in paragraph at lines 10--11\n"
            )
            issues = parse_layout_issues(log_text, project_dir=root)
            self.assertEqual(len(issues), 1)
            self.assertEqual(issues[0].file, "main.tex")

    def test_check_layout_requires_build_log(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            report = check_layout(Path(temp_dir))
        self.assertEqual(report.issues, [])
        self.assertIn("Compile the project first", report.note)

    def test_fix_layout_injects_global_policy_and_sloppy_file(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "main.tex").write_text("\\documentclass{article}\n\\begin{document}\n\\input{sec}\n\\end{document}\n", encoding="utf-8")
            (root / "sec.tex").write_text("A paragraph.\n", encoding="utf-8")
            (root / "build.stdout.log").write_text(
                "This is pdfTeX\n(./main.tex\n(./sec.tex\nOverfull \\hbox (21.0pt too wide) in paragraph at lines 1--1\n",
                encoding="utf-8",
            )
            report = fix_layout(root)
            self.assertTrue(any(issue.file == "sec.tex" for issue in report.issues))
            self.assertIn("\\emergencystretch=3em", (root / "main.tex").read_text(encoding="utf-8"))
            sec_text = (root / "sec.tex").read_text(encoding="utf-8")
            self.assertIn("\\sloppy", sec_text)
            self.assertIn("\\fussy", sec_text)

    def test_compile_project_reports_missing_engine(self) -> None:
        with mock.patch("arxiv_trans.compile.shutil.which", return_value=None), mock.patch(
            "pathlib.Path.exists", return_value=False
        ):
            report = compile_project(FIXTURE_ROOT)
        self.assertFalse(report.success)
        self.assertIn("No TeX compiler found", report.note)

    def test_decode_output_replaces_invalid_utf8(self) -> None:
        self.assertEqual(_decode_output(b"abc\xe9def"), "abc�def")


if __name__ == "__main__":
    unittest.main()
