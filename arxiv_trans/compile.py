from __future__ import annotations

import shutil
import subprocess
import os
from pathlib import Path
from typing import List, Optional

from .inspector import detect_main_tex, list_tex_files
from .models import CompileReport, relativize


def _decode_output(data: bytes) -> str:
    return data.decode("utf-8", errors="replace")


def _detect_engine(preferred_engine: Optional[str] = None) -> Optional[str]:
    candidates = [preferred_engine] if preferred_engine else ["latexmk", "xelatex", "pdflatex", "lualatex"]
    for engine in candidates:
        if not engine:
            continue
        resolved = shutil.which(engine)
        if resolved:
            return resolved
        fallback = Path("/Library/TeX/texbin") / engine
        if fallback.exists():
            return str(fallback)
    return None


def _build_command(engine: str, main_tex: Path) -> List[str]:
    engine_name = Path(engine).name
    if engine_name == "latexmk":
        return [
            engine,
            "-pdf",
            "-interaction=nonstopmode",
            "-halt-on-error",
            "-file-line-error",
            main_tex.name,
        ]
    return [engine, "-interaction=nonstopmode", "-halt-on-error", "-file-line-error", main_tex.name]


def compile_project(project_dir: Path, preferred_engine: Optional[str] = None) -> CompileReport:
    project_dir = project_dir.resolve()
    tex_files = list_tex_files(project_dir)
    main_tex = detect_main_tex(project_dir, tex_files)
    main_tex_rel = relativize(main_tex, project_dir) if main_tex else None
    engine = _detect_engine(preferred_engine)

    if main_tex is None:
        return CompileReport(
            project_dir=str(project_dir),
            main_tex=None,
            engine=engine,
            command=[],
            success=False,
            returncode=None,
            stdout_path=None,
            stderr_path=None,
            note="No main TeX file detected.",
        )

    command = _build_command(engine, main_tex) if engine else []
    stdout_path = project_dir / "build.stdout.log"
    stderr_path = project_dir / "build.stderr.log"

    if engine is None:
        return CompileReport(
            project_dir=str(project_dir),
            main_tex=main_tex_rel,
            engine=None,
            command=[],
            success=False,
            returncode=None,
            stdout_path=str(stdout_path),
            stderr_path=str(stderr_path),
            note="No TeX compiler found. Install latexmk, xelatex, pdflatex, or lualatex.",
        )

    completed = subprocess.run(
        command,
        cwd=str(main_tex.parent),
        env={
            **os.environ,
            "PATH": f"/Library/TeX/texbin:{os.environ.get('PATH', '')}",
        },
        capture_output=True,
        check=False,
    )
    stdout_text = _decode_output(completed.stdout)
    stderr_text = _decode_output(completed.stderr)
    stdout_path.write_text(stdout_text, encoding="utf-8")
    stderr_path.write_text(stderr_text, encoding="utf-8")
    return CompileReport(
        project_dir=str(project_dir),
        main_tex=main_tex_rel,
        engine=engine,
        command=command,
        success=completed.returncode == 0,
        returncode=completed.returncode,
        stdout_path=str(stdout_path),
        stderr_path=str(stderr_path),
        note=None,
    )
