from __future__ import annotations

import json
import tarfile
import urllib.request
from pathlib import Path

from .inspector import list_tex_files, detect_main_tex
from .models import ProjectManifest, relativize


def _safe_extract(archive: tarfile.TarFile, destination: Path) -> None:
    destination = destination.resolve()
    for member in archive.getmembers():
        member_path = (destination / member.name).resolve()
        if not str(member_path).startswith(str(destination)):
            raise ValueError(f"Archive member escapes destination: {member.name}")
    archive.extractall(destination)


def fetch_source_project(arxiv_id: str, workdir: Path) -> ProjectManifest:
    workdir = workdir.resolve()
    project_root = workdir / arxiv_id.replace("/", "_")
    archive_path = project_root / "source.tar.gz"
    unpack_dir = project_root / "source"

    project_root.mkdir(parents=True, exist_ok=True)
    source_url = f"https://arxiv.org/e-print/{arxiv_id}"

    urllib.request.urlretrieve(source_url, archive_path)

    unpack_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:gz") as handle:
        _safe_extract(handle, unpack_dir)

    tex_paths = list_tex_files(unpack_dir)
    main_tex = detect_main_tex(unpack_dir, tex_paths)
    manifest = ProjectManifest(
        arxiv_id=arxiv_id,
        source_url=source_url,
        archive_path=str(archive_path),
        unpack_dir=str(unpack_dir),
        tex_files=[relativize(path, unpack_dir) for path in tex_paths],
        main_tex=relativize(main_tex, unpack_dir) if main_tex else None,
    )

    (project_root / "manifest.json").write_text(
        json.dumps(manifest.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest
