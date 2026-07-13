#!/usr/bin/env python3
"""Dependency-free helpers for the research vault scripts."""

from __future__ import annotations

import ast
import json
import re
import unicodedata
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit


SKILL_DIR = Path(__file__).resolve().parent.parent
VAULT_ROOT = SKILL_DIR.parents[2]
SOURCE_DIR = VAULT_ROOT / "01 Sources"
TAG_POOL_PATH = VAULT_ROOT / "System" / "Tag Pool.md"
INDEX_PATH = VAULT_ROOT / "System" / "Indexes" / "sources.jsonl"

SOURCE_TYPES = {
    "paper",
    "repository",
    "blog",
    "website",
    "documentation",
    "dataset",
    "book",
    "video",
    "course",
    "other",
}
STATUSES = {"saved", "active", "done"}
METADATA_STATUSES = {"unverified", "verified"}
ID_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class FrontmatterError(ValueError):
    pass


class TagPoolError(ValueError):
    pass


def _parse_scalar(value: str):
    value = value.strip()
    if not value or value in {"null", "~"}:
        return None
    if value.lower() == "true":
        return True
    if value.lower() == "false":
        return False
    if value.startswith(("\"", "'")):
        try:
            return ast.literal_eval(value)
        except (SyntaxError, ValueError):
            return value[1:-1]
    if value.startswith("[") and value.endswith("]"):
        try:
            parsed = ast.literal_eval(value)
            return list(parsed) if isinstance(parsed, (list, tuple)) else parsed
        except (SyntaxError, ValueError):
            try:
                return json.loads(value)
            except json.JSONDecodeError:
                return value
    if re.fullmatch(r"-?\d+", value):
        return int(value)
    if re.fullmatch(r"-?\d+\.\d+", value):
        return float(value)
    return value


def parse_frontmatter(path: Path) -> dict:
    text = path.read_text(encoding="utf-8-sig")
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise FrontmatterError("missing opening frontmatter delimiter")
    try:
        end = next(i for i in range(1, len(lines)) if lines[i].strip() == "---")
    except StopIteration as exc:
        raise FrontmatterError("missing closing frontmatter delimiter") from exc

    data: dict = {}
    current_key: str | None = None
    for line_number, raw in enumerate(lines[1:end], start=2):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if not raw.startswith((" ", "\t")) and ":" in raw:
            key, value = raw.split(":", 1)
            key = key.strip()
            if not key:
                raise FrontmatterError(f"empty key on line {line_number}")
            data[key] = _parse_scalar(value)
            current_key = key
            continue
        if stripped.startswith("- ") and current_key:
            if data[current_key] is None:
                data[current_key] = []
            if not isinstance(data[current_key], list):
                raise FrontmatterError(f"mixed scalar and list for {current_key!r}")
            data[current_key].append(_parse_scalar(stripped[2:]))
            continue
        raise FrontmatterError(f"unsupported frontmatter syntax on line {line_number}")
    return data


def as_list(value) -> list:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def normalize_term(value: str) -> str:
    ascii_value = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "", ascii_value.lower())


def normalize_url(value: str) -> str:
    try:
        parts = urlsplit(value.strip())
    except ValueError:
        return value.strip()
    if parts.scheme.lower() not in {"http", "https"} or not parts.netloc:
        return value.strip()
    filtered_query = [
        (key, item)
        for key, item in parse_qsl(parts.query, keep_blank_values=True)
        if not key.lower().startswith("utm_") and key.lower() not in {"fbclid", "gclid"}
    ]
    path = parts.path.rstrip("/") or "/"
    return urlunsplit(
        (parts.scheme.lower(), parts.netloc.lower(), path, urlencode(filtered_query), "")
    )


def source_paths() -> list[Path]:
    return sorted(SOURCE_DIR.rglob("*.md")) if SOURCE_DIR.exists() else []


def tag_pool_records() -> list[dict]:
    if not TAG_POOL_PATH.exists():
        raise TagPoolError(f"missing tag pool: {TAG_POOL_PATH}")
    records: list[dict] = []
    in_pool = False
    saw_end = False
    for line_number, raw in enumerate(TAG_POOL_PATH.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if stripped == "<!-- TAG_POOL_START -->":
            in_pool = True
            continue
        if stripped == "<!-- TAG_POOL_END -->":
            saw_end = True
            break
        if not in_pool or not stripped.startswith("|"):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if len(cells) != 3:
            raise TagPoolError(f"tag-pool row {line_number} must contain exactly three columns")
        canonical_matches = re.findall(r"`([^`]+)`", cells[0])
        if not canonical_matches:
            continue  # Header and separator rows.
        if len(canonical_matches) != 1:
            raise TagPoolError(f"tag-pool row {line_number} must contain one canonical tag")
        records.append(
            {
                "tag": canonical_matches[0].strip(),
                "aliases": [item.strip() for item in re.findall(r"`([^`]+)`", cells[1])],
                "description": cells[2].strip(),
                "line": line_number,
            }
        )
    if not in_pool or not saw_end:
        raise TagPoolError("tag pool must contain TAG_POOL_START and TAG_POOL_END markers")
    return records


def source_record(path: Path, data: dict) -> dict:
    return {
        "source_id": data.get("source_id"),
        "source_type": data.get("source_type"),
        "title": data.get("title"),
        "creators": as_list(data.get("creators")),
        "year": data.get("year"),
        "tags": [str(item) for item in as_list(data.get("tags"))],
        "status": data.get("status"),
        "rating": data.get("rating"),
        "added": data.get("added"),
        "path": path.relative_to(VAULT_ROOT).as_posix(),
        "url": data.get("url"),
        "doi": data.get("doi"),
        "arxiv_id": data.get("arxiv_id"),
        "metadata_status": data.get("metadata_status"),
    }


def build_index_content() -> str:
    records = []
    for path in source_paths():
        data = parse_frontmatter(path)
        if data.get("type") == "source":
            records.append(source_record(path, data))
    records.sort(key=lambda item: (str(item.get("source_id") or ""), item["path"]))
    lines = [json.dumps(item, ensure_ascii=False, separators=(",", ":")) for item in records]
    return "\n".join(lines) + ("\n" if lines else "")
