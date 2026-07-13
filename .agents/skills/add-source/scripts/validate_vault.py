#!/usr/bin/env python3
"""Validate source metadata, taxonomy uniqueness, and the generated index."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from vaultlib import (
    DATE_PATTERN,
    ID_PATTERN,
    INDEX_PATH,
    METADATA_STATUSES,
    SOURCE_TYPES,
    STATUSES,
    TAG_POOL_PATH,
    FrontmatterError,
    TagPoolError,
    as_list,
    build_index_content,
    normalize_term,
    normalize_url,
    parse_frontmatter,
    source_paths,
    tag_pool_records,
)


REQUIRED_SOURCE_KEYS = {
    "schema_version",
    "type",
    "source_type",
    "source_id",
    "title",
    "aliases",
    "creators",
    "year",
    "published",
    "updated",
    "url",
    "doi",
    "arxiv_id",
    "license",
    "tags",
    "status",
    "rating",
    "added",
    "metadata_status",
}


def add_problem(problems: list[str], path: Path, message: str) -> None:
    problems.append(f"{path}: {message}")


def validate_tag_pool(errors: list[str], warnings: list[str]) -> set[str]:
    term_owners: dict[str, list[str]] = defaultdict(list)
    known_tags: set[str] = set()
    try:
        records = tag_pool_records()
    except TagPoolError as exc:
        errors.append(str(exc))
        return known_tags
    for record in records:
        tag = record["tag"]
        if not ID_PATTERN.fullmatch(tag):
            errors.append(f"{TAG_POOL_PATH}: canonical tag {tag!r} must be lowercase kebab-case")
        if tag in known_tags:
            errors.append(f"{TAG_POOL_PATH}: duplicate canonical tag {tag!r}")
        known_tags.add(tag)
        for term in [tag, *record["aliases"]]:
            normalized = normalize_term(term)
            if normalized:
                term_owners[normalized].append(tag)
    for term, owners in term_owners.items():
        unique = sorted(set(owners))
        if len(unique) > 1:
            errors.append(f"tag name/alias collision {term!r}: {', '.join(unique)}")
    if not known_tags:
        warnings.append("tag pool contains no canonical tags")
    return known_tags


def validate_sources(errors: list[str], warnings: list[str], known_tags: set[str]) -> None:
    duplicate_fields: dict[str, dict[str, list[str]]] = {
        field: defaultdict(list) for field in ("source_id", "url", "doi", "arxiv_id")
    }

    for path in source_paths():
        try:
            data = parse_frontmatter(path)
        except FrontmatterError as exc:
            add_problem(errors, path, str(exc))
            continue
        if data.get("type") != "source":
            add_problem(errors, path, "files in 01 Sources must have type: source")
            continue

        missing_keys = sorted(REQUIRED_SOURCE_KEYS - data.keys())
        if missing_keys:
            add_problem(errors, path, f"missing fixed properties: {', '.join(missing_keys)}")

        for field in ("source_id", "title", "url", "added"):
            if data.get(field) in (None, "", []):
                add_problem(errors, path, f"required property {field!r} is empty")

        source_id = data.get("source_id")
        if source_id and (not isinstance(source_id, str) or not ID_PATTERN.fullmatch(source_id)):
            add_problem(errors, path, "source_id must be lowercase kebab-case")
        if source_id and not path.name.startswith(f"{source_id} - "):
            add_problem(errors, path, "filename must start with 'source_id - '")

        if data.get("source_type") not in SOURCE_TYPES:
            add_problem(errors, path, f"invalid source_type {data.get('source_type')!r}")
        if data.get("status") not in STATUSES:
            add_problem(errors, path, f"invalid status {data.get('status')!r}")
        if data.get("metadata_status") not in METADATA_STATUSES:
            add_problem(errors, path, f"invalid metadata_status {data.get('metadata_status')!r}")

        for field in ("aliases", "creators", "tags"):
            if field in data and not isinstance(data[field], list):
                add_problem(errors, path, f"{field} must be a list")

        tags = as_list(data.get("tags"))
        if not tags:
            add_problem(errors, path, "tags must contain at least one user-supplied canonical tag")
        for item in tags:
            tag = str(item).strip()
            if tag.startswith("#") or not ID_PATTERN.fullmatch(tag):
                add_problem(errors, path, f"tag {tag!r} must be lowercase kebab-case without #")
            elif tag not in known_tags:
                add_problem(errors, path, f"tag {tag!r} is missing from System/Tag Pool.md")

        for field in ("added", "published", "updated"):
            value = data.get(field)
            if value not in (None, "") and not DATE_PATTERN.fullmatch(str(value)):
                add_problem(errors, path, f"{field} must use YYYY-MM-DD")

        url = data.get("url")
        if url and normalize_url(str(url)) == str(url).strip() and not str(url).startswith(("http://", "https://")):
            add_problem(errors, path, "url must use http:// or https://")

        for field in duplicate_fields:
            value = data.get(field)
            if value not in (None, ""):
                normalized = normalize_url(str(value)) if field == "url" else str(value).strip().lower()
                duplicate_fields[field][normalized].append(path.as_posix())

        if data.get("metadata_status") == "verified" and not as_list(data.get("creators")):
            warnings.append(f"{path}: verified metadata has no creator")

    for field, values in duplicate_fields.items():
        for value, owners in values.items():
            if len(owners) > 1:
                errors.append(f"duplicate {field} {value!r}: {', '.join(owners)}")


def main() -> int:
    errors: list[str] = []
    warnings: list[str] = []
    known_tags = validate_tag_pool(errors, warnings)
    validate_sources(errors, warnings, known_tags)

    expected_index = build_index_content()
    actual_index = INDEX_PATH.read_text(encoding="utf-8") if INDEX_PATH.exists() else None
    if actual_index != expected_index:
        errors.append(
            "System/Indexes/sources.jsonl is stale; run build_source_index.py before validation"
        )

    for warning in warnings:
        print(f"WARNING: {warning}")
    for error in errors:
        print(f"ERROR: {error}")

    print(
        f"Checked {len(source_paths())} source note(s) and {len(known_tags)} canonical tag(s): "
        f"{len(errors)} error(s), {len(warnings)} warning(s)"
    )
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
