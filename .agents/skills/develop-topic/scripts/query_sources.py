#!/usr/bin/env python3
"""Query the generated source index by tags, type, and status."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


VAULT_ROOT = Path(__file__).resolve().parents[4]
INDEX_PATH = VAULT_ROOT / "System" / "Indexes" / "sources.jsonl"


def load_records() -> list[dict]:
    if not INDEX_PATH.exists():
        raise SystemExit("source index is missing; run build_source_index.py first")
    records = []
    for line_number, line in enumerate(INDEX_PATH.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise SystemExit(f"invalid JSONL on line {line_number}: {exc}") from exc
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description="Filter vault sources for a topic workbench")
    parser.add_argument("--tags", nargs="+", required=True, help="Canonical tags to match")
    parser.add_argument("--match", choices=("all", "any"), default="all")
    parser.add_argument("--types", nargs="*", default=[], help="Optional source_type values")
    parser.add_argument("--statuses", nargs="*", default=[], help="Optional source status values")
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown")
    args = parser.parse_args()

    query_tags = set(args.tags)
    records = []
    for record in load_records():
        record_tags = set(record.get("tags") or [])
        tag_match = query_tags <= record_tags if args.match == "all" else bool(query_tags & record_tags)
        if not tag_match:
            continue
        if args.types and record.get("source_type") not in args.types:
            continue
        if args.statuses and record.get("status") not in args.statuses:
            continue
        records.append(record)

    status_order = {"active": 0, "done": 1, "saved": 2}
    records.sort(
        key=lambda item: (
            status_order.get(item.get("status"), 9),
            -(item.get("rating") or 0),
            -(item.get("year") or 0),
            str(item.get("title") or "").lower(),
        )
    )

    if args.format == "json":
        print(json.dumps(records, ensure_ascii=False, indent=2))
        return 0

    print(f"Matches: {len(records)}")
    if not records:
        return 0
    print("| Source | Type | Status | Tags |")
    print("|---|---|---|---|")
    for record in records:
        path = str(record.get("path") or "").removesuffix(".md")
        title = str(record.get("title") or record.get("source_id") or path).replace("|", "\\|")
        tags = ", ".join(record.get("tags") or [])
        print(
            f"| [[{path}|{title}]] | {record.get('source_type') or ''} | "
            f"{record.get('status') or ''} | {tags} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

