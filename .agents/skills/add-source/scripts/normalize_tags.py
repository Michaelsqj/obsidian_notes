#!/usr/bin/env python3
"""Normalize only user-supplied tags against the canonical tag pool."""

from __future__ import annotations

import argparse
import json
import re
import unicodedata

from vaultlib import normalize_term, tag_pool_records


def kebab_case(value: str) -> str:
    ascii_value = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode()
    return re.sub(r"-+", "-", re.sub(r"[^a-z0-9]+", "-", ascii_value.lower())).strip("-")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Normalize explicit user tags; this script never reads source content."
    )
    parser.add_argument("tags", nargs="+", help="Tags supplied by the user")
    args = parser.parse_args()

    lookup: dict[str, set[str]] = {}
    for record in tag_pool_records():
        for term in [record["tag"], *record["aliases"]]:
            lookup.setdefault(normalize_term(term), set()).add(record["tag"])

    results = []
    canonical_tags = []
    for original in args.tags:
        matches = sorted(lookup.get(normalize_term(original), set()))
        if len(matches) > 1:
            results.append({"input": original, "ambiguous": matches})
            continue
        canonical = matches[0] if matches else kebab_case(original)
        if not canonical:
            results.append({"input": original, "error": "tag has no usable characters"})
            continue
        results.append(
            {
                "input": original,
                "canonical": canonical,
                "new": not matches,
            }
        )
        if canonical not in canonical_tags:
            canonical_tags.append(canonical)

    print(json.dumps({"tags": canonical_tags, "details": results}, ensure_ascii=False, indent=2))
    return 1 if any("ambiguous" in item or "error" in item for item in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())

