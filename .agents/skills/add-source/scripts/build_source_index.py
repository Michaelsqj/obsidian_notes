#!/usr/bin/env python3
"""Rebuild the generated JSONL source index from Markdown frontmatter."""

from vaultlib import INDEX_PATH, build_index_content, source_paths


def main() -> int:
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    INDEX_PATH.write_text(build_index_content(), encoding="utf-8")
    print(f"Indexed {len(source_paths())} source note(s) into {INDEX_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

