---
name: add-source
description: Add, deduplicate, normalize, and index an external work in this research vault using tags explicitly supplied by the user. Use when the user provides a paper, DOI, arXiv page, standalone GitHub repository, blog, website, documentation, dataset, book, video, course, or other source together with one or more tags and asks to add, save, collect, or capture it.
---

# Add Source

Create exactly one Markdown note for the work the user supplied. Treat papers, standalone repositories, blogs, websites, and other works uniformly while preserving their `source_type`.

## Load the vault contract

Before editing, read these files completely:

1. `AGENTS.md`
2. `System/Vault Schema.md`
3. `System/Tag Pool.md`
4. `90 Templates/Source.md`
5. `references/extraction.md`
6. `references/tag-normalization.md`

## Require user-owned tags

The request must contain at least one tag chosen by the user.

- If no tag is supplied, stop before browsing or creating files and ask the user to provide tags.
- Never infer, suggest, add, or remove semantic tags based on the URL, title, abstract, README, or source content.
- Normalize only the tags the user explicitly supplied.

## Capture workflow

Follow this order:

1. Confirm that the request contains a source reference and at least one user-supplied tag. Stop and ask if tags are missing.
2. Run `python3 .agents/skills/add-source/scripts/normalize_tags.py -- <user tags>` and use its output to normalize only the supplied tags.
3. When a supplied tag is genuinely new, convert it to lowercase kebab-case and add it to the tag-pool table. Do not create additional related tags.
4. Identify the supplied work and classify it using an allowed `source_type`.
5. Find its canonical URL and retrieve metadata from the best primary source available.
6. Search `01 Sources/` and `System/Indexes/sources.jsonl` for the normalized URL, DOI, arXiv ID, repository owner/name, title, and likely `source_id`.
7. If the work exists, merge the user's supplied tags into the existing canonical tag list without overwriting user-written analysis. Do not create a duplicate.
8. Generate a stable `source_id` according to `System/Vault Schema.md` and name the file `source_id - Title.md`.
9. Copy the complete structure of `90 Templates/Source.md` into the new note and replace template variables.
10. Populate verified metadata. Populate Why did I save this only from context the user supplied. Optionally copy or paraphrase a clearly source-provided description under that heading.
11. Leave the entire comprehension test, My judgment, Connections, Final verdict, and Done gate unanswered. These are the user's evidence of having worked through the source.
12. Set `status: saved` and set `metadata_status` according to actual verification.
13. Run `python3 .agents/skills/add-source/scripts/build_source_index.py`.
14. Run `python3 .agents/skills/add-source/scripts/validate_vault.py` and fix all errors caused by the addition.

## Metadata discipline

- Never invent a creator, publication date, DOI, arXiv ID, license, or URL.
- Use an empty YAML value when a field cannot be verified.
- Prefer canonical pages over search-result or tracking URLs.
- Store DOI values without `https://doi.org/` and arXiv IDs without a URL.
- Quote YAML text containing punctuation that may change YAML parsing.
- Do not remove fixed frontmatter keys or body questions.

## Completion report

Report:

- the created or updated note path;
- the resolved source type and canonical URL;
- the exact user-supplied tags and their canonical normalized forms;
- any new tag-pool entries created from user-supplied tags;
- unresolved metadata;
- whether the index and validator completed successfully.
