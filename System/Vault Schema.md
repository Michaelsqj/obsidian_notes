# Vault schema

This file defines the human-readable contract for the vault. AI assistants must also follow [[AGENTS]].

## Note types

| `type` | Location | Purpose |
|---|---|---|
| `source` | `01 Sources/` | One external work worth collecting |
| `topic` | `02 Topics/` | An optional shared scratch board for exploring an idea with agents |
| `writing` | `03 Writing/` | A review, blog post, or other synthesis |
| `reflection` | `04 Reflections/` | A periodic review of the research system |
| `home` | `00 Home/` | Navigation and Bases dashboards |

## Topic notes

Topic notes are flexible, collaborative scratch boards—not taxonomy nodes or prescribed workflows. Their shape should follow the question, idea, blog, or review being developed.

- `tags`: optional canonical tags that may help source discovery.
- `created`: creation date.

The note body has no fixed contract. Users and agents may gather sources, ask questions, compare ideas, expose uncertainty, organize rough notes, and develop possible writing in whatever structure is useful. Agents must preserve the user's prose and judgment unless asked to edit them.

## Citations

Use `citation_style` on a writing note to remember its bibliography style. Allowed values are `apa-7`, `ieee`, `chicago-author-date`, and `mla-9`; an empty value means the style has not been chosen yet. APA 7 is the offered default, not an assumed choice.

A cited work may remain citation-only. It does not need a source note, tags, or an index record. Citation-only metadata must still be verified against a canonical source and written into the target note's references. If the work already has a source note, use it for vault retrieval but verify any unverified metadata before formal citation.

Do not guess where an inline citation belongs. Insert one only at an unambiguous location supplied by the user; otherwise add the reference and provide the suggested inline form.

## Source types

Use exactly one of:

`paper`, `repository`, `blog`, `website`, `documentation`, `dataset`, `book`, `video`, `course`, `other`.

## Source lifecycle

| Status | Meaning | Completion condition |
|---|---|---|
| `saved` | Collected for later | Title, URL, and user-supplied canonical tags exist |
| `active` | Being read, tested, watched, or used now | Work has actively started |
| `done` | Finished enough to be useful | The note contains whatever summary or thoughts you want to keep |

Move a source back to `active` whenever you return to it. Use the optional `rating` from 1–5 only when it feels useful; it is not required.

## Metadata confidence

- `unverified`: metadata was inferred, incomplete, or not checked against the canonical source.
- `verified`: title, creator, URL, and identifiers were checked against a primary source.

Do not generate a confident formal citation from an unverified source note.

## Required source properties

Every source note must retain all properties from [[90 Templates/Source]]. At minimum, populate:

- `schema_version`
- `type`
- `source_type`
- `source_id`
- `title`
- `url`
- `tags`
- `status`
- `added`
- `metadata_status`

Use `YYYY-MM-DD` for dates. Keep URLs canonical. Store DOI values without the `https://doi.org/` prefix and arXiv identifiers without the URL.

## Stable identifiers and filenames

Use a lowercase ASCII `source_id`:

- Paper: `firstauthor-year-keyword`, for example `vaswani-2017-attention`.
- GitHub repository: `github-owner-repository`.
- Other web work: `domain-year-short-slug` when the year is known, otherwise `domain-short-slug`.

Name files as `source_id - Human-readable title.md`. Never change a `source_id` merely to improve its wording.

## Source body and completion rules

- The agent may populate metadata, Why did I save this when the user supplies context, and Source-provided description.
- The agent must leave every comprehension-test, judgment, connection, verdict, and Done-gate response to the user.
- Record page, section, figure, timestamp, heading, or URL fragment when making evidence-based notes.
- The user alone checks the Done gate and decides when to set `status: done`.
- A polished source description is not evidence that the work was read.
