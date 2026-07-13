# Research vault instructions

These instructions apply to the entire repository.

## Required context

Before changing vault content, read:

- `System/Vault Schema.md`
- `System/Tag Pool.md`
- the relevant template in `90 Templates/`

When adding or saving an external work, use the repo skill at `.agents/skills/add-source/SKILL.md` and follow its ordered workflow.

When creating or continuing a topic scratch board, gathering sources for a blog/review, or helping develop an idea, use `.agents/skills/develop-topic/SKILL.md`.

When inserting an inline citation or bibliography entry into a Markdown note, use `.agents/skills/cite-source/SKILL.md`.

## Invariants

- Treat one collected work as one source note, whether it is a paper, standalone repository, blog, website, documentation set, dataset, book, video, course, or another work.
- Store source notes under `01 Sources/` using the complete `90 Templates/Source.md` structure.
- Search `source_id`, normalized URL, DOI, arXiv ID, repository identity, and title before creating a source. Never create duplicates.
- Use only source types, statuses, and metadata states defined in `System/Vault Schema.md`.
- Require the user to supply at least one tag when adding a source. Never infer tags from a URL, title, abstract, README, or source content.
- Normalize only the tags the user supplied against canonical tags and aliases in `System/Tag Pool.md`.
- When the user supplies a genuinely new tag, add its canonical lowercase kebab-case form to the tag pool in the same change.
- Treat `02 Topics/` as optional synthesis authored on demand, never as the source-classification vocabulary.
- Never invent bibliographic or source metadata. Leave unknown values empty and use `metadata_status: unverified`.
- Never invent content under `My thoughts` or present agent-generated interpretation as the user's opinion.
- Preserve existing user prose. Enrich or reorganize it only when explicitly requested.
- Do not answer the comprehension grill, check the Done gate, or promote a source to `done` on the user's behalf.
- Keep claims attributable: record a page, section, figure, timestamp, heading, or URL fragment when available.
- Treat `System/Indexes/sources.jsonl` as generated output. Never edit it manually.

## Topic scratch boards

- Treat notes in `02 Topics/` as flexible shared scratch boards for exploring ideas with the user—not as tag definitions or fixed workflows.
- Adapt the structure to the current topic and request. Do not require particular sections, checklists, selection mechanics, or handoff rituals.
- Use existing tags, the source index, or full-text search for discovery when helpful, but do not change source-note tags while developing a topic.
- Preserve user prose, judgments, and manual structure unless the user explicitly asks for editing or reorganization.
- Ground substantive claims in linked source notes and keep uncertainty visible.
- Continue an existing topic rather than creating a duplicate.

## Citations

- Ask for citation style the first time a target note is cited. Offer APA 7 as the default and also support IEEE, Chicago author-date, and MLA 9.
- Reuse the target note's `citation_style` after it is chosen unless the user overrides it.
- Allow unseen works to remain citation-only. Do not create a source note, ask for tags, or invoke `add-source` merely to cite them.
- Verify citation metadata against a canonical source and never invent missing bibliographic fields.
- Deduplicate references and preserve consistent inline markers, bibliography ordering, and IEEE numbering.
- Insert inline citations only at an unambiguous user-specified location; otherwise add the bibliography entry and suggest the inline marker.

## After source or topic changes

Run:

```bash
python3 .agents/skills/add-source/scripts/build_source_index.py
python3 .agents/skills/add-source/scripts/validate_vault.py
```

Fix errors caused by the change before finishing.

## Retrieval and synthesis

- Start with `System/Indexes/sources.jsonl`, tags, and structured properties to identify candidates.
- Prefer `done` and `metadata_status: verified` sources for citation-ready synthesis.
- Read the full source notes before asserting what a work claims.
- Distinguish source claims, the user's thoughts, and the agent's inference in all answers and writing.
- Link synthesized claims back to supporting source notes.
