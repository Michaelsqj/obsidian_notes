---
name: cite-source
description: Verify and insert citations for an existing vault source, title, DOI, or URL into a Markdown note, with APA 7, IEEE, Chicago author-date, and MLA 9 support. Use when the user asks to cite, reference, add a bibliography entry, insert an inline citation, or build references while writing in the vault.
---

# Cite Source

Add a verified citation to the Markdown note the user is writing. Allow works that are not collected as source notes to remain citation-only.

## Load context

Before editing, read:

1. `AGENTS.md`
2. `System/Vault Schema.md`
3. the target Markdown note
4. any matching source note in `01 Sources/`

## Resolve the request

1. Identify the target Markdown note. If more than one note is plausible, ask which file to edit.
2. Identify the work from a vault link, title, DOI, or URL. Search `System/Indexes/sources.jsonl` and `01 Sources/` before treating it as unseen.
3. If the work is unseen, verify it from a canonical primary page. Do not create a source note, invoke `add-source`, request tags, or add it to the source index.
4. If a title is ambiguous, stop and ask the user to choose before inserting anything.

## Choose the style

Use the target note's `citation_style` when it is already set or a style supplied in the current request.

When neither exists, stop before researching or editing and ask:

> Citation style? APA 7 (default), IEEE, Chicago author-date, or MLA 9?

If the user says `default`, use `apa-7`. Store the choice in the target note as one of:

- `apa-7`
- `ieee`
- `chicago-author-date`
- `mla-9`

An explicit style in the current request overrides the stored style for that request. Change the stored style only when the user asks to change the note's style.

## Verify metadata

- Prefer DOI records, publisher or proceedings pages, arXiv records, official repository releases, and original web pages.
- Verify identity and the fields the chosen style needs. Never invent creators, title, date, venue, version, publisher, DOI, or URL.
- Use the chosen style's legitimate missing-data form, such as an organization author or `n.d.`, only when supported by the source.
- Treat an existing source note with `metadata_status: unverified` as a lead, not sufficient evidence. Verify externally before producing a confident formal citation.
- Do not modify a source note while citing unless the user separately requests that update.

## Insert the citation

1. Preserve the user's prose and formatting.
2. Insert an inline citation only when the user gives a sentence, passage, heading, or other unambiguous location. Otherwise add the bibliography entry and report the inline form the user can place later.
3. Reuse an existing citation for the same work. Deduplicate by `source_id`, DOI, canonical URL, and normalized title plus creator—not title alone.
4. Use the existing `References`, `Bibliography`, or `Works Cited` section when present. Otherwise add a final `# References` section; use `# Works Cited` for MLA 9.
5. Format both the inline marker and bibliography entry consistently in the selected style.
6. For APA 7, Chicago author-date, and MLA 9, maintain the style's alphabetical ordering and disambiguation rules.
7. For IEEE, reuse the work's existing number. When a new citation changes first-appearance order, renumber inline citations and bibliography entries consistently across the note.
8. Link to the canonical DOI or URL in the bibliography. When a matching vault source exists, also include an unobtrusive Obsidian link to that source note without replacing the canonical external link.

## Finish

Report the target note, style, inserted inline marker or suggested marker, bibliography action, canonical source used for verification, and whether the work is vault-backed or citation-only.
