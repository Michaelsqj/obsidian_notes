---
name: develop-topic
description: Create or continue a flexible topic scratch board shared by the user and agents. Use when the user wants to explore a question, gather or compare sources, develop an idea, prepare a blog or review, organize rough thinking, or continue an existing topic without imposing a fixed workflow.
---

# Develop Topic

Treat a topic note as an evolving shared scratch board for the user and agents. It is not a classification record, a polished final document, or a prescribed research process.

## Load context

Before editing, read:

1. `AGENTS.md`
2. `System/Vault Schema.md`
3. `System/Tag Pool.md`
4. `90 Templates/Topic.md`
5. the existing topic note when continuing one

## Work with a topic

1. Search `02 Topics/` for an existing note covering the same idea. Continue it rather than creating a duplicate.
2. Create a new note from `90 Templates/Topic.md` when needed. Give it a concise title and state the purpose only as specifically as the user's request supports.
3. Adapt the note's structure to the work at hand. Sections in the template are suggestions and may be renamed, removed, reordered, or replaced.
4. Add whatever helps the topic move forward: questions, source links, rough notes, comparisons, disagreements, tentative claims, evidence gaps, diagrams, outlines, or draft fragments.
5. Use tags, `System/Indexes/sources.jsonl`, the optional `scripts/query_sources.py` helper, or full-text search when source discovery would help. No particular discovery method is mandatory.
6. Read relevant source notes before making claims about their contents. Link claims back to source notes and include locators when available.
7. Preserve the user's prose, judgments, and manual structure. Reorganize or rewrite them only when explicitly asked.
8. Keep uncertainty and disagreement visible. Distinguish source claims, user thinking, and agent inference when the distinction matters.

## Boundaries

- A topic has no required lifecycle, checklist, selection mechanism, ownership zones, or handoff log.
- Tags on a topic are optional discovery handles, not a definition of the topic's scope.
- Topic discovery may combine existing canonical tags when helpful.
- Do not add or alter tags on source notes while developing a topic.
- Do not force a topic into the template after the user has shaped it differently.
- Do not turn rough exploration into confident synthesis without evidence.

## Completion report

Briefly report the topic-note path, what was added or changed, and any important uncertainty or useful next direction.
