# Tag normalization

Normalize only tags explicitly supplied by the user. Never derive tags from source content.

1. Read every row in `System/Tag Pool.md`.
2. Compare the supplied tag case-insensitively against canonical tags and accepted aliases.
3. Ignore routine differences in spaces, underscores, hyphens, punctuation, acronym case, and plural wording when matching an existing row.
4. Store only the canonical tag value from the matching row.
5. Preserve the user's full intended set: do not add related tags and do not remove a supplied tag merely because it appears redundant.
6. If two supplied tags normalize to the same canonical tag, store it once and report the merge.
7. If no row matches, convert the user's tag to lowercase kebab-case, add exactly that canonical tag to the pool, and record the user's original wording as an alias when different.
8. If the intended mapping is ambiguous between multiple existing tags, ask the user instead of choosing.

Examples:

- User supplies `LLMs` → store `llm`.
- User supplies `RL` → store `reinforcement-learning`.
- User supplies `agentic AI` → store `agents`.
- User supplies `test-time-compute` and it is new → store it and add it to the pool; do not also invent `inference-scaling`.

