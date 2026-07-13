# Tag pool

This is the canonical vocabulary for source tags. Tags are lightweight retrieval handles; they are not required to form a hierarchy or share one degree of abstraction.

## Ownership rules

1. The user always supplies tags when asking an agent to add a source.
2. The agent never infers, suggests, adds, or removes semantic tags based on source content.
3. The agent normalizes user-supplied tags against canonical tags and aliases below.
4. When the user supplies a genuinely new tag, the agent converts it to lowercase kebab-case, uses it on the source, and adds it to this pool in the same change.
5. A tag should be a term the user would intentionally search across multiple works. Different levels of abstraction are acceptable.
6. Keep source tags short and reusable. Put source-specific phrases in the note body instead.

## Canonical tags

Keep this table machine-readable: one row per tag, backticks around tags and aliases, and aliases separated by commas.

<!-- TAG_POOL_START -->
| Canonical tag | Accepted aliases | Meaning |
|---|---|---|
| `3d-generation` | `3d models`, `3d modeling`, `generative 3d`, `3d content generation` | Generating or modeling three-dimensional objects and scenes |
| `agents` | `agent`, `ai agent`, `ai agents`, `agentic ai`, `agentic systems`, `autonomous agents` | AI systems that pursue goals or act over multiple steps |
| `llm` | `llms`, `large language model`, `large language models`, `foundation language models` | Large foundation-scale language models |
| `medical-imaging` | `biomedical imaging`, `medical image analysis`, `medical image computing` | Computational work involving medical images |
| `model-evaluation` | `evaluation methods`, `model evaluation methods`, `evaluation harnesses` | Methods or tooling for assessing models |
| `neural-architecture` | `model architecture`, `model architectures`, `neural architecture`, `neural network architectures`, `network architecture` | Structural design of neural models |
| `reinforcement-learning` | `rl`, `reinforcement learning methods`, `reinforcement learning algorithms` | Learning through rewards, interaction, or sequential decisions |
| `self-supervised-learning` | `ssl`, `self supervision`, `self-supervision`, `self supervised learning` | Learning supervisory signals from unlabeled data structure |
<!-- TAG_POOL_END -->

## Manual use

- Choose existing tags with Obsidian's tag autocomplete.
- Store canonical values without `#`, for example `llm` and `reinforcement-learning`.
- If you intentionally introduce a new tag, add a row above with known aliases and a short meaning.
- Run the vault validator; it rejects used tags missing from this pool and alias collisions.

