---
schema_version: 1
type: source
source_type: paper
source_id: ouyang-2022-neighborhood-embedding
title: "Self-supervised learning of neighborhood embedding for longitudinal MRI"
aliases:
  - "Longitudinal Neighborhood Embedding"
  - "LNE"
creators:
  - "Jiahong Ouyang"
  - "Qingyu Zhao"
  - "Ehsan Adeli"
  - "Greg Zaharchuk"
  - "Kilian M. Pohl"
year: 2022
published: "2022-08-27"
updated:
url: "https://doi.org/10.1016/j.media.2022.102571"
doi: "10.1016/j.media.2022.102571"
arxiv_id:
license:
tags:
  - "self-supervised-learning"
  - "medical-imaging"
status: active
rating:
added: "2025-01-30"
metadata_status: verified
---

# Capture

## Why did I save this?



## Source-provided description

> This may be copied or paraphrased from the source during capture. It is not my summary or evidence that I have read the work.

The paper proposes Longitudinal Neighborhood Embedding, a self-supervised representation intended to make local MRI neighborhoods consistent with brain age and longitudinal progression.

# The comprehension test

## What problem is this work actually trying to solve?

Explain it without copying the abstract, introduction, or README.



## Why are existing approaches insufficient?

What specific limitation motivates this work?



## What did they actually do?

Reconstruct the method, argument, system, or implementation in my own words.

### Definitions

```text
x_1: image acquired at 1st visit
x_2: image acquired at 2nd visit
Delta_t: the time difference of two visits
```

Taking $(x_1,x_2,\Delta t)$, calculate three losses and generate embeddings $z_1,z_2$ with dimension 1000.

### Losses

1. Reconstruction loss
   `x -> encoder -> z -> decoder -> x'`
   enforce: `x ~ x'`
2. ProtoNCE loss
   using k-means to cluster embeddings;
   encourages $z$ to be closer to its k-means center and distant from other centers.
3. Progression-consistent neighborhood loss
   $x$ with similar $z$ should also have similar $\Delta z$. ==Assumption==

### Sampling strategy for mini-batches

Sample pairs from each k-means center to approximate the dataset distribution.

## What is genuinely new?

Separate the novel contribution from standard components, engineering, or presentation.



## What evidence do they provide?

For a paper: experiments, datasets, baselines, metrics, ablations, and source locators. For a repository: implementation, examples, tests, architecture, and demonstrated capabilities. For a blog or website: evidence, examples, reasoning, and cited sources.

### Datasets

T1w, FA

Resampled to $64\times64\times64$.

### Evaluation

- age prediction;
- alcohol drinking classification;
- AD and other disease binary classification.

## What is the strongest evidence or idea?

Why is this the most convincing part?



## What is the weakest link?

Identify the least supported claim, weakest experiment, questionable comparison, or implementation limitation.

ProtoNCE loss based on k-means clusters requires specifying the number of clusters.

## What assumptions does it rely on?

Which assumptions are explicit, hidden, or unrealistic?



## What would make its conclusion false?

Describe a counterexample, missing experiment, alternative explanation, or failure condition.



## Are the comparisons fair?

What important baseline, alternative, cost, or trade-off is missing?



## Where will this fail?

Consider data, scale, compute, generalization, usability, maintenance, and edge cases.



# My judgment

## What do I believe after reading this?

Not what the creators believe—what do I believe?



## What changed my mind?



## What remains unclear?



## Would I use, cite, or recommend this?

Explain exactly where and why.



# Connections

## What does this support, contradict, or extend?



## Which other works should be compared directly?



# Final verdict

## One-sentence verdict



## The one thing worth remembering



# Done gate

> Only I check these boxes. An agent may not complete this gate for me.

- [ ] I can explain the central contribution without reopening the source.
- [ ] I can explain how the work supports its claims.
- [ ] I identified its strongest point.
- [ ] I identified its weakest assumption or evidence.
- [ ] I wrote at least one judgment that did not come from the source.
- [ ] I connected it to another idea, work, or possible use.

