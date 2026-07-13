---
schema_version: 1
type: source
source_type: paper
source_id: zhu-2024-hyper-connections
title: "Hyper-Connections"
aliases:
  - "HYPER-CONNECTIONS"
creators:
  - "Defa Zhu"
  - "Hongzhi Huang"
  - "Zihao Huang"
  - "Yutao Zeng"
  - "Yunyao Mao"
  - "Banggu Wu"
  - "Qiyang Min"
  - "Xun Zhou"
year: 2024
published: "2024-09-29"
updated: "2025-03-18"
url: "https://arxiv.org/abs/2409.19606"
doi: "10.48550/arXiv.2409.19606"
arxiv_id: "2409.19606"
license:
tags:
  - "neural-architecture"
status: active
rating:
added: "2025-02-01"
metadata_status: verified
---

# Capture

## Why did I save this?



## Source-provided description

> This may be copied or paraphrased from the source during capture. It is not my summary or evidence that I have read the work.

The paper presents hyper-connections as an alternative to residual connections that learns connection strengths across depth and can dynamically rearrange layer interactions.

# The comprehension test

## What problem is this work actually trying to solve?

Explain it without copying the abstract, introduction, or README.

Pre-Norm leads to collapse in deep representation.

Post-Norm leads to gradient vanishing.

Residual connections use predefined connection strength between input and output.

The work explores adjusting the connection strength between different layers.

==Analysis of increased computational cost due to replicated h==

## Why are existing approaches insufficient?

What specific limitation motivates this work?



## What did they actually do?

Reconstruct the method, argument, system, or implementation in my own words.

![[99 Attachments/Pasted image 20250119115744.png]]
![[99 Attachments/Pasted image 20250115162632.png]]
![[99 Attachments/Pasted image 20250119111540.png]]

### Static hyper connections

- Hyper hidden matrix
  $$H=(h_1,h_2,...,h_n)^T$$
- Hyper connection matrix
  $$HC=\begin{pmatrix}0&B\\A_m&A_r\end{pmatrix}$$
  - Depth connections
    $$DC=\begin{pmatrix}B\\diag(A_r)\end{pmatrix}=\begin{pmatrix}\beta_1&\beta_1&...&\beta_n\\\alpha_{1,1}&\alpha_{2,2}&...&\alpha_{n,n}\end{pmatrix}$$
  - Width connections
    $$WC=\begin{pmatrix}A_m&A_r\end{pmatrix}$$

### Data dependent hyper connections

The parameters for connection strength $A_m,A_r,B$ are dependent on the input matrix $H$ (eg., via a linear layer).

$$HC(H)=\begin{pmatrix}0&B(H)\\A_m(H)&A_r(H)\end{pmatrix}$$

### Overall algorithm

1. Expand the initial hidden vector $h^0$ to $H^0$.
2. In layer $k$:
   1. the input is $H^{k-1}$;
   2. use $A_m$, $A_r$ to transform $H^{k-1}$ to two parts, $$h'\in R^d$$ and $$H'\in R^{n\times d}$$;
   3. **only** $h'$ passes through the original layer computation (e.g., attention, convolution, FFN), and is then transformed by $B^k$ to get $\hat{H}$;
   4. $H^k=\hat{H}+H'$.

## What is genuinely new?

Separate the novel contribution from standard components, engineering, or presentation.



## What evidence do they provide?

For a paper: experiments, datasets, baselines, metrics, ablations, and source locators. For a repository: implementation, examples, tests, architecture, and demonstrated capabilities. For a blog or website: evidence, examples, reasoning, and cited sources.



## What is the strongest evidence or idea?

Why is this the most convincing part?



## What is the weakest link?

Identify the least supported claim, weakest experiment, questionable comparison, or implementation limitation.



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

