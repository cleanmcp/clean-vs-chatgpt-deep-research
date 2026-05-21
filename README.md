# Clean vs ChatGPT Deep Research

**The test:** identical prompt, identical paper, two tools. ChatGPT Deep Research vs Clean.

**The paper:** [*Titans: Learning to Memorize at Test Time*](https://arxiv.org/abs/2501.00663) — Behrouz, Zhong, Mirrokni (Google Research, 2024).

**The prompt:** a six-section deep technical brief that asks for equations, PyTorch code, critical reading, a reproduction plan, and open questions. Strict rules: cite equation numbers, mark inferred claims, don't invent hyperparameters. Full prompt in [`prompt.md`](./prompt.md). Raw outputs in [`outputs/`](./outputs/).

**The verdict:**

| Metric | Clean | ChatGPT Deep Research |
|---|---|---|
| Inline equation citations | ~20 | ~12 |
| Equation accuracy | Correct | **Inverted α and γ in Section 3** |
| Working PyTorch code | Real (`torch.func` + `vmap` + `grad`) | Pseudocode that won't run |
| Critical pushback on paper | 5+ specific weaknesses | 1 mild critique |
| `[INFERRED]` tag usage | Correct | Used twice, both on non-inferred claims |
| Caught real reproducer issues | Yes (the lucidrains parallel-scan bug) | No |
| Followed format spec | Yes | Returned 6 open questions instead of 5 |
| Repro plan specificity | Model sizes, data, GPU-hours, named bugs | "Use a small Transformer block" |

Clean wins 6, ties 2, loses 0.

---

## The most damning finding

The paper has three update equations that build on each other:

- Eq. 8: basic surprise (gradient descent)
- Eqs. 9–10: surprise with momentum
- Eqs. 13–14: surprise with momentum *and* weight decay (forgetting)

In Eq. 13, the paper uses `α_t` as the **weight-decay (forgetting) gate** on `M_{t-1}`. ChatGPT inverted this — it wrote `α` as the momentum coefficient and introduced `γ` as the forgetting gate. The notation in ChatGPT's brief is literally backwards from the paper.

This isn't a vibes critique. If you implemented Section 3 from ChatGPT's output, your update rule would be wrong.

Clean got the notation right and additionally noted that `α_t`, `θ_t`, `η_t` are learned data-dependent projections of the input — not constants. That detail is in §3.1 of the paper and changes how you write the code.

See [`outputs/`](./outputs/) for the unedited side-by-side.

---

## The second-most-damning finding

The prompt asked for **critical reading** in Section 4 — "where might the paper be overclaiming."

**ChatGPT produced a fan review.** Phrases like "Titan's claim is justified," "Titan exceeds it," "the empirical tables back up the core claims." The one mild critique it offered (that the 2M context claim is "aspirational") was wrapped in an `[INFERRED]` tag even though the observation is directly verifiable from the paper's tables.

**Clean produced five specific critiques**, each falsifiable:

1. The 2M-context headline rests on a figure with no error bars (Fig. 6); the table data only extends to 16K.
2. The largest model is 760M parameters; GPT-4 comparisons are not parameter-matched.
3. RAG baselines are reused from prior benchmarks rather than tuned for this comparison — weakly controlled.
4. No code, no FLOP tables, no hyperparameter appendix in v1 — reproducibility claims are thin.
5. Community analysis frames Titans as "gated DeltaNet + momentum on a deep memory" — the conceptual delta from prior work is smaller than the abstract implies.

This is the qualitative gap. A deep research tool should *interrogate* the paper. ChatGPT summarized it.

---

## The repro plan gap

Section 5 asked for a seven-day plan for one ML engineer with a single A100.

**ChatGPT's plan**, paraphrased:

> Day 1: Set up the project. Day 4: Use a small Transformer block (or PyTorch `nn.TransformerEncoder`). Day 7: Run experiments.

There are no model sizes, no data choices, no compute budgets, no concrete bugs the engineer will hit.

**Clean's plan** specifies a 30–60M parameter model, d_model 512, 8–12 layers, memory depth 2, trained on 2–4B FineWeb-Edu tokens, ~5–12 GPU-hours for the smoke test, and calls out the specific reproduction failures the community port (lucidrains) ran into — the parallel chunked update equivalence test being the gotcha that broke it.

This is the difference between research and search. ChatGPT pattern-matched what a plan should look like. Clean wrote one.

---

## Where ChatGPT held up

Being honest about this matters more than dunking does:

- **Section 1 (Core Innovation)** — both tools produced an accurate explanation of the LMM module and what "learning at test time" means. ChatGPT's LaTeX is actually cleaner.
- **Section 2 (Three Variants)** — both got the equation flow right. Clean had better diagrams and a trade-off table; ChatGPT's prose was solid.

ChatGPT Deep Research isn't broken. It produces competent summaries. The problem is that the prompt didn't ask for a summary — it asked for an implementation brief with critical analysis. On those axes, it underperformed.

---

## Why the gap exists

We think the architectural reason is that Clean runs **seven parallel research sub-agents** per query, each on a focused slice. One agent on equations, one on ablations, one on the reproducer ecosystem, one on the comparison literature, and so on. The synthesis step has all of that work in front of it.

ChatGPT Deep Research is a single serial agent that browses, reads, and writes. It can be thorough on breadth — there's a reason its Section 1 is fine — but the depth-per-subsection ceiling is lower because no single agent can read the paper, audit the math, cross-reference DeltaNet, and pull GitHub issues from community reproducers in one pass.

This is hypothesis, not measurement. But the output patterns are consistent with it.

---

## How to reproduce

1. Open ChatGPT Deep Research, Clean, and any other deep research tool you want to test.
2. Paste the prompt from [`prompt.md`](./prompt.md) into each, unmodified.
3. Hit go on all simultaneously.
4. Save the full outputs into `outputs/<tool>.md`.
5. Score against the eight metrics in the table above.

If you want to extend this: swap the paper. Try a denser one (a Mamba follow-up, the AlphaProof writeup, anything with multi-stage math). The pattern should hold — depth-of-analysis tasks reward parallel architecture more than serial browsing.

---

## About Clean

https://tryclean.ai

Clean is a local-first IDE with proprietary QA and a deep research agent that runs parallel sub-agents against your files and the web. It runs on your machine, indexes your codebase and documents, and delivers token-optimized context across your workflow. This repository is the comparison data, prompts, and raw outputs from the research agent. Fork it, run your own paper through both tools, and open a PR with the results.

## License

MIT. Use, fork, redistribute, run your own comparisons. We'll merge interesting ones.
