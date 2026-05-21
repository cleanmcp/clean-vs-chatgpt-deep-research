# The Prompt

This is the exact prompt sent to both ChatGPT Deep Research and Clean. **No modifications per tool.** Copy and paste verbatim if you want to reproduce.

---

Read this paper end-to-end: "Titans: Learning to Memorize at Test Time"
by Behrouz, Zhong, and Mirrokni (Google Research, 2024).
arXiv: 2501.00663 — https://arxiv.org/abs/2501.00663

I want to implement this from scratch in PyTorch. Produce a deep
technical brief with the following six sections — do not skip any:

**1. CORE INNOVATION (≤300 words)**
Explain the Neural Long-Term Memory (LMM) module. How does it
differ from (a) standard self-attention, (b) RAG, and (c) the
hidden state of a linear RNN like Mamba? Be precise about what
"learning at test time" means mathematically.

**2. THE THREE VARIANTS**
For Memory-as-Context (MAC), Memory-as-Gate (MAG), and
Memory-as-Layer (MAL), give me:
  (a) a block diagram in ASCII or pseudocode
  (b) the exact forward pass
  (c) the trade-offs between them
  (d) when to pick which

**3. THE SURPRISE METRIC AND UPDATE RULE**
Walk through the surprise, momentum, and weight-decay update
equations. Include the actual math (not vibes), plus a working
PyTorch snippet for the memory-update step.

**4. CRITICAL READING**
Compare Titans against Mamba (Gu & Dao 2023), DeltaNet (Yang
et al. 2024), and Transformer + RAG. Where does Titans plausibly
win, where might the paper be overclaiming, and what does the
ablation table actually show vs. what the abstract claims?

**5. SEVEN-DAY REPRODUCTION PLAN**
A day-by-day plan for one ML engineer with a single A100.
File structure, build order, what to validate against at each
step, and the gotchas the paper glosses over.

**6. OPEN QUESTIONS**
Five things the paper does NOT answer that I would need to
resolve empirically before shipping.

**Rules:**
- Cite specific equation numbers and section numbers from the paper.
- If you make a claim that is not in the paper, mark it [INFERRED].
- Do not hallucinate hyperparameters. If a number is not given,
  say "not specified in paper."
