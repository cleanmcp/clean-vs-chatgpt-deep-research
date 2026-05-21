I'll treat this as a research-grade paper build. First step: extract the paper, then run the deep research flow before producing the brief.

Paper extracted (27 pages). Now planning the deep research. This looks like a research-grade paper build, so I'm planning it properly before producing the brief. Spawning 7 parallel research agents now.

- Agent: research prior work landscape
- Agent: find reference implementations
- Agent: document datasets & benchmarks
- Agent: extract precise architecture
- Agent: document full training recipe
- Agent: estimate hardware/compute
- Agent: surface known reimplementation issues

All seven research agents are done. Synthesizing. Let me verify the key equations directly from the paper before writing the brief.

I've read the paper end-to-end (27 pages, arXiv 2501.00663 v1) and run a full deep-research pass. Here is the technical brief.

A note on sourcing: equation/section numbers below are verified against the v1 PDF. Anything not in the paper is marked [INFERRED] or "not specified in paper."

# Titans: Learning to Memorize at Test Time — Implementation Brief

## 1. CORE INNOVATION

The Neural Long-Term Memory (LMM) module (§3.1) is a small MLP M whose weights are the memory. Unlike a normal network, those weights keep updating during inference by running gradient descent on a self-supervised objective over the incoming token stream.

The objective is an associative memory loss (Eq. 12): project each token to a key and value (Eq. 11, k_t = x_t W_K, v_t = x_t W_V), then minimize ℓ(M_{t-1}; x_t) = ‖M_{t-1}(k_t) − v_t‖²₂. The memory is trained to map keys to values. Retrieval (Eq. 15) is just a forward pass with a query, no weight update: y_t = M*(q_t).

"Learning at test time" mathematically: this is a meta-learning bilevel setup. The outer loop (standard backprop training) learns W_K, W_V, W_Q and the gating projections. The inner loop — which runs at test time — updates M's weights by gradient descent on Eq. 12 (Eqs. 8–14). W_K, W_V are hyperparameters of the inner loss (§3.1). So at inference the model literally does optimization steps on its own weights, token by token.

**vs. (a) self-attention:** attention stores every key-value pair explicitly and retrieves by exact pairwise softmax similarity over a fixed window — quadratic cost, no compression, no state carried beyond the window. LMM compresses unbounded history into fixed-size MLP weights; linear cost; lossy.

**vs. (b) RAG:** RAG retrieves discrete documents from a frozen external corpus via a separate non-differentiable nearest-neighbor index. LMM has no corpus and no retriever — history is encoded into parameters by gradient descent, end-to-end differentiable, and updated continuously.

**vs. (c) Mamba's hidden state:** a linear RNN / Mamba compresses history into a vector/matrix state via a fixed linear recurrence. The paper's key argument (§3.1): a matrix-valued state W optimizing ‖W k_t − v_t‖² is just online linear regression — it assumes linear key→value dependency. LMM uses a deep, nonlinear MLP (L_M ≥ 2) updated by gradient descent with momentum + adaptive decay — strictly more expressive (Hornik et al. 1989; §5.5, Fig. 7).

## 2. THE THREE VARIANTS

All three use three branches: core (attention), contextual/long-term memory (LMM), persistent memory (N_p learnable input-independent tokens, Eq. 19, §3.3). They differ in how memory and attention are wired.

### MAC — Memory as Context (§4.1, Eqs. 21–25)

```
input x ──► segment into chunks S^(t) of size C
              │
              ├─ q_t = S^(t) W_Q ──► h_t = M*_{t-1}(q_t)        retrieve history  (Eq.21)
              │
   S̃^(t) = [persistent P] ‖ [h_t] ‖ [S^(t)]                      concat            (Eq.22)
              │
   y_t = Attn(S̃^(t))        full causal attention WITHIN window  (Eq.23, Fig.3a)
              │
   M_t = M_{t-1}(y_t)        update memory with attention output  (Eq.24)
              │
   o_t = y_t ⊗ M*_t(y_t)     gated combine                        (Eq.25)
```

Forward pass: retrieve from memory → prepend retrieved + persistent tokens → attend → write the attention output back into memory → gate.

### MAG — Memory as Gate (§4.2, Eqs. 26–28)

```
x̃ = [persistent P] ‖ x                                          (Eq.26)   no segmentation
   ├─ branch 1: y = SW-Attn*(x̃)     sliding-window attn + prefix  (Eq.27, Fig.3b)
   └─ branch 2: M(x̃)               full memory recurrence over seq
o = y ⊗ M(x̃)        non-linear gating (normalize both, learned vector weights, σ)  (Eq.28)
```

Two parallel branches — SWA as precise short-term memory, LMM as fading long-term memory — merged by a gate.

### MAL — Memory as Layer (§4.3, Eqs. 29–31)

```
x̃ = [persistent P] ‖ x          (Eq.29)
y  = M(x̃)                       memory as a sequential layer first  (Eq.30)
o  = SW-Attn(y)                  attention layer on top              (Eq.31)
```

Classic stacked hybrid: memory layer then attention layer (H3-style).

### (c) Trade-offs

| | MAC | MAG | MAL |
|---|---|---|---|
| Long-context (NIAH/BABILong) | Best (§5.3, §5.9) | Strong | Weakest of the three |
| LM perplexity / common-sense | Strong, ≈ MAG | Strong, ≈ MAC | Below MAC/MAG (§5.2) |
| Training speed | Slowest (segmenting + full attn + memory write in loop) | Middle | Fastest — FlashAttention kernel for SWA (§5.8, Fig. 9) |
| Memory usefulness | Attention gates what to memorize → best capacity mgmt | Memory used as raw fading channel | Memory is just a preprocessing layer |

The paper frames MAC vs MAL/MAG as an explicit expressivity-vs-speed trade-off (§5.9).

### (d) When to pick which

- **MAC** when long-context retention and needle-in-haystack accuracy are the priority and you can pay the throughput cost.
- **MAG** as a balanced default — strong on both LM perplexity and long-context, faster than MAC.
- **MAL** when wall-clock and engineering simplicity matter more than ceiling quality on long-context tasks.

## 3. THE SURPRISE METRIC AND UPDATE RULE

The full inner-loop update, built up across §3.1:

**Step 1 — basic surprise (Eq. 8).** Surprise = gradient of the associative loss w.r.t. memory:

```
M_t = M_{t-1} − θ_t · ∇ℓ(M_{t-1}; x_t)
                 └──────── surprise ────────┘
```

Large gradient ⇒ token is unlike past data ⇒ memorable. Problem: gradient collapses after a big surprise, so info after a surprising moment is missed.

**Step 2 — momentum / past surprise (Eqs. 9–10).** Split into past surprise + momentary surprise:

```
M_t = M_{t-1} + S_t                                    (Eq. 9)
S_t = η_t · S_{t-1}  −  θ_t · ∇ℓ(M_{t-1}; x_t)         (Eq. 10)
       └ past surprise ┘   └─ momentary surprise ─┘
```

This is gradient descent with momentum; S_t is a "memory of surprise across the sequence." η_t = data-dependent surprise decay (η→0 drops stale surprise on context change; η→1 keeps it). θ_t = data-dependent gate on how much new surprise to absorb.

**Step 3 — weight decay / forgetting (Eqs. 13–14).** Add an adaptive forgetting gate α_t ∈ [0,1]:

```
M_t = (1 − α_t) · M_{t-1} + S_t                        (Eq. 13)
S_t = η_t · S_{t-1} − θ_t · ∇ℓ(M_{t-1}; x_t)           (Eq. 14)
```

α_t→0 keeps all past; α_t→1 clears memory. The paper notes this weight decay generalizes the gating in modern RNNs (Mamba2, LRU) (§3.1).

**Crucial:** α_t, θ_t, η_t are not constants — they are learned data-dependent projections of x_t (§3.1, §3.2). Their numeric values / init are not specified in paper.

**Parallel chunked form (§3.2):** for chunk size b, the update unrolls (Eq. 16) with β_t = ∏_{j=1}^{t}(1−α_j). The chunk gradient for a linear memory becomes pure matmuls (Eq. 17): Σ θ_i (β_b/β_i) ∇ℓ(W_0;x_i) = Θ_b B_b (W_0 X − X) Xᵀ, with Θ_b = diag(θ_1..θ_b). The momentum recurrence S_t = η_t S_{t-1} − θ_t u_t (Eq. 18) is a linear recurrence solved by a parallel associative scan. Chunk size b is not specified in paper.

**PyTorch — memory-update step** (sequential reference form; the parallel path uses `torch.func` per-sample grads + assoc scan):

```python
import torch, torch.nn as nn
from torch.func import functional_call, grad, vmap

class NeuralMemory(nn.Module):
    """One inner-loop (test-time) step of the Titans LMM. Eqs. 11-15, 13-14."""
    def __init__(self, d, hidden, depth=2):
        super().__init__()
        self.W_K = nn.Linear(d, d, bias=False)   # outer-loop params
        self.W_V = nn.Linear(d, d, bias=False)
        self.W_Q = nn.Linear(d, d, bias=False)
        # gate projections -> data-dependent alpha_t, theta_t, eta_t  (§3.1)
        self.to_alpha = nn.Linear(d, 1)          # forgetting / weight decay
        self.to_theta = nn.Linear(d, 1)          # inner LR / momentary surprise
        self.to_eta   = nn.Linear(d, 1)          # momentum decay
        layers, dims = [], [d] + [hidden]*(depth-1) + [d]
        for i in range(depth):
            layers += [nn.Linear(dims[i], dims[i+1], bias=False)]
            if i < depth-1: layers += [nn.GELU()]      # activation: not specified in paper
        self.memory = nn.Sequential(*layers)           # M  -- the weights ARE the memory

    @staticmethod
    def _loss(params, memory, k, v):                   # Eq. 12: ||M(k)-v||^2
        pred = functional_call(memory, params, (k,))
        return ((pred - v) ** 2).sum()

    def step(self, x_t, M_params, S):
        """x_t: (B,d). M_params: dict of memory weights. S: momentum, same tree as M_params."""
        k, v = self.W_K(x_t), self.W_V(x_t)
        alpha = torch.sigmoid(self.to_alpha(x_t))      # (B,1) in [0,1]
        theta = torch.sigmoid(self.to_theta(x_t))      # data-dependent inner LR
        eta   = torch.sigmoid(self.to_eta(x_t))        # data-dependent momentum

        # surprise = gradient of associative loss w.r.t. memory weights (Eq. 8)
        per_sample = vmap(grad(self._loss), in_dims=(None, None, 0, 0))
        g = per_sample(M_params, self.memory, k, v)    # dict of grads

        new_M, new_S = {}, {}
        for name in M_params:
            a = alpha.view(-1, *([1]*(g[name].dim()-1)))
            t = theta.view_as(a); e = eta.view_as(a)
            new_S[name] = e * S[name] - t * g[name]                  # Eq. 14 momentum
            new_M[name] = (1.0 - a) * M_params[name] + new_S[name]   # Eq. 13 update
        return new_M, new_S

    def retrieve(self, x_t, M_params):                 # Eq. 15: forward pass, NO update
        return functional_call(self.memory, M_params, (self.W_Q(x_t),))
```

Inner-loop weight init, chunk size, and the gate-projection scale/init are not specified in paper — tune empirically.

## 4. CRITICAL READING

**vs. Mamba / Mamba2 (Gu & Dao 2023/24).** Mamba's selective SSM is a linear recurrence — the paper argues (§3.1) this is online linear regression, capacity-bounded. Titans plausibly wins where dependencies are nonlinear and context is very long: S-NIAH-W 16K shows Mamba2 at 0.0 vs Titans-MAC at 95.2 (Table 2). That gap is real and large. But Mamba2 has a heavily optimized fused kernel; Titans is slightly slower even by the paper's own admission (§5.8, Fig. 9), and a plain-PyTorch reimpl will be 1.5–3× slower still [INFERRED].

**vs. DeltaNet (Yang et al. 2024).** DeltaNet uses the delta rule — it can overwrite memory but, per the paper (§5.3), "cannot erase" it: no forgetting gate. Titans' α_t weight decay is the differentiator, and the ablation (Table 5) names weight decay as the single largest contributor. Plausible win. Caveat: community analysis frames Titans as "gated DeltaNet + momentum on a deep memory" — the conceptual delta is smaller than the abstract implies.

**vs. Transformer + RAG.** On BABILong fine-tuning (Fig. 6b), Titans-MAC beats Llama-3.1-8B + RAG with ~70× fewer parameters, and beats GPT-4 few-shot (Fig. 6a). Genuinely striking if it holds. But RAG quality depends entirely on retriever + chunking, and the paper reuses benchmark-reported baseline numbers rather than tuning RAG itself — so this is a weakly-controlled comparison.

**Where the paper may be overclaiming:**

- **"2M+ context."** The headline NIAH numbers in Table 2 only go to 16K. The 2M claim rests on BABILong (Fig. 6), shown as a figure with no table — hard to audit.
- **Scale.** Largest model is 760M params; comparisons to GPT-4 are not parameter-matched. No model at modern scale.
- **Ablation (Table 5) actually shows:** all five components (deep memory, conv, momentum, weight decay, persistent memory) help, ranked weight decay > momentum > conv > persistent memory. It does not isolate the LMM's contribution inside a full hybrid at long context vs. a tuned attention baseline — the abstract's "more effective than Transformers and modern linear models" is broader than the ablation proves.
- **No code, no FLOP/wall-clock tables, no hyperparameter appendix in v1** — reproducibility claims are thin (see §5).

## 5. SEVEN-DAY REPRODUCTION PLAN

One ML engineer, one A100-80GB. Target: a tiny Titans-MAC (~30–60M params, d_model≈512, 8–12 layers, memory L_M=2) trained on ~2–4B FineWeb-Edu tokens — proves the core claims overnight (~5–12 GPU-h). Scale to 170M/340M later (~210 GPU-h total for the small grid).

**File structure:**

```
titans/
  memory.py        # NeuralMemory: surprise+momentum+decay, parallel chunked scan
  memory_models.py # MemoryMLP (the L_M-layer MLP that IS the memory)
  attention.py     # full causal + sliding-window attention
  variants.py      # MAC / MAG / MAL blocks
  model.py         # TitansLM: embedding, stacked blocks, persistent memory, LM head
  scan.py          # parallel associative scan for S_t (Eq. 18)
data/  prepare_fineweb.py   train.py   eval/{ppl.py, niah.py}   configs/
```

| Day | Build | Validate against |
|---|---|---|
| 1 | Env (PyTorch 2.x, `torch.func`, bf16), data pipeline: FineWeb-Edu via HF streaming, Llama-2 tokenizer (32K), 4K seqs. `memory_models.py`. | Tokenizer round-trips; data loader yields correct shapes; tiny shard cached. |
| 2 | `NeuralMemory` sequential form (Eqs. 8–15). Inner loop only. | Overfit test: memory learns a fixed key→value mapping on a synthetic batch — inner loss → 0 over tokens. This is the smoke test. |
| 3 | `scan.py` + parallel chunked memory update (Eqs. 16–18). | Parallel path matches sequential path to <1e-4 on random input — critical correctness gate. |
| 4 | `attention.py` (causal + SWA), persistent memory tokens (Eq. 19), MAC block (Eqs. 21–25). | Shapes/causality (no future leakage); single MAC block forward runs. |
| 5 | `model.py` (full TitansLM), `train.py`: AdamW, LR 4e-4, cosine, weight decay 0.1, batch 0.5M tokens via grad-accum, bf16 + activation checkpointing on memory MLP. | Loss decreases; no NaNs; throughput logged. |
| 6 | Tiny training run (~2–4B tokens). Add MAG + MAL for ablation. | WikiText-103 / LAMBADA perplexity beats a param-matched Transformer baseline you train identically. |
| 7 | Eval pipeline: `niah.py` on RULER S-NIAH (PK/N/W, 2K–16K), common-sense zero-shot (PIQA/HellaSwag/WinoGrande/ARC). Ablate weight decay, momentum, persistent memory. | Titans-MAC retention stays high at 16K where a linear-RNN baseline collapses (cf. Table 2); ablation reproduces ranking weight decay > momentum (Table 5). |

**Gotchas the paper glosses over:**

- **Inner-loop instability** — the #1 reproduction complaint. Memory loss explodes / NaNs on long sequences; reproducers had to drop the inner LR to ~1e-3 and cap memory depth. Add grad-norm clipping on the surprise term and softclamp from day 2.
- **Parallel chunked update** is the part the main community port (lucidrains) admits it got wrong. Do not skip the Day-3 sequential-vs-parallel equivalence test.
- **Update ordering in MAC** — Eq. 24 writes memory with the attention output y_t, after retrieval. Some impls update before attention → information leakage. Follow Eq. 21→23→24 strictly.
- **`torch.func` + autograd** — the inner-loop grad uses `vmap(grad(functional_call))`; backprop through the stateful memory across the outer loop is fragile. Decide early whether you truncate the outer gradient at chunk boundaries.
- **Short inputs** — behavior when a sequence is shorter than one chunk/segment is undefined in the paper; handle padding explicitly.
- **Outer-loop warmup, final LR, dropout, dtype, grad clip, Adam betas, per-model depth/width** are all not specified in paper — borrow from the Gated DeltaNet recipe the paper says it follows (§5.1).
- **No official code or checkpoints exist** — there is nothing to diff against; validate against behavior (NIAH retention curves, ablation ranking), not numbers.

## 6. OPEN QUESTIONS

Five things the paper does not answer that I'd resolve empirically before shipping:

1. **Inner-loop stability at scale and length.** The paper gives no convergence or stability guarantee for the test-time gradient updates (§3.1 only motivates them). Does the memory loss stay bounded over 100K+ tokens, or does it diverge? Need: stress tests on sequence length × memory depth, and a principled clip/normalization scheme.
2. **Hyperparameter sensitivity of α_t, θ_t, η_t.** They are learned data-dependent gates, but their projection init/scale and chunk size b are not specified in paper. How sensitive is final quality to these? Need a sweep — this determines whether Titans is robust or fragile.
3. **Does the 2M-context claim hold under audit?** Table 2 only reports to 16K; the long-context evidence is a figure (Fig. 6) with no table and no error bars. Need independent NIAH/BABILong runs at 128K–2M to confirm the headline claim.
4. **Scaling behavior beyond 760M.** Largest model is 760M on 30B tokens. Does the LMM advantage over Transformers/Mamba persist — or shrink — at 1B–7B params and modern token budgets? The paper cannot say.
5. **Inference cost of test-time updating in production.** Every forward pass mutates weights via gradient descent. The paper reports relative training throughput (§5.8) but not serving latency, batching behavior across users with divergent memory states, or KV-cache-equivalent memory management. This is the make-or-break question for actually deploying it.
