# Core Innovation

The **Neural Long-Term Memory (LMM)** in Titans is a deep, associative memory whose **parameters are updated online during inference** to "memorize" past inputs. Concretely, each new token $x_t$ is mapped via learned projections to a key $k_t = W_K x_t$ and value $v_t = W_V x_t$. The LMM (an MLP) is then trained in an *inner loop* to minimize the associative loss

$$\ell(M_{t-1}; k_t, v_t) \;=\; \tfrac{1}{2}\|M_{t-1}(k_t) - v_t\|^2,$$

i.e. make the memory network's output at key $k_t$ match $v_t$. Crucially, this optimization step is performed **at test time**: the memory's weights are updated by gradient descent on each incoming token. In effect (Eq. 8),

$$M_t \;=\; M_{t-1} \;-\; \nabla_M \ell(M_{t-1}; k_t, v_t),$$

so that surprising or novel inputs (which produce large gradients) cause the LMM to change most. This "learning at test time" makes the LMM a **meta-learned associative memory**: it adapts its parameters online, rather than relying solely on fixed weights or a fixed-size hidden state.

**Differences:** Standard self-attention treats each context token as a stored key-value pair but does *not learn* any new parameters at inference; it is limited to a fixed context window. In contrast, LMM continually **re-encodes history into its weights** (like learning from each token), enabling an effectively unbounded memory. Unlike Retrieval-Augmented Generation (RAG), which relies on a separate, static document store queried at runtime [INFERRED], LMM's memory is internal and dynamically updated by data. And unlike a linear-RNN hidden state (e.g. Mamba), which updates a fixed-size vector via a fixed linear/gated function, Titan's LMM is a **nonlinear MLP** updated by gradient descent. It therefore has higher expressivity and a learnable forgetting gate (weight decay), whereas linear RNN states compress all history without trainable forgetting. In summary, "learning at test time" here means that the LMM's parameters $M$ are treated as the memory contents and are **optimized on each new input** via the loss $\ell(M;k,v)$ (inner loop), while the rest of the model is trained in an outer loop. This is unlike standard models where test-time inference is purely feed-forward.

# The Three Variants

*Titans* explores three ways to integrate the LMM with a Transformer core. In all cases a small set of **Persistent Memory** tokens (fixed, learnable parameters) are prepended to each input. Let $x$ be the current input (or chunk) and $M_{t-1}$ the LMM state from past. We outline each variant:

- **Memory-as-Context (MAC):** The input is split into fixed-size segments $S_i$. For each segment $S_i$, we first **query** the LMM with a representation of the segment (e.g. the segment embedding) to retrieve a long-term context $h_i$:

  $$h_i \;=\; M^*_{i-1}(q_i) \quad (\text{Eq.21, } q_i \text{ from } S_i).$$

  We then **prepend** this memory output (and persistent memory tokens) to the current segment and apply self-attention:

  $$\tilde S_i \;=\; [\,(\text{persistent tokens}) \,\|\, h_i \,\|\, S_i\,], \qquad \hat S_i \;=\; \mathrm{Attn}(\tilde S_i) \quad (\text{Eqs.22–23}).$$

  After attention we update the LMM using the processed segment (often via gradient steps on all its key/value tokens), roughly $M_i = M_{i-1} - \nabla \ell(M_{i-1}; k(S_i), v(S_i))$ (Eq.24), and combine the attention output $y_i$ with the memory output by a (learnable) **gating** $\otimes$:

  $$y_i \;=\; y_i^{\rm attn} \,\otimes\, M^*_{i-1}(\hat S_i) \quad (\text{Eq.25}).$$

  *Block diagram:*

  ```
  [Previous memory M_{i-1}]───query──► h_i = M_{i-1}*(S_i) ──┐
                                                              │
                                              ┌─────────▼─────────┐
  [Persistent params] [Input chunk S_i]──►│ Self-Attention  │──► y_i^{attn}
                                              └───────────────────┘
                                              ┌───────────────────┐
                                              │  Memory Update    │
                                              └────────┬──────────┘
                                                       │
                                          update weights of M using S_i
                                                       ↓
  ```

- **Memory-as-Gate (MAG):** The LMM and attention run in *parallel* on the same input. We form the extended input $\tilde X = [\text{(persistent)} \;|\; x]$. One branch applies a sliding-window (local) self-attention $\mathrm{SW\text{-}Attn}$, giving $Y = \mathrm{SW\text{-}Attn}(\tilde X)$ (Eq.27). In the other branch, the LMM processes $\tilde X$ to produce a long-term output, and we **gate** it with the attention output:

  $$Z \;=\; Y \,\otimes\, M^*_{t-1}(\tilde X) \quad (\text{Eq.28}).$$

  Meanwhile, the LMM is updated by seeing the raw input $x$ (no explicit segments).

  *Block diagram:*

  ```
  [Persistent tokens]┬─► Slide-Attn ──► Y ┐
                     │                      │
                     │                      ▼
                     └─► LMM(learns)────► M_out
                                  ┌────────┴────┐
                                  │   Gate (⊗)  │──► final output
                                  └─────────────┘
  ```

  (Here $Y$ is the short-term attention output and $M_{\rm out}$ the LMM's recall; they are combined by learnable gating.)

- **Memory-as-Layer (MAL):** The memory is interleaved as a layer before the attention. The input is concatenated with persistent tokens as usual, then passed through the LMM first:

  $$\tilde X \;=\; [\text{persistent} \,\|\, x], \qquad X' \;=\; M_{t-1}(\tilde X) \quad (\text{Eq.30}),$$

  and *then* through a sliding-window attention:

  $$\hat y \;=\; \mathrm{SW\text{-}Attn}(X') \quad (\text{Eq.31}).$$

  The memory update occurs after the attention (or simultaneously with it).

  *Block diagram:*

  ```
  Input x, persistent tokens──► LMM layer ──► h───► Slide-Attn ──► output
  ```

**Trade-offs:** MAC allows attention to "see" the retrieved history $h_i$ directly, letting it decide what to store/ignore; this yields the highest accuracy on extremely long tasks (e.g. 16K+ token NIAH tasks). However, it requires explicit chunking and multiple attentions (one per chunk). MAG is more efficient (parallel branches, no chunking) and balances performance vs speed: it outperforms MAL on almost all tasks and runs faster than MAC. MAL is simplest (just alternate memory and attention layers) but was empirically weaker on long-context tasks (Table 5 shows MAL lagging MAC/MAG on NIAH) because it cannot jointly attend memory and context.

**When to pick:** As the authors note, MAC is best when memory recall is critical (needle-in-haystack or 2M-token context tasks). MAG is a good default for mixed scenarios (gains of long-memory with modest overhead). MAL or a simpler hybrid might be chosen if implementation simplicity or marginal speedups are needed. In practice, one can start with MAG and switch to MAC if context grows very large, whereas MAL can serve as a baseline hybrid.

# Surprise Metric and Update Rule

The Titans LMM uses a **"surprise"-driven online update** (a form of gradient descent with momentum and forgetting). Let $\ell(M; k_t, v_t)$ be the associative loss from Eq.12. The **momentary surprise** is taken as $-\nabla_M \ell$. Initially (Eq.8) they propose:

$$M_t \;=\; M_{t-1} \;-\; \nabla_M \ell(M_{t-1}; k_t, v_t) \quad (\text{Surprise update}).$$

To capture **persistent attention** to surprising events, they introduce a momentum-like surprise accumulator. They define a **past surprise** $S_{t-1}$ and update (Eq.9–10) as:

$$M_t = M_{t-1} + \alpha_{t-1} S_{t-1} - \nabla_M \ell(M_{t-1}), \qquad S_t = (1 - \beta_t)\bar S_t + \beta_t\big(-\nabla_M \ell(M_{t-1})\big),$$

where $\alpha$ is a momentum scalar and $\beta$ a (data-dependent) mixing factor. In other words, the LMM update effectively has a momentum term $\alpha S_{t-1}$ plus the new gradient. Intuitively, if a token remains "surprising" over a stretch, the memory keeps part of that signal.

Next, they add **adaptive forgetting** (weight decay) by introducing a gate $\gamma_t \in [0,1]$ (Eq.13–14):

$$M_t \;=\; (1 - \gamma_t) M_{t-1} \;+\; \alpha_{t-1} S_{t-1} \;-\; \nabla_M \ell(M_{t-1}; k_t, v_t),$$

where $\gamma_t$ is learned or computed (e.g. a sigmoid of the state) to decide how much old memory to keep. If $\gamma_t = 1$, the old memory is cleared; if $\gamma_t = 0$, no decay occurs. This completes a GRU-like gating. In practice, the authors implement $\gamma_t$ via a small learned network, so that irrelevant or stale memories can be forgotten on the fly (weight-decay of $M$).

**PyTorch snippet:** The core memory-update (for one gradient step) might look like this (simplified to one parameter tensor `M` and momentum `S`):

```python
# Assume M is a torch tensor of memory weights, S is tensor of same shape (momentum).
# k_t, v_t = key,value for current input; alpha,beta,gamma = scalars; lr=1.0 (for simplicity).
output = M(k_t)                       # forward through memory network (e.g. linear for simplicity)
loss = 0.5 * (output - v_t).pow(2).sum()
grad = torch.autograd.grad(loss, M, create_graph=False)[0]  # dM loss
surprise = -grad
# Update surprise momentum:
S_new = (1 - beta) * S + beta * surprise
# Update memory with decay, momentum, and gradient:
with torch.no_grad():
    M.copy_((1-gamma) * M + alpha * S - grad)
# Assign new momentum
S.copy_(S_new)
```

Here we combine Eqs.8–10 and 13–14: the gradient `grad` is subtracted (surprise), the old momentum `S` contributes via `alpha*S`, and `(1-gamma)` multiplies old `M` for forgetting. All of these steps exactly mirror the math in Eq.9–13. (In a real model `M` would be all parameters of an MLP; the loop above would be applied elementwise to each tensor.)

# Critical Reading

**Vs. Mamba (Gu & Dao 2024):** Mamba is a linear-gated RNN with a small state vector and fixed update rule (no inner-loop learning). Titans plausibly outperform Mamba on long-context tasks because the LMM is non-linear and uses gradient updates. Indeed, the paper shows Titans (all variants) achieve far higher accuracy on NIAH (needle) tasks than Mamba2 or Mamba+Attention. The authors attribute this to the **deeper, non-linear memory**: whereas Mamba's linear state must compress everything, Titans' MLP memory can store complex associations. Mamba does have a forget gate, but Titans add **momentum** and **gradient-driven surprise**, so memorable events persist longer. The ablations confirm that removing momentum or decay hurts Titans significantly; Mamba lacks these "meta-learning" features, explaining why Titan exceeds it.

**Vs. DeltaNet (Yang et al. 2024):** DeltaNet uses a "delta rule" (gradient update) but in a linear RNN, without a reset gate. Titan adds exactly the missing pieces: an adaptive forget gate and deeper memory. The authors note that DeltaNet *cannot erase old memories*, lacking a forgetting mechanism. In contrast, Titans explicitly decay irrelevant weights via $\gamma_t$. Empirically, DeltaNet's performance also drops sharply on longer sequences (e.g. 16K NIAH) whereas Titan (MAC) stays near 97–99%. Thus Titan's claim of "better memory management" beyond DeltaNet is justified. The ablation table also shows linear memory (like DeltaNet) performs much worse (85–90% on NIAH vs 96–98% for Titan).

**Vs. Transformer+RAG:** RAG models (e.g. retrieval-augmented Llama) rely on an external datastore. Titans instead internalize memory. In the fine-tuning experiments (BABILong), Titan (MAC) outperforms even large Transformer+RAG models like Llama-3.1-8B with RAG. The paper argues this is because RAG still compresses retrieved facts into hidden states, whereas Titan's LMM *continually re-learns* the facts into its weights. While the comparisons are convincing on the chosen benchmarks (Titan tops GPT-4 and Llama+RAG on BabiLong), one should be cautious: these tasks focus on single-context retrieval. It is not shown whether Titans would always beat RAG on more open-ended generation tasks.

**Ablation vs Abstract:** The abstract claims "Titans are more effective than Transformers and recent linear recurrent models" and "scale to larger than 2M context windows." The experiments support effectiveness on language modeling and reasoning (Table 1 shows Titan topping baselines) and especially on needle-in-haystack tasks (Table 2 and BabILong). The ablation (Table 5) shows each Titan component (deep memory, convolution, momentum, decay, persistent memory) *indeed improves results*. In particular, MAC/MAG variants beat MAL on long-context NIAH (97–98% vs 95–96%). However, the *2M-token* claim is aspirational: the paper shows up to 16K context in NIAH, not literally 2 million, so the scaling claim exceeds the demonstrated results [INFERRED]. Overall, the empirical tables back up the core claims (Titan > linear RNNs and Transformers on their tasks), though one should note Titan's benefits hinge on tasks with extreme memory demands.

# Seven-Day Reproduction Plan

A practical roadmap for implementing Titan from scratch (PyTorch) on one A100:

1. **Day 1: Project Setup and Basic Modules.**
   - *Task:* Create project structure: e.g. `memory.py`, `titans_models.py`, `train.py`, `data_utils.py`. Define a skeleton LMM module class. Include configuration/hyperparameter files.
   - *Validation:* Write tests that the LMM can take a key tensor $k$ and produce an output of correct shape. Ensure persistent-memory tokens are handled (e.g. as learnable `nn.Parameter`).
   - *Gotchas:* Be clear on shapes: the LMM maps key-dimension to value-dimension. Also decide how to implement convolutional layers (the paper uses 1×1 convs in MLP) versus plain linear MLP.

2. **Day 2: LMM Forward & Surprise Update.**
   - *Task:* Implement the **forward pass** of the LMM (e.g. a simple 2-layer MLP with ReLU or conv1x1 layers). Compute associative loss: project input tokens to $(k,v)$, run $v_{\rm pred} = M(k)$, and define $\ell = \tfrac12\|v_{\rm pred} - v\|^2$. Use `autograd` to compute $\nabla_M \ell$.
   - *Validation:* For a toy key-value pair, check that a gradient descent step on $M$ reduces the loss. E.g., feed one key/value, apply update $M \leftarrow M - \eta \nabla \ell$, and confirm $M(k)$ is closer to $v$.
   - *Gotchas:* PyTorch's `autograd.grad` returns grads w.r.t all parameters. You may want to accumulate and manually apply updates. Ensure to use `.detach()` for momentum buffers to avoid graph issues.

3. **Day 3: Surprise Momentum and Forgetting.**
   - *Task:* Add the **momentum surprise** and **gate** ($\alpha, \beta, \gamma$) to updates. Create buffers for past surprise $S_{t-1}$. After computing `grad`, update $S_t = (1-\beta)S_{t-1} + \beta(-\nabla \ell)$ and then update $M_t = (1-\gamma)M_{t-1} + \alpha S_{t-1} - \nabla \ell$.
   - *Validation:* Simulate a sequence of two or three steps and verify momentum accumulates: e.g. when feeding identical inputs, check that $\alpha S_{t-1}$ term makes learning "compound" surprise. Also test $\gamma=0$ vs $\gamma>0$ for clearing.
   - *Gotchas:* Choosing initial $S_0 = 0$ is typical. Ensure $\beta, \gamma$ can depend on input (the paper suggests data-dependent gating). For now use fixed scalars (tune later). Remember to use `no_grad` when updating M, and preserve `S_t` as a detached buffer.

4. **Day 4: Integrate with Transformer Core — MAC.**
   - *Task:* Implement the Memory-as-Context variant. Use a small Transformer block (or PyTorch `nn.TransformerEncoder`) as attention. Split input into chunks. For each chunk: (i) query LMM to get $h_i = M^*(\text{chunk})$, (ii) form $\tilde S_i = [P | h_i | S_i]$, (iii) run attention on $\tilde S_i$ to get output tokens $\hat S_i$, (iv) update LMM weights on all tokens of $S_i$ (as in steps 1–3), (v) combine $\hat S_i$ and $h_i$ by gating.
   - *Validation:* On a toy task (e.g. synthetic sequence where the answer depends on a token from far back), verify that adding the memory token $h_i$ improves recall versus no memory. Also check that when $\hat S_i$ is gated with $M^*(\hat S_i)$, the output dims match.
   - *Gotchas:* Chunking logic is error-prone: be careful with indexing if sequence isn't a multiple of chunk size. During attention, mask padding properly. Use `detach()` when retrieving from LMM so you don't train the memory during the attention pass itself (only update it separately).

5. **Day 5: Implement MAG and MAL Variants.**
   - *Task:* In `titans_models.py`, add classes for MAG and MAL. MAG: run sliding-window attention on input, run LMM on input (full sequence or prefixes), then gate as $Y \otimes M^*(x)$. MAL: apply LMM as a layer (i.e. $x' = M(x)$) before attention.
   - *Validation:* Compare outputs of all three models on a small fixed input. They should not crash and shapes should align. Write unit tests feeding random tensors to ensure no shape mismatches.
   - *Gotchas:* For MAG, ensure both branches see the same input tokens (one for LMM training, one for attention). The gating function $\otimes$ can be a learned elementwise weight (e.g. a sigmoid vector) as described. For MAL, confirm memory update is still happening (e.g. feed one token multiple times and see LMM weights evolve).

6. **Day 6: Training Pipeline & Small-scale Experiment.**
   - *Task:* Write a simple training loop (in `train.py`) to optimize a Titans model end-to-end on a small dataset (e.g. language modeling on a tiny text). The loop should run forward (as above) and backward on the outer loss (language modeling loss), while memory updates are done inside each forward pass.
   - *Validation:* Check that training doesn't blow up: loss should decrease. Run an ablation: disable memory updates (fix M) and confirm that perplexity is worse than with Titan's LMM enabled. This validates the memory is doing something useful.
   - *Gotchas:* Mixing inner-loop memory updates with outer-loop training can be tricky. You might need to detach M after each step or freeze certain components. Also track multiple optimizers if separating memory weights vs model weights.

7. **Day 7: Reproduce Key Results & Ablations.**
   - *Task:* Using either real or synthetic tasks similar to the paper's benchmarks (e.g. a toy "needle in haystack" dataset), run full experiments to compare Titan variants against a baseline. For instance, try a simple retrieval task where the answer token is far out of context, and verify MAC retains high accuracy at long distances. Also try ablations: remove momentum or weight-decay and see performance drop (as Table 5).
   - *Validation:* Check that (a) Titan outperforms a plain Transformer or linear-RNN on your task, (b) MAC beats MAG/MAL on extreme sequences, and (c) turning off momentum/decay worsens results. Confirm approximate agreement with at least qualitative trends from Tables 1/5.
   - *Gotchas:* Full-scale experiments may be slow on one GPU. Use small batch sizes or smaller models to iterate. Ensure random seeds are set so you can compare with baseline runs. Watch for numerical stability: the LMM gradients can be large if $\ell$ is large — you may need to clip or use small inner-loop lr.

By Day 7 the engineer should have a running Titans codebase, verified on simple tasks and qualitatively matching the paper's claims (e.g. higher long-range recall).

# Open Questions

1. **Memory Network Architecture:** The paper uses simple 2–3 layer MLPs (with 1×1 convs) for the LMM, but it does not explore more powerful architectures. What is the optimal architecture/depth for the memory module? Are there better choices (e.g. Transformer encoder, Hopfield layers) that improve memorization?

2. **Hyperparameter Tuning:** Key update hyperparameters (inner-loop learning rate $\eta$, momentum $\alpha$, gating function parameters, chunk size, etc.) are not fully specified. How sensitive is performance to these? For instance, how should one set the surprise momentum decay $\alpha_t$ or gate $\beta(\cdot)$ in practice?

3. **Persistent Memory Design:** The use of fixed "persistent" tokens is mentioned but underspecified. How many such tokens ($N_p$) are needed, and how should they be initialized? What do they learn, and how much do they contribute relative to LMM? Ablation showed some drop without them, but their optimal sizing is unclear.

4. **Stability and Forgetting Dynamics:** When is forgetting (weight decay) triggered? The paper gives a gate $\gamma$ but doesn't detail its learning rule. How does one prevent catastrophic forgetting or instability if $\gamma$ is mis-set? What mechanisms ensure the memory doesn't drift or collapse during long runs?

5. **Scalability and Efficiency:** Training the LMM requires extra gradient computations (inner-loop) every token. How does this affect training speed on large corpora? Are there optimizations (e.g. scan algorithms mentioned) that preserve speed? Empirical trade-offs (throughput vs context length) remain to be quantified on real hardware.

6. **Generalization Beyond Benchmarks:** The results are strong on needle-in-haystack and some reasoning tasks. But how does Titan fare on more diverse NLP tasks (e.g. dialogue, summarization) or with real-world streaming data? Does the memory ever overfit to spurious patterns at test time?

These questions would need empirical investigation before deploying Titans in production.

---

**Sources:**
- [(PDF) Titans: Learning to Memorize at Test Time](https://www.researchgate.net/publication/387671240_Titans_Learning_to_Memorize_at_Test_Time)
- [\[2501.00663\] Titans: Learning to Memorize at Test Time](https://ar5iv.labs.arxiv.org/html/2501.00663v1)
- [openreview.net](https://openreview.net/pdf/8cd62cb08869de77128e63a849345dea7da48b60.pdf)
