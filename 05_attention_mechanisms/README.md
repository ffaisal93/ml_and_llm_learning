# Attention: from a weighted lookup to efficient LLM decoding

Attention lets a token select information from other tokens. The many names become easier to remember when you ask **what changed and which cost or limitation that change addresses**.

Read through position handling for the mechanism and working code. Continue through cache sharing, long context and efficient execution to understand modern designs. The [final questions](#questions) are short answers for revision. [Position handling](#positions) and the [reusable attention class](#boilerplate) are on this page too. All numerical examples are illustrative.

## The route through this page

| Question driving the next step | Design choice |
|---|---|
| How can an output choose the useful input information? | [A weighted lookup: additive and dot-product attention.](#basics) |
| How can tokens read their own sequence or another one? | [Self-attention and cross-attention.](#sources) |
| How can one token make several different lookups? | [Multi-head attention.](#heads) |
| How do we prevent reading future answers? | [A causal mask, with correct padding and position handling.](#causal) |
| Why repeat old work while generating? | [KV caching.](#cache) |
| Why store separate keys and values for every query head? | [MQA and GQA; MLA takes a different compression route.](#kv-sharing) |
| How can we reduce the number of token pairs? | [Sliding windows, local/global and other sparse patterns.](#sparse) |
| How can exact dense attention avoid storing the score matrix? | [FlashAttention and online softmax.](#flash) |
| How can the past become a fixed-size running state? | [Kernel/linear attention, with a changed attention rule.](#linear) |
| How do concurrent requests use cache memory efficiently? | [Paged allocation and, separately, KV quantization.](#paging) |

These choices can combine. A model can use causal GQA with a sliding window, a suitable FlashAttention kernel and a paged cache. A causal mask, fewer KV heads and a better kernel solve different problems.

<a id="basics"></a>

## 1. Start with one weighted lookup

Imagine a decoder translating a sentence. To write the next word, it should consult different source words at different steps. A fixed vector summarizing the entire source can be a bottleneck. Attention replaces that single summary with a lookup that changes with the question being asked.

- A **query** $q$ says what the current position is looking for.
- A **key** $k_j$ describes what position $j$ can be matched on.
- A **value** $v_j$ contains the information copied into the result.

A score compares the query with each key. Softmax converts scores into nonnegative weights that sum to one. The output is a weighted sum of values:

$$
\alpha_j=\frac{\exp(s_j)}{\sum_m\exp(s_m)},\qquad
 o=\sum_j\alpha_jv_j.
$$

**Example:** scores $[1,0]$ give weights about $[0.731,0.269]$. With values $[10,0]$ and $[0,20]$, the result is $[7.31,5.38]$. Attention mixes available value vectors; it does not just return the largest-scoring token. Later projections, residuals and feed-forward layers perform further computation.

### Additive attention to scaled dot-product attention

An additive score can be $s_j=w^\top\tanh(W_q q+W_k k_j)$. A small learned network evaluates a query–key pair. This is associated with [Bahdanau-style sequence-to-sequence attention](https://arxiv.org/abs/1409.0473). Dot-product attention instead uses $s_j=q^\top k_j/\sqrt{d_h}$, making all pairwise scores easy to compute with a matrix multiplication.

The scale $\sqrt{d_h}$ has a statistical motivation. If query and key coordinates are independent, zero-mean and unit-variance, the unscaled dot product has variance $d_h$. Dividing by $\sqrt{d_h}$ keeps its variance near one. Otherwise larger dimensions can make softmax very peaked and gradients through it small. Learned activations need not satisfy those assumptions exactly; this is the motivation, not a universal proof of healthy gradients.

**A clear interview answer:** “Attention compares a query with keys, normalizes those scores, and uses the weights to combine values. Scaled dot-product attention makes that comparison efficient as a matrix multiplication. The square-root scaling controls score growth with head dimension.”

<a id="sources"></a>

## 2. Self-attention and cross-attention change where Q, K and V come from

For token representations $X$, learned projections give $Q=XW_Q$, $K=XW_K$ and $V=XW_V$. When all three come from the same sequence, it is **self-attention**. Each token constructs its own query and reads the sequence's keys and values.

In encoder–decoder **cross-attention**, decoder states provide $Q$ while encoded source states provide $K,V$. Query and source lengths need not match. A decoder writing three target words can attend to seven source words. Cross-attention does not mean reversing this direction: the sequence producing queries receives the output.

For one head, let $Q\in\mathbb R^{T_q\times d_h}$, $K\in\mathbb R^{T_k\times d_h}$ and $V\in\mathbb R^{T_k\times d_v}$. Then:

$$
S=\frac{QK^\top}{\sqrt{d_h}}\in\mathbb R^{T_q\times T_k},\qquad
A=\operatorname{softmax}_{\text{keys}}(S),\qquad O=AV\in\mathbb R^{T_q\times d_v}.
$$

Rows are queries; columns are keys. **Normalize over keys**, because each query distributes its weight over the information it can read. Value width $d_v$ can differ from key/query width $d_h$.

### A small, reusable reference implementation

This is deliberately ordinary dense attention, so the equation is visible in the code. It expects floating-point tensors shaped `[batch, heads, tokens, width]`. An optional boolean mask uses `True = allowed` and must broadcast to the score shape. The function rejects a query with no allowed key rather than inventing a softmax over an empty set. It has no dropout.

```python
import math
import torch
import torch.nn.functional as F


def attention(q, k, v, allowed=None):
    if k.shape[-2] == 0:
        raise ValueError("Attention needs at least one key")
    if q.shape[-1] != k.shape[-1] or k.shape[-2] != v.shape[-2]:
        raise ValueError("Query/key widths and key/value lengths must agree")
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    if allowed is not None:
        if allowed.dtype != torch.bool:
            raise ValueError("allowed must be a boolean keep mask")
        keep = torch.broadcast_to(allowed, scores.shape)
        if not keep.any(dim=-1).all():
            raise ValueError("Each query needs at least one allowed key")
        scores = scores.masked_fill(~keep, float("-inf"))
    weights = scores.softmax(dim=-1)  # Normalize over key positions.
    return weights @ v, weights


q = torch.tensor([[[[math.sqrt(2), 0.0]]]])
k = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])
v = torch.tensor([[[[10.0, 0.0], [0.0, 20.0]]]])
out, weights = attention(q, k, v)
print("Weights:", weights.flatten().tolist())
print("Output:", out.flatten().tolist())
assert torch.allclose(weights.sum(-1), torch.ones(1, 1, 1))
expected = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
assert torch.allclose(out, expected, atol=1e-6)
```

This reference materializes the score matrix. Production code usually calls a supported optimized kernel; an explanatory mask or Python loop is not evidence of a fast sparse implementation.

<a id="heads"></a>

## 3. Multi-head attention makes several lookups in parallel

A single attention head produces one distribution over source positions. Multiple heads give different learned query/key/value subspaces, allowing different mixtures. One head might favor a nearby syntactic relation while another retrieves an earlier entity. Those roles are learned behaviors, not labels assigned to heads in the architecture.

With model width $D$, $H_q$ query heads and $d_h=D/H_q$:

$$
\operatorname{head}_h=\operatorname{softmax}\left(\frac{Q_hK_h^\top}{\sqrt{d_h}}\right)V_h,
\qquad
Y=\operatorname{concat}(\operatorname{head}_1,\ldots,\operatorname{head}_{H_q})W_O.
$$

For ordinary MHA with $d_v=d_h$, split `[B,N,D]` into `[B,N,Hq,dh]`, transpose to `[B,Hq,N,dh]`, attend, transpose back, concatenate and apply $W_O$. If $D=128,H_q=4$, each head is width 32. Scores have shape `[B,4,N,N]`; the output returns to `[B,N,128]`.

Holding $D$ fixed, four standard dense projections $W_Q,W_K,W_V,W_O$ contain approximately $4D^2$ weights, excluding biases. More heads do not multiply that count by $H_q$ when their widths shrink accordingly. They do increase the number of attention maps, and changing head count can change expressivity, kernel behavior and quality. There is no theorem that more heads always help.

The configurable MHA/MQA/GQA module below is the reusable projection-and-reshape boilerplate. First understand the mask it needs.

<a id="causal"></a>

## 4. Causal attention stops a position from reading its future

In left-to-right language modeling, the representation at position $i$ predicts the next token. It may read positions $j\leq i$, including its own input token, but not the target token at $i+1$. With rows as queries and columns as keys, the allowed square mask is lower triangular:

| Query position | key 0 | key 1 | key 2 | key 3 |
|---|---:|---:|---:|---:|
| 0 | 1 | 0 | 0 | 0 |
| 1 | 1 | 1 | 0 | 0 |
| 2 | 1 | 1 | 1 | 0 |
| 3 | 1 | 1 | 1 | 1 |

Apply the mask **before softmax** by replacing blocked logits with $-\infty$. Their exponential becomes zero. Multiplying already-normalized weights by a zero/one mask without renormalizing is a different operation: the remaining weights no longer sum to one.

During teacher-forced training, all input positions are available in one tensor, but the causal mask restricts each position's dependencies. Targets are shifted by one. During one-token decoding, all cached keys are from the past/current token, so there are no future keys to block. Cached **multi-token chunks** still need a causal mask within the chunk.

### Boolean masks, padding and dropout: three practical traps

```python
import torch
import torch.nn.functional as F

torch.manual_seed(4)
batch, heads, length, width = 2, 2, 4, 8
q = torch.randn(batch, heads, length, width)
k = torch.randn_like(q)
v = torch.randn_like(q)
causal = torch.ones(length, length, dtype=torch.bool).tril()
valid_keys = torch.tensor([[True, True, True, True],
                           [True, True, False, False]])
allowed = causal[None, None, :, :] & valid_keys[:, None, None, :]

out = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, dropout_p=0.0)
v_changed = v.clone()
v_changed[1, :, 2:, :] = 10000  # Padded keys must not contribute.
out_changed = F.scaled_dot_product_attention(
    q, k, v_changed, attn_mask=allowed, dropout_p=0.0)
assert torch.allclose(out[1], out_changed[1], atol=1e-6)
print("Causal and padding masks preserve the expected output.")
```

For `torch.nn.functional.scaled_dot_product_attention` (**SDPA**), boolean `True` means **keep**. In `nn.MultiheadAttention` boolean attention/key-padding masks use `True` to **block**. Check the API instead of transferring one mask blindly. SDPA applies its supplied dropout probability; pass `0.0` during evaluation rather than assuming it reads a module's `.training` state. [SDPA documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html).

A key-padding mask prevents reading padded positions. It does not automatically zero padded **query** outputs or remove them from a loss. In the example those query rows can still produce outputs; discard or mask them under your batching/training contract. For a genuinely all-padded sequence, handle or reject it explicitly. Do not rely on softmax over all $-\infty$ behaving like a meaningful distribution.

### Cross-attention boilerplate with source padding

```python
import torch
from torch import nn

torch.manual_seed(2)
layer = nn.MultiheadAttention(16, 4, dropout=0.0, batch_first=True)
decoder_states = torch.randn(2, 3, 16)
encoder_states = torch.randn(2, 7, 16)
source_valid = torch.tensor([[1, 1, 1, 1, 1, 1, 1],
                             [1, 1, 1, 1, 0, 0, 0]], dtype=torch.bool)
output, _ = layer(decoder_states, encoder_states, encoder_states,
                  key_padding_mask=~source_valid, need_weights=False)
assert output.shape == (2, 3, 16)  # Output length follows queries, not keys.
print("Cross-attention output:", tuple(output.shape))
```

Ordinary encoder–decoder cross-attention can read the full encoded source. Do not apply a target causal triangle to source positions unless a streaming/task constraint requires it. Its projected source K/V can be computed once per decoder layer and reused while that source remains fixed; they can still be large if the source is long. A decoder-only model instead puts its prompt and generated tokens in one causal self-attention sequence. It does not need a separate cross-attention block to read that prompt.



<a id="positions"></a>

## 5. How does attention know where a token is?

### “Without position embeddings, does attention ignore order?”

For unrestricted self-attention with shared tokenwise projections and no position-dependent information, permuting the input tokens permutes the output tokens in the same way. This is **permutation equivariance**, not invariance: the outputs move with their corresponding inputs.

Let $P$ permute sequence rows. Since $Q'=PQ$, $K'=PK$ and $V'=PV$, the score matrix becomes $PQK^\top P^\top$. Rowwise softmax permutes consistently, giving

$$
\operatorname{Attention}(PX)=P\operatorname{Attention}(X).
$$

Consequently, a bare full-attention layer cannot distinguish “dog bites person” from its permutation by knowing which position came first. Token content still matters; sequence order was the missing signal. Shared positionwise feed-forward layers and residual connections preserve this property.

**The causal nuance:** a fixed lower-triangular mask breaks arbitrary permutation equivariance. Different positions have different accessible prefixes, and deeper layers can use the contextual representations built from those prefixes. It is therefore too strong to say that every causal transformer without explicit positions is order-blind. But the mask is not a complete substitute for an explicit position representation: in the first attention layer, a final query sees an unordered collection of earlier input representations. If all input vectors are identical, without a distinct boundary token or other positional signal, averaging identical values cannot reveal the prefix length.

**Say it aloud:** “Full self-attention without positions is permutation-equivariant. Causal connectivity introduces order-dependent structure, so the same statement does not apply unchanged to a causal stack. Explicit position methods give the model a more direct way to represent location and distance.”


The simplest explicit position method adds a learned or sinusoidal vector $p_i$ to each token embedding $x_i$. A learned table needs a policy for positions outside its trained range. Sinusoidal coordinates can be evaluated at new positions, but that alone does not establish long-context quality. RoPE instead rotates queries/keys; ALiBi changes attention logits. These are different ways to make location or distance affect the read.

### RoPE: absolute rotations produce a relative score relationship

A two-dimensional rotation is

$$
R(\alpha)=
\begin{bmatrix}\cos\alpha&-\sin\alpha\\\sin\alpha&\cos\alpha\end{bmatrix}.
$$

Rotate a query at position $m$ by $R(m\omega)$ and a key at position $n$ by $R(n\omega)$. Because $R(\alpha)^\top R(\eta)=R(\eta-\alpha)$,

$$
(R(m\omega)q)^\top(R(n\omega)k)=q^\top R((n-m)\omega)k.
$$

The rotation contribution to this dot product depends on the relative offset. RoPE applies this idea to coordinate pairs at multiple frequencies. Rotations preserve each vector's norm. This algebra does not say the whole trained model ignores absolute positions: the input content, masks, boundaries and prior contextual computation still matter. Nor does it guarantee good behavior at unseen distances. See [RoFormer](https://arxiv.org/abs/2104.09864).

### Runnable check: move both positions without changing their distance

```python
import torch

def rotate_pairs(x, positions, frequencies):
    """Adjacent coordinate pairs; x:[tokens, even_dim], positions:[tokens]."""
    if x.ndim != 2 or x.shape[-1] % 2:
        raise ValueError("Expected [tokens, even_dim]")
    if positions.shape != x.shape[:1] or frequencies.numel() != x.shape[-1] // 2:
        raise ValueError("Position/frequency dimensions do not match")
    angle = positions.to(dtype=x.dtype, device=x.device)[:, None] * frequencies.to(x)[None, :]
    even, odd = x[:, 0::2], x[:, 1::2]
    cosine, sine = angle.cos(), angle.sin()
    return torch.stack((even * cosine - odd * sine,
                        even * sine + odd * cosine), dim=-1).flatten(-2)

torch.manual_seed(4)
q = torch.randn(2, 4, dtype=torch.float64)
k = torch.randn(2, 4, dtype=torch.float64)
frequency = torch.tensor([1.0, 0.01], dtype=torch.float64)
m = torch.tensor([2, 5])
n = torch.tensor([0, 3])
q_rotated = rotate_pairs(q, m, frequency)
k_rotated = rotate_pairs(k, n, frequency)
score = (q_rotated * k_rotated).sum(-1)
shifted_score = (rotate_pairs(q, m + 17, frequency)
                 * rotate_pairs(k, n + 17, frequency)).sum(-1)
relative_score = (q * rotate_pairs(k, n - m, frequency)).sum(-1)
assert torch.allclose(score, shifted_score, atol=1e-10, rtol=1e-10)
assert torch.allclose(score, relative_score, atol=1e-10, rtol=1e-10)
assert torch.allclose(q.norm(dim=-1), q_rotated.norm(dim=-1))
print("RoPE relative-offset and norm checks passed")
```

This teaches adjacent-pair rotation, not a universal checkpoint layout. Implementations differ in pairing, frequency schedules, rotary dimensions and scaling. Cache reuse must preserve the intended position IDs; treating a cache slot number as the token's position can change scores after eviction.

### “Does ALiBi solve length extrapolation?”

For causal attention with allowed key positions $j\leq i$, an ALiBi-style score is

$$
s_{i,j}^{(h)}=\frac{q_i^\top k_j}{\sqrt{d_k}}-a_h(i-j),\qquad a_h>0.
$$

The head-specific slope penalizes distant keys. At slope 0.1, distance 10 adds −1 and distance 100 adds −10. It introduces a recency bias without a learned position table. The [ALiBi paper](https://arxiv.org/abs/2108.12409) demonstrates useful extrapolation in its tested settings; an equation defined at arbitrary length is not a guarantee of arbitrarily long retrieval or reasoning. Measure quality by length, distance and task.



<a id="complexity"></a>

## 6. What attention actually costs

Use $N$ for sequence length, $D$ for model width, $H_q$ for query heads and $d_h=D/H_q$. These are costs **per layer**, for one sequence unless batch size is shown.

| Operation | Standard equal-width MHA cost | Why |
|---|---|---|
| Q/K/V and output projections | $O(ND^2)$ | Tokenwise dense projections; head sharing reduces the K/V projection widths. |
| Full-sequence attention core | $O(N^2D)$ | $H_q$ heads score/aggregate token pairs of width $d_h$. |
| Naive score/probability storage | $O(H_qN^2)$ elements | One map per head; this is not the whole model's memory. |
| One-token cached attention core | $O(ND)$ | Only the new query is compared with the prefix. |
| One-token projections | $O(D^2)$ | Process the new hidden vector rather than every old token again. |

A causal triangle removes roughly half the pairs; it remains quadratic during full-sequence attention. Doubling sequence length roughly quadruples that pairwise work, but doubles a conventional KV cache. Doubling batch size multiplies both by two. At fixed $D$, changing the number of standard heads keeps the leading $N^2D$ core term while changing attention-map storage and implementation details.

**Put numbers on the score matrix:** $N=4096,H_q=32$, batch 1 and two-byte elements require $32\times4096^2\times2=1$ GiB for just one dense score-sized tensor. That excludes Q/K/V, gradients, model weights and other layers. An exact memory-efficient kernel can avoid storing that tensor; it does not erase all model memory.

Prefill often uses large efficient matrix multiplications; one-token decode often spends much of its time moving weights and KV data. These are common regimes, not laws independent of batch size and hardware. Batching, model size, quantization, context length and the kernel change the bottleneck. Profile prefill and decode separately.

The next two questions are therefore different: **can we avoid recomputing old states, and can we store fewer old values?** KV caching addresses the first; KV-head sharing and latent caching address the second.


<a id="cache"></a>

## 7. The KV cache: reuse the past without changing causality

### Prefill first, decode afterward

**Prefill** processes a known prompt. All prompt positions are available to the hardware at once, while a causal mask prevents each position attending to its future. Each layer saves the prompt's projected keys and values. **Decode** processes newly generated tokens, appending their K/V and attending over the old cache plus the current permitted positions.

Old tokens do not depend on future tokens in a causal decoder, so their layer states and K/V remain valid while the model, positions and prefix are unchanged. That is why reuse works. A cache from another prompt, changed weight version, incompatible position convention or different batch ordering is not interchangeable merely because its shape matches.

A cache saves repeated prefix computation. It does not make long-context attention constant-time: a new query still reads/attends to a growing history. With one new token, its attention score row grows with cached length. Grouping KV heads can reduce memory traffic, but actual latency depends on the kernel and serving workload. Training normally processes the full teacher-forced sequence in parallel rather than token-by-token inference caching.

**Why cache K/V rather than old queries?** At the next step, we need the new token's query to retrieve information from all available keys and values. Old queries were used to compute old outputs; the new output does not reuse those old query vectors. Keeping old queries would therefore consume memory without serving this ordinary causal decode calculation. Cross-attention has a related reuse opportunity: encoder/source K/V can remain fixed across decoder steps, while decoder queries change. That is a different cache scope from growing decoder self-attention.

### Calculate bytes, with every factor named

For $L$ layers, batch size $B$, cached length $T$ per sequence, $H_{kv}$ KV heads, head dimension $d_h$ and $b$ bytes per element:

$$
M_{KV}=2LBT H_{kv}d_hb\quad\text{bytes}.
$$

The 2 is K **and** V. It is not an extra two-byte multiplier; BF16/FP16 have $b=2$ already. This formula assumes equal key/value dimensions, uniform lengths, and no KV sharing across sequences. For unequal lengths, replace $BT$ by $\sum_jT_j$. It excludes weights, activations, allocator rounding, quantization metadata, tensor-parallel layout and temporary workspace. GPU-local storage depends on actual sharding or replication.

For $L=32$, $B=1$, $T=8192$, $H_q=32$, $d_h=128$, and $b=2$:

| Cache architecture | $H_{kv}$ | KV bytes | Binary units |
|---|---:|---:|---:|
| MHA | 32 | 4,294,967,296 | 4 GiB |
| GQA | 8 | 1,073,741,824 | 1 GiB |
| MQA | 1 | 134,217,728 | 128 MiB |

These ratios concern cache capacity under these assumptions, not guaranteed speedups or equal quality. Eight such independent GQA sequences require 8 GiB of cache before other memory. A model fitting its weights in GPU memory can therefore still fail when concurrency or context length rises.



<a id="kv-sharing"></a>

## 8. Share K/V across query heads: MHA, MQA and GQA


During generation, old keys and values are reused. We can retain many query heads while reducing how many distinct KV heads we store:

| Mechanism | Query heads | KV heads | Who shares keys and values? |
|---|---:|---:|---|
| Multi-head attention, MHA | $H_q$ | $H_q$ | Each query head has its own pair. |
| Multi-query attention, MQA | $H_q$ | 1 | Every query head uses the same pair. |
| Grouped-query attention, GQA | $H_q$ | $H_{kv}$ | A group of $H_q/H_{kv}$ query heads shares one pair. |

Require $H_q$ divisible by $H_{kv}$ for this equal-group implementation. The query heads still have different queries, so sharing keys does not force their attention weights to match. MQA and GQA are architectural restrictions, not a lossless compression you can apply to arbitrary trained MHA weights without changing the model. Conversion/uptraining and quality need evaluation; the [GQA paper](https://arxiv.org/abs/2305.13245) studies such a recipe.

For $D=4096$, $H_q=32$ and $d_h=128$, MHA's K projection has output width 4096. GQA with eight KV heads uses width 1024; MQA uses 128. V shrinks similarly, while Q and the combined query-head output retain width 4096. This reduces KV projection/storage work. It does not divide the number of query-head attention distributions by four or 32.



<a id="boilerplate"></a>

## 9. One PyTorch class for full causal attention and cached chunks

This class changes only $H_{kv}$ to represent MHA, GQA or MQA. A cache contains **unexpanded** K/V with shape $[B,H_{kv},T_{past},d_h]$. The explicit head expansion is for readable teaching code; it allocates temporary repeated tensors and does **not** demonstrate an optimized GQA kernel or its peak-memory advantage.

There is no position encoding, padding support or dropout here. Add a position scheme consistently before comparing a real decoder: RoPE uses the new tokens' absolute position offsets, with previously rotated keys retained in cache. Position handling and causality solve different problems. The class returns `(output, cache)`; request a cache with `use_cache=True`.

```python
import torch
from torch import nn
from torch.nn import functional as F


class SelfAttention(nn.Module):
    """Causal MHA/GQA/MQA; no position encoding, padding or dropout."""

    def __init__(self, dmodel, hq, hkv):
        super().__init__()
        if min(dmodel, hq, hkv) <= 0 or dmodel % hq or hq % hkv:
            raise ValueError("Require dmodel divisible by hq, and hq by hkv")
        self.hq, self.hkv, self.dh = hq, hkv, dmodel // hq
        self.q = nn.Linear(dmodel, hq * self.dh, bias=False)
        self.k = nn.Linear(dmodel, hkv * self.dh, bias=False)
        self.v = nn.Linear(dmodel, hkv * self.dh, bias=False)
        self.out = nn.Linear(hq * self.dh, dmodel, bias=False)

    def forward(self, x, cache=None, use_cache=False):
        batch, length, _ = x.shape
        if length == 0:
            raise ValueError("Each chunk must contain at least one token")

        def split(projection, heads):
            return projection(x).reshape(batch, length, heads, self.dh).transpose(1, 2)

        q = split(self.q, self.hq)
        k, v = split(self.k, self.hkv), split(self.v, self.hkv)
        past = 0
        if cache is not None:
            old_k, old_v = cache
            if (old_k.ndim != 4 or old_k.shape != old_v.shape
                    or old_k.shape[:2] != (batch, self.hkv)
                    or old_k.shape[-1] != self.dh):
                raise ValueError("Cache must be two [batch,hkv,past,dh] tensors")
            past = old_k.shape[2]
            k = torch.cat((old_k, k), dim=2)
            v = torch.cat((old_v, v), dim=2)
        new_cache = (k, v) if use_cache else None  # Stored with hkv, not hq.

        groups = self.hq // self.hkv
        # Teaching expansion: these temporary tensors are not a fused GQA kernel.
        k_heads = k.repeat_interleave(groups, dim=1)
        v_heads = v.repeat_interleave(groups, dim=1)
        query_positions = past + torch.arange(length, device=x.device)
        key_positions = torch.arange(k.shape[2], device=x.device)
        allow = key_positions[None, :] <= query_positions[:, None]
        y = F.scaled_dot_product_attention(
            q, k_heads, v_heads, attn_mask=allow,
            dropout_p=0.0, is_causal=False,
        )
        y = y.transpose(1, 2).contiguous().reshape(batch, length, -1)
        return self.out(y), new_cache


torch.manual_seed(5)
x = torch.randn(2, 7, 16, dtype=torch.float64)
for hkv in (4, 2, 1):  # MHA, GQA, MQA with four query heads.
    layer = SelfAttention(dmodel=16, hq=4, hkv=hkv).double()
    with torch.no_grad():
        full, _ = layer(x)
        cache, pieces = None, []
        for start in range(0, x.shape[1], 2):
            piece, cache = layer(x[:, start:start + 2], cache, use_cache=True)
            pieces.append(piece)
        chunked = torch.cat(pieces, dim=1)
        torch.testing.assert_close(full, chunked, atol=1e-10, rtol=1e-10)
        assert cache[0].shape == (2, hkv, 7, 4)
print("MHA, GQA and MQA agree between full and cached-chunk execution.")
```

### Why the mask needs the old length

Suppose three tokens are cached and a two-token chunk arrives. Query positions are 3 and 4; key positions are 0 through 4. The allowed mask is

$$
\begin{bmatrix}
1&1&1&1&0\\
1&1&1&1&1
\end{bmatrix}.
$$

The first new token sees the whole old prefix and itself, but not the second new token. Using a plain top-left two-by-five triangular mask would allow only key 0 in its first row. That is a different computation. This implementation therefore passes its offset-aware Boolean mask with `is_causal=False`; `True` means **allowed** in functional SDPA. Other APIs may use different Boolean conventions. See [PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html).

The same rule handles an entire sequence ($T_{past}=0$), one-token decode and longer chunks. Inference should use `torch.no_grad()` or inference mode so caches do not retain training graphs. The code does not detach automatically: retaining the graph lets a correctness check compare full-sequence gradients with cached-chunk gradients. Production inference also avoids repeated `torch.cat` copying using a managed/preallocated cache.

**Check what matters:** with identical weights and inputs, concatenate cached outputs and compare them with one full causal forward pass. Test both one-token and two-token chunks, including an uneven last chunk, for every KV-head configuration. Compare against an explicit score → mask → softmax → value reference. Check input and parameter gradients when graphs are retained. Perturbing the last input must not change earlier outputs. Matching just output shapes would miss the offset-mask bug.

**Toy diagnosis:** full-sequence output looks right, but chunked output changes after adding a cache → inspect absolute query/key positions and the allow mask → correct the offset → compare every output and gradient against full-sequence attention. If position encoding is added, test those offsets too.



<a id="mla"></a>

## 10. MLA: cache a joint latent rather than full keys and values

MLA uses one joint KV latent $c_t=W_Dh_t$ of width $d_c$. Content keys/values are projected from it. For a content key $k_t=W_{UK}c_t$, reassociation gives $q^Tk_t=(W_{UK}^Tq)^Tc_t$. Value up-projection can likewise move after latent aggregation and combine with output projection. Efficient decoding need not reconstruct/store every full historical K/V tensor.

Naively applying position-dependent RoPE to the content keys obstructs this fixed weight absorption. DeepSeek-V2 instead uses a decoupled rotary-key component of width $d_R$, shared across heads, alongside the content latent. Its stored cache is approximately

$$
M_{MLA}=LBT(d_c+d_R)b,
$$

not $2LBTd_cb$: the latent jointly supplies K and V. With $d_c=512$ and $d_R=64$, that is 576 stored elements per token/layer, compared with 8192 for MHA with 32 heads of width 128. Query-side latents need not persist for past tokens.

This arithmetic is not an equal-quality comparison or universal speedup. MLA changes parameterization and compute layout; kernel implementation matters. See [DeepSeek-V2, Section 2.1](https://arxiv.org/html/2405.04434v5#S2.SS1).



<a id="sparse"></a>

## 11. If pairwise arithmetic is the bottleneck, change the connectivity

### Sliding-window attention: local edges, longer paths

Define a causal window of width $W$ **including the current position**. Query $i$ may read positions $\max(0,i-W+1),\ldots,i$. The **per-head** attention-core cost becomes $O(NW(d_h+d_v))$; sum over query heads for the layer. With a suitable streaming implementation, purely local layers can evict keys and values that no future query will need. Full-attention layers or additional retrieval/global mechanisms have separate storage requirements.

One layer reaches back $W-1$ positions. With $L$ consecutive layers of the same window, no dilation and no other cross-position links, position $i$ can depend on original input positions as far back as $i-L(W-1)$. The maximum span including the current token is:

$$
R_L=1+L(W-1),
$$

bounded by the actual available prefix. For $W=4,L=3$, it is 10 tokens: layer one reaches back 3, layer two 6, layer three 9. If someone defines $W$ as the number of *previous* tokens excluding self, the corresponding span is $1+LW$. Agree on the convention before quoting a formula.

This is a graph-reachability statement, not a guarantee of reliable recall. A fact traveling through several intermediate representations may be lost. Evaluate distant retrieval, multi-hop reasoning and realistic long documents rather than assuming a large theoretical receptive field means full-attention quality.

### Global tokens are relays, with causal constraints

In a bidirectional local-global graph, a designated global position can read the document, while ordinary positions can read the global position. Information from input position $a$ can reach the global position at layer one and position $b$ at layer two: **two attention edges across two layers**, not instant same-layer write-and-read. Layer outputs are computed from the previous layer's representations.

An autoregressive model cannot reuse an unrestricted bidirectional global token. If its representation already contains future text, reading it leaks that future even when the final read edge appears causal. Every edge and every cached summary must obey the generation order. A fixed global token at the beginning of a causal sequence cannot aggregate tokens that arrive later. A later relay can summarize only its own prefix, and only later queries may read that summary.

### Longformer, BigBird and Reformer solve different graph problems

[Longformer](https://arxiv.org/abs/2004.05150) combines a local window with task-chosen global positions. [BigBird](https://arxiv.org/abs/2007.14062) combines local, global and random connections. Their connectivity can make distant communication cheaper than a pure local chain. Expressiveness results under a paper's assumptions do not promise that every sparse checkpoint matches every dense checkpoint.

For window degree $w$, $g$ global positions and random degree $r$, an edge-count estimate for these local/global/random patterns is $O(N(w+g+r))$, including the $O(Ng)$ global-query work. For **one head**, multiply by the appropriate widths for arithmetic: $O(N(w+g+r)(d_h+d_v))$; sum over query heads for the layer. This is linear in sequence length only when those degrees stay bounded. Longformer is not intrinsically $O(N\sqrt N)$; choosing $w$ or $g$ proportional to $\sqrt N$ would produce that different scaling.

[Reformer](https://arxiv.org/abs/2001.04451) instead uses locality-sensitive hashing to group similar query/key representations and restrict comparisons to candidates in sorted hash neighborhoods. Its familiar $O(N\log N)$ description assumes controlled bucket/chunk sizes and a fixed number of hash rounds, with sorting included. Growing candidate sets or hash rounds changes the accounting. Reformer also uses reversible layers to address activation storage; that is a separate contribution from its attention graph.

Strided and dilated patterns offer other long-range edges. Uniform spacing and offsets $1,2,4,8,\ldots$ are different patterns: the latter gives increasingly long hops but leaves gaps. Account for the actual number of permitted edges, and use a supported block layout when GPU efficiency requires it.

**Why fewer edges might still run slower:** irregular gathers, sorting, padding, low occupancy and small matrix multiplies can outweigh saved arithmetic. Block structure and a supporting kernel can help. Conversely, dense kernels are not universally the best choice: a large supported windowed/block-sparse workload can benefit substantially. Benchmark the actual shape and hardware, and measure quality at the same task budget. Flash-style tiling and a supported sparse pattern can be combined.



<a id="flash"></a>

## 12. FlashAttention: compute the same dense read with less memory traffic

The naive implementation also writes an $N\times N$ score or probability matrix to device memory. **That storage is an implementation choice, not a mathematical requirement of softmax.** You can compute the same weighted average incrementally. The [FlashAttention paper](https://arxiv.org/abs/2205.14135) turns that observation into an IO-aware tiled GPU algorithm: keep small working blocks in fast on-chip memory and avoid repeatedly materializing large intermediates in high-bandwidth memory.

### Online softmax: the three things you must remember

Consider one query row. For scores seen so far, maintain a maximum $m$, a rescaled denominator $\ell$, and a rescaled weighted-value numerator $\mathbf u$:

$$
\ell=\sum_j e^{s_j-m},\qquad
\mathbf u=\sum_j e^{s_j-m}\mathbf v_j.
$$

When the next block $B$ arrives, set:

$$
m'=\max\left(m,\max_{j\in B}s_j\right),
$$

$$
\ell'=e^{m-m'}\ell+\sum_{j\in B}e^{s_j-m'},
\qquad
\mathbf u'=e^{m-m'}\mathbf u+
\sum_{j\in B}e^{s_j-m'}\mathbf v_j.
$$

Return $\mathbf o=\mathbf u/\ell$. If the maximum increases, rescale the old accumulators to the new coordinate system; otherwise you would mix incompatible exponent scales. Initialize from the first nonempty allowed block, or handle the empty state explicitly. A fully masked block contributes nothing; do not blindly evaluate $-\infty-(-\infty)$.

**With numbers:** scores 0 and $\log 2$ have unnormalized weights 1 and 2. With scalar values 10 and 40, the output is $(10+80)/3=30$. After the first item, $m=0,\ell=1,u=10$. After the second, $m'=\log2,\ell'=0.5+1=1.5,u'=5+40=45$, so the output is still 30.

FlashAttention applies this merge across tiles and recomputes selected intermediates in backward rather than storing every probability. It preserves dense softmax attention in real arithmetic; floating-point operation order can produce small numerical differences. It does **not** make the attention core linear-time: dense pairwise arithmetic remains quadratic in $N$. Its attention-related working storage avoids the quadratic matrix, while Q/K/V, outputs, saved statistics and the rest of the network still use memory. Hardware, shapes, dtype and backward requirements determine the actual speedup.

**Say it aloud:** “FlashAttention changes how exact attention is computed. Sparse attention changes which pairs exist. Linear attention changes or approximates the similarity rule. Those are three different interventions.”



<a id="linear"></a>

## 13. If you want fixed-size history, change the mathematical summary

### Kernel attention: what is actually reassociated?

Ordinary softmax uses weights proportional to $\exp(q_i^\top k_j/\sqrt{d_h})$. You cannot turn that operation into $Q(K^\top V)$ by associativity alone: the exponential/normalization is between the products. Instead choose or approximate a similarity of the form:

$$
\kappa(q,k)=\phi(q)^\top\phi(k),\qquad
\phi:\mathbb R^{d_h}\rightarrow\mathbb R^{d_\phi}.
$$

Use nonnegative features and a suitable nonzero denominator to obtain normalized weights. For noncausal attention:

$$
S=\phi(K)^\top V\in\mathbb R^{d_\phi\times d_v},
\quad z=\sum_j\phi(k_j),
\quad o_i=\frac{\phi(q_i)^\top S}{\phi(q_i)^\top z}.
$$

The state width is $d_\phi\times d_v$, **not automatically model-width squared**. Excluding feature-map generation, the leading arithmetic is $O(Nd_\phi d_v)$, plus normalization. For fixed widths this is linear in $N$; increasing feature count to improve approximation changes the constant and may change scaling assumptions.

### Causal recurrence and an explicit check

Include the current token by updating before querying:

$$
S_t=S_{t-1}+\phi(k_t)v_t^\top,
\quad z_t=z_{t-1}+\phi(k_t),
\quad o_t=\frac{\phi(q_t)^\top S_t}{\phi(q_t)^\top z_t}.
$$

Here $S_0,z_0$ are zero before any tokens. To exclude self, query before the update and handle the empty prefix separately. The [Linear Transformer paper](https://arxiv.org/abs/2006.16236) develops this recurrent connection. Below, a short loop equals an explicitly constructed causal **kernel** attention matrix. It is not compared to softmax because it computes a different kernel.

```python
import torch
import torch.nn.functional as F

torch.manual_seed(3)
q = torch.randn(6, 4, dtype=torch.float64)
k = torch.randn(6, 4, dtype=torch.float64)
v = torch.randn(6, 3, dtype=torch.float64)
qf, kf = F.elu(q) + 1, F.elu(k) + 1
eps = 1e-12

# Recurrent causal kernel attention; self is included.
state = torch.zeros(4, 3, dtype=q.dtype)
normalizer = torch.zeros(4, dtype=q.dtype)
outputs = []
for t in range(q.shape[0]):
    state = state + torch.outer(kf[t], v[t])
    normalizer = normalizer + kf[t]
    denominator = (qf[t] @ normalizer).clamp_min(eps)
    outputs.append((qf[t] @ state) / denominator)
recurrent = torch.stack(outputs)

# The same kernel, materialized only to verify the recurrence.
weights = qf @ kf.T
allowed = torch.ones(6, 6, dtype=torch.bool).tril()
weights = weights.masked_fill(~allowed, 0)
dense_kernel = (weights @ v) / weights.sum(-1, keepdim=True).clamp_min(eps)
assert torch.allclose(recurrent, dense_kernel, atol=1e-10, rtol=1e-10)
assert torch.allclose(recurrent[0], v[0])  # Only self is visible initially.
print("Causal recurrent and explicit kernel attention agree.")
```

The loop's inference state is independent of prefix length. That does not make training activation memory constant: naive autograd retains intermediate states, and efficient backward/parallel scans need their own implementation. A sequential Python loop is a correctness reference, not a fast GPU kernel. Tiny denominators and long accumulation can cause numerical problems; the clamp here is an explicit stabilization choice.

### Different kernels and recurrent families are not interchangeable

`ELU(x)+1` supplies positive features in this toy; it does not exactly reproduce the exponential dot-product kernel. [Performer](https://arxiv.org/abs/2009.14794) uses FAVOR+, including positive orthogonal random features, to approximate softmax attention. Calling it ordinary random Fourier features obscures an important construction. Finite features introduce approximation error; even an unbiased kernel estimate would not automatically make the normalized ratio unbiased.

[RetNet](https://arxiv.org/abs/2307.08621) adds a retention formulation with decay and parallel/recurrent/chunkwise modes. [RWKV](https://arxiv.org/abs/2305.13048) uses recurrent weighted-key-value mechanisms with its own parameterization. State-space models such as [Mamba](https://arxiv.org/abs/2312.00752) use state transitions and selective dynamics; they are not all the normalized positive-kernel formula above. These families share an interest in efficient history compression, but that is not an identity of their equations.

There is also a precise connection for specified subclasses: structured state-space recurrences can be expressed as structured sequence-mixing matrices and evaluated in recurrent or attention-like forms. [Structured State Space Duality / Mamba-2](https://arxiv.org/abs/2405.21060) develops this connection. It does not identify every SSM with the normalized positive-kernel equation above.

Fixed-size state trades explicit historical addressability for a compressed representation. How much that affects exact retrieval, in-context learning or long-range reasoning depends on architecture, state width, training and workload. Hybrid architectures can interleave recurrent/local blocks with full-attention blocks, paying selective cache and pairwise costs where useful. State the actual mixture when calculating complexity: a fixed fraction of full-attention layers still contributes quadratic prefill work in sequence length.

### A practical interview decision: which change would you make first?

Suppose a model fails to fit a long training sequence because the naive attention probabilities consume most of memory. First try an appropriate exact memory-efficient kernel: it addresses storage without requiring a different connectivity or kernel learned during training. If the run then fits but remains dominated by quadratic attention arithmetic, changing the graph or replacing the mechanism becomes a different experiment, with a quality evaluation and possibly retraining.

For a stream that never ends, ask what history must remain directly retrievable. A local-window model can retain recent exact key/value entries while losing old direct access. A recurrent model retains a fixed-size summary whose contents depend on its update rule. A full-attention model retains growing explicit key/value state. These are different product behaviors, even if all three currently answer the short test prompt correctly.

| Change | What it saves | What you must validate |
|---|---|---|
| Exact tiled softmax | Attention intermediates and memory traffic | Numerical tolerances, supported masks, real kernel dispatch and throughput. |
| Local/global/random connectivity | Number of scored token pairs | Reachability, causal information flow, distant retrieval and kernel efficiency. |
| Kernel/recurrent summary | Pairwise work and growing explicit history state | Feature/state capacity, stability, recall and training cost. |
| Hybrid layers | A chosen mixture of the above costs | Whole-model quality and total cost, including remaining full layers. |

**A useful debugging answer:** “I would separate a correctness test from a speed test. First compare a small implementation against its intended reference: Flash-style output against dense softmax, sparse output against dense attention with the same sparse mask, or a recurrent kernel against an explicit kernel matrix. Then check causal leakage by changing future inputs and verifying earlier outputs stay fixed. Only after that would I benchmark latency and peak memory with realistic lengths, batches and precision. A fast implementation of the wrong attention rule is not an optimization.”


<a id="paging"></a>

## 14. PagedAttention: change placement, not which tokens attend

A growing contiguous cache can waste reserved space or become hard to allocate. PagedAttention organizes KV storage in fixed-size blocks and uses a block table to map logical token blocks to physical storage. The attention kernel reads through that mapping; the causal attention rule is unchanged.

With block size $P$ tokens, one unshared length-$T$ sequence needs $\lceil T/P\rceil$ blocks and wastes $P\lceil T/P\rceil-T$ slots in its last block. At $T=33,P=16$, three blocks provide 48 slots, leaving 15 unused. Paging reduces allocation/fragmentation problems; it does not literally eliminate all overhead.

Compatible identical prefixes can share physical blocks. A branch that writes a shared block requires copy-on-write or another safe ownership scheme. Different continuations still need their own state. **KV quantization** instead reduces bytes per stored value, with scales/metadata and possible numerical effects. Paging and quantization address different factors and can be combined. Neither alone reduces dense attention's logical quadratic interaction count during full-sequence attention. See the [PagedAttention paper](https://arxiv.org/abs/2309.06180).

A long-context OOM therefore needs a specific diagnosis: too many KV elements, bytes per element, unused allocation, temporary expansion or unrelated model memory? Choose head sharing/latent caching, quantization, paging or kernel changes according to the measured cause, then recheck quality and throughput.


<a id="interpretability"></a>

## 15. What attention maps can—and cannot—tell you

### “What is an induction head?”

Consider `[A][B] ... [A]`: a model may predict B by locating the earlier occurrence of A and copying what followed it. In a studied two-head circuit, an earlier previous-token head writes information about A into the representation at B. A later induction head at the second A matches that information at B and reads B's value. Matching A is not the same as attending to A: the useful destination is the token after the earlier match.

[Induction-head research](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) gives evidence for this mechanism in studied models. It does not establish that every model has exactly this circuit or that all in-context learning is copying. Test a mechanism with controlled repeated-token examples and interventions, not a suggestive heatmap alone.

A large attention weight is only one coefficient in a value mixture. Value vectors, output projections, residual paths and later layers determine its eventual effect. A low-weight value with a large relevant contribution can matter; a high-weight value can contribute little. The [attention/explanation study](https://aclanthology.org/N19-1357/) illustrates why weights alone should not be treated as a causal explanation. Ablation and activation patching provide stronger evidence, although interventions can themselves move activations off distribution. Head-pruning results are model/task-specific, not proof that an arbitrary head is disposable.

### “Why does the first token receive so much attention?”

An **attention sink** is a position, often near the beginning, that attracts substantial attention even when its text is not semantically important. Softmax must distribute total weight one; learned computation may use a stable position as a place to allocate mass. This is a useful hypothesis, not proof that every first-token head has the same role.

[StreamingLLM](https://arxiv.org/abs/2309.17453) shows that retaining initial tokens can stabilize window-based streaming in studied models. A sink is not a global memory of evicted content. In a causal model, an initial token cannot attend to later text and retroactively store it.

**A useful cache-eviction experiment:** compare (a) recent $W$ tokens, (b) initial $s$ tokens plus recent $W-s$, and (c) another matched-budget retention rule. Keep model, cache budget, positional convention and scored text fixed. Measure teacher-forced loss on the same targets to avoid conflating eviction effects with diverging generated text; also test generation and retrieval. Include warmup and results around eviction boundaries. Recovery of local language-modeling stability does not demonstrate access to an old fact whose KV entries were discarded.


<a id="choices"></a>

## 16. Put the choices together

For dense softmax attention, first distinguish **the operation**, **its graph**, **its stored state** and **its implementation**. That makes a design discussion concrete:

| What you observe | Plausible change | What the change cannot promise |
|---|---|---|
| Training runs out of memory on dense attention maps | A supported memory-efficient SDPA/FlashAttention kernel | It does not remove quadratic dense pairwise arithmetic. |
| Decode cache dominates memory | Fewer KV heads, a trained latent-cache architecture, or validated KV quantization | These are not interchangeable lossless switches on an arbitrary checkpoint. |
| Variable request lengths waste allocated cache | Paged allocation and prefix sharing where compatible | Paging does not reduce the number of useful KV values per unshared token. |
| Very long contexts make dense attention arithmetic too expensive | A supported sparse/window graph or a changed recurrent/kernel architecture | Fewer pairs or fixed state can change retrieval quality and require training changes. |
| Streaming must use bounded history memory | A window/sink policy or fixed-state architecture, according to the model | Keeping initial sink tokens does not retain all evicted facts. |
| Full-sequence and cached outputs disagree | Inspect positions, causal offsets, cache ownership and precision first | A faster kernel cannot fix a different input history or wrong mask. |

**A concrete example:** a decoder uses 32 query heads and eight KV heads, causal attention, RoPE and a supported sliding window. GQA reduces stored KV heads; the window limits directly retained positions; RoPE changes positional scores; a fused kernel implements the permitted attention efficiently; paging manages the cache's physical blocks. Each choice has a distinct job. If some layers instead use full attention, include their growing cache and quadratic prefill work in whole-model estimates.

An SDPA API call can dispatch to different backends depending on device, dtype, dimensions and mask. Calling SDPA on CPU verifies functionality; it is not a benchmark showing that a FlashAttention GPU kernel ran. Compare correctness first, then measure synchronized/warmed GPU timings and peak memory under realistic batches, prompt lengths and generated lengths. Report numerical tolerance and quality alongside throughput.

<a id="questions"></a>

## 17. Questions to answer without reopening another page

**Why have separate keys and values?** A key controls whether a position matches; its value controls what information it contributes. Separate projections let the model learn those roles independently. Sharing a KV head across query heads does not make all those query heads ask the same question.

**Why not cache Q as well?** A new output needs the new query against previous K/V. The old queries were used for old outputs and are not needed for that new lookup.

**Does causal attention reduce training to linear time?** No. It restricts the dense square to a triangle: still quadratic pair count. Its benefit is preventing future leakage while computing all teacher-forced positions in parallel.

**Can I implement sparse attention by masking a full score matrix?** That checks the intended pattern, but still forms the dense matrix. Obtain computational savings with a kernel/data layout that skips blocked pairs.

**Is MQA always worse, and is GQA with eight KV heads always best?** Neither is a universal quality rule. Compare trained checkpoints and serving kernels on your tasks. At fixed $H_q,d_h$, fewer KV heads reduce cache elements; the accuracy and latency consequences need measurement.

**Can MQA use less cache than MLA?** Yes, depending on dimensions. MQA uses $2d_h$ elements per token/layer in the equal-width case; the cited MLA design uses roughly $d_c+d_R$. Compare actual dimensions, not a fixed leaderboard of names. Quality comparisons also need controlled training/evaluation.

**Does a 100K-token context mean a model can retrieve any fact from it?** No. The permitted positional range, graph reachability and reliable task performance are different things. Test retrieval by distance, distractors, multi-hop requirements and context length.

**Does FlashAttention approximate softmax?** It computes the same operator by tiling and online normalization, with ordinary floating-point differences. Performer approximates a kernel using features; a local window deliberately removes attention edges. Name which change is being made.

**Is the attention scale a generation temperature?** Both rescale logits, but attention logits choose among key positions; generation logits choose among vocabulary tokens. Changing one does not equal changing the other.

**What should a cache correctness test compare?** Full causal output against concatenated one-token and multi-token cached outputs under identical weights, positions and inputs. Check every KV-head configuration, future isolation, and gradients where applicable—not only shapes.

**What if masks produce NaNs?** Inspect empty/all-blocked query rows, non-finite scores, mixed-precision ranges and mask semantics. A finite large negative constant can hide an invalid row rather than fix it. Handle padded queries and empty sequences explicitly.

**Why can an attention head be removable?** Its contribution might be redundant, distributed or unimportant for the tested task; other pathways may compensate. Test individual and joint interventions. One harmless ablation does not establish that the head never matters.

**Do sink tokens solve the local window's long-range problem?** They can stabilize some eviction schemes, but a causal initial token cannot collect later facts. Evaluate sink retention and remote factual retrieval separately.

**Which original papers/examples should I recognize?** [Transformer/MHA](https://arxiv.org/abs/1706.03762), [MQA](https://arxiv.org/abs/1911.02150), [GQA](https://arxiv.org/abs/2305.13245), and [DeepSeek-V2/MLA](https://arxiv.org/abs/2405.04434). Llama 2 **70B** is a historical example with 64 query heads and eight KV heads; do not generalize that configuration to every Llama 2 model. The original Mistral 7B used a 4096-token window; do not assume every later model carrying that name uses the same pattern. Consult the actual checkpoint configuration. [Llama 2](https://arxiv.org/abs/2307.09288), [Mistral 7B](https://arxiv.org/abs/2310.06825).

<a id="practice"></a>

## 18. A short practice routine

Explain one lookup with the two-value numerical example. Then write causal attention from memory, checking the softmax axis and the diagonal. Next explain the full-sequence versus cached-chunk mask with three old tokens and two new ones. Calculate the MHA/GQA/MQA cache table with units.

Finally, answer this design question: **“We doubled the context and ran out of memory. What would you inspect?”** Separate weights, dense score/activation memory, persistent KV state, allocator waste and temporary tensors. Choose an intervention addressing the measured cause. Check that outputs remain correct under the intended attention rule before claiming a speedup.

The progression to remember is: **weighted lookup → learned heads and legal positions → reuse K/V → reduce stored K/V → change the connectivity or summary when necessary → implement and allocate efficiently**. You should be able to explain what each step changes without relying on a model name.
