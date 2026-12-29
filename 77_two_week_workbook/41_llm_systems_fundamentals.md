# LLM systems fundamentals: follow one token from math to serving

An interviewer asks, “Why do we cache keys and values?” A useful answer explains which computation would otherwise repeat. The next questions—how the cache grows, which matrix multiplications remain, and why decoding can be slow despite doing fewer FLOPs—then follow from the same picture.

This chapter builds that picture. Read sections 1–5 to understand the computation, 6–9 to estimate its cost, and 10–14 to explain serving decisions. The final section is a practice interview with answers. All hardware numbers below are illustrative assumptions, not benchmark results.

## 1. Start with the job: predict one more token

Suppose the prompt is `The capital of France is`. A tokenizer turns it into token IDs. An embedding lookup turns each ID into a vector. A stack of transformer layers updates those vectors using the preceding context. A final normalization and vocabulary projection produce logits: one score per possible next token. Softmax converts those scores into probabilities; a sampling rule chooses a token.

The selected token might represent ` Paris`. To produce the token after that, the model needs the prompt and ` Paris`. This is **autoregressive generation**: each new prediction depends on the tokens already accepted.

The model does not update its weights during ordinary generation. What changes is the input context and the per-request state stored for it.

<svg viewBox="0 0 850 170" role="img" aria-label="Token IDs become embeddings, transformer layers, logits, then a sampled token that is fed back into the next step" style="width:100%;max-width:850px;background:#f5f7fa;border-radius:10px;color:#17212f" xmlns="http://www.w3.org/2000/svg">
<defs><marker id="token-arrow" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto"><path d="M0,0 L0,6 L7,3 z" fill="#325e94"/></marker></defs>
<g fill="#e4eefb" stroke="#325e94"><rect x="15" y="25" width="105" height="55" rx="7"/><rect x="155" y="25" width="120" height="55" rx="7"/><rect x="310" y="25" width="170" height="55" rx="7"/><rect x="515" y="25" width="130" height="55" rx="7"/><rect x="680" y="25" width="150" height="55" rx="7"/></g>
<g fill="#17212f" text-anchor="middle" font-family="sans-serif" font-size="16"><text x="67" y="58">Token IDs</text><text x="215" y="58">Embeddings</text><text x="395" y="48">Transformer</text><text x="395" y="68">layers + cache</text><text x="580" y="58">Vocab logits</text><text x="755" y="48">Sample next</text><text x="755" y="68">token</text><text x="425" y="151">Feed the accepted token into the next forward pass</text></g>
<g stroke="#325e94" stroke-width="2" fill="none" marker-end="url(#token-arrow)"><path d="M120 52 H153"/><path d="M275 52 H308"/><path d="M480 52 H513"/><path d="M645 52 H678"/><path d="M755 80 V115 H67 V82"/></g>
</svg>

**Say it aloud.** “Generation repeatedly predicts the next token. The weights stay fixed; the sequence and its cached activations grow.”

## 2. What happens inside one transformer layer?

Use a common **pre-norm decoder** as our concrete architecture. With input hidden states $X$, the layer computes

$$
U=X+\operatorname{Attention}(\operatorname{Norm}(X)),\qquad
Y=U+\operatorname{MLP}(\operatorname{Norm}(U)).
$$

Normalization controls activation scale. Attention lets positions exchange information. The MLP transforms each position independently. The additions are **residual connections**: they preserve a direct path for information and gradients. Architectures vary, but this is a useful block to explain from memory.

For an ordinary two-matrix MLP,

$$\operatorname{MLP}(x)=\phi(xW_1)W_2.$$

The hidden width expands from $D$ to $F$, the activation $\phi$ makes the transformation nonlinear, and the output returns to width $D$. A SwiGLU block instead uses three matrices:

$$\operatorname{SwiGLU}(x)=\big[\operatorname{SiLU}(xW_g)\odot(xW_u)\big]W_d.$$

Here $\odot$ means elementwise multiplication. One projected branch gates another. An interview about attention can easily turn into an MLP cost question, because these projections often account for much of the arithmetic.

## 3. Attention, with shapes you can reconstruct

Let $B$ be batch size, $T$ sequence length, $D$ model width, $H_q$ query heads, $H_{kv}$ key/value heads, and $d$ head width. Assume $D=H_qd$ and define $D_{kv}=H_{kv}d$.

For each layer, project the normalized input $X\in\mathbb R^{B\times T\times D}$:

$$Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V.$$

The matrices have shapes $W_Q:[D,D]$ and $W_K,W_V:[D,D_{kv}]$. Reshape the results into $Q:[B,H_q,T,d]$ and $K,V:[B,H_{kv},T,d]$. In **multi-head attention (MHA)**, $H_{kv}=H_q$. In **grouped-query attention (GQA)**, several query heads share a KV head. In **multi-query attention (MQA)**, $H_{kv}=1$.

For each query head, using its assigned KV head,

$$A=\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt d}+M\right),\qquad O=AV.$$

The score matrix compares queries with keys. Divide by $\sqrt d$ to control the scale of the dot products. The causal mask $M$ is zero for allowed past/current positions and negative infinity for future positions. Softmax runs **over the keys for each query**. Multiplying by $V$ makes a weighted average of the values. Concatenate the head outputs and multiply by $W_O:[D,D]$.

**Toy calculation.** A query $q=[1,0]$ compares with keys $[1,0]$ and $[0,1]$. Ignoring the scale just for this arithmetic, the scores are $[1,0]$, so softmax gives approximately $[0.731,0.269]$. If the values are $[10,0]$ and $[0,20]$, the result is $[7.31,5.38]$. Keys decided the mixture; values supplied the information being mixed.

Position information is also needed. With **RoPE**, queries and keys are rotated according to their token positions before the attention comparison. Cached keys retain their original position rotations. An array index after cache eviction is not automatically the token's original position ID.

## 4. Why cache K and V, but not Q?

Consider a three-token prompt: `A B C`. In a causal decoder, the representation of `A` cannot depend on `B` or `C`. When we append `D`, none of the old positions gains permission to read `D`. Consequently, their previously computed keys and values remain valid at every layer, assuming unchanged weights, positions and deterministic inference.

To process `D`, its new query asks a new question of **all four positions' keys and values**. Earlier queries already produced their outputs. The new query never needs to compare against an old query.

That is the reason for the cache: future queries reuse old K and V. Keeping Q would consume memory without removing a needed operation in ordinary next-token decoding. A training implementation may retain Q for backward, and another algorithm may use it differently; this explanation concerns the persistent inference cache.

### How is the cache actually built?

During **prefill**, every layer projects all prompt positions into Q, K and V. It uses Q/K/V to compute the prompt's attention outputs and saves that layer's K and V. The next layer performs its own projections and saves its own cache. There is one KV cache per layer, not one cache computed from the embeddings and reused by all layers.

During **decode**, a layer receives one new hidden state, projects one new Q/K/V row, appends the new K/V, and attends the query over the expanded cache. Its output moves to the next layer, which repeats this using its own cache.

| Forward pass | Positions processed now | Cache length afterwards | What the final logits predict |
|---|---|---|---|
| Prefill `A B C` | Three | Three per layer | The first output token, say `D` |
| Decode `D` | One | Four per layer | The second output token, say `E` |
| Decode `E` | One | Five per layer | The third output token |

**Off-by-one follow-up.** Prefill already produces the logits for the first generated token. To sample $G$ output tokens, an ordinary loop needs $G-1$ subsequent decode forwards if it stops immediately after the final sample. The final sampled token need not yet exist in the cache.

## 5. Read and run a cache, rather than only memorizing it

This standalone single-head example isolates the cache mechanics. It compares a full causal pass with a prompt prefill followed by one-token steps. It also changes a future token to verify that past outputs stay unchanged.

It deliberately omits positions, normalization, the MLP and multiple layers so the cache operation is visible. Production implementations reserve or page cache storage; repeatedly concatenating a growing tensor copies memory and is inefficient.

```python
import math
import torch

torch.manual_seed(7)
width = 8
x = torch.randn(1, 5, width, dtype=torch.float64)
wq, wk, wv = [
    torch.randn(width, width, dtype=x.dtype) / math.sqrt(width)
    for _ in range(3)
]

def attend(q, k, v, past_length):
    # A new query's absolute position includes the cached prefix.
    query_positions = past_length + torch.arange(q.shape[1])
    key_positions = torch.arange(k.shape[1])
    allowed = key_positions[None, :] <= query_positions[:, None]
    scores = q @ k.transpose(-2, -1) / math.sqrt(width)
    scores = scores.masked_fill(~allowed, float("-inf"))
    return scores.softmax(dim=-1) @ v

def forward_chunk(new_x, cache=None):
    q, new_k, new_v = new_x @ wq, new_x @ wk, new_x @ wv
    past_length = 0 if cache is None else cache[0].shape[1]
    if cache is None:
        k, v = new_k, new_v
    else:
        k = torch.cat([cache[0], new_k], dim=1)
        v = torch.cat([cache[1], new_v], dim=1)
    return attend(q, k, v, past_length), (k, v)

full, _ = forward_chunk(x)
prompt_output, cache = forward_chunk(x[:, :3])
pieces = [prompt_output]
for position in range(3, 5):
    output, cache = forward_chunk(x[:, position:position + 1], cache)
    pieces.append(output)
cached = torch.cat(pieces, dim=1)
torch.testing.assert_close(full, cached)

changed = x.clone()
changed[:, -1] += 100
changed_output, _ = forward_chunk(changed)
torch.testing.assert_close(full[:, :-1], changed_output[:, :-1])
assert cache[0].shape == (1, 5, width)
print("Full and cached outputs match; future tokens cannot change the past.")
```

**Why is the mask offset necessary?** If three tokens are cached, the first new query is at position 3 and may read keys 0–3. A mask that treats it as position 0 incorrectly hides the cached prefix. This bug can produce plausible text while silently changing the model's computation.

## 6. Count FLOPs from matrix shapes

A **FLOP** is one floating-point operation. We count one multiply and one add as two FLOPs. A matrix multiplication $[m,k]@[k,n]$ costs approximately $2mkn$ FLOPs. Start here instead of memorizing an unexplained $2N$ rule.

The following estimates cover a forward pass through **one layer**, excluding normalization, nonlinearities, softmax and positional operations. Let $F$ denote MLP intermediate width. These smaller terms still matter for runtime through memory traffic and kernel overhead.

| Operation | Prompt prefill, length $T$ | One decode step, $S$ total keys including the new token |
|---|---|---|
| Q and output projections | $4BTD^2$ | $4BD^2$ |
| K and V projections | $4BTDD_{kv}$ | $4BDD_{kv}$ |
| Attention score and value products | $4BT^2D$ for full square products | $4BSD$ |
| Two-matrix MLP | $4BTDF$ | $4BDF$ |
| SwiGLU MLP, instead | $6BTDF$ | $6BDF$ |

For example, $XW_K$ costs $2BTDD_{kv}$; $XW_V$ costs the same. **Creating the KV cache already has a cost in the K/V projections.** Storing the resulting tensors adds memory writes, not a second projection. During decode, computing only the new K/V rows removes the old projection work, but reading the old cache and comparing with it remain necessary.

The square prefill estimate includes masked entries. A causal kernel that skips the upper triangle has only $T(T+1)/2$ useful query/key pairs, giving

$$\text{causal attention FLOPs}=2BT(T+1)D.$$

For a chunk of $q$ new tokens after $p$ cached tokens, replace the pair count with $qp+q(q+1)/2$. The useful attention cost is $4BD[qp+q(q+1)/2]$. This is why a short uncached suffix of a long prefix is cheaper than a cold full prefill, but does not have zero attention cost.

Multiply layer costs by the number of layers $L$. Add a vocabulary projection separately: approximately $2BDV$ for a decode position, where $V$ is vocabulary size. A serving engine may compute only the final prompt position's logits; scoring every prompt position is more work.

### What does “about 2N FLOPs per token” mean?

Each dense learned matrix uses roughly two FLOPs per weight per processed token. Thus $2N$ is a convenient estimate for the linear layers when $N$ counts the relevant weights. It omits the context-dependent attention products and can miscount embeddings or unused experts. It is useful at short/moderate context; derive the shape-based terms when context is long or the architecture is unusual.

## 7. A complete numerical example you can reproduce

Assume $L=32$, $D=4096$, $H_q=32$, $H_{kv}=8$, $d=128$, $F=11008$, BF16 KV with two bytes per element, and a SwiGLU MLP. This is an illustrative configuration, not a claim about one named model.

With $B=1$ and a 2,048-token prompt, each layer needs approximately 0.726 TFLOPs for projections and MLP, plus 0.0344 TFLOPs for useful causal attention. Across 32 layers that is about **24.327 TFLOPs**, before the excluded operations and vocabulary head.

One decode step at $S=2048$ costs about **12.415 GFLOPs** across those layers. There are far fewer FLOPs, yet this does not imply proportionally lower latency: the GPU has far fewer token rows over which to reuse the weights.

This calculator makes the assumptions explicit. Change batch size, context length or KV heads and explain which terms move.

```python
def estimate(batch, length, layers=32, width=4096,
             query_heads=32, kv_heads=8, head_width=128,
             ff_width=11008, kv_bytes_per_element=2):
    assert width == query_heads * head_width
    assert query_heads % kv_heads == 0
    kv_width = kv_heads * head_width
    linear_per_token = 4 * width**2 + 4 * width * kv_width
    linear_per_token += 6 * width * ff_width  # SwiGLU
    prefill = layers * (
        batch * length * linear_per_token
        + 2 * batch * length * (length + 1) * width
    )
    decode = layers * (
        batch * linear_per_token + 4 * batch * length * width
    )
    kv_bytes = (2 * layers * batch * length * kv_width
                * kv_bytes_per_element)
    return prefill, decode, kv_bytes

prefill, decode, cache = estimate(batch=1, length=2048)
assert cache == 268435456  # exactly 256 MiB
assert estimate(2, 2048)[2] == 2 * cache
assert estimate(1, 2048, kv_heads=32)[2] == 4 * cache
print(f"Prefill: {prefill / 1e12:.3f} TFLOPs")
print(f"Decode step: {decode / 1e9:.3f} GFLOPs")
print(f"KV capacity: {cache / 2**20:.0f} MiB")
```

## 8. Cache capacity and cache traffic are different questions

For equal-length unshared requests,

$$M_{KV}=2LBTH_{kv}d\,b_{kv}\quad\text{bytes}.$$

The factor two means K plus V. $b_{kv}$ is bytes per cached element. For different request lengths, replace $BT$ with $\sum_i T_i$. This counts stored elements; add allocator rounding, quantization scales and other metadata for a real capacity estimate.

Our example uses 128 KiB of KV per token across all layers. At 8,192 tokens, one request therefore uses **1 GiB**. Sixteen such requests use 16 GiB, before weights, workspace and spare capacity for generation. GQA with eight KV heads uses one quarter of the KV capacity of 32-head MHA at the same head width.

**Capacity** asks whether state fits. **Traffic** asks how much data moves during a step. Dense decode keeps revisiting the growing cache: the new query compares against all retained keys and combines all retained values. Ideally those reads are around one cache traversal; actual traffic depends on head sharing, kernel tiling and reuse. Appending one row is small compared with scanning a long cache.

Weight quantization may make weights much smaller while leaving BF16 KV unchanged. Then long-context KV can become the dominant capacity and bandwidth problem. The right optimization depends on which memory you actually measured.

## 9. Why prefill and decode have different bottlenecks

**Compute-bound** means arithmetic capacity is the main limiter. **Memory-bandwidth-bound** means moving data from high-bandwidth GPU memory (HBM) is the main limiter. **Memory capacity** is a third issue: running out of room is not the same as moving bytes too slowly.

Define **arithmetic intensity** $I=\text{FLOPs}/\text{bytes moved}$. A simple **roofline model** says

$$\text{attainable FLOP/s}\leq\min(C,\ I\cdot BW),\qquad
t\gtrsim\max\!\left(\frac{\text{FLOPs}}{C},\frac{\text{bytes}}{BW}\right).$$

Here $C$ is the applicable compute ceiling and $BW$ the applicable bandwidth. These are estimates/lower bounds, not measured runtimes; synchronization, communication and launch overhead can add time. Use the rates for the actual precision and hardware, and compare with profiling.

Assume 300 TFLOP/s and 2 TB/s. Their balance point is $150$ FLOPs/byte. For weight-dominated dense layers with $N$ weights, two-byte weights and $B$ decode sequences,

$$I\approx\frac{2BN}{2N}=B\quad\text{FLOPs/byte}.$$

At batch one, a weight load does very little arithmetic before the next weight is needed. A larger batch reuses the weights across more token rows. Prefill does this across prompt positions as well, often making it more compute-intensive.

**Toy latency bound.** Suppose weights occupy 14 GB. Reading them once at 2 TB/s takes at least 7 ms. Doing 14 GFLOPs at 300 TFLOP/s takes only 0.047 ms. The byte cost dominates this simplified batch-one step. This excludes KV reads and other overhead, so 7 ms is an optimistic bound, not a speed prediction.

Avoid saying “prefill is always compute-bound; decode is always memory-bound.” Short prefills may be overhead/bandwidth limited. Larger decode batches can improve weight reuse until compute becomes important. Very long contexts add attention work and KV traffic; communication can dominate a model spread across GPUs.

## 10. Change the workload, then predict the consequence

| Change | What changes first | Consequence and useful response |
|---|---|---|
| Prompt grows from 2k to 8k | Linear-layer work grows 4×; useful dense causal attention about 16×; KV capacity 4× | Expect worse cold TTFT and less concurrency. Measure attention time; consider a shorter prompt, prefix reuse or a model designed for local attention. |
| More concurrent decode requests | Weight reuse improves, but aggregate KV state and per-step attention work grow | Throughput can rise while each user waits longer. Tune against latency targets and cache capacity. |
| Output length grows | More sequential decode steps; context grows each step | End-to-end latency and KV lifetime grow. Prefix caching does not remove these output steps. |
| Shared system prompt grows | Cold processing costs more, but an exact-prefix hit can avoid repeated prefix computation | Retaining reusable prefix blocks can improve TTFT; unique suffix queries still read prefix KV. |
| Weight precision drops | Weight storage/traffic may shrink | Benefits a weight-bound workload; does not automatically fix a KV-bound workload. |
| GPU count grows | Per-device work may fall, but communication appears or grows | Measure collectives and interconnect latency; more devices need not improve a small request. |

**Cold versus warm cache.** A cold request computes its full prefix. A warm prefix hit reuses saved state for identical preceding token IDs, with compatible model weights, adapters, positions and cache format. Semantic similarity is insufficient. Changing an early system-prompt token can invalidate reuse for everything after it.

Prefix reuse saves prefill work and may share physical memory; it does not shorten the logical attention context during decode. A KV-only full-prefix hit may still require processing a final token to obtain next-token logits if the engine did not cache the needed logits/hidden state. [vLLM's prefix-cache documentation](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/) describes this feature's workload-dependent benefit.

## 11. What vLLM and PagedAttention actually do

A serving engine must accept requests, form GPU work batches, maintain each request's state, run kernels and return tokens. vLLM combines these responsibilities; it is more than a replacement for the attention formula.

<svg viewBox="0 0 850 220" role="img" aria-label="Requests enter a scheduler, which selects token work and allocates KV blocks, then a model worker runs the batch and returns tokens to requests" style="width:100%;max-width:850px;background:#f5f7fa;border-radius:10px" xmlns="http://www.w3.org/2000/svg">
<defs><marker id="serve-arrow" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto"><path d="M0,0 L0,6 L7,3 z" fill="#325e94"/></marker></defs>
<g fill="#e4eefb" stroke="#325e94"><rect x="15" y="35" width="130" height="65" rx="7"/><rect x="185" y="35" width="190" height="65" rx="7"/><rect x="415" y="35" width="190" height="65" rx="7"/><rect x="645" y="35" width="185" height="65" rx="7"/><rect x="400" y="145" width="225" height="55" rx="7"/></g>
<g fill="#17212f" text-anchor="middle" font-family="sans-serif" font-size="16"><text x="80" y="61">Requests</text><text x="80" y="82">+ token IDs</text><text x="280" y="61">Scheduler</text><text x="280" y="82">token + KV budgets</text><text x="510" y="61">Model worker</text><text x="510" y="82">GPU forward</text><text x="737" y="61">Sample + stream</text><text x="737" y="82">finish or continue</text><text x="512" y="169">KV block pool</text><text x="512" y="190">+ per-request block tables</text></g>
<g stroke="#325e94" stroke-width="2" fill="none" marker-end="url(#serve-arrow)"><path d="M145 67 H183"/><path d="M375 67 H413"/><path d="M605 67 H643"/><path d="M510 100 V143"/><path d="M737 100 V124 H280 V102"/></g>
</svg>

The **scheduler** decides which pending prefills and decodes run next. A **KV block manager** assigns storage. A **model worker** executes batched forwards using those mappings. Sampling chooses the next tokens; completed or cancelled requests release their references to cache blocks. Cached prefixes can remain available for reuse. Performance depends on the interaction of these parts and the workload. The [vLLM architecture overview](https://docs.vllm.ai/en/latest/design/arch_overview/) describes the implementation components.

### Why page the cache?

If every request reserves one contiguous allocation for its maximum possible length, much of that reservation can sit unused. Growing a contiguous allocation can also require expensive moves. **PagedAttention** divides logical KV sequences into fixed-size blocks and maps them to separately allocated physical blocks. A compatible attention kernel follows a block table to find each token's K/V. This is GPU cache management inspired by virtual memory; it does not imply every attention read goes to CPU RAM or disk. See the [PagedAttention paper](https://arxiv.org/abs/2309.06180).

**Toy mapping.** With four token slots per block, a ten-token request needs three blocks. Its logical blocks 0, 1, 2 might map to physical blocks 7, 2, 9. Token 5 lives in logical block $\lfloor5/4\rfloor=1$, offset $5\bmod4=1$, so the kernel reads physical block 2, slot 1. There are two unused slots in the last block.

Paging reduces allocation waste; the query still attends over ten logical positions. Shared prefix blocks can have multiple references. If an append would modify shared storage, **copy-on-write** creates private storage before mutation. Reference counting prevents freeing a block another live request still needs. A real implementation also handles eviction, cancellation and allocation failures. The [vLLM kernel walkthrough](https://docs.vllm.ai/en/latest/design/paged_attention/) shows how physical blocks participate in attention.

**PagedAttention versus FlashAttention.** Paging addresses where persistent KV lives. FlashAttention tiles attention and uses an online softmax to avoid materializing the full score matrix in HBM. They address different costs and can coexist in serving systems. FlashAttention computes the same mathematical attention operator up to floating-point effects; it does not make full dense attention's FLOPs linear in sequence length. See [FlashAttention](https://arxiv.org/abs/2205.14135).

## 12. Batching: explain the scheduler, not just the word

With **static batching**, a batch often waits for its longest-running member. Suppose A needs two output tokens, B needs five, and C is waiting. If A's slot remains reserved until B finishes, useful capacity is wasted. **Continuous batching** revisits membership between generation iterations: after A finishes, C can enter while B continues.

Implementation needs more than stacking tensors. Track each request's token history, current cache length, block table, remaining output allowance and stop/cancellation state. Build a batch of scheduled token positions; use lengths/offsets to avoid confusing different requests. After the forward, scatter sampled outputs back to the correct requests and release completed state.

Prefill is the complication. A new long prompt can monopolize a step and delay existing users' next tokens. **Chunked prefill** breaks it into smaller pieces and schedules them alongside decode work. A token budget limits new computation per iteration; a KV budget limits stored context. These are different budgets: one decode token may attend to thousands of cached positions.

Smaller prefill chunks can protect inter-token latency, but may increase a new request's time to first token and add scheduling overhead. Larger batches improve weight reuse but can worsen per-user latency and exhaust KV capacity. [vLLM's tuning guide](https://docs.vllm.ai/en/latest/configuration/optimization/) discusses these scheduling tradeoffs; defaults and supported paths depend on the installed version.

Use three distinct metrics:

- **TTFT:** request arrival to first returned token, including queueing and prompt work.
- **ITL/TPOT:** the spacing/time per output token after the first; report its distribution, not only an average.
- **Output throughput:** output tokens per second across the server. State whether reported throughput includes prompt tokens.

A server producing more total tokens can still feel slower to every individual user. Compare configurations under the same arrival pattern and prompt/output-length distribution, and enforce p95/p99 latency targets.

## 13. Quantization: what is being rounded, and why?

Quantization represents values with fewer bits. A simple integer scheme uses

$$q=\operatorname{clip}(\operatorname{round}(x/s)+z,q_{min},q_{max}),\qquad
\hat x=s(q-z).$$

$s$ is the scale, $z$ the zero point, and $q_{min},q_{max}$ the allowed integers. Rounding introduces error; clipping introduces additional error for values outside the represented range. A symmetric scheme often uses $z=0$ and a range centered near zero.

For signed symmetric INT8 with $s=0.01$, $0.37$ becomes integer 37 and reconstructs exactly in decimal arithmetic; $0.374$ reconstructs as $0.37$. A value of 4 clips at 127 and reconstructs as 1.27. Enlarging the scale avoids clipping but makes the rounding grid coarser. This is the range-versus-resolution tradeoff.

| Choice | What it changes | Why choose it; what to check |
|---|---|---|
| Weight-only, such as W4A16 | Low-bit weights; higher-precision activations | Reduces weight capacity/traffic. Needs efficient unpack/dequantization kernels; may have limited benefit when KV dominates. |
| Weight and activation, such as W8A8 | Both matrix operands use reduced precision | Can use efficient low-precision compute; activation outliers and scaling require care. |
| KV-cache quantization | Cached K/V use fewer bits | Reduces growing state and potentially KV traffic. Validate long-context behavior; scale metadata and conversion add cost. |
| Per-tensor scale | One scale covers a whole tensor | Cheap metadata, but one outlier may waste range for most values. |
| Per-channel/group scales | Smaller subsets have their own scales | Better local resolution; more metadata and kernel complexity. |
| PTQ versus QAT | Post-training calibration versus training with quantization effects | PTQ avoids retraining; quantization-aware training can adapt weights but costs training effort. |

Integer formats have a uniform grid within each scale. FP8 is a low-bit floating-point family with exponent/mantissa tradeoffs; it is not simply INT8 with another name. Exact format support matters.

Named methods help when you can explain the mechanism. **AWQ** uses activation information to choose scaling that protects important weight channels during low-bit weight quantization. **GPTQ** uses an approximate second-order reconstruction objective to compensate weight-quantization errors. **SmoothQuant** rescales equivalent weight/activation channels to make activation outliers easier to quantize. See [AWQ](https://arxiv.org/abs/2306.00978), [GPTQ](https://arxiv.org/abs/2210.17323), and [SmoothQuant](https://arxiv.org/abs/2211.10438).

**A concrete decision.** A short-context, batch-one service streams large weights every step. Try a supported weight-only format and compare quality and TPOT. If weights shrink but a 64k-context workload stays slow, measure KV bandwidth before trying still smaller weights. KV quantization or reducing retained context may target that workload better.

Evaluate task accuracy, reasoning/coding success, long-context retrieval, and latency under representative batches. Lower-bit weights alone do not guarantee faster inference: unpacking, poor kernel support and unchanged attention costs can erase gains. Check the [runtime's hardware/format support](https://docs.vllm.ai/en/latest/features/quantization/) for the deployed version.

## 14. Diagnose a slow service in a causal order

**Scenario A: TTFT rises after a system-prompt update.** Check exact prefix-cache hit rate and token IDs. A changing timestamp near the beginning can invalidate an otherwise shared prefix. Move genuinely variable data after the stable prefix where semantics permit, then replay the same workload. If hit rate and prefill time recover, you have evidence for the mechanism.

**Scenario B: output tokens become irregular when a long request arrives.** Correlate ITL spikes with scheduled prefill tokens. Try smaller prefill chunks or a tighter per-step token budget. Confirm the ITL improvement while checking the cost in new-request TTFT and total throughput.

**Scenario C: memory failures begin only after several minutes.** Plot active KV tokens, free blocks, cancellations and completed-request references. Growing contexts may explain legitimate pressure; unreleased references indicate a lifecycle bug. Stop admitting requests before exhausting the pool; preempt/recompute or reject according to policy. For a corrupted cache mapping, discard the affected request state and rebuild it from token IDs rather than reusing suspect activations.

**Scenario D: more GPUs reduce throughput for short requests.** Inspect collective communication and launch time. Tensor parallelism shards layer computation but needs inter-device exchange. If weights fit and communication dominates, fewer devices per model replica plus more replicas can serve concurrent requests better. This depends on hardware, batch size and the latency objective.

For each experiment, hold model, precision, prompt/output distribution and load constant. Separate cold-start, cold-prefix and warm-prefix measurements. Record TTFT, ITL, throughput, cache occupancy, preemptions, achieved bandwidth and GPU kernel traces. “GPU utilization is high” alone does not identify whether arithmetic or data movement is limiting you.

## 15. An interview that keeps asking “why?”

**Why not cache the entire hidden state and recompute K/V?** You can, but then each decode step repeats the old K/V projections. Saving the projected K/V spends memory to avoid that repeated work. A specialized compression/recomputation design needs its own tradeoff analysis.

**Does a cache make attention constant time?** It avoids recomputing old token states and projections. Dense attention for a new query still reads a context of length $S$, so its score/value work is $O(SD)$ per layer. Generating many tokens also grows that context.

**Does GQA reduce all attention FLOPs in proportion to KV heads?** No. It reduces K/V projections and stored KV width. There are still $H_q$ query-head lookups, so score/value arithmetic remains proportional to query width in the formulas here. Efficient kernels must exploit shared KV to realize traffic savings.

**Why can prefill process all prompt tokens at once if generation is sequential?** The prompt tokens are already known. Causal masking lets their computations run in parallel while blocking future information. Future generated token IDs are not known until the preceding samples have been accepted.

**Can two different questions share cache?** They can reuse an identical token prefix under compatible model/cache conditions. Different suffixes need their own work. Sharing the idea or containing the same substring in a different earlier context is insufficient.

**Why doesn't paging reduce FLOPs?** It changes allocation and addressing, not which logical token pairs are compared. Its throughput benefit can come from fitting more active requests without wasting memory.

**Would doubling batch size double throughput?** Doubling requires step time to stay unchanged. If step time grows by less than 2×, throughput improves by some smaller amount, provided capacity/latency limits permit the batch. Weights gain reuse; KV reads, per-request computation and memory consumption also increase.

**How do you estimate whether a deployment fits?** Add weight storage, aggregate KV for expected concurrent lengths, activation/workspace, runtime/communication allocations and headroom. Use per-device sharding/replication details. Quantized scales and paging round-up mean ideal bit counts are optimistic.

**What should you say before giving any FLOP number?** State architecture, batch size, prompt/context length, head layout, precision, whether the number includes all layers and vocabulary projection, and whether causal masked work is skipped. Precision changes hardware throughput/bytes more directly than this conventional operation count.

**One-minute answer connecting the chapter.** “A causal transformer projects token states into Q, K and V at every layer. Prefill processes the known prompt and saves each layer's K/V. Decode processes a new token: its query reads old and new KV, so old queries are unnecessary. Linear-layer work is roughly proportional to processed tokens and model weights; dense decode attention also grows with context. Small decode batches often lack enough weight reuse and become bandwidth limited. Larger batches improve reuse but consume more KV and can worsen latency. Paging improves allocation, prefix reuse avoids repeated prompt work, FlashAttention reduces attention IO, and quantization targets particular stored values. I choose among them after measuring the workload's bottleneck.”

## A focused practice pass

Spend 15 minutes drawing one layer and narrating `A B C → D → E`. Spend 15 minutes deriving the FLOP table from $2mkn$ and reproducing the cache-size example. Spend 20 minutes running the code, changing context/batch/KV heads, and predicting each result before reading it. Finish by answering the follow-ups aloud and diagnosing one of the four service failures.

For more attention variants, use the [one-page attention guide](../05_attention_mechanisms/index.html). For a shorter recall sheet, use [inference and serving](08_inference_serving.md). Return to the [two-week plan](../73_night_before_review/TWO_WEEK_PLAN.md) to continue the schedule.
