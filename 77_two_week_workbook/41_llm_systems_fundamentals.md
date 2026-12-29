# LLM systems: interview questions, examples and follow-ups

Each question has a short answer you can say aloud, one concrete example, and answered follow-ups. Equations appear only where they help explain a mechanism or estimate a cost. The numbers are illustrative, not measured performance.

Start with questions **1–9** to understand the model and cache. Continue with **10–16** for performance, then **17–25** for serving and debugging.

<a id="1-start-with-the-job-predict-one-more-token"></a>

## 1. What happens when an LLM generates a response?

**Answer.** The model converts token IDs into vectors, passes them through transformer layers, and produces scores for the next token. A sampling rule selects a token. The model then uses that accepted token to predict the next one. Its weights stay fixed during ordinary generation; the sequence and its cached state grow.

**Example.** For `The capital of France is`, the model may select ` Paris`. It then processes that accepted token to predict what comes after it, perhaps a period.

**Follow-up: Why can't it generate every future token in parallel?** In ordinary autoregressive generation, later token IDs depend on earlier samples. The prompt is already known, so its positions can be processed together using a causal mask.

## 2. What happens inside one transformer layer?

**Answer.** In a common pre-norm decoder, the layer normalizes its input, applies attention and adds the original input back. It then normalizes again, applies an MLP and adds another residual connection. Attention exchanges information between positions; the MLP transforms each position's vector independently.

**Example.** In `The animal was tired because it ran`, attention can help `it` use information from `animal`. The MLP then transforms the resulting vector. The residual path preserves the incoming representation while these changes are added.

**Follow-up: Why use normalization and residual connections?** Normalization controls activation scale. Residual connections provide a direct path for information and gradients, making a deep stack easier to train.

**Follow-up: What is SwiGLU?** An MLP with two input projections: one branch gates the other, followed by an output projection. It uses three learned matrices rather than the usual two.

<a id="3-attention-with-shapes-you-can-reconstruct"></a>

## 3. What are Q, K and V, and what does attention calculate?

**Answer.** Q is the current position's query: what information it is looking for. K provides keys for matching, and V supplies the information to combine. They are learned linear projections of hidden states. Attention compares Q with K, normalizes the scores with softmax, and uses them to weight V:

$$\operatorname{Attention}(Q,K,V)=\operatorname{softmax}(QK^\top/\sqrt d+M)V.$$

Here $d$ is head width and $M$ masks disallowed positions. Softmax runs over keys for each query.

**Example.** Two scaled scores are 1 and 0. Softmax gives weights about 0.73 and 0.27. If the corresponding scalar values are 10 and 20, attention returns approximately $0.73(10)+0.27(20)=12.7$.

**Follow-up: Why divide by the square root of d?** Dot-product scale tends to grow with head width. Scaling helps avoid overly sharp softmax distributions and poor gradients.

**Follow-up: Self-attention versus cross-attention?** Self-attention takes Q/K/V from the same sequence. Cross-attention takes queries from one sequence and keys/values from another.

## 4. Why cache K and V, but not Q?

**Answer.** Every new token needs to compare its query with earlier keys and combine earlier values. Those old K/V are therefore reused. Earlier queries already produced their outputs; the new token does not need them. Caching K/V avoids rebuilding the old token states and projections on every step.

**Example.** After processing `A B C`, the model predicts `D`. When processing `D`, it creates Q/K/V for D. D's query reads K/V for A, B, C and D. It does not read the old queries for A, B or C.

**Follow-up: Why are old K/V still valid?** In a causal decoder, adding D cannot change what A, B or C were allowed to see. Their earlier states remain valid under unchanged weights, positions and inference settings.

**Follow-up: Could we cache Q anyway?** Yes, but ordinary next-token decoding would spend memory keeping something future queries do not reuse. Training or a different algorithm can have different storage needs.

<a id="how-is-the-cache-actually-built"></a>

## 5. How is the KV cache built, layer by layer?

**Answer.** During prompt processing, each layer computes and saves K/V for all prompt positions. During decoding, that layer computes one new K/V row and appends it to its own cache. There is a separate cache for every layer, because each layer receives different hidden states.

**Example.** A two-layer model processes three prompt tokens. Layer 1 saves three K/V rows; layer 2 saves three different K/V rows. Processing one additional token grows both caches to four positions.

**Follow-up: Is the cache just the token embeddings?** No. It contains projected activations from particular layers, after the appropriate positional handling. Token IDs alone are not a ready-to-use KV cache.

**Follow-up: Does writing the cache require another projection?** No. The K/V projections already produce the values to store. Saving them adds memory writes, not a second projection.

## 6. What is the difference between prefill and decode?

**Answer.** Prefill processes the known prompt, usually many token positions together, and builds the cache. Decode processes newly accepted tokens, normally one position per active request per step. Prefill already produces the logits used to select the first output token.

**Example.** Prefill `A B C` builds a three-position cache and predicts D. Processing D grows the cache to four and predicts E. Processing E predicts the following token.

**Follow-up: How many extra forwards generate ten tokens?** After the prompt prefill, ordinary generation needs nine more decode forwards if it stops immediately after sampling the tenth token. The final sampled token need not yet be in the cache.

<a id="5-read-and-run-a-cache-rather-than-only-memorizing-it"></a>

## 7. What mistakes commonly break cached attention?

**Answer.** Incorrect position IDs, incorrect masks, or mixing state between requests can silently change the computation. A new query must see the entire allowed prefix. With RoPE, cached keys keep their original position rotations; their current storage index is not automatically their original token position.

**Example.** Three tokens are cached. The next query is at absolute position 3 and may read keys 0 through 3. Treating it as position 0 incorrectly hides most of the prefix.

**Follow-up: How would you test correctness?** Compare full causal outputs with prefill-plus-decode outputs using the same tokens and weights, with dropout disabled. Also test multi-token chunks, different prefix lengths and separate requests.

**Follow-up: Why is a causal mask needed during prefill?** Without it, an earlier prompt position can read future positions. That changes the computation the autoregressive model was trained to perform.

<a id="8-cache-capacity-and-cache-traffic-are-different-questions"></a>

## 8. How much memory does the KV cache use?

**Answer.** Multiply the number of cached elements by bytes per element. For equal-length requests with standard K/V dimensions,

$$\text{KV bytes}=2LBTH_{kv}d\,b.$$

The factors are K plus V, layers $L$, batch size $B$, cached length $T$, KV heads $H_{kv}$, head width $d$, and bytes per element $b$.

**Example.** With 32 layers, one request, 8,192 positions, eight KV heads, head width 128 and two-byte elements, the cache uses exactly 1 GiB. Sixteen unshared requests of that length need 16 GiB before weights and workspace.

**Follow-up: What if requests have different lengths?** Replace $BT$ with the sum of their cached lengths. Account separately for shared prefixes, block rounding and quantization metadata.

**Follow-up: Capacity versus bandwidth?** Capacity asks whether the cache fits. Bandwidth asks how quickly its contents can be read. A cache can fit and still make decoding slow.

## 9. How do MHA, GQA and MQA change the cache?

**Answer.** Multi-head attention (MHA) gives every query head its own KV head. Grouped-query attention (GQA) shares one KV head among several query heads. Multi-query attention (MQA) shares one KV head among all query heads. Sharing reduces K/V projection work and stored state, with an architectural capacity tradeoff that must be evaluated.

**Example.** Keep 32 query heads and head width fixed. Changing from 32 KV heads to eight cuts KV storage to one quarter. One KV head uses one thirty-second of the original KV storage.

**Follow-up: Does GQA cut all attention FLOPs by four?** No. There are still 32 query-head lookups. The K/V projections and cache shrink, while score/value arithmetic still depends on the query-head count. Kernels must exploit sharing to realize traffic savings.

<a id="6-count-flops-from-matrix-shapes"></a>
<a id="what-does-about-2n-flops-per-token-mean"></a>

## 10. How do you count FLOPs for a matrix multiplication?

**Answer.** Multiply the three matrix dimensions and count approximately two operations per multiply-and-add. A multiplication $[m,k]@[k,n]$ therefore costs about $2mkn$ FLOPs. State which operations you include before giving a model-level total.

**Example.** Project four token vectors of width eight through an $8\times8$ matrix. The cost is $2(4)(8)(8)=512$ FLOPs. Doing the same projection for one new token costs 128 FLOPs.

**Follow-up: Why do people say roughly 2N FLOPs per token?** Dense learned matrices use about two operations per weight per processed token. This shorthand omits context-dependent attention products and can miscount embeddings or unused experts. It is an estimate, not a complete architecture-independent formula.

<a id="7-a-complete-numerical-example-you-can-reproduce"></a>

## 11. Which matrix operations remain after adding a KV cache?

**Answer.** Each new token still needs its Q/K/V projections, attention against cached K/V, the attention output projection and the MLP in every layer. The cache removes repeated computation of the old positions. It does not remove the new query's work over the context.

**Example.** With model width eight, ordinary MHA projections cost $8D^2=512$ FLOPs per new token per layer. Attending to four positions adds $4SD=128$ FLOPs. A two-matrix MLP of intermediate width 16 adds $4DF=512$. The simplified layer total is 1,152 FLOPs, excluding other operations.

**Follow-up: What are D, S and F?** Model width, total key positions including the new token, and MLP intermediate width. These formulas assume batch one; multiply by batch size and layer count as applicable.

**Follow-up: What changes for SwiGLU?** Its three MLP matrices cost approximately $6DF$ instead of $4DF$ per token. Normalization, activation functions, softmax and the final vocabulary projection are additional work.

<a id="9-why-prefill-and-decode-have-different-bottlenecks"></a>

## 12. Why is prefill often compute-intensive while decode is bandwidth-limited?

**Answer.** Prefill can reuse model weights across many prompt positions. Small-batch decode uses those weights for relatively few token vectors before moving on, so moving weights from GPU memory can cost more time than the arithmetic. The difference is data reuse, not simply the total FLOP count.

**Example.** Suppose weights occupy 14 GB and memory bandwidth is 2 TB/s. Reading those weights once takes at least 7 ms. If the arithmetic would take only a fraction of a millisecond, faster arithmetic alone cannot remove the main bottleneck. Cache reads and overhead make actual latency higher.

**Follow-up: Is decode always bandwidth-bound?** No. Larger batches improve weight reuse. Very long contexts add attention work and KV traffic; communication or launch overhead can also dominate. Profile the actual workload.

## 13. What is arithmetic intensity, and how do you use the roofline model?

**Answer.** Arithmetic intensity is FLOPs performed per byte moved. The roofline model compares compute capacity with the work supported by memory bandwidth:

$$\text{attainable FLOP/s}\leq\min(C,\ I\cdot BW).$$

Here $C$ is the compute ceiling, $I$ arithmetic intensity and $BW$ bandwidth. Low intensity suggests data movement is limiting performance.

**Example.** A hypothetical GPU has 300 TFLOP/s and 2 TB/s, giving a balance point of 150 FLOPs/byte. A kernel doing only one FLOP per byte is far below that point; it cannot reach the compute ceiling while moving that much data.

**Follow-up: Does the formula predict exact latency?** No. It is a ceiling/bound under its assumptions. Use the relevant precision and achieved rates, and account for communication, synchronization and kernel overhead.

## 14. How does batch size change latency and throughput?

**Answer.** A larger batch reuses weights across more requests, which can improve total tokens per second. It also increases per-step work and KV storage. Total throughput can rise while each user waits longer for their next token.

**Example.** Batch one takes 10 ms per step: 100 tokens/s. Batch four takes 20 ms per step: 200 total tokens/s, but each user's token spacing is now 20 ms instead of 10 ms.

**Follow-up: Does doubling batch double throughput?** Only if step time stays unchanged. Measure throughput together with user latency and cache occupancy; do not optimize one number alone.

<a id="10-change-the-workload-then-predict-the-consequence"></a>

## 15. How does context length change the cost?

**Answer.** For dense attention, cold prefill compares many prompt positions with each other, so its attention work grows roughly quadratically with prompt length. One-token decode compares one query with the retained context, so its attention work grows linearly with that context. KV capacity also grows linearly.

**Example.** Increasing a prompt from 2k to 8k tokens means about 16 times the prefill attention work and four times the KV storage. Decode attention per new token also becomes about four times larger, although total latency includes other operations.

**Follow-up: Is all prefill work quadratic?** No. Projections and MLPs grow linearly with processed positions. The quadratic term is the dense attention comparison; a causal kernel can skip the future half without changing that growth rate.

## 16. What does prefix caching save?

**Answer.** It reuses already computed state for an identical preceding token prefix. This avoids repeated prefix processing and can share physical KV storage. It does not shorten the logical context that new queries attend to during decoding.

**Example.** Many requests begin with the same long system prompt. After one request builds its KV, later compatible requests can reuse that prefix and compute their own suffixes. Changing a timestamp near the start can invalidate much of the reuse.

**Follow-up: Can semantically similar prompts share the cache?** Not just because they mean the same thing. Token IDs, earlier context, positions, model weights/adapters and cache format must be compatible.

**Follow-up: Does a full prefix hit mean zero prompt work?** Not necessarily. A KV-only cache may still require processing a final token to obtain next-token logits if the required final hidden state or logits were not cached.

<a id="why-page-the-cache"></a>

## 17. What problem does PagedAttention solve?

**Answer.** KV caches grow and shrink as requests run. Reserving large contiguous buffers can waste memory or make growth expensive. PagedAttention stores logical KV sequences in fixed-size physical blocks and uses a block table to find them. It improves allocation flexibility; it does not remove logical attention comparisons.

**Example.** With four token slots per block, ten tokens need three blocks. Logical blocks 0, 1 and 2 might live in physical blocks 7, 2 and 9. Token 5 is in logical block 1, offset 1, so the kernel reads physical block 2, slot 1.

**Follow-up: Is there still waste?** Yes. The last block can be partly empty—two slots in this example. Paging reduces waste; it does not eliminate every overhead.

**Follow-up: How are shared prefixes updated?** Track block references and use copy-on-write before modifying shared storage when needed. Freeing a block still used by another request is a correctness bug.

## 18. How is FlashAttention different from PagedAttention?

**Answer.** FlashAttention changes how attention computation is tiled and how softmax is accumulated, avoiding a full score matrix stored in GPU memory. PagedAttention addresses the layout of persistent KV state. They target different memory costs and can coexist in a serving system.

**Example.** A long prefill creates large query/key score matrices in a naive implementation. FlashAttention computes the result in tiles. Later, many growing request caches create allocation pressure; paged KV storage addresses that separate problem.

**Follow-up: Does FlashAttention approximate attention or make dense FLOPs linear?** Neither. It computes the same mathematical operator up to floating-point effects, with less memory traffic and intermediate storage. Dense attention still has quadratic sequence-length arithmetic.

<a id="11-what-vllm-and-pagedattention-actually-do"></a>
<a id="12-batching-explain-the-scheduler-not-just-the-word"></a>

## 19. What is continuous batching?

**Answer.** It lets the server change batch membership between generation iterations. Finished requests leave and waiting requests enter while other requests continue. This reduces wasted capacity compared with keeping a fixed batch together until its longest member finishes.

**Example.** A needs two output tokens, B needs ten, and C is waiting. After A finishes, the scheduler can admit C while B continues instead of leaving A's place unused.

**Follow-up: What must the implementation track?** Each request's tokens, cache length, block mapping, stop state and output routing. Correct batching requires preserving request identity, not merely stacking tensors.

**Follow-up: Where does vLLM fit?** It is a serving engine that coordinates requests, scheduling, KV memory, model execution and token output. Continuous batching and paged KV management are parts of that system, not the entire architecture.

## 20. Why use chunked prefill?

**Answer.** A long new prompt can delay the next tokens for existing requests. Chunked prefill splits prompt work into smaller scheduled pieces, allowing decode work to run between or alongside them. It trades scheduling efficiency and new-request latency against ongoing users' token latency.

**Example.** An 8k-token prompt arrives while several users are decoding. Processing smaller prefill chunks can stop that prompt from occupying one long step that stalls everyone's next token.

**Follow-up: Is the token budget the same as the KV budget?** No. The token budget limits newly processed positions per step. The KV budget limits stored context. One newly processed decode position may read thousands of cached positions.

**Follow-up: Are smaller chunks always better?** No. They can add overhead and delay the new request's first token. Tune with the actual arrival and length distribution.

## 21. What does quantization reduce?

**Answer.** Quantization uses fewer bits to represent selected values. Weight-only quantization targets weights, weight-and-activation quantization targets both matrix operands, and KV quantization targets the cache. Choose according to the measured bottleneck and validate quality as well as speed.

**Example.** A model with seven billion weights needs about 14 GB for two-byte weights versus 3.5 GB at an ideal four bits per weight. A BF16 KV cache stays the same size unless it is quantized separately. Scales, metadata and workspace add memory.

**Follow-up: Does four times smaller imply four times faster?** No. Dequantization, kernel support and unchanged KV or compute costs can limit the gain. The useful format depends on the hardware and workload.

<a id="13-quantization-what-is-being-rounded-and-why"></a>

## 22. How does rounding to low precision cause errors?

**Answer.** A quantizer maps values to a limited set of representable levels. Rounding loses small differences; clipping loses values outside the supported range. A wider range can reduce clipping while making the grid coarser. Smaller groups with separate scales can improve resolution but add metadata.

**Example.** With scale 0.01, a signed INT8 value of 37 reconstructs as 0.37. A value of 0.374 rounds to roughly 0.37, while a value of 4 clips to about 1.27 if the largest integer is 127.

**Follow-up: AWQ, GPTQ and SmoothQuant in one sentence each?** AWQ uses activation information to protect important weight channels through scaling. GPTQ uses approximate second-order information to compensate weight-quantization error. SmoothQuant rescales equivalent weight/activation channels to make activation outliers easier to quantize.

<a id="14-diagnose-a-slow-service-in-a-causal-order"></a>

## 23. How would you debug a slow LLM service?

**Answer.** First separate time to first token (TTFT) from the time between output tokens (ITL). Then check queueing, prompt/cache behavior, batch sizes, cache occupancy and GPU kernel time. Change one factor at a time while keeping the workload comparable.

**Example.** TTFT rises after a system-prompt update, but output-token spacing is unchanged. Prefix-cache hit rate has collapsed because the prompt now starts with a changing timestamp. Restoring a stable reusable prefix can target the repeated prefill work.

**Follow-up: What if ITL spikes only when long prompts arrive?** Inspect scheduled prefill work and try chunking or a smaller per-step token budget. Check the resulting TTFT and throughput tradeoff rather than assuming the improvement is free.

## 24. The model fits initially but later runs out of memory. Why?

**Answer.** Weights are only part of the memory budget. Active contexts grow, requests overlap and the engine needs workspace and allocation headroom. I would inspect active KV tokens, free blocks, preemptions and whether finished/cancelled requests release their references.

**Example.** An engine loads successfully with 14 GB of weights. Concurrent long requests later add 16 GiB of KV. Loading the model proved that weights fit; it did not establish capacity for the intended serving workload.

**Follow-up: What if a cache mapping is corrupted?** Discard affected state and rebuild from the recorded token sequence under the same model settings. Continuing with suspect KV can produce silent incorrect results.

<a id="15-an-interview-that-keeps-asking-why"></a>

## 25. Why can adding GPUs make a request slower?

**Answer.** Splitting a model reduces some work per GPU but introduces communication and synchronization. For small requests, those overheads can exceed the compute saved. The right choice depends on model size, interconnect, batching and latency targets.

**Example.** A short request fits on one GPU. Moving it to several tensor-parallel GPUs adds collectives at many layers, and latency gets worse. If capacity permits, separate replicas may serve concurrent requests better.

**Follow-up: How would you decide?** Compare end-to-end latency and throughput on the same workload, and inspect communication traces. More GPUs are a resource choice, not a guaranteed speedup.

<a id="a-focused-practice-pass"></a>

## A two-minute interview answer

“A causal transformer predicts one token at a time. Prefill processes the known prompt and saves each layer's keys and values. Decode computes a new query and K/V, then reads the retained context; old queries are unnecessary. Cache size grows with layers, KV heads, sequence length and concurrent requests. Small decode batches often spend more time moving weights and KV than doing arithmetic. Batching improves reuse but can worsen user latency and consume more memory. Prefix caching avoids repeated prompt work, paging improves KV allocation, FlashAttention reduces attention IO, and quantization targets selected stored values. I would measure TTFT, token latency and memory before choosing an optimization.”

For full attention code, use the [one-page attention guide](../05_attention_mechanisms/index.html). Continue with [RL interview practice](42_rl_fundamentals.md) or return to the [two-week plan](../73_night_before_review/TWO_WEEK_PLAN.md).
