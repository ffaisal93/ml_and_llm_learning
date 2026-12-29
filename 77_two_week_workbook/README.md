# Topic 77: The Two-Week Workbook

Topic pages and focused practice sections hold what you need to say and write in an interview. The material includes the
equations with a plain-language gloss, code short enough to type from memory, and the questions with a
spoken answer for each. Every code block on every page was executed before it was published, and where a
result can be checked against a library — sklearn, PyTorch — it was checked and the agreement is stated
in the text.

This is the practice material. The schedule that routes you through it is
[the two-week plan](../73_night_before_review/TWO_WEEK_PLAN.md), and the compression pass for the last
evening is the rest of [topic 73](../73_night_before_review/README.md).

## Fundamentals for interviews with deep follow-up questions

These three single-page chapters build each topic from a concrete example instead of assuming you already know the mechanism. Each includes worked calculations, runnable code, failure analysis, answered follow-ups and a focused practice pass.

- [LLM systems: interview questions and follow-ups](41_llm_systems_fundamentals.md): 25 questions with short answers, one example each and answered follow-ups. Covers transformer computations, KV caching, prefill/decode, FLOPs, bandwidth, batching, paging and quantization. Use on Days 5 and 7.
- [RL for LLMs: interview questions and follow-ups](42_rl_fundamentals.md): 28 questions with short answers, one example each and answered follow-ups. Covers rollouts, verifiable and subjective rewards, human/AI preferences, reward models, PPO/GRPO/DPO, action masks and training failures. Use on Day 6.
- [Agent evaluation: interview questions and follow-ups](43_agentic_eval_fundamentals.md): 24 interview questions, each with a short spoken answer, one concrete example and answered follow-ups. Covers task success, judges, RAG, statistics, recovery, training and deployment. Use on Day 10.

## Evaluation-role interview practice

[Evaluation-role interviews: one-page preparation guide](40_eval_role_interviews.md).
A single focused read covering the four practical scenarios—judge replacement, infrastructure failures,
suite speed and dataset quality—plus 36 short follow-up answers and six sandbox questions on isolation, failures and recovery. Includes named methods with plain-language explanations, useful equations, implementation cues and toy examples
plus a final revision checklist.

## The pages

| Page | Covers |
|---|---|
| [Classical ML](01_classical_ml.md) | Linear and logistic regression, regularisation, bias-variance, trees, SVM, bagging and boosting. |
| [Optimization and training dynamics](02_optimization.md) | SGD through Adam and AdamW, normalisation, warmup, mixed precision, and how to read a broken loss curve. |
| [Optimizer evolution: from SGD to AdamW](36_optimizer_evolution.md) | The optimizer family as a sequence of fixes: direction, per-parameter scale, memory, bias correction, and decoupled weight decay. |
| [Activation-function evolution: from sigmoid to SwiGLU](37_activation_evolution.md) | The activation family as a sequence of gradient fixes: saturation, centring, dead units, smooth self-gating, and learned gates. |
| [Attention mechanisms: from alignment to efficient long context](38_attention_evolution.md) | Twenty mechanisms organized by role, KV sharing, sparsity, approximation, exact kernels, and serving memory—with intuition, tradeoffs, complexity, and interview code. |
| [The grind list: 122 questions answered](39_grind_list.md) | Every question from the 123ofAI AI/ML Grind List, answered in about a minute each. Roughly two hours spoken, so it fits a two- or three-day pass. |
| [Evaluation metrics and A/B testing](03_evaluation.md) | Precision and recall through calibration and proper scoring rules, ranking metrics, and experiment design. |
| [Probability and statistics](04_probability_stats.md) | Bayes, expectation, MLE and MAP, KL divergence, and the scenario problems, each verified by simulation. |
| [Transformers and attention](05_transformers.md) | Scaled dot-product attention, multi-head shapes, the KV cache, and where the parameters live. |
| [Tokenization and positional embeddings](06_tokenization_positional.md) | BPE, sinusoidal encoding, RoPE and ALiBi, and why tokenization causes the failures it does. |
| [LLM training and alignment](07_llm_training.md) | Pretraining through SFT to PPO, GRPO and DPO, reward models, LoRA and QLoRA. |
| [LLM inference and serving](08_inference_serving.md) | Prefill versus decode, the roofline argument, PagedAttention, batching, quantisation, speculative decoding. |
| [Retrieval-augmented generation](09_rag.md) | Chunking, hybrid search, reranking, the RAGAS quartet, and what breaks at a million documents. |
| [Agents](10_agents.md) | The ReAct loop, tool design, loop control, memory, multi-agent failure, and MCP. |
| [Evaluating LLM and agent systems](11_agent_evaluation.md) | The four evaluation levels, trajectory scoring, LLM-as-judge and its biases, statistical deploy gates. |
| [Evaluation-role interviews: one-page guide](40_eval_role_interviews.md) | A fast preparation guide: four worked answers, 36 concise follow-ups, and sandbox failure/recovery practice, all on one page. |
| [ML system design](12_system_design.md) | The framework, capacity estimates, the tail math, monitoring and drift, canary and rollback. |
| [LLM security and safety](13_security.md) | The OWASP list, direct and indirect injection, the lethal trifecta, access control at retrieval time. |
| [The ML coding round](14_ml_coding.md) | Six primitives to write cold — softmax, cross-entropy, attention, k-means, k-NN, the training loop. |
| [The algorithms round](15_leetcode.md) | Binary search, sliding window, BFS and DFS, dynamic programming, heaps, graphs, and how to talk while coding. |
| [Linear algebra](16_linear_algebra.md) | Rank, SVD, eigendecomposition, PCA, condition number, and the matrix gradients backprop is built on. |
| [Conditional probability: worked problems](17_conditional_probability_problems.md) | Seventeen scenario problems worked end to end, every answer confirmed by simulation. |
| [The breadth round: machine learning](18_breadth_ml.md) | 68 rapid-fire questions — generative versus discriminative, the L1 and L2 priors, bias-variance, ensembles, gradient boosting. |
| [The breadth round: NLP and deep learning](19_breadth_nlp.md) | 79 questions — activations, normalisation, sequence models, embeddings, metrics, and the "why not just do the simple thing" family. |
| [The breadth round: LLMs and modern systems](20_breadth_llm.md) | 70 questions — scaling, RLHF and GRPO, LoRA parameters, inference, retrieval, agents, safety. |
| [Sliding window: every variation](21_sliding_window.md) | The four templates, the at-most-k trick, 21 worked problems, and the one case where a window is the wrong pattern. |
| [Arrays and hash tables](22_arrays_hashing.md) | Deciding what to key on, prefix sums in a hash map, and 22 problems from two-sum to first missing positive. |
| [Two pointers](23_two_pointers.md) | Converging, fast-and-slow, and cycle detection; k-sum reduction with the duplicate skipping worked out. |
| [Binary search](24_binary_search.md) | One half-open invariant used everywhere, boundary searches derived from it, and binary search on the answer. |
| [Trees](25_trees.md) | Choosing the traversal by what the node needs, and the return-one-thing-record-another shape behind four hard problems. |
| [Graphs](26_graphs.md) | Naming the nodes and edges before the algorithm, the grid as a graph, multi-source BFS, topological sort, union-find, Dijkstra. |
| [ML system design case studies](27_system_design_case_studies.md) | Sixteen designs worked end to end with a whiteboard diagram each: survey text, driver analysis, response quality, summarisation and alerting; the classics; and six internal platform systems — benchmarking under privacy, historical re-scoring, annotation, redaction, natural-language query, survey quality. |
| [Stack and monotonic stack](28_stack.md) | Next-greater in disguise, the sentinel trick, largest rectangle, 20 problems. |
| [Heap and priority queue](29_heap.md) | Why the k largest needs a min-heap, the two-heap median, 16 problems. |
| [Linked lists](30_linked_list.md) | Dummy heads, pointer discipline, reversing a sublist, LRU cache, 18 problems. |
| [Backtracking and tries](31_backtracking.md) | The shape of the choice, the duplicate-skip guard, pruning that actually matters, 19 problems. |
| [Dynamic programming I](32_dp_one_dimension.md) | Defining the state in one sentence, space reduction, 19 problems including Kadane and both coin changes. |
| [Dynamic programming II](33_dp_two_dimensions.md) | One two-string table read three ways, grids, intervals, 18 problems. |
| [Intervals and greedy](34_intervals_greedy.md) | Sort by start or by end, the sweep line, the exchange argument, 20 problems. |
| [Matrices, maths and bit tricks](35_matrix_math_bits.md) | The tricks you memorise rather than derive, 22 short problems. |

## How to use a page

Read the equations once. Then close the page and write the code from a blank file. Then read the
questions and say your own answer aloud BEFORE reading the one given. The gap between what you said and
what is written is the thing to work on, and it is almost always the same two things: the failure mode
you did not name, and the tradeoff you did not state.

Recognition and recall are different skills, and only recall gets tested. Reading a page twice feels
like progress and is not.

## The breadth round is a different exam

Pages 18 to 20 are shaped differently from the rest, because a breadth round is. The interviewer asks
twenty short questions in forty minutes and wants about a minute on each: the direct answer, then the
equation or the mechanism, then one sentence of consequence. Therefore those answers carry no separate
spoken block — the answer is already written the way you would say it.

The habit that carries that round is to stop talking. Answer, then wait. A candidate who talks for four
minutes on question one fails even when every sentence is correct.

Where a question has a real derivation or turns on a number, the answer carries two extra blocks.
**Walk the derivation** gives the reasoning as two to four named steps, in the order you would speak
them. **With numbers** works one small case with real arithmetic and ends with the single sentence the
numbers reveal. Every figure in those blocks was computed, not recalled.

Q6 on the machine-learning page, on logistic regression, is the shape the rest follow.
