---
name: multi-agent-program-scheduling-and-tool-wait-kv
description: Schedule multi-turn agent DAGs, price tool-wait KV hold vs async host/NVMe offload, accelerate sub-agent fan-out via CoW + Cascade Attention + mid-prompt selective recompute, bound grammar caches, and enforce salted tenant isolation.
surprise_score: 8.0
surprise_tier: 3
effectiveness_score: 7.8
effectiveness_tier: 3
---

# Multi-Agent Program Scheduling & Tool-Wait KV Lifecycle

## When to Use

Load this skill when building or tuning an inference runtime for **multi-turn tool-use loops, multi-agent DAG workflows, parallel branch fan-out (`K >= 2`), heterogeneous JSON/grammar constraints, or multi-tenant prefix caching**:

- **HBM fills with paused KV blocks during `1–60 s` external tool calls**, triggering `14×` recompute thrash when fair schedulers interleave workflows without an async host offload tier.
- **Greedy longest-prefix-match (`LPM`) or per-call shortest-job scheduling starves cold-prefix sessions (`7×` p99)** or schedules non-critical leaf sub-agents ahead of critical-path blockers.
- **Sub-agent fan-out (`K` branches) re-reads identical system/tool-schema KV `K` times per decode step**, or reordered mid-prompt RAG/tool blocks invalidate suffix KV hashes.
- **Per-request JSON schema compilation leaks `250–380 MB` host RSS per schema**, or unsalted side caches (`mm_hash`, drafters, in-flight coalescers) leak cross-tenant state.

Deep-dive references: [`references/tool-wait-and-program-scheduling-matrix.md`](references/tool-wait-and-program-scheduling-matrix.md), [`references/fanout-cascade-and-tenant-isolation.md`](references/fanout-cascade-and-tenant-isolation.md), and [`docs/cross-pollination/multi-agent-and-multi-model-serving.md`](../../../docs/cross-pollination/multi-agent-and-multi-model-serving.md).

## Quantitative Crossovers & Equations

Let $L$ be context tokens, $b$ be KV bytes/token across all layers, $B = L \cdot b$, $R_{\text{pf}}$ be prefill throughput (`tok/s`), $\text{BW}$ be host/storage link bandwidth (`B/s`), and $T_{\text{tool}}$ be external tool-wait duration (`s`):

1. **Tool-Wait Offload vs. Recompute & Hold Crossover (`Laws 1–2`)**:
   $$\rho = \frac{2 b \cdot R_{\text{pf}}}{\text{BW}} \quad (\text{write-through read-only: } \rho_{\text{load}} = \frac{b \cdot R_{\text{pf}}}{\text{BW}}), \qquad T^* = \frac{2 B}{\text{BW}} + \frac{w}{\mu \cdot \text{BW}}$$
   Offload strictly beats recompute iff **$\rho < 1$**. Under HBM contention, `Hold` beats `Offload` iff $T_{\text{tool}} < T^*$ ($T^*_{\text{prefetch}} = 2B/\text{BW}$ when tool-return notice arrives $\ge B/\text{BW}$ early). Unpinned `Soft-Hold` blocks survive in LRU with $P_{\text{surv}}(T) \approx \exp(-T \cdot r_{\text{alloc}} / C_{\text{ahead}})$. System stability requires $\rho_{\text{eff}} = \rho_0 (1 + m \cdot \kappa) < 1$: **always deploy async host-RAM offload (cutting $\kappa$ by $1/\rho_{\text{load}}$) before enabling workflow-interleaving schedulers**.

2. **Hybrid Recurrent Checkpoint Spacing & TPOT-Safe Chunk Size (`Laws 1 & 4`)**:
   $$\Delta^* = \sqrt{\frac{2 L \cdot S_{\text{rec}} \cdot T_{\text{tool}} \cdot \lambda \cdot R_{\text{pf}}}{P_{\text{div}}}}, \qquad C^* = \left\lfloor \frac{F \cdot \left(\text{TPOT}_{\text{SLO}} - B_{\text{dec}} / \text{BW}_{\text{mem}}\right)}{2 P_{\text{active}}} \right\rfloor$$
   Non-trimmable `GDN`/`Mamba2` state ($S_{\text{rec}}$ bytes) combines boundary probes (`user_turn`, `pre_think`, `post_tool`) with $\Delta^*$ periodic snapshots and endpoint-only `forkable_at` guards. Snap $C^*$ down to canonical batch-invariance grid multiples (`256`/`512`) and yield cooperatively when $2 L_{\text{short}} \le L_{\text{long}}$.

3. **Cascade Fan-Out Crossover ($P^*$) & Chained Isolation Key (`Law 5`, `Gate G9`)**:
   $$P^* = \frac{L_{\text{layers}} \cdot t_{\text{ovh}} \cdot \text{BW}_{\text{mem}}}{(K - 1) \cdot b}$$
   Switch $K$-way shared-prefix decode from flat CoW paged attention to 2-stage `CascadeAttention` (`merge_states` base-2 online LSE) iff $K \ge 2$ and $P > P^*$. Key every block by chained SHA-256 over `(parent_hash, tokens, mm_spans, pos_3d)` seeded at block 0 with `(cache_salt, model_digest, weight_version, adapter_id_ver, numerics_id)`.

## Step-by-Step Optimization Recipe

1. **Implement the 4-tier Tool-Wait KV lifecycle (`Hold -> Soft-Hold -> Async Offload -> Recompute`)**:
   - On turn completion (`finish_reason == tool_calls`), drop active `ref_cnt` to `0` (`Soft-Hold` in hash-indexed LRU scored by Laplace marginal worth $w_i = (p_i - p_{\text{fallback}})\frac{h_i+1}{\ell_i+2}$) **and** asynchronously DMA dirty tail blocks to L2 pinned host RAM on a dedicated copy stream whenever $\rho < 1$.
   - For hybrid recurrent + attention models, run 3-probe synthetic `0xE000` template renders at admission to snapshot before `<think>` stripping and tool-call boundaries, enforce `forkable_at` endpoint-only reuse on recurrent layers, and strip volatile harness headers so history stays append-only.
2. **Schedule by Program/Critical-Path Attained Service (`PLAS`/`ATLAS`) + Bounded LPM + Monotone Swap**:
   - Aggregate GPU service $A_{\text{crit}}(w)$ across each agent `workflow_id`'s ancestor chain into $4$ discretized MLFQ quanta (`Q_{k+1} = 2 Q_k`) with hard `20–30 s` starvation promotion.
   - Break ties **only inside a bounded cohort (`W = 64`)** by longest prefix match (`bounded_lpm`), never globally.
   - Stamp active sessions with monotonic birth time `t0`: under HBM pressure, **evict youngest (`max t0`) to RAM first; restore oldest (`min t0`) swapped session first** to eliminate swap limit cycles.
3. **Accelerate sub-agent fan-out, in-flight cold bursts, and mid-prompt RAG**:
   - Coalesce simultaneous cold identical-prefix sub-agents onto `0` follower KV slabs until leader prefill completes (`shared_with_prompt_of`), then fork via refcounted CoW / 64-bit cell owner bitmasks.
   - Enable 2-level `CascadeAttention` dynamically when $K \ge 2$ and shared prefix $P > P^*$. For reordered mid-context RAG/tool chunks, inverse/forward re-RoPE cached chunk keys and selectively recompute only the top `~15%` highest-KV-deviation tokens (`CacheBlend`).
4. **Bound structured-output FSM compilation and thread `cache_salt` everywhere**:
   - Maintain a size-bounded (`~1 GiB`) background LRU cache of compiled grammar tables; allocate per-request lightweight `GrammarMatcher` cursors writing into pinned UVA bitmask rows `[R, ceil(V/32)]` (skipping rejected speculative subtrees via Euler-tour `dead_until`).
   - Propagate `(cache_salt, weight_version, adapter_id_ver, numerics_id)` across L1/L2/L3 KV, multimodal encoder caches, in-flight coalescers, speculative ngram/EAGLE proposers, and prefix-aware routers.
5. **Validate thresholds with the bundled stdlib advisor**:
   - Run `python skills/common/multi-agent-program-scheduling-and-tool-wait-kv/scripts/agent_scheduler_and_kv_advisor.py --self-test` and query `tool-wait`, `chunk`, `fanout`, `schedule`, and `keycheck` for target hardware.

## Cross-Engine Evidence

| Runtime | Commit / Module | Mechanism | Measured / Verified Effect |
| :--- | :--- | :--- | :--- |
| `SGLang` | `#48409`, `#34012`, `#50122`, `HiRadixCache` | `W=64` `bounded_lpm` + L1/L2/L3 async write-through + `T-LRU` / `StateCost` | Eliminates `7×` cold-prefix p99 starvation & `14×` tool-wait recompute thrash |
| `vLLM V1` | `#59335` (`b67dfdd2`), `#45087` (`11eb6a2b`) | Immutable adapter identity + `cache_salt` APC keys; `1 GiB` XGrammar LRU cache | Fixes stale-KV adapter collisions & `250–380 MB/schema` host RSS leak |
| `Magnitude` | `#309` (`5360997a`), `prefix_cache.rs`, `preparation.rs` | `0`-slab in-flight peer coalescing + `0xE000` 3-probe + Laplace $w_i$ + `forkable_at` | Zero duplicate cold fan-out slabs; safe hybrid recurrent endpoint branching |
| `Basalt` | `session_engine.cpp:1789`, `43e47bd0` | Monotone `t0` newest-out/oldest-in RAM swap + `BYIELD` + SHA-256 scoped disk KV | Zero swap oscillation under overload; cooperative short-turn latency protection |
| `FlashInfer` & `ExecuTorch` | `cascade.py:303`, `cell_cache.cpp:103` | Base-2 online LSE `MultiLevelCascadeAttentionWrapper`; 64-bit bitmask `seq_clone` | Single shared-prefix KV read across $K$ branches; $O(\text{cells})$ zero-copy fork |

## Anti-Patterns & Reverted Traps

- **Never enable workflow-interleaving / fair scheduling without async host KV offload when $\sum B_{\text{paused}} > B_{\text{HBM}}$**: Maximizing concurrent paused sessions drives $m \to 1$ and $\rho_{\text{eff}} > 1$ (**`14×` goodput collapse**, `Opus B16`).
- **Never run unbounded global longest-prefix-match (`LPM`)**: Chatty warm cohorts starve cold-prefix requests by **`7×+` p99** (`SGLang #48409`, `Opus B17`); cap LPM lookahead to `W = 64` with aging.
- **Never evict oldest active slots or restore newest swapped slots**: Causes limit-cycle swap ping-pong (`Opus B19`).
- **Never omit `cache_salt` from `EncoderCacheManager` (`mm_hash`), in-flight coalescers, or speculative drafters**: Leaks cross-tenant prompt/image presence even when token KV blocks are salted (`Opus B22`).
- **Never slice interior positions of recurrent (`GDN`/`Mamba`) or draft-coupled checkpoints**: Corrupts recurrent state summaries (`Magnitude prefix_cache.rs:2591`).

## Verification Contract

1. **Gate `G9` (Multi-Tenant & Version Isolation)**: Replay identical text + multimodal prompts across two distinct `cache_salt` tenants, swapped adapter versions, and post-reload weights; assert **zero** cross-hits across L1/L2/L3 KV, encoder caches, coalescers, and drafters.
2. **Gate `G10` (Tool-Loop Goodput, Fairness & Bounded RSS)**: On a 64-workflow DAG trace (`1–30 s` tool waits, `4`-way fan-out, 10% cold prefixes, 32 JSON schemas at >90% HBM), verify $\rho_{\text{eff}} < 0.95$, cold p99 TTFT $\le 2.5\times$ median, decode p99 TPOT $\le 1.05\times$ SLO, `0` swap oscillations, and grammar RSS $\le 1.1\times$ LRU cap.
3. **Gate `G1/G2` (Cascade & Re-RoPE Accuracy)**: Verify `CascadeAttention` matches flat paged attention within `lossless` tier (`KL p99 <= 1e-4`), and selective `CacheBlend` recompute stays within `quantized` tier (`KL p99 <= 5e-3`) on [`dual_accuracy_gate.py`](../../../skills/common/five-gate-verification-and-negative-results/scripts/dual_accuracy_gate.py).
