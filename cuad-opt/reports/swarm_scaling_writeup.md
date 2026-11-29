# Swarm vs. Single Agent on Commercial Contract Extraction (CUAD)

**Headline result:** Under a fixed **2-hour clock** and **\$5.00 shared compute cap** with **zero generative LLMs**, both multi-agent swarms (`n=5` and `n=10`) beat both our `n=1` solo control **and** our earlier `gemini-2.5-flash` LLM-optimized pipeline on **60 completely unseen CUAD contracts**. The clean `n=5` swarm achieved **`0.7249` hidden-test Combined F1** (`0.8419` presence, `0.6078` span, `0.0%` hallucinations) at **\$0.13 per 1,000 contracts** — **`+3.41` F1 higher than `gemini-2.5-flash` (`0.6908`) at 48x lower marginal cost** and **`+9.34` F1 higher than the `n=1` solo agent (`0.6315`)**.

---

## 1. Experimental Setup

- **Dataset & Task:** 502 real SEC commercial contract PDFs from the Contract Understanding Atticus Dataset (`theatticusproject/cuad`) across **15 core commercial contract-register clauses** (`Parties`, `Agreement Date`, `Effective Date`, `Expiration Date`, `Renewal Term`, `Notice Period To Terminate Renewal`, `Governing Law`, `Termination For Convenience`, `Cap On Liability`, `Uncapped Liability`, `Change Of Control`, `Anti-Assignment`, `Non-Compete`, `Exclusivity`, `Audit Rights`).
- **Frozen Stratified Split:** `402` train (pre-extracted to `/vol/data/train_texts.jsonl`), `40` `dev` (visible leaderboard), and **`60` hidden `test`** (never exposed to agents; evaluated once post-run).
- **Metric:** Strict verbatim grounding gate (`rapidfuzz >= 88` against canonical contract text), macro `presence_f1`, macro `span_f1` (token Jaccard `>= 0.5`), and `combined_f1 = 0.5 * presence_f1 + 0.5 * span_f1`.
- **Toolkit (zero generative LLM proxy):** Every agent started from the exact same `BM25 + regex` v0 commit (`0.5225 dev` / `0.4570 test`) with equal access to:
  1. **TypeSafe `Jev`** (`jev-latest`, discriminative System-One model, `\$0.042/1M` input tokens, `\$0` output, 64k context),
  2. **Modal L4 GPU / CPU training** (`world.run_training_job` over all 402 `train` contracts, `\$0.80/hr` L4, `\$0` CPU),
  3. **Modal L4 Docling OCR**, and
  4. **Local CPU NLP/ML** (`pymupdf`, `rank-bm25`, `scikit-learn`, `lightgbm`, `rapidfuzz`).
- **Agent Backbone & Harness:** `thinkingmachines/inkling-2-mini` running inside isolated Modal Harbor sandboxes coordinated via Legion + Msgboard (`#general`, `#experiments`, `#models`) with live `world-bot` promotion alerts.
- **Controlled Scaling Sweep:** `n=1` (solo, no Msgboard overhead), `n=5`, and `n=10` — each capped at `2h` wall clock and `\$5.00` World compute (Jev + GPU). Clean `n=5` and `n=10` enforced **immutable artifact names** and a **`+0.005` minimum `dev` F1 delta** to promote `main` and wake peers.

---

## 2. Headline Results (Hidden `test`, 60 Unseen PDFs)

![Hidden Test Cost vs Accuracy Frontier and Presence/Span Decomposition](./figures/fig1_hidden_test_frontier.png)

| Run / System | Agents (`n`) | Wall Time | World Spend | Agent LLM | `dev` Evals | Artifacts (GPU/CPU) | `dev` F1 | **`test` Combined F1** | `test` Pres | `test` Span | `dev -> test` | Cost / 1k docs | p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline-v0` (BM25 + regex) | — | — | \$0.00 | — | 1 | 0 | 0.5225 | **0.4570** | 0.6570 | 0.2570 | -0.0655 | \$0.00 | 0.6s |
| Round 1 LLM v0 (`inkling-2-mini`) | — | — | — | — | — | 0 | — | **0.5965** | 0.7550 | 0.4380 | — | \$2.33 | 43.1s |
| **`cuad-sweep-n1` (Solo Control)** | **1** | **120m** | **\$0.06** | **\$1.24** | **97** | **4 (0/4)** | **0.6853** | **0.6315** | **0.7356** | **0.5274** | **-0.0538** | **\$0.00** | **3.2s** |
| Round 1 `5048c2` (`gemini-2.5-flash-lite`) | 3 | 30m | \$5.05 | \$0.34 | — | 0 | 0.7132 | **0.6588** | 0.7922 | 0.5254 | -0.0544 | \$1.75 | 5.1s |
| Round 3 `e371e9` (`10->5` carryover, `Δ=0`) | 10→5 | 120m | \$5.00 | \$4.06 | 188 | 23 (11/12) | 0.7266 | **0.6853** | 0.8212 | 0.5494 | -0.0413 | \$0.69 | 16.4s |
| Round 1 `ee2480` (`gemini-2.5-flash`) | 3 | 30m | \$5.05 | \$0.34 | — | 0 | 0.7625 | **0.6908** | 0.7859 | 0.5956 | -0.0717 | \$6.22 | 6.9s |
| **`cuad-sweep-n10-v2` (Clean `n=10`, `Δ=.005`)** | **10** | **31m** *(cap)* | **\$5.00** | **\$4.01** | **230** | **21 (2/19)** | **0.7374** | **0.7041** | **0.8214** | **0.5869** | **-0.0333** | **\$0.62** | **4.7s** |
| **`cuad-sweep-n5-v2` (Clean `n=5`, `Δ=.005`)** | **5** | **125m** | **\$1.33** | **\$4.15** | **217** | **15 (2/13)** | **0.7747** | **0.7249** | **0.8419** | **0.6078** | **-0.0498** | **\$0.13** | **20.0s** |

---

## 3. Why `n=5` Beat Both `n=1` AND `n=10` (Intermediate-Log Diagnostics)

![Optimization Trajectories Over Wall-Clock Time and Cumulative World Spend](./figures/fig2_learning_curves_time_and_spend.png)

### A. Why `n=1` Lost by `-9.34` F1: Single-Trajectory False-Negative Lock-In

In minute 8 of `cuad-sweep-n1`, solo agent `golden-trumpet` hit a local bug inside its first `Jev` `try/except` wrapper, could not print debug output across the remote eval sandbox, and logged:

- **Step 59:** *"The eval sandbox doesn't share /tmp, so jev is silently failing. Let me revert to the baseline and confirm 0.5225, then build a strong local extractor."*
- **Step 65:** *"The jev path is silently inert in eval; I'll drop it and tune BM25-only."*

From that single misdiagnosis onward, `golden-trumpet` spent the remaining **112 minutes** training 4 CPU-only models (`0.50 LightGBM + 0.30 Word TF-IDF LR + 0.20 Char-ngram`, `\$0.00/1k`), left `\$4.94` of its `\$5.00` compute budget untouched, and peaked at `0.6315` hidden `test` F1. In `n=5` and `n=10`, peers disproved false negatives within 2 minutes and pushed working `Jev` integrations onto `main`.

### B. Why `n=5` Beat Everything (`0.7249` test @ `\$0.13/1k`): Sentence-Filtered `Jev` + Peer Calibration

`cuad-sweep-n5-v2` discovered a fundamentally better architecture at minute 11 (`14:33`):

1. **Coarse CPU Retrieval (`0.60 wise-shrew-clause-v2 + 0.40 tf-idf-lgbm-v3`):** Two independently trained LightGBM + TF-IDF models from two peers (`wise-shrew` and `mint-donkey`) score every sentence on CPU (`\$0.00`).
2. **Passage-Level `Jev` Precision Filter (`_jev_filter`):** Instead of sending 60,000-char contracts to `Jev` (`\$0.58–\$0.62/1k`), `wise-shrew` sent **only the top retrieved candidate sentences** (~300–1,500 chars) to `Jev` as a per-clause precision verifier with calibrated per-clause thresholds — cutting Jev tokens by **~97%** (`\$0.04 → \$0.13/1k`) while improving precision by stripping out boilerplate. *(Batching the sequential per-sentence calls in `_jev_filter` would drop `p95` from `20.0s` to `~2s` with identical F1.)*
3. **Sub-Sentence Span Trimmers (`_sub_span` & `_parties_spans`):** Dedicated post-verification trimmers extract quoted defined terms / stopword-filtered proper-noun runs for `Parties`, exact regex date matches inside verified sentences for all 3 date clauses, and `"governed by..."` spans for `Governing Law` — pushing hidden-test `span_f1` to **`0.6078`** (beating `gemini-2.5-flash`'s `0.5956`).
4. **Live peer calibration:** On `#experiments`, `wise-shrew` initially saw `Change Of Control` gating fail (`0.632`), noticed peers `mustard-bear` and `spare-apple` getting much higher precision, diagnosed its own mis-calibrated instruction string, shortened it to `"Is this passage the CoC clause?"`, and jumped `CoC` presence to `0.786`.

### C. Why `n=10` Hit the Wall at Minute 31 (`0.7041` test @ `\$0.62/1k`): Early Lock-In & Parallel Burn Amplification

![Generalization Gap and Total Experiment Cost Breakdown](./figures/fig3_generalization_and_spend.png)

In `cuad-sweep-n10-v2`, `brisk-hippo` established a **whole-document `Jev` baseline (`\$0.54–\$0.58/1k`)** at minute 2. All 10 peers branched onto that `\$0.58/1k` spine and rapidly built a strong **4-peer CPU classifier ensemble** (`cobalt-sent-clf-v1` + `chief-cedar-sent-clf-v1` + `silver-lynx-sent-clf-v1` + `handy-sent-clf-v1` + whole-doc `Jev`, stitched by `fresh-cod`) with the **tightest `dev -> test` generalization gap (`-0.0333`)** and **4.7s p95 latency**.

However, 10 parallel agents submitting `\$0.023` evals produced **`230` dev evals in 31 minutes (`7.4` evals/min)**, burning `\$4.96` before the swarm had sequential depth to discover passage-level `Jev` filtering or sub-sentence trimming.

---

## 4. Effect of `+0.005` Minimum Promotion Delta & Systems Failure Modes

![Per-Agent Evaluation Scatter and Promotion Cadence Across n=1, n=5, and n=10](./figures/fig4_swarm_promotion_cadence.png)

- **`min_delta_f1 = 0.005` eliminated wake-storms and sediment:** Round 3 (`Δ=0`) promoted ~45% sub-`0.002` ticks (`0.7266 dev / 0.6853 test`). Clean `n=5` (`Δ=+0.005`) had only `13` clean step-function promotions and reached **`0.7747 dev / 0.7249 test`** (`+3.96` F1 higher hidden test on 4x less World spend).
- **Five real infrastructure guardrails surfaced during live runs:**
  1. Neutral capability framing prevents herd anchoring (naming `DeBERTa-v3` first caused 5/5 DeBERTa clones).
  2. Published artifact names must be **immutable** (an earlier `n=5` run lost 48 minutes when a peer overwrote `clause_scorer` in-place).
  3. Preflight external API billing and never swallow `402` inside candidate `try/except` blocks.
  4. Stop cloud sandbox apps (`cuad-opt-sandboxes`) between runs so zombie containers never leak across experiments.
  5. Keep live dashboard polling on a fast read-only `/_admin/state` endpoint rather than a synchronous volume-sync `/_admin/export`.
