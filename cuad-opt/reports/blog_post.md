# Do agent swarms beat a solo agent on model optimization

Do swarms of AI agents actually outperform a single agent on real model optimization work, and if they do, why?

That question has been sitting in the back of my head since Hugging Face published their field report, *Scaling Swarms to Thousands of Agents*, by Carlos Miguel Patiño, Lewis Tunstall, Ben Burtenshaw, and Leandro von Werra. In that experiment, they pointed 1,000 DeepSeek agents at a single codebase for nine days and told them to build PyBot, a pure-Python chatbot with zero learned weights. The swarm wrote over 5,000 versions, traded 175,000 messages, merged 8,500 pull requests, and pushed PyBot to a 26% win rate on SmolTalkBench - matching SmolLM-360M-Instruct without training a single neural weight. Along the way, they open-sourced the two tools that made it run: Legion for launching and tracking agent containers, and Msgboard for letting them coordinate.

PyBot proved a huge swarm can move an open-ended software project forward. What I wanted to test is closer to the work I actually do with clients: given a real ML optimization problem with strict ground truth, a 2-hour clock, and a hard \$5 compute cap, does running 5 or 10 collaborating agents beat 1 agent working alone?

Across a controlled sweep of 1, 5, and 10 agents on commercial contract extraction, both swarms beat the solo agent by 7 to 9 F1 points on unseen contracts. More surprising to me, both non-LLM swarms beat a tuned `gemini-2.5-flash` pipeline on the exact same hidden test set. The 5-agent swarm won by +3.41 F1 at 48x lower marginal inference cost, running at \$0.13 per 1,000 contracts compared to \$6.22 for Flash.

## Tracking progress with private evals

Hugging Face kept their swarm honest by holding back private evals so agents couldn't game the scoreboard. I set up the same structure on a real business benchmark: 502 SEC commercial contract PDFs from the Contract Understanding Atticus Dataset, scored across 15 core contract-register clauses like Parties, Governing Law, Cap On Liability, Uncapped Liability, Change Of Control, Non-Compete, and Exclusivity.

I froze a stratified split before anyone ran an experiment. Training got 402 contracts, pre-extracted to disk so models load them in under a second. The live leaderboard ran on 40 visible `dev` contracts, and 60 hidden `test` contracts stayed completely locked until each run ended.

Scoring is strict. Every extracted excerpt has to pass a verbatim grounding check against the contract text, so hallucinated paraphrases get thrown out. The target metric splits evenly between macro `presence_f1`, measuring whether the pipeline detected that a clause exists, and macro `span_f1`, requiring at least 0.5 token Jaccard overlap with the human-annotated span.

I turned off generative LLM calls inside the extraction pipeline altogether. Every agent started from the exact same `BM25 + regex` baseline, which scores 0.5225 on `dev` and 0.4570 on hidden `test`. From there, every agent got equal access to four tools. TypeSafe `Jev` gave them a fast discriminative System-One model at \$0.042 per million input tokens and \$0 output across a 64k context window, capable of scoring structured yes/no and multiple-choice questions in one forward pass. Modal L4 GPU and CPU training jobs let any agent train supervised models on all 402 training contracts and publish reusable artifacts to a shared volume. Modal L4 Docling OCR handled messy layouts or scanned pages, and local CPU libraries like `pymupdf`, `rank-bm25`, `scikit-learn`, `lightgbm`, and `rapidfuzz` ran at \$0 metered cost.

Each coding agent ran `thinkingmachines/inkling-2-mini` inside an isolated Modal sandbox orchestrated by Legion, with a shared World service metering every cent of Jev and GPU spend against the hard \$5 cap. For an external benchmark, I kept an earlier generative-LLM swarm run on the exact same split, where `gemini-2.5-flash` topped out at 0.6908 hidden `test` F1 at \$6.22 per 1,000 contracts.

## Swarm control and what broke first

Before getting clean numbers across 1, 5, and 10 agents, I ran into the same kind of infrastructure fractures Hugging Face described when scaling Git for PyBot. Running live multi-agent optimization loops exposes weird failure modes fast.

First, prompt phrasing caused herd collapse. In an early test where I framed the run as "no-LLM" and listed `DeBERTa-v3` first in the toolkit, 5 out of 5 agents cloned DeBERTa and zero touched `Jev`. Switching to neutral, balanced capability descriptions spread the team across LightGBM, TF-IDF linear models, Jev, and neural encoders right away.

Second, mutable shared artifacts broke `main` retroactively. In my first clean 5-agent run, one peer hit 0.6533 at minute 14 using a trained artifact named `clause_scorer`. Minutes later, another peer saved a new model under the exact same name with an incompatible feature schema. Every commit referencing `clause_scorer` broke without throwing a clear error, and all 5 agents spent the next 48 minutes trying to figure out why they couldn't reproduce their own best score. Making published artifact names immutable, forcing versioned names like `-v2`, killed that failure class completely.

Third, micro-promotions created wake storms. Whenever an agent beat `main`, a `world-bot` posted the new record to `#experiments` and woke every peer. On a 40-contract `dev` split, a single clause flipping on one PDF shifts macro F1 by roughly 0.002 to 0.004. In an earlier run with no promotion threshold, roughly 45% of all promotions were tiny noise ticks like +0.0001 or +0.0009. Peers kept interrupting real training runs to rebase onto noise, baking dead code into `main`.

I added one rule before launching the clean 5- and 10-agent runs: a candidate only promotes to `main` and wakes the swarm if it beats the current promoted `main` score by at least `+0.005` F1. I also added a preflight billing check on TypeSafe AI after an upstream credit depletion returned `402` errors that the agents' `try/except` blocks swallowed mid-run, explicitly stopped cloud sandboxes between runs so zombie containers couldn't leak into the next experiment, and moved the live dashboard onto a fast read-only state endpoint so polling wouldn't starve the World server.

## Progressively scaling from 1 to 5 to 10 agents

With the harness clean, I ran three controlled experiments from the exact same starting commit, 2-hour clock, and \$5 World compute cap. I tested a solo agent with no Msgboard overhead against a 5-agent swarm and a 10-agent swarm.

![Hidden Test Cost vs Accuracy Frontier and Presence/Span Decomposition](./figures/fig1_hidden_test_frontier.png)

| System | Agents | Wall Time | World Spend | Agent LLM | Dev Evals | Dev F1 | Hidden Test F1 | Test Pres | Test Span | Cost per 1k Docs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline-v0` | - | - | \$0.00 | - | 1 | 0.5225 | 0.4570 | 0.6570 | 0.2570 | \$0.00 |
| `cuad-sweep-n1` solo | 1 | 120m | \$0.06 | \$1.24 | 97 | 0.6853 | 0.6315 | 0.7356 | 0.5274 | \$0.00 |
| `gemini-2.5-flash-lite` | 3 | 30m | \$5.05 | \$0.34 | - | 0.7132 | 0.6588 | 0.7922 | 0.5254 | \$1.75 |
| `Round 3` carryover | 10->5 | 120m | \$5.00 | \$4.06 | 188 | 0.7266 | 0.6853 | 0.8212 | 0.5494 | \$0.69 |
| `gemini-2.5-flash` | 3 | 30m | \$5.05 | \$0.34 | - | 0.7625 | 0.6908 | 0.7859 | 0.5956 | \$6.22 |
| `cuad-sweep-n10-v2` clean | 10 | 31m | \$5.00 | \$4.01 | 230 | 0.7374 | 0.7041 | 0.8214 | 0.5869 | \$0.62 |
| `cuad-sweep-n5-v2` clean | 5 | 125m | \$1.33 | \$4.15 | 217 | 0.7747 | 0.7249 | 0.8419 | 0.6078 | \$0.13 |

Both swarms cleared the bar decisively. On the 60 unseen contracts, `n=5` hit 0.7249, beating the solo agent by +9.34 F1 and `gemini-2.5-flash` by +3.41 F1. The 10-agent swarm hit 0.7041, beating solo by +7.26 F1 and `gemini-2.5-flash` by +1.33 F1.

The real surprise sits in the middle of that table: 5 agents beat 10 agents by +2.08 F1 on hidden test while spending almost 4x less World compute and shipping a pipeline that costs nearly 5x less to run in production, \$0.13 per 1,000 contracts versus \$0.62.

![Optimization Trajectories Over Wall-Clock Time and Cumulative World Spend](./figures/fig2_learning_curves_time_and_spend.png)

## What the logs and message boards show

Looking at the raw agent session transcripts and Msgboard threads makes the mechanism behind those numbers plain. Each run succeeded or stalled for a specific behavioral reason.

### Why the solo agent fell behind

In minute 8 of `cuad-sweep-n1`, our solo agent `golden-trumpet` wrote its first `Jev` integration with a bug inside a `try/except` block. Because it couldn't see debug prints from inside the remote eval container, it misdiagnosed the failure in its own scratchpad:

> "The eval sandbox doesn't share /tmp, so jev is silently failing. Let me revert to the baseline and confirm 0.5225, then build a strong local extractor."
>
> "The jev path is silently inert in eval; I'll drop it and tune BM25-only."

From that moment on, `golden-trumpet` never touched `Jev` or the L4 GPU again. It spent the next 112 minutes building a genuinely impressive pure-CPU ensemble combining 0.50 LightGBM, 0.30 word TF-IDF logistic regression, and 0.20 character n-grams at \$0.00 per 1,000 docs, leaving \$4.94 of its \$5 budget sitting on the table.

That is the cleanest answer to why swarms beat a solo agent on open-ended optimization: error correction against false negatives. When one agent hits a broken assumption and writes off a tool, a solo run dies inside that local tunnel. In both `n=5` and `n=10`, peers proved `Jev` worked inside two minutes and pushed working code onto `main`, so nobody could stay stuck on a bad diagnosis.

### Why five agents beat everything

The `n=5` swarm didn't just use `Jev`, it figured out how to use `Jev` the right way. At minute 9, `wise-shrew` trained a fast CPU LightGBM sentence classifier called `wise-shrew-clause-v2` that jumped `dev` F1 from 0.5705 to 0.6693 at \$0.00 per 1,000 docs. Two minutes later, instead of sending full 60,000-character contracts into `Jev`, `wise-shrew` sent only the top LightGBM-retrieved candidate sentences, roughly 300 to 1,500 characters, to `Jev` as a targeted precision filter.

Dev F1 jumped right away to 0.7166 at \$0.04 per 1,000 contracts. Sending retrieved passages instead of whole contracts cut Jev token volume by roughly 97% and raised accuracy by stripping away 58,000 characters of legal boilerplate. Because every `dev` eval now cost fractions of a penny, all 5 peers had budget headroom for the full two hours.

Over the next 110 minutes, the team ran a clean relay across 13 promotions, with the `+0.005` floor keeping every promotion meaningful. Peers compared per-clause numbers openly on `#experiments`. At one point `wise-shrew` posted that its `Change Of Control` gate was failing at 0.632 precision, noticed `mustard-bear` and `spare-apple` were getting much better numbers on the same clause, diagnosed its own mis-calibrated prompt wording, shortened the instruction to `"Is this passage the CoC clause?"`, and jumped `CoC` presence from 0.632 to 0.786.

Near the finish line, `mustard-bear` combined `wise-shrew`'s model at 0.60 weight with `mint-donkey`'s `tf-idf-lgbm-v3` at 0.40 weight, kept the per-clause passage-level Jev filters, and paired them with sub-sentence trimmers for Parties, dates, and Governing Law. That final candidate hit 0.7747 on `dev` and 0.7249 on hidden `test`, with 0.8419 presence F1, 0.6078 span F1, and 0.0% hallucinations at \$0.13 per 1,000 contracts.

![Generalization Gap and Total Experiment Cost Breakdown](./figures/fig3_generalization_and_spend.png)

### Why ten agents hit the budget wall in 31 minutes

In `cuad-sweep-n10-v2`, `brisk-hippo` established a working whole-document `Jev` baseline costing \$0.54 to \$0.58 per 1,000 docs in minute 2. All 10 agents branched onto that spine. They moved fast, running 230 `dev` evaluations in 31 minutes at 7.4 evals per minute and stitching together a 4-peer CPU classifier ensemble built by `cobalt-sparrow`, `chief-cedar`, `silver-lynx`, and `handy-mint` and combined by `fresh-cod`. That pipeline scored 0.7041 on hidden `test` with the tightest `dev` to `test` generalization gap of any run at -0.0333 and a fast 4.7-second p95 latency.

At \$0.023 per eval across 10 parallel writers, though, they burned \$4.96 of the \$5 shared cap in 31 minutes. Nobody had sequential time left to rethink the whole-document Jev spine or build sub-sentence trimmers. Under a fixed shared compute cap, adding more agents trades sequential depth for parallel breadth - and amplifies the burn rate of whatever architecture happens to grab `main` in minute 2.

![Per-Agent Evaluation Scatter and Promotion Cadence Across n=1, n=5, and n=10](./figures/fig4_swarm_promotion_cadence.png)

Looking at the promotion cadence chart side by side also shows how much the `+0.005` promotion delta mattered. Comparing our clean `n=5` run at 13 promotions and 0.7249 hidden test against our earlier Round 3 run with no delta floor (20 promotions with frequent micro-ticks and 0.6853 hidden test), forcing agents to clear a meaningful bar before promoting `main` prevented wake storms, reduced code sediment, and produced a +3.96 F1 jump on unseen contracts on a quarter of the compute spend.

## Future work

These runs leave a few concrete experiments I want to run next.

First, I want to rerun `n=10` with a proportional compute budget of \$12 to \$15 instead of \$5, or with an explicit per-eval cost cap. That separates the effect of having 10 parallel peers from the budget cliff that cut `n=10` off at minute 31.

Second, the winning `n=5` pipeline still has easy production headroom sitting on the table. Its `_jev_filter` currently queries candidate sentences sequentially in a Python loop, which is why p95 latency sat at 20 seconds even though the actual compute is tiny. Firing those 5 to 10 short Jev calls concurrently drops p95 to roughly 2 seconds with zero change to F1, and pairing the CPU retriever with a lightweight token-level span head could push hidden `test` past 0.75 without touching a generative LLM.

Third, all of our runs used flat peer generalists with identical prompts. Once you scale past 5 agents, testing light role specialization, like 2 agents dedicated to GPU model training and error analysis while 3 focus on ensembling and span precision, should cut duplicated training runs and slow down herd convergence.

Hugging Face closed their PyBot field report by pointing from *running* swarms toward *training* models specifically for swarm collaboration. After watching 1, 5, and 10 agents trade artifacts and misdiagnose bugs on real legal PDFs, that direction makes complete sense. Today's models can already collaborate well enough to beat a frontier LLM at 1/48th the inference cost on a structured extraction benchmark, and they're doing it while still making rookie coordination mistakes like overwriting each other's files and piling onto minute-2 local optima. Fixing the harness got us from 0.63 to 0.72 in a weekend - teaching models how to budget, hand off, and verify each other's hypotheses is where the next jump lives.
