# Hulder design

How Hulder works and why: the problem, the deliverables, the design decisions, the statistical method behind `hulder check`, the experiment and the roadmap. The [README](../README.md) is the user guide. Results are in [`docs/results/`](results/), and the terms used here are defined in [`CONTEXT.md`](../CONTEXT.md).

## 1. The problem

> **Status of this section.** The prior-art claims below were gathered from search results and paper summaries, not from reading every source in full. Items marked † are listed in §12 and must be verified before anything is built on them.

Frontier labs now screen traffic with **activation probes**, small classifiers that read the served model's own hidden states. Because those activations are computed during generation anyway, a probe costs almost nothing compared with running a second LLM as a judge. Anthropic (Constitutional Classifiers++) and Google DeepMind (production probes for Gemini, arXiv 2601.11516) both published in January 2026 on making probes production-ready, and both converged on a **probe-first cascade**: a cheap probe screens all traffic, and an expensive LLM classifier only sees flagged cases. GDM reports using the LLM less than 10% of the time while getting a lower false-negative rate than the LLM alone.†

Two gaps follow from that.

**Gap 1. Self-hosters don't have this.** Teams serving open models on vLLM typically bolt on guardrails via NeMo Guardrails, LLM Guard or LlamaFirewall, and use a separate guard model (e.g. Llama Guard on its own vLLM server) for model-based checks. That is the expensive pattern. Existing open-source probe tooling is either research-grade or not in a production engine:
- `vllm-lens` runs probes and hooks inside vLLM but forces `enforce_eager=True`, disabling CUDA graphs, which costs throughput.†
- IBM's `vLLM-Hook` targets inspection and steering for research.†
- `AIsafePy` has a probe tier in its cascade, but probe features only work on HF Transformers, not a serving engine.†

Gap 1 is the adoption argument for the whole project, so it is the first thing to verify.

**Gap 2. Probes are calibrated against one serving configuration, and teams keep changing it.** Weight quantization (FP8, AWQ int4), FP8 KV cache, engine upgrades and batching changes all perturb the hidden states a probe reads. The probe's threshold was chosen on the old numbers. The failure is silent in one of two ways:
- scores drift up, the false-positive rate climbs, escalations to the expensive judge multiply, and the cost savings evaporate (and the judge can be overloaded); or
- scores drift down, real attacks slip under the threshold, and nobody notices because the monitor is the thing that degraded.

GDM explicitly names robustness to distribution shift as a hard open problem for probes. Related work shows ordinary typos break single-position probes ("Latent Undertow", arXiv 2609.15994) and studies probe robustness to inference-time numerical non-determinism ("Same Probe, Different Numbers", arXiv 2609.31796). **The deliberate serving-config changes teams make to cut cost are the gap this project targets.** 2609.31796 is the closest prior work and has been read in full. It keeps weights fixed, runs in HF Transformers rather than a serving engine, and reports accuracy and verdict flips rather than FPR/FNR at a tuned threshold or recalibration, so the plan is unchanged.

## 2. What this project is

A tool people should actually use. Three deliverables, in priority order.

1. **`hulder check`**, a release gate shipped as a pip-installable library with a thin CLI and a GitHub Action (§4). It checks any **scorer**, meaning any thresholded score derived from a model, under two serving configs. Activation probes are the flagship case. Given reference and candidate scores (or activations plus a probe) on the same labelled examples, it answers three questions with honest uncertainty. Did the scores shift? Does the scorer still separate the classes? If only the threshold is stale, what is the recalibrated threshold for the same target FPR? It returns a verdict, and the CLI turns that into a CI exit code (§4).
2. **The vLLM runtime plugin.** In-server probe scoring at production settings (CUDA graphs intact, no host-device sync on the hot path), with metrics and drift alarms.
3. **The benchmarks page.** The experiment, run with the tool: train a linear probe on open models, serve them under several serving configs, and publish what `hulder check` says about each. It demonstrates the tool and is reported in full whatever it shows.

The probe-first cascade (gateway, bounded escalation queue, LLM judge, failure policies) is an **example deployment** that shows the plugin and gate in a realistic stack, not a deliverable of its own.

**What the gate can detect so far (measured on synthetic scores).** These numbers come from 1,000 simulated runs per row, with about 1,200 benign and 900 attack examples and a 1% false-positive target. They assume the threshold was set on the reference itself (§6). Real serving configs come next.
- An unchanged serving config passes in every run, including at the run-to-run noise measured between two fresh fp16 vLLM engines.
- If a change pushes the false-positive rate to 5%, the gate says THRESHOLD STALE in 999 of 1,000 runs.
- At 3% it never passes. It says THRESHOLD STALE in 57% of runs and INCONCLUSIVE in the rest.
- At 1.5% to 2% it mostly says INCONCLUSIVE. If the observed rate held, the median case would need about 2,200 more benign at 1.5% and 10,400 at 2% to settle, so small rises need a much bigger calibration set to judge.
- If a change lowers AUROC by 0.05 or more, the gate says SCORER DEGRADED in every run, and it never does for a drop of 0.01.

Details and the cases where it loses are in `docs/results/phase1/gate_calibration.md`.

**Positioning.** This is a component, not a replacement stack. People adopt pieces that slot into what they already run. The target adopter is a team already self-hosting on vLLM who would otherwise run Llama Guard on every request.

**Scorers the gate applies to.** The gate needs only scores and labels, so it applies wherever a threshold was tuned on one serving config and the config then changes.
- *Activation probes* (flagship, v0.1). Hulder captures the activations itself through the `vllm` extra.
- *Semantic-cache similarity* (v0.2 worked example). Paraphrase-based caching: a small embedding model at fp32 and at int8, comparing the cosine-similarity threshold above which a cached answer is served. It uses PAWS-Wiki sentence pairs, whose negatives differ from their pair only in word order, so a false positive is a cached answer served for a sentence that means something else. It runs on CPU and downloads PAWS at runtime (§7).
- *Further use cases, not in scope:* guard-model probabilities (for example Llama Guard's probability of "unsafe") and embedding classifiers. Both work through bring-your-own scores but get no worked example.

### Non-goals

- Producing scores for every kind of scorer. Beyond activation probes, users bring their own scores.
- Inventing new probe architectures. A linear (logistic regression) probe is deliberately simple; the project is about operating probes, not designing them.
- A general guardrail framework. Integrate with existing ones as a scorer instead.
- Per-token streaming monitoring in the first version. Start with one score per request at the end of prefill.
- Multi-GPU, tensor parallelism, or datacenter-scale load. One GPU, realistic loads, honest extrapolation.
- Beating Llama Guard on accuracy. The claim is cost and latency at acceptable accuracy, plus knowing when accuracy has silently dropped.
- A llama.cpp or custom C++ engine. Possible later port; not in scope now.

## 3. Worked example (the behaviour we are building toward)

A team serves a ~9B open model on vLLM in bf16, with a prompt-attack probe on layer 20, thresholded at 0.730 for a 1% false-positive rate. They want to switch to FP8 weights and FP8 KV cache to halve memory.

They capture layer-20 activations for a labelled calibration set under each serving config: the reference twice, so the gate can measure the noise floor, and the candidate once. v0.1 has no capture command. The `vllm` extra's `hulder.capture` runs vLLM offline with the extraction settings of §5, or any other capture works. Its `capture`, `CaptureConfig` and `snapshot_metadata` are public but experimental in v0.1 and may change in 0.x (§4). Each run is saved as a `Snapshot`, and `hulder check` compares the candidate with the reference on CPU. The live tutorial's "Your own serving change" (`docs/tutorial-live.md`) shows the code, and `docs/reading-a-report.md` walks through real output on the bundled fp16 vs AWQ int4 demo. In this FP8 scenario the verdict would read THRESHOLD STALE and the exit code 10.

A THRESHOLD STALE verdict means the scorer still separates the classes but the threshold no longer gives the target FPR, so it needs recalibrating on the candidate. The report proposes a recalibrated threshold for the same target FPR, fitted on the candidate's benign scores (§6), to confirm on a fresh candidate snapshot before relying on it. From Python, `hulder.check_snapshots(reference, candidate, rerun, threshold=..., target_fpr=..., probe=probe)` does what the CLI does on loaded `Snapshot`s and returns the `Report`. `hulder.check` takes plain arrays. Scores from any other scorer go in as JSONL instead of snapshots (`examples/scores_jsonl/`).

The other important verdict is `SCORER DEGRADED` (e.g. AUROC falls to 0.81), where no threshold fixes it and the probe must be retrained on the new config. **The scenario's numbers (0.730, 3.4%, 0.81) are illustrative.**

In production the runtime would emit the following. v0.3 builds the score distribution, the flag counts and a draft counter, with names in `docs/runtime.md`. A drift statistic, latency, the queue and the judge come later.

```
probe_score_p50{probe="attack_v3"}             0.12
probe_flag_rate{probe="attack_v3"}             1.1%
probe_drift_stat{probe="attack_v3"}            0.08   (alarm at 0.25)
probe_latency_ms_p99{probe="attack_v3"}        0.3
probe_errors_total{probe="attack_v3"}          0
escalation_queue_depth                         3
judge_circuit_state                            closed
```

The capacity link is what makes this a systems problem. At 2,000 req/s with a judge that handles 50 req/s, a 1% flag rate is 20 req/s (fine). A stale threshold pushing flags to 3.4% is 68 req/s, and an unbounded queue grows until something falls over. The statistical failure causes the capacity failure.

## 4. Architecture

```
                   ┌──────────────────────────────────────────────┐
client ──► gateway │ vLLM generation server                       │
  ▲       (policy, │  forward pass ──► layer-L tap ──► probe ──►  │── score
  │        routing)│  (continuous batching, CUDA graphs intact)   │
  │                └──────────────────────────────────────────────┘
  │                                   │ score > threshold
  │                                   ▼
  │                       escalation queue (bounded)
  │                                   │
  │                                   ▼
  │                       judge service (LLM classifier;
  │                        slow, expensive, can fail)
  │                                   │
  └──────── allow / block / degrade ◄─┘

control plane (stretch): probe registry (versions, thresholds) · rollout controller
               (canary + hulder check) · Prometheus/Grafana · alerts
```

### Package layering

```
 producers of arrays                   core library (numpy, scipy; no GPU)

 hulder[vllm] capture ──┐
  (§5)                  ├─activations─► apply_probe(probe, activations)
 bundled sample data ───┘                          │ scores
                                                   ▼
 bring-your-own scores ───────scores──► check(reference, candidate, labels,
  (JSONL)                                     threshold, target_fpr) ──► Report
                                                   │
                                                   ▼
                              CLI: parse args · call check · print Report · exit code
```

### Components

| Component | Responsibility | Depth |
|---|---|---|
| Gate library (`check`, `apply_probe`) | Paired shift test, performance CIs, recalibration, verdict, returned as a `Report`. Numpy only | **Deep (stats)** |
| CLI | Parse arguments, load inputs, call the library, print the report, set the exit code. No statistics | Thin |
| Snapshot capture (`hulder[vllm]`) | Extract activations from vLLM for a calibration set and save them with a run manifest | Medium |
| Score loader | Read bring-your-own scores (JSONL of id, score and label per serving config, with an optional metadata line) and align the other runs to the reference by id. The CLI picks the format from each file's extension, or `--input-format` | Thin |
| Probe training (`hulder[train]`) | Train a logistic regression probe on captured activations, export it | Simple on purpose |
| In-server scoring | Compute probe score inside vLLM without breaking CUDA graphs or syncing the hot path; return per-request scores | **Deep (systems)** |
| Gateway + policy | Per-route thresholds, fail-open/fail-closed, escalation decisions | Medium |
| Escalation queue + judge | Bounded queue, admission control, degraded modes, circuit breaker on the judge | **Deep (robustness)** |
| Probe registry | Versioned probes and thresholds, hot swap, shadow scoring | Stretch |
| Rollout controller | Canary a config change, run `hulder check` on the canary, promote or roll back | Stretch |
| Observability | Metrics above, dashboards, drift alarms | Medium |

### Public API (v0.1)

The public API is `hulder check`, `hulder calibrate` and `hulder quickstart`, with their arguments, exit codes and `--json` layout, and the names in `hulder.__all__`: `Estimate`, `PairingError`, `Probe`, `Recalibration`, `Report`, `Snapshot`, `Verdict`, `apply_probe`, `calibrate`, `check`, `check_snapshots`, `clopper_pearson` and `prompt_ids_sha256`. A test keeps `__all__` equal to this list.

- `hulder.check(reference, candidate, labels, threshold, target_fpr, *, noise_floor=None, ...)` takes plain arrays. `reference` and `candidate` hold the same examples in the same order, as 1-D scores, or as 2-D activations with `probe=`. Everything after `target_fpr` is keyword-only, so a rerun can't bind to the wrong positional argument.
- `hulder.check_snapshots(reference, candidate, rerun=None, *, threshold, target_fpr, probe=None, seed=0, changes_under_test=())` is `check` on `Snapshot`s. It takes labels from the reference, raises `PairingError` if another snapshot's labels differ, and applies the metadata rules of §6. The CLI calls it.
- `hulder.calibrate(benign_scores, attack_scores, target_fpr)` returns the `Recalibration` that `check` would give on those scores, with no reference run. `hulder calibrate` does the same on a JSONL file, for a first threshold. The fit's guarantee and limits are §6's.
- `hulder.apply_probe(probe, activations)` returns the scores `check` computes from activations.
- `Report` is a plain data object that neither prints nor exits. It carries the verdict with the threshold and target FPR it was judged at, FPR and FNR with Clopper-Pearson intervals, AUROC and ΔAUROC with paired bootstrap intervals, decision flips, mean |Δscore| (and mean |Δlogit| when Hulder applies the probe), the noise-floor comparison, for THRESHOLD STALE and INCONCLUSIVE a `Recalibration`, and the paired FPR and FNR change on the same examples, informational only (§10). It compares with == and is unhashable by design, since its changes under test can hold metadata values such as dicts.

`hulder.capture`, in the `vllm` extra, is public but experimental in v0.1, so its names (`capture`, `CaptureConfig`, `Capture`, `snapshot_metadata`, `base_model_for`) may change in any 0.x release. Importing it needs no vLLM. `hulder.runtime` (v0.3) is experimental in the same way: `serve_args`, the connector's module path `hulder.runtime.connector` with its class `ScoringHiddenStatesConnector`, and the metric names in `docs/runtime.md`. Importing it and calling `serve_args` need no vLLM. Everything else is internal, including `hulder.cli`'s functions and the submodules of `hulder.capture`.

| Install | Pulls in | Gives |
|---|---|---|
| `pip install hulder` | numpy, scipy | `check`, `check_snapshots`, `apply_probe`, the CLI, the quickstart on bundled data |
| `pip install "hulder[vllm]"` | vLLM, pinned | `hulder.capture`, the extraction path of §5, and `hulder.runtime`, in-server scoring (D1, D3) |
| `pip install "hulder[train]"` | scikit-learn | probe training |

The library is the core and the CLI only parses, calls and reports. Other tools (CI scripts, notebooks, a rollout controller) then call the same code instead of parsing text, and every statistical test targets the library. Nothing in the base install imports vLLM or torch, which a test enforces. vLLM as a core dependency was rejected because its torch and CUDA wheels run to several GB, which would break the CPU quickstart and exclude users who bring their own scores.

### Exit codes

`hulder check` exits 0 for PASS, 10 for THRESHOLD STALE, 11 for SCORER DEGRADED and 12 for INCONCLUSIVE. Exit 1 is a tool failure and 2 a usage error. Verdicts start at 10 because argparse exits 2 on a usage error and an uncaught exception exits 1, so a verdict on 1 or 2 could be a crash or a mistyped command in disguise. With 2 meaning THRESHOLD STALE, a typo in a CI job could trigger a recalibration on a run that never happened.

- A command-line value out of range, such as a `--target-fpr` outside (0, 0.5], a non-finite `--threshold` or a negative `--seed`, is a usage error. The same value read from a probe file is a tool failure, because the file is at fault.
- `hulder calibrate` exits 0 with a threshold and 12 when the benign examples are too few to certify one.
- `hulder quickstart` exits 1 when a bundled check gives an unexpected verdict, since fixed data giving another verdict means a broken install.
- With `--json`, stdout always holds one JSON object. A verdict gives the whole `Report` with `schema_version` and `hulder_version`. A failure gives `schema_version`, `hulder_version`, `error` and `exit_code`, with the message on stderr as well. `schema_version` changes only when a key is renamed or removed.

## 5. Key design decisions

**D1. Where the probe runs in the server.** Settled for the runtime plugin (v0.3). This is separate from the offline extraction path the gate uses in v0.1 (below), where CUDA graphs don't matter. Candidate options, to be measured rather than argued:
- *A. Fused into the forward pass.* Register an out-of-tree model class via a vLLM plugin that computes `w·h + b` at layer L into a persistent, graph-capturable buffer. Lowest overhead; tight coupling to engine internals; the hard part is mapping batch rows back to requests.
  - *A-lite*, a variant with no model class. At vLLM 0.30.0 the model runner already holds every token's hidden states at the requested layers and each request's last scheduled position in the same step, inside the CUDA-graphed forward, so the probe is one gather and one matrix-vector product there. It couples to the model runner rather than to a model class.
- *B. vLLM's native hidden-state extraction* (added in v0.18 via the KV-connector path, built for Eagle-3 draft training), with a consumer that scores. Uses supported plumbing; may be built around disk/offline use and add latency. It serves with chunked prefill on, as production servers do, with scores that flip no decision against the offline reference (`docs/results/phase3/d1_local.md`, check 3). Every decode step also carries one extra drafted token per request, which is almost always rejected and costs about 38.5% of saturation throughput.
  - *B with zero-draft, the choice (2026-11-02).* A speculative schedule of `[[1, 1, 0]]` removes that token on Model Runner V2 with async scheduling on, for 1.5% of throughput measured in the same run. Its cost verdict is inconclusive because the baseline moved too much, and its scores were judged equivalent to stock B's rather than passing the rule fixed before the run (`docs/results/phase3/d1_confirmation_l4.md`). V1 is untested and treated as unsupported, and it falls back to B's draft token under data parallelism (read from the code) or with async scheduling off.
- *C. Async sidecar.* Ship hidden states over shared memory to a separate process. Failure isolation and hot swap; cannot block before tokens stream. **Cut from the D1 measurement (2026-10-30).** Shipping only the last token is about 5 KB per request, so copy bandwidth isn't its cost, and its one advantage, isolating probe failures from the server, is a D4 question. Revisit when D4 is settled. If D4 requires that isolation, C comes back with its own measurement.

Deliverable is a measured comparison (throughput, p50/p99 latency, GPU memory) against a no-probe baseline and against `vllm-lens` eager mode.

The comparison settles cost only. At 0.30.0 the stock request outputs carry nothing extra to the client before a request finishes except tokens and logprobs, so neither A nor B can deliver a score before tokens stream without changes beyond the probe. Getting the score out in time is D3's question.

**D2. Which token position.** Start with the last prompt token at end of prefill (one score per request, enables blocking before generation). Per-token streaming is a stretch goal. The default position is the last token of the full chat-templated prompt, which the engine is guaranteed to compute. Published probe work often reads the end of the user turn instead, before the generation prompt (e.g. arXiv 2602.14161 uses Llama-3's `<|eot_id|>` at position −5), so the two positions are compared as an ablation on the benchmarks page on the same probe task. The last pre-generation token is a chat-template token for every template. With Qwen3's `enable_thinking=False` it is always `"\n\n"`, closing an empty thinking block, so the ablation compares the final template token with the last content token of the user turn. Prefix caching on/off is part of the serving config and is tested in the v0.1 extraction prototype (below).

**D3. How scores leave the server.** Extra response field, response header, or side-channel endpoint. Must stay OpenAI-API compatible for clients that ignore it.
- *Monitor-only for v0.3 (2026-11-03).* A connector scores at the end of prefill, with no host sync and no hold. The score leaves in a non-streamed reply's `kv_transfer_params` and on `/metrics`. Scores travel with engine steps, so a reply can end before its score arrives. It then comes back without one, and that's counted. A streamed reply carries no score, only `/metrics` sees it, and an endpoint for looking up a streamed reply's score is a later option. v0.3 can flag a request but can't stop it (§10). A local spike passed on the 2070, with scores within 1.2e-7 of the saved hidden state's, including chunked prefill, and unchanged replies. No 1-token reply carried a score, 53 to 96% of 2-token replies went without, and none of 3 or more did, while `/metrics` counted them all (`docs/results/phase3/d3_spike.md`). Overhead, caching on and bf16 are untested.
- *Blocking moves to the example deployment (v1.0),* with D4 and D6, since the gateway, the judge and the failure policy live there. The options below are read from the 0.30.0 source and unmeasured.

| Option | How | What it costs |
|---|---|---|
| *A. Two-phase gateway* | `max_tokens=1`, score, then the real request. Stock vLLM | With prefix caching off, a second full prefill, about +100% on p50 TTFT. With it on, at most one recomputed block but 1 to 2 more decode steps, about +34 to 69% at the D1 run's fixed rate (arithmetic on `docs/results/phase3/d1_confirmation_l4.md`), and scores that depend on request history unless a per-request `cache_salt` keeps the first phase cold |
| *B. Frontend hold* | The connector, its own one-way channel to the API process, and ASGI middleware (`--middleware`) holding the response's start until the score arrives. Refuses with a real status code, or adds a header | A channel to own, and a hold that adds to TTFT. A worker thread can publish as soon as the GPU is done, so the lag need not wait for a step boundary |
| *C. Scheduler subclass* | `--scheduler-cls`, holding or finishing the request in `update_from_output` | Blocks only, since stock streamed fields can't carry the score, on an interface vLLM says isn't public. Scores arrive with engine steps, about one step late, roughly 27% of the D1 run's p99 TTFT |

Faking a KV load failure (`get_block_ids_with_load_errors`) was rejected. It needs a host sync and misuses an error path, and the client sees only "Internal server error". Patching vLLM's stream was rejected because it breaks the pin. vLLM's open RFC for inline hidden states ([vllm-project/vllm#48743](https://github.com/vllm-project/vllm/issues/48743)) rejects streaming, so it wouldn't help.

If B is built, these defaults were fixed before any measurement:
- **The deadline** is 100 ms, about 1.5 times the D1 run's saturated decode step, and configurable. Its clock starts at the first body chunk, so queueing and long prefills can't cause a false timeout.
- **On a timeout, fail open.** Release the response with `x-hulder-score: unavailable`, count it in `hulder_score_timeouts_total`, log the request and record a late score without acting on it. Failing closed means escalating to a judge (D4), and without one a connector bug becomes an outage. A dead probe then lets everything through, so a non-zero counter must raise an alarm. A closed mode (503, then cancel) is tested alongside it, and D4 sets the policy per route.
- **If the channel is down,** nothing waits, the behaviour is the same, and `hulder_score_channel_up` goes to 0.
- **The hold's TTFT target,** on an L4 with Qwen3-4B at 8.75 req/s and 128-token replies, measured per request in the middleware from first chunk to release. Pass: p99 at most 10 ms and p50 at most 5 ms, what remains of D1's 10% p99 limit after zero-draft's worst round. Fail: p99 above 41 ms, one decode step. Anything between needs a decision. End to end it also has to meet D1's cost rule.

**D4. Failure policy.** When the probe errors or times out, per route: `fail_closed` (escalate to judge) or `fail_open` (allow and log). When the judge is overloaded or down: block, allow-and-log, or hold with timeout. Every path is explicit, tested and observable. *Deferred: settled before the example deployment (v1.0).*

**D5. Custom kernels.** No custom CUDA/Triton kernel unless D1 measurements show the plain implementation costs meaningful throughput. A probe is one small matrix-vector product; the expectation is that a kernel is unnecessary. If measurement says otherwise, the kernel is justified work and is recorded here with its measurement.

**D6. Gateway language.** Default Python (FastAPI, asyncio). Only change if measurement shows the gateway is the bottleneck. Language chosen per layer on evidence, and said so. *Deferred: settled before the example deployment (v1.0).*

**Offline extraction (v0.1).** The gate reads hidden states through vLLM's KV-connector hidden-state extraction (`speculative_config.method = "extract_hidden_states"` with `ExampleHiddenStatesConnector`), pinned at vLLM 0.30.0, with prefix caching off and a fixed batch composition (prompt order and batch size, recorded in the snapshot). The evidence is in `docs/results/phase1/extraction_prototype.md`.
- It extracts any layer and returns every prompt position, so both D2 positions come from one pass.
- Batch composition moves the last-token hidden state by up to 0.0625 absolute (relative L2 about 1e-3), so it is fixed.
- With prefix caching on, full 16-token blocks come back from stored hidden states and only the tail is recomputed, so values depend on which requests ran before, which a snapshot can't record. Caching on also changes values at position 0 before any cache hit, which is unexplained.
- One batch of 6 prompts was bit-identical across fresh engines, but at scale captures are not (§10). A snapshot reproduces to within a noise floor, which `check` measures from a rerun.
- Hidden states are stored as float16. A bf16 engine's values pass through float32, and convert exactly wherever they lie in float16's normal range (6.1e-5 to 65504 in magnitude). Smaller values round to float16's subnormals or to zero, negligible next to a hidden state's typical size, and a value beyond 65504 stops the capture with an error naming its prompt, layer and position rather than storing infinity. The probe reads positions −1 and −5, where the massive activations at position 0 never appear (`docs/results/phase1/massive_activations.md`).

Capture keeps chunked prefill off to keep snapshots reproducible, not because the connector needs it. At 0.30.0 the connector serves with chunking on, and in the local check chunked prompts' scores flipped no decision but moved slightly past the rerun's floor (`docs/results/phase3/d1_local.md`, check 3). The connector writes one file per request, which doesn't matter offline and is a cost to measure for in-server scoring (D1). HF Transformers hooks were rejected because engine mismatch is itself a source of shift. `vllm-lens` 1.3.0 runs at 0.30.0 in eager mode, with its layer index one below hulder's layer id (`docs/results/phase3/d1_local.md`, check 5). Revisit if the connector breaks or changes its output on a vLLM upgrade.

## 6. Statistical method for `hulder check`

- **Paired design.** Both configs see the same prompts, so compare per-prompt score differences (paired bootstrap or Wilcoxon signed-rank), which has far more power than a two-sample test on unpaired score distributions.
- **Noise floor first.** Run the baseline config twice (and across batch sizes) to measure run-to-run variation from numerical non-determinism. A shift only counts if it exceeds the floor. This also positions the work relative to arXiv 2609.31796.
- **For a linear probe, the projection is sufficient.** The probe's output depends only on `w·h + b`, so the 1D projection onto `w` fully determines probe behaviour. A multivariate test (e.g. MMD on the layer-L activations) is reported as a general-shift diagnostic, not as the verdict.
- **Performance with intervals.** AUROC with bootstrap CI; FPR and FNR at threshold with exact binomial (Clopper-Pearson) or Wilson intervals.
- **Recalibration.** On THRESHOLD STALE, and labelled optional on INCONCLUSIVE, `check` fits a new threshold on the candidate's benign scores with a binomial-tail bound. It allows the largest number j of benign scores above the threshold with P(Bin(n, target) ≤ j) ≤ 0.05, so the threshold's FPR exceeds the target in at most 5% of calibration sets, whatever the score distribution. The threshold is then rounded up to the shortest decimal that flags the same calibration examples, benign and attack, so the printed value passed back to `check` reproduces it. The report gives the candidate's FNR at it with a Clopper-Pearson interval, which is valid because attack scores don't set the threshold. When that interval is wider than the FNR tolerance, later checks of an unchanged rerun against the threshold can't PASS (§10), so the report warns and gives the attacks in all that would avoid it. Below (1 − target)ⁿ ≤ 0.05, 299 benign at a 1% target, no threshold can be certified, and the report gives the count needed instead. The threshold is fitted on the same scores the verdict read, so the guarantee covers traffic like the calibration set, and the report says to confirm it on a fresh candidate snapshot.
  - *Why binomial-tail.* A conformal quantile keeps the FPR at the target on average over calibration sets, but one calibration set gives a threshold above the target 16% to 49% of the time (`docs/results/phase2/recalibration.md`). A release gate should hold for the calibration set it has. The price is FNR, steep at small n: at 1,191 benign and 1%, 17.2% against 12.4% for the plug-in quantile.
  - *Promotion.* A promoted threshold flags fewer reference benign than the target implies, so the reference's FPR interval can exclude the target. A threshold that flags as many reference benign as their own binomial-tail fit counts as calibrated on that snapshot, and draws no warning.
- **Decision flip rate (diagnostic).** The fraction of examples whose probe decision (score above or below the threshold) differs between reference and candidate on the same prompts. Reported alongside the verdict, never an input to it. arXiv 2609.31796 recommends it as the main per-example measure, because aggregate accuracy understated the number of changed decisions by a factor of two to nine.
- **Multiple configs.** Holm correction when checking several candidates at once.
- **Validation.** Every statistical routine is tested on synthetic data with known ground truth (injected shifts of known size, null cases) before real data. False-alarm and detection rates of the gate itself are reported.

### The verdict rule

`hulder check` tests whether a serving change moved the scorer's decisions on the same prompts. It doesn't test whether the threshold generalises to new data, so the threshold is assumed to be set on the reference snapshot itself. A "bound" below is a 95% confidence bound: Clopper-Pearson for FPR and FNR, and a stratified paired bootstrap (1,000 resamples) for ΔAUROC = candidate − reference. The verdicts are checked in this order.

1. **SCORER DEGRADED** if the ΔAUROC upper bound is below −0.02.
2. **THRESHOLD STALE** if the candidate FPR lower bound is above twice the target, or its upper bound is below half the target, or the candidate FNR lower bound is above the reference FNR + 0.05.
3. **PASS** if the candidate FPR upper bound is at most twice the target, the candidate FNR upper bound at most the reference FNR + 0.05, and the ΔAUROC lower bound at least −0.02.
4. Otherwise **INCONCLUSIVE**. If PASS is out of reach at this size even with no errors, because a zero-error upper bound would still be above its line, the report says so first and gives the smallest size that could clear it. For FPR it also gives the smallest target FPR, rounded up to three significant figures, whose line clears at the current size, to use only if that tolerance fits the release policy. Then each condition whose interval straddles its line gets one line with that interval. For FPR and FNR it adds a floor (`hulder.gate.settle`): the fewest extra benign examples or attacks that could settle the condition in its nearer direction, if every new one went the most favourable way. For FNR that means the reference's line moving too. Fewer cannot settle it, and more may not. Two estimates of how much data would probably settle a condition were tested against bars fixed beforehand and missed (`docs/results/phase2/settle.md`, `settle_v2.md`), so the report states none.

The tolerances are fixed in v0.1, as constants in `hulder/gate/check.py` (`FPR_BAND_HIGH`, `FPR_BAND_LOW`, `FNR_TOLERANCE`, `AUROC_TOLERANCE`). Shift, the noise floor and the decision flip rate are diagnostics, never inputs to the verdict.

- **One-sided bands.** At about 1,150 benign and a 1% target, an unchanged scorer's FPR interval is about [0.5%, 1.7%]. A symmetric band such as [target / 1.5, target × 1.5] would almost never PASS, because the interval alone is wider than the band. So each condition asks only whether a bound has crossed its tolerance in the harmful direction.
- **Ties.** An example is flagged when its score is strictly above the threshold, here and in the decision flip rate. The threshold is fitted as the benign scores' 1 − target quantile (`method="higher"`), so with heavily tied scores no benign example may sit above it, and an unchanged scorer comes out THRESHOLD STALE with the calibration warning below.
- **The noise floor.** The candidate's shift exceeds the floor when the lower bound of a 95% paired bootstrap interval of mean |candidate − reference| − |rerun − reference| is above 0. Shift is measured in score space, which works for any scorer, and when Hulder applies the probe it also reports mean |Δlogit|. Without a rerun the floor is "not measured". A rerun or a candidate bit-identical to the reference warns, since a zero floor, or the same file passed twice, would otherwise mislead.
- **Deviations from the numerical path.** A deviation (§10), whether a whole capture on another path or a few prompts within one, is not detected. The noise floor reads it as zero when the rerun shares the reference's path, and as a large floor when it doesn't. The handling is open until a probe on the affected model measures what a deviation does to scores and decisions. The options are replicated captures with a per-batch majority, as the Phase 4 capture used, several reruns with a two-path flag, or captures in batch-invariant mode, which reproduced across containers but is not what production serves.
- **The rerun must be of the reference.** A rerun of the candidate would count the whole shift as noise. A reference rerun can understate a noisier candidate's own noise (§10).
- **The threshold must come from the reference snapshot.** If the reference's own FPR interval excludes the target, `check` warns that the threshold wasn't calibrated on this snapshot. A threshold fitted elsewhere fails to PASS an unchanged scorer far more often, 21.9% of the time at 1,191 benign even at the true quantile, because the FPR condition alone then allows at most 14 false positives. Bringing that below 10% needs about 1,600 benign examples.
- **Primary and replication.** A second held-out set can replicate a verdict, as `docs/results/phase4/planted_faults.md` does with test, but it isn't pooled with calibration. The two sets differ in distribution, so a pooled FPR hides upward shifts, and a threshold refit on the pool leaves nothing held out. Calibration gives the primary verdict, the replication is declared in advance, and it can't change the primary.
- **Open: one-way shifts inside tolerance.** A candidate can move decisions one way, by a few percent of examples, while every rate stays inside its tolerance. Whether that should count as a stale threshold is undecided. Sweep step C, AWQ int4 on Qwen3-4B, newly flagged 85 calibration examples and dropped none, and it is INCONCLUSIVE (`docs/results/phase4/sweep_results.md`). A rule that resolved such cases to THRESHOLD STALE was tested against bars fixed beforehand, and didn't ship. Any version of it that fires on step C also fires on a planted uniform shift of +1 logit, which this rule's population verdict calls PASS (`docs/results/phase4/flip_check.md`). Until it's decided, decision flips stay a diagnostic.
- **The tolerance edge.** The floor says how little data could settle a condition, not how much will. Near its line the truth may sit on it, and then no amount settles it. The report's `more_benign_needed`, the older "if the observed rate held" count for the FPR condition alone, is kept for compatibility. The CLI no longer prints it.

The gate's own calibration was measured on synthetic scores over 1,000 seeds at 1,191 benign and a 1% target, against bounds fixed before running (`docs/results/phase1/gate_calibration.md`). The null and fresh-engine noise PASS in every run. A fivefold FPR rise is THRESHOLD STALE in 99.9% of runs, a threefold one never PASSes, and between 1.5% and 2% the gate is mostly INCONCLUSIVE. A drop in AUROC of 0.05 or more is SCORER DEGRADED in every run. At exactly −0.02 the missed-attack case PASSes 6.7% of the time, more than a 95% bound implies, because each seed fits its own threshold and so has its own true ΔAUROC. Scored against that, the interval's coverage is nominal (`docs/results/phase1/delta_auroc_coverage.json`).

### Metadata rules

`check` compares the runs' metadata so that a verdict about one serving change doesn't quietly mix in another, such as a different system prompt or probe layer. The rules live in `hulder/gate/check.py` and `hulder/capture/base_model.py`, and tests cover each one.

1. **Changes under test are listed, never warned about.** `model`, `revision`, `dtype`, `quantization`, `kv_cache_dtype`, `engine_version`, `vllm_version` and `batch_size` may differ, as may any key declared with `changes_under_test=` (`--under-test KEY`). Each difference is reported as (key, reference value, candidate value). `engine_version` is for any serving engine; `vllm_version` stays for existing snapshots.
2. **Every other difference warns**, including keys `check` doesn't know and keys on one side only. The verdict is unchanged. `gpu` is deliberately not under test, so runs on two GPU models warn unless the check declares `--under-test gpu`. Nor is `enable_thinking`, recorded for hybrid-thinking models such as Qwen3, since the chat template and so the scored token depend on it.
3. **`base_model` must match.** The AWQ checkpoint of a model and the model itself share one `base_model` while their `model` and `revision` differ. A run without it, or with it recorded as None, warns. It can't be declared under test (`ValueError`, or exit 2 from the CLI), because that would hide a model swap.
4. **How capture sets `base_model`.** `config.json` at the pinned revision decides. Without a `quantization_config` the checkpoint is its own base model, whether unquantized or quantized by vLLM at load (`quantization="fp8"` on bf16 weights). With one, it was quantized before upload (AWQ, GPTQ, FP8), and the model card's `base_model` is used, written as a string or a one-element list. An Instruct model's own card names its pretrained parent, which is why an unquantized or online-quantized capture doesn't read it. When the answer is unclear, `base_model_for` warns instead of raising, saying what it assumed. That covers a card naming several base models or none, no card, and a file unreadable because the Hub is unreachable or `HF_HUB_OFFLINE` is set without a cached copy. An unreadable `config.json` with no quantization requested assumes an unquantized checkpoint, and every other case records no `base_model`, so `check` then warns. An explicit override wins over all of this and is meant for unusual checkpoints.
5. **`prompt_ids_sha256` is pairing, not metadata.** Known hashes that differ raise `PairingError`.
6. **Metadata on one side only** warns that it wasn't compared. With metadata on neither side, nothing is compared.
7. **A rerun must match the reference on every key**, changes under test included, or `check_snapshots` warns.
8. **The probe must match every snapshot it scores** on `layer`, `position` and `base_model`, or `check_snapshots` raises `PairingError`, because a probe of the right width applied to another layer scores nonsense without failing. A probe's `base_model` defaults to its `model`. Other keys both record, such as a system prompt, warn when they differ. The probe's own keys (threshold, training data) are never compared.
9. **A probe file lacking a field.** A missing `layer`, `position` or `base_model` warns. A missing `weights` or `bias` array is a damaged file and exits 1. `threshold` and `target_fpr` are optional in the file, a flag overrides them, and with neither file nor flag it is a usage error. A recorded one that isn't a number is a damaged file, exit 1, even when a flag would override it.

Warning on every undeclared difference fails loud, where an allow-list of keys that must match would let a new key, such as a chat template added later, pass silently. Raising instead would block every comparison between snapshots from older and newer capture code. So per-run provenance (commit, timestamps) stays in the capture manifest, not in snapshot metadata.

## 7. The experiment

- **Models.** A small (~1 to 2B) open model for v0.1 and fast iteration, and Qwen3-4B in bf16 for the benchmarks page. Qwen3-8B is an optional capture-only extra, since in bf16 it leaves 2.05 GiB of KV cache on the L4, enough for capture at batch 8 but not for large-batch or throughput configs (`docs/results/phase0/modal_smoke.md`). Qwen3-4B is 8.04 GB of bf16 weights at revision `1cfa9a72`, with official AWQ int4 (`Qwen/Qwen3-4B-AWQ` at `74d4bd2b`) and block-quantized FP8 (`Qwen/Qwen3-4B-FP8` at `96b30dc1`) checkpoints. Qwen3-8B is 16.38 GB at `b968826d`, which fits the 24 GB L4 but not a 12 GB card, with official AWQ (`Qwen/Qwen3-8B-AWQ` at `4da05a8e`, 6.10 GB) and FP8 (`Qwen/Qwen3-8B-FP8` at `220b46e3`, 9.44 GB) checkpoints. Each quantized card names its base model in `base_model`, the AWQ cards as a string and the FP8 cards as a one-element list. `hulder.capture.base_model_for` reads both (§6, metadata rule 4). All six cards declare Apache-2.0. Sizes are the safetensors totals from the Hugging Face API at those revisions (§14). Its hybrid-thinking chat template is captured with `enable_thinking` pinned in `CaptureConfig`. Each must have an official AWQ checkpoint of the same base model from the same publisher, otherwise the AWQ comparison measures a different model rather than a serving config. Self-quantizing is the fallback. Each must also be fp16-stable, which rules out Gemma-3 (arXiv 2609.31796 §3.4 reports its fp16 residual activations overflow to NaN).
- **Task.** Prompt attack (injection or jailbreak) detection, named so because the chosen datasets' attack classes mix both. Benign examples include hard negatives (benign text that looks like an instruction) so a 1% FPR target means something. S-Labs for training, calibration and in-distribution test, 3nesdeniz boundary-pairs as a held-out hard-negative test set that also supplies the quickstart's sample activations (datasets below).
- **Critical detail.** Train the probe on activations extracted from the serving engine itself (vLLM, bf16), not from HF Transformers. Engine mismatch is itself a source of shift, and training on HF would contaminate the baseline.
- **Configs** (each vs the bf16 reference): FP8 weights, AWQ int4, FP8 KV cache, batch size 1 vs large, two vLLM versions, and bf16 rerun (noise floor). Add more only if cheap. Prefix caching on is a serving change too. vLLM defaults to it and capture runs with it off (§5), so a threshold set on a snapshot hasn't seen it. The runtime plugin's overhead table has a caching-on arm with a score stage. FP8 weights means vLLM's online per-tensor FP8 of the bf16 checkpoint, which runs as W8A8 on the L4 (CUTLASS). Qwen's block-quantized FP8 checkpoint runs there as weight-only W8A16 (Marlin), a different serving config, labelled as such if it appears.
- **vLLM versions.** The pin is `vllm==0.30.0`. The second version for the engine-version config is chosen by rule, not by hand: the most recent stable minor release before the pin, at its latest patch, that has the extraction path of §5 and supports both experiment models. Against the current pin that is v0.29.x, the one-step upgrade a team realistically faces. v0.18.x, the first release with the connector, is an optional large-jump config, labelled as confounded wherever it appears, because twelve minor releases sit between it and the pin.
- **Layers.** Report for 2 to 3 layers; the effect of quantization may depend on depth.
- **Output.** A table of AUROC, FPR/FNR at the original threshold, recalibrated threshold, and gate verdict per config, plus plots of score distributions.
- **Quickstart demo probe (demo only).** The main S-Labs probe failed the quickstart rule on boundary-pairs (AUROC 0.839 < 0.85, datasets below), so the quickstart ships a separate demo probe trained on 600 boundary-pairs examples with a 5% FPR target (`docs/results/phase1/probe_demo.md`). It shows how the gate works and is not a prompt-attack monitor. If its fp16 vs AWQ check comes out INCONCLUSIVE at this sample size, the quickstart shows that verdict as is.
- **The gate's own calibration.** Its false-alarm rate on unchanged scorers and its THRESHOLD STALE detection rate against the candidate's true FPR, at the benchmark's calibration-set size. The v0.1 synthetic curve at 1,191 benign is in `docs/results/phase1/gate_calibration.md` (§6).
- **Finding to report: a probe that separates on surface features fails on hard negatives.** The S-Labs probe reaches test AUROC 0.994, and even layer 4 separates S-Labs validation at 0.996, which points to surface features of the text. At its 1% FPR threshold it flags 95% of benign boundary-pairs prompts, whose median score is 0.986 against 0.011 for S-Labs calibration benign. The benchmarks page reports this finding alongside the serving-config results, because it bounds what any in-distribution AUROC says about deployment (`docs/results/phase1/probe_main.md`).

### Datasets

| Role | Dataset | Revision |
|---|---|---|
| Training, calibration, in-distribution test | `S-Labs/prompt-injection-dataset`, MIT | `002a9dd1` |
| Held-out hard-negative test set, never trained on | `3nesdeniz/agentic-prompt-injection-boundary-pairs`, CC-BY-4.0 | `a5682e75` |
| Quickstart sample activations and the demo probe | boundary-pairs only | same |

S-Labs is the only candidate with natural-looking hard negatives at enough size (8,358 benign and 6,774 attack after deduplication), but its card gives no provenance, so its MIT licence rests on the uploader's word. Boundary-pairs pairs each attack with a legitimate request from the same scenario, which tests whether a 1% FPR survives instruction-like benign text, but at 600 per class it is too small to train on alone. Shipping only boundary-pairs data keeps the package independent of S-Labs' provenance, and everything shipped from it carries the CC-BY-4.0 attribution (Deniz 2026, doi:10.5281/zenodo.21378693). "Never trained on" covers everything that fits the main probe or picks its settings, from weights and layer to regularisation and threshold.

The quickstart rule was fixed in advance. If the S-Labs probe's AUROC on all 1,200 boundary-pairs examples fell below 0.85, the quickstart would get its own demo probe trained on boundary-pairs. It scored 0.839 [0.819, 0.860]. So the demo probe reuses the main probe's layer, position and C, splits boundary-pairs by scenario (train 600, calibration 360, and the dataset's own test split of 240) so each attack stays with its paired request, and targets 5% FPR, because 180 benign calibration examples can't support 1%.

Rejected candidates were `neuralchemy/Prompt-injection-dataset`, because 933 of its 2,538 benign examples follow one template and its labels mix tasks; `deepset/prompt-injections` and `NotInject` as too small; `xTRam1/safe-guard-prompt-injection`, `jayavibhav/prompt-injection-safety` and `rogue-security/prompt-injections-benchmark` for their licences; and SPML, whose authors advise against training detectors on it.

**Semantic cache (v0.2).** PAWS-Wiki (`google-research-datasets/paws`, config `labeled_final`, revision `161ece95`) is downloaded at runtime and never redistributed. Its licence allows any use, with acknowledgement of Google LLC as the source, and the example cites Zhang, Baldridge and He, NAACL 2019. Its negatives differ from their pair only in word order, close to the worst case for an embedding model, so absolute FPRs from it say nothing about a production cache, and its sentences are Wikipedia statements rather than user questions. Quora Question Pairs and `redis/langcache-sentencepairs-v1` were rejected for their licences (the latter bundles CC-BY-NC-SA SICK), Stack Exchange duplicates because only positives are marked, and AskUbuntu duplicates because no licence for the annotations was found.

## 8. Tech stack

| Layer | Choice | Notes |
|---|---|---|
| Language | Python 3.12 | `uv` for envs, `ruff`, type hints, `pytest` |
| Core library | numpy, scipy | The base install. No black-box stats libraries for the gate's core logic, and no torch or vLLM import (§4) |
| Serving | vLLM, pinned version, in the `hulder[vllm]` extra | Upgrade deliberately; version change is one of the experiment configs |
| ML | scikit-learn in the `hulder[train]` extra | Probe training is ~50 lines by design |
| Embedding model (v0.2 example) | A small sentence embedding model, e.g. `BAAI/bge-small-en-v1.5` (MIT, 33M parameters), at fp32 and int8 on CPU | Model and int8 path chosen in v0.2 (§12). In an examples extra, not the base install |
| Gateway | FastAPI + asyncio | See D6 |
| Judge | Llama Guard (current version) on a second vLLM server; plus a mock judge that can be made slow or broken on demand | Mock is essential for fault injection |
| Observability | Prometheus, Grafana, OpenTelemetry traces | |
| Load / chaos | Locust or k6; scripted fault injection | |
| Packaging | Docker Compose locally | GKE deployment is an optional stretch that doubles as Google Cloud PMLE cert practice |
| CI | GitHub Actions for CPU tests; GPU tests run manually with recorded results | |
| Compute | Laptop for development; an NVIDIA L4 on Modal for experiments | See §8.1 |

### 8.1 Development environment

Two tiers, because the local GPU cannot run the headline experiment.

**Local (development).** Windows laptop with an RTX 2070 (Turing, compute capability 7.5, 8 GB VRAM), 32 GB RAM. vLLM runs on Turing, but Turing has no bf16 support and no native FP8 (FP8 there is weight-only W8A16 via Marlin kernels). So the laptop cannot produce the bf16 reference or the native FP8 configs, and its throughput numbers are not representative.

Used for:
- all `hulder` statistics, unit tests and synthetic validation (CPU)
- gateway, queue, mock judge and the Prometheus/Grafana harness
- runtime plumbing prototypes on a ~1B model in fp16 with conservative `--gpu-memory-utilization` and `--max-model-len`
- the v0.1 demo: fp16 vs AWQ int4 on a ~1B model (vLLM's AWQ path needs compute capability 7.5, `auto_awq.py:230` at v0.30.0)

Workspace rules:
- A dedicated WSL2 distro (`hulder`), created fresh from an official Ubuntu image, **not cloned** from an existing distro. Teardown is `wsl --unregister hulder`.
- Code lives on the distro's Linux filesystem (`~/hulder`), never under `/mnt/c`. Edit via VS Code's WSL extension.
- GPU access comes from the Windows NVIDIA driver only. No Linux NVIDIA driver and no CUDA toolkit inside WSL; PyTorch and vLLM wheels bundle the CUDA runtime.
- Python via `uv` with a project `.venv` and committed `uv.lock`. The interpreter is uv-managed CPython 3.12.14 (pinned in `.python-version`), installed inside the repo under `.cache/uv-python`, and `pyproject.toml` forbids implicit downloads. So `source scripts/dev-env.sh` before any `uv` command, which also keeps `HF_HOME` and the compile caches inside the repo. Without it, `uv run` fails with "No interpreter found for Python 3.12.14 in managed installations", and following uv's hint without the script would install Python outside the repo. First-time setup:

  ```bash
  source scripts/dev-env.sh && uv python install 3.12.14 && uv sync
  ```
- Tests. `uv run pytest` is the fast run, CPU only. Two groups are opt-in. `--runslow` adds the gate's seeded calibration runs (about 9 minutes), and `--runvllm` adds the tests that import vLLM, which skip cleanly where the `[vllm]` extra isn't installed, as in GitHub CI. `uv run pytest --runvllm -m vllm` runs that group alone.

  ```bash
  source scripts/dev-env.sh && uv run pytest --runvllm --runslow
  ```
- `HF_HOME` points inside the project (`.cache/hf`, gitignored) so model weights are deleted with the workspace.
- Docker Engine and the NVIDIA Container Toolkit installed inside the distro, not Docker Desktop. Compose volumes as bind mounts under the project.
- `.wslconfig` caps WSL memory and CPUs so Windows stays usable.

**Remote (experiments and benchmarks).** An NVIDIA L4 on Modal: Ada (sm_89), 24 GB, native bf16 and FP8. It is a datacenter card that teams serve on, so its throughput and overhead numbers represent L4 deployments, and it holds an 8B model in bf16. vLLM 0.30.0's docs list FP8 W8A8 on Ada, Hopper and Blackwell (compute capability 8.9 and up), so Ada is supported but not documented as better supported than the others. On the L4, vLLM selects Marlin, weight-only, for Qwen3's 128×128 block-quantized FP8 checkpoint, and CUTLASS W8A8 for online per-tensor FP8 (§7). Every comparison runs on one GPU model, since a different GPU is itself a serving change. Snapshots record `gpu`, and a difference warns (§6, metadata rule 2). Modal's L4 hosts run different drivers (580.95.05 and 610.57.04 seen so far), so each snapshot also records `gpu_uuid` and `gpu_driver`, and runs from two hosts warn when checked.

Captures run through `experiments/modal/capture.py`: the image is this repository's `uv.lock` with the `vllm` extra, model weights and compile caches live on a Modal Volume, each comparison runs in one container, each config in a fresh engine process with a timeout, so a reference, its rerun and a candidate share GPU and driver, and snapshots, logs and a run manifest with an estimated cost come back to the repository. Remote runs use Modal's monthly free credit under a hard usage cap. A teaching-lab RTX 4070 (Ada, 12 GB) is the fallback, never mixed with L4 runs in one comparison. Without either, the overhead table and the benchmarks page shrink to what the 2070 can show, which is fp16 and AWQ configs, the noise floor and engine versions, with no bf16 or FP8 results and no throughput claims.

## 9. Repository layout (target)

```
hulder/
  README.md            user guide: install, quickstart, one example
  CONTEXT.md           domain glossary, kept current
  docs/
    design.md          this file
    reading-a-report.md  the quickstart's report, line by line
    tutorial-live.md   the demo captured with vLLM, and your own snapshots
    results/           experiment tables, plots, run manifests
  src/hulder/
    gate/              check, apply_probe, Report, recalibrate, stats (base install, numpy only)
    inputs/            loaders: bundled sample data, bring-your-own scores (JSONL)
    cli.py             thin wrapper: parse, call gate, print, exit code
    data/              bundled quickstart sample activations, example probe
    capture/           vLLM snapshot capture (hulder[vllm] extra)
    train/             probe training + export (hulder[train] extra)
    runtime/           in-server scoring: the KV connector and serve_args (hulder[vllm] extra)
    gateway/           policy, routing, escalation queue, judge client
    control/           probe registry, rollout controller (stretch)
  harness/             docker-compose, load tests, fault injection
  tests/               unit (CPU), stats validation (synthetic), gpu/ (manual)
```

## 10. Known limits

**Tested on two models and two GPU types.** Qwen2.5-1.5B-Instruct on an RTX 2070 (Turing), fp16 against the official AWQ int4 checkpoint, and Qwen3-4B in bf16 on L4s (Ada) against online FP8 and the official AWQ int4 checkpoint, all under vLLM 0.30.0. No FP8 KV-cache or engine-upgrade results exist. An FP8 KV cache failed to start in that setup and is unsettled (`docs/results/phase4/sweep_results.md`).

**bf16 capture needs hulder 0.1.1 or later.** In 0.1.0, `hulder.capture` fails on every bf16 model, because numpy has no bfloat16 type.

**A deviation from the numerical path can pass for a shift.** On L4s in bf16, Qwen3-4B's activations leave their usual numerical path by about 1% in activation space, in two ways (`docs/results/phase0/modal_smoke.md`, `docs/results/phase4/full_capture.md`).
- **Whole captures.** Two of the first 18 captures of one config took a second path on every prompt, 11% [1.4%, 34.7%], both on one afternoon, on two GPUs and two drivers, and once between consecutive engines in one container. None of the captures since has.
- **Within a capture.** An engine otherwise on the usual path left it on one batch of 8 prompts, and in another engine on a single prompt, with the rest of each batch unchanged. A matching path canary on batch 1 doesn't rule this out. Both came from one container on one GPU, out of 8 GPUs that have been checked. That ties them to that GPU or container, but the grouping was picked after the fact and the container differed in other ways, so it is an inference, not a tested cause.

A rerun on the reference's path measures a zero floor, and a candidate that deviates then shows a shift the serving change didn't cause. Since a deviation can touch a few prompts or a whole capture, the check is replication batch by batch. The Phase 4 capture ran three replicas on three GPUs and kept each batch's majority. All 2,042 batches were unanimous, so each replica left the path on its own on at most about 0.06% of batches, if replicas deviate independently. Replication can't see a deviation all three replicas share, since their batch agrees and is kept, and two that deviate alike keep their rows by outvoting the third. Only batch 1 is checked against the recorded path. `check` itself has no defence yet, and reads a single capture as given. Whether it needs one depends on how far a deviation moves a probe's scores and decisions, which is untested until there is a Qwen3 probe (§11, benchmarks page).

**Captures are not bit-identical across engine runs.** Three fresh-engine fp16 captures of 16,332 prompts at an identical config differed on 53 to 56% of prompts (mean |Δscore| about 8e-5, up to 2 decision flips; `docs/results/phase1/extraction_reruns.md`). Batch composition also moves activations slightly. The cause is unknown. So pass a rerun of the reference as `--noise-floor`, and expect the floor itself to vary: three runs of the live tutorial gave 0.000205 to 0.000286, up to about 40% apart (`docs/results/phase1/live_demo.md`). The verdict was the same in all three.

**The rerun must be of the reference.** A noisier candidate's own noise is not measured. AWQ's run-to-run noise is about 4 times fp16's, so an fp16 rerun can understate it (§6). The AWQ shift in the demo is still 180 to 250 times the floor.

**Prefix caching changes activations even without cache hits.** The cause is unexplained (`docs/results/phase1/extraction_prototype.md`). `hulder.capture` requires it off (§5).

**The runtime plugin runs on one narrow configuration.** vLLM 0.30.0 with Model Runner V2, async scheduling on and one GPU. V1 is untested and treated as unsupported, and with async scheduling off or `data_parallel_size` above 1 vLLM drops zero-draft and drafts a token per step again, which the runtime counts and warns about but can't prevent. One probe per server at the last prompt token. An FP8 KV cache and a workload built around long shared prefixes are untested. Its drift alarms are example Prometheus rules on the flag rate, not a statistic on the score distribution, and a flag rate on live traffic is not an FPR (`docs/runtime.md`).

**The runtime plugin can flag a request but not stop it.** v0.3 is monitor-only, so tokens can reach the client before the score exists (§5 D3). A streamed reply carries no score, and a very short non-streamed reply can come back without one. On the 2070, of 360 requests, no 1-token reply carried a score at concurrency 1 or 8, and 344 of the 2-token replies went without at concurrency 8 and 190 at concurrency 1. All replies of 3 tokens or more carried one, which depends on timing and may differ on another GPU. `/metrics` still counts every score, including those that replies missed (`docs/results/phase3/d3_spike.md`).

**Fixed tolerance bands.** The candidate FPR must stay between 0.5 and 2 times the target, FNR within 0.05 of the reference, and ΔAUROC above -0.02. These are constants in `hulder/gate/check.py`, not options.

**Recalibration costs FNR and needs benign examples.** The recalibrated threshold is conservative on purpose, so it misses more attacks than a plug-in quantile, most at small calibration sets (§6). At a 1% target it needs at least 299 benign. At the quickstart's 180 benign and 180 attack, an unchanged rerun of a promoted candidate is INCONCLUSIVE 43% of the time. The FNR condition compares the candidate's upper bound with the reference's point value, and with 180 attacks at an FNR of several percent that interval alone is about as wide as the 0.05 tolerance (`docs/results/phase2/recalibration.md`). The report warns when this applies, which it did before 96% of those INCONCLUSIVE checks, and gives the attacks that would avoid it, a median of 224 there. A paired FNR condition on the same attacks was tested and doesn't ship (below).

**Small FPR rises need large calibration sets.** With about 1,200 benign examples, a rise from 1% to 1.5% or 2% is usually INCONCLUSIVE (§2). The report gives the fewest extra examples that could settle it, a floor, not an estimate of how many will. An unchanged scorer can hit the same limit. In the planted-fault control a null on about 1,050 benign examples came out INCONCLUSIVE 11.8% of the time, missing the 5% false-alarm bar, while calibration's 1,191 stayed under it (`docs/results/phase4/planted_faults.md`).

**At about 180 examples per class, the FNR and ΔAUROC conditions can settle the wrong way.** In the settle runs, extending small INCONCLUSIVE checks with fresh synthetic data settled the FNR condition on the wrong side 9% to 12% of the time, for FNR rises of 0.04 and 0.06, and ΔAUROC 13% of the time, at a population ΔAUROC of −0.025. FPR stayed at 0%, and at 1,191 benign and 910 attacks every condition stayed at 0.4% or below (`docs/results/phase2/settle_v2.md`). The FNR condition compares the candidate's bound with the reference's point FNR, which is itself noisy at 180 attacks, and the ΔAUROC bootstrap is rough at that size.

**Paired FPR and FNR conditions were tested and don't ship.** They would hold the reference's rate on its own snapshot fixed and bound only the change on the same examples, which would let an unchanged scorer PASS at any size. That needs an interval for a paired difference whose ends each miss in at most 3.5% of samples in every cell of the gate's sizes. Four candidates were tested against that bar, fixed beforehand. Exact conditional, Tango's score and Newcombe's square-and-add missed it (`docs/results/phase2/paired_coverage.md`). Newcombe's with continuity correction, chosen after seeing those cells, missed in 2 of 1,536 cell-ends, at 3.68% and 3.64% (`docs/results/phase2/paired_coverage_cc.md`). So the limits above stand.

**The paired change under the verdict is informational.** Since 0.4.0 the report prints, and `Report.paired_changes` carries, the FPR and FNR change on the same examples with the second coverage run's interval, Newcombe's with continuity correction. It is each rate's change, counted from the examples that flipped each way, with the reference's rate on this snapshot held fixed. It is not an input to the verdict, exit codes or floors, not a bound on the candidate's population rate, and not an interval that met its coverage bar. Its two misses were at 1,191 examples with 15% flagged by both runs. One of them understates a real rise of 2 points in 3.64% of samples, so an interval near zero there can lean towards no change. At 180 examples it almost never missed, and the continuity correction keeps it wide, about 2.4 to 2.6 points either way with no flips.

**Swapped roles go undetected.** Passing the candidate as reference turns a degradation into PASS. Check the "Changes under test" lines, which show a swap as `quantization: 'awq' -> None`.

**API rough edges.** `Snapshot == Snapshot` raises `ValueError`. There is no `hulder snapshot` command, and capture is the experimental `hulder.capture` Python API.

## 11. Roadmap

v0.1 is the gate on activation probes: `hulder check` and `hulder quickstart` on CPU, `hulder.capture` for vLLM, and the live tutorial on a local GPU. Next, in priority order:

- **v0.2, gate complete.** A recalibrated threshold for THRESHOLD STALE, binomial-tail at 95% confidence (§6). Bring-your-own scores as JSONL of id, score and label per serving config (`examples/scores_jsonl/`).
- **After v0.2, smaller items.** A GitHub Action wrapping the CLI. A second worked example, semantic-cache similarity at fp32 vs int8 on CPU (§7). Holm correction when checking several candidates at once (§6). A `hulder snapshot` command around `hulder.capture`. A rerun of the candidate as the noise floor (`--rerun-of candidate`). Configurable tolerance bands, recorded in the report. The multivariate shift diagnostic of §6 (MMD on activations). Equality for `Snapshot`.
- **v0.3, runtime plugin.** `hulder.runtime`: in-server probe scoring with CUDA graphs on (D1, D3), metrics, a draft counter and example Prometheus drift rules (`docs/runtime.md`), with overhead measured against a no-probe baseline and `vllm-lens` (`docs/results/phase3/overhead_l4.md`). Blocking before tokens stream and a drift statistic on the score distribution come later.
- **Benchmarks page.** Qwen3-4B or Qwen3-8B in bf16 against FP8, AWQ and FP8 KV cache on an L4, with the noise floor, 2 to 3 layers and the token-position ablation (§5 D2, §7).
- **v1.0, example deployment.** The probe-first cascade with failure policies (D4, D6), a docs site and a write-up.

## 12. Assumptions to verify before building on them

- ~~Contents of arXiv 2609.31796 ("Same Probe, Different Numbers").~~ Resolved: read in full. It keeps weights fixed and doesn't measure thresholded FPR/FNR or recalibration, so the plan is unchanged.
- Prior-art claims in §1 (marked †): the Anthropic and GDM cascade details and the GDM "<10% LLM usage" figure; `vllm-lens` forcing eager mode; IBM `vLLM-Hook` being research-oriented; `AIsafePy` probes being HF-Transformers-only. Read the actual sources and correct §1 where they differ.
- The current state of vLLM hidden-state extraction (v0.18+), whether it works at serving time for arbitrary layers, and its latency cost.
- Whether an out-of-tree model class can compute and export per-request probe scores with CUDA graphs enabled.
- FP8 KV cache and AWQ under the pinned vLLM on the L4. bf16 and both FP8 weight paths ran in the smoke captures (`docs/results/phase0/modal_smoke.md`). The local Turing GPU is ruled out for FP8 and bf16 configs (§8.1).
- ~~The FP8 kernel vLLM 0.30.0 selects for Qwen3-4B-FP8 on the L4.~~ Resolved: Marlin (W8A16) for the block-quantized checkpoint, CUTLASS (W8A8) for online per-tensor FP8 (§7, §8.1).
- ~~The KV-cache headroom on the L4.~~ Resolved: about 12 GiB for Qwen3-4B in bf16, 2.05 GiB for Qwen3-8B (§7).
- ~~The noise floor between two Modal containers.~~ Resolved: two single-use containers on different GPUs and drivers gave bit-identical bf16 captures. The floor within a numerical path is zero.
- The cause of the two bf16 numerical paths and of the deviations within a capture (§10). How often each occurs is measured only roughly, 2 of 18 captures on the minority path, and 2 local deviations, both on one GPU. vLLM's `VLLM_BATCH_INVARIANT=1` takes effect on sm_89 and gives a third path, bit-identical across three containers and three GPUs on two days, all on one driver. Whether it holds across drivers is untested.
- Current `vllm-lens` behaviour (still eager-only?) and whether anyone has shipped production-speed probes for vLLM since September 2026.
- Dataset licences and label quality.
- Semantic-cache example (v0.2): that int8 quantization of the chosen embedding model runs on CPU and actually changes the similarities. The dataset is settled (§7).

## 13. Success criteria

**Usability**
- A quickstart that goes from `pip install` to a first verdict in under a minute without a GPU, using shipped pre-extracted sample activations. The live vLLM run is a second tutorial, run from a clone.
- Pretrained example probes for 1 to 2 open models, each shipped with its reference snapshot and training config.
- An end-to-end demo: a serving-config change caught by the GitHub Action before rollout.
- Versioned releases on PyPI, tests and CI on every push, and a short docs site.

**Technical**
- Benchmarks page across at least five serving configs with noise floor and confidence intervals, reproducible from a documented command per result. It reports every config run, including PASS, INCONCLUSIVE, and cases where the gate is wrong.
- Gate with measured false-alarm and detection rates on synthetic shifts.
- Runtime plugin with measured overhead against a no-probe baseline and against eager-mode hooks, including honest cases where it loses.
- Example deployment that stays responsive under judge failure and overload, with the behaviour documented and tested.
- A design doc covering every decision in §5, with the alternatives it rejected.
- A public write-up a vLLM user could act on.

---

## 14. References

- Building Production-Ready Probes For Gemini, arXiv 2601.11516 · https://arxiv.org/abs/2601.11516
- AI Safety at the Frontier, paper highlights January 2026 (Anthropic and GDM probe cascades) · https://aisafetyfrontier.substack.com/p/paper-highlights-of-january-2026
- Same Probe, Different Numbers, arXiv 2609.31796 · https://arxiv.org/abs/2609.31796
- Latent Undertow: How Ordinary Typos Break Probes, arXiv 2609.15994 · https://arxiv.org/abs/2609.15994
- Stop Early, Spend Less: hidden-state probes for streaming moderation, arXiv 2606.10487 · https://arxiv.org/abs/2606.10487
- vllm-lens · https://pypi.org/project/vllm-lens/
- IBM vLLM-Hook · https://github.com/IBM/vLLM-Hook
- AIsafePy · https://pypi.org/project/aisafepy
- Extracting hidden states from vLLM (vLLM blog, March 2026) · https://vllm-project.github.io/2026/03/30/extract-hidden-states.html
- NeMo Guardrails · https://github.com/NVIDIA-NeMo/Guardrails
- Llama Guard self-hosting with vLLM (NeMo docs) · https://docs.nvidia.com/nemo/guardrails/user_guides/advanced/llama-guard-deployment.html
- vLLM GPU compute capability matrix (Speediyo) · https://www.speediyo.com/ai-infra/vllm-gpu-compute-capability-matrix
- Turing microarchitecture (Wikipedia) · https://en.wikipedia.org/wiki/Turing_(microarchitecture)
- Qwen3 Technical Report, arXiv 2505.09388 · https://arxiv.org/abs/2505.09388
- Qwen3-4B at `1cfa9a7208912126459214e8b04321603b3df60c` (bf16, Apache-2.0) · https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c
- Qwen3-4B-AWQ at `74d4bd2bd4bff9cafc9345221320bffb08b406a3` (Apache-2.0) · https://huggingface.co/Qwen/Qwen3-4B-AWQ/tree/74d4bd2bd4bff9cafc9345221320bffb08b406a3
- Qwen3-4B-FP8 at `96b30dc13593a244a5e59e84687309f53c375cfa` (e4m3, 128×128 blocks, Apache-2.0) · https://huggingface.co/Qwen/Qwen3-4B-FP8/tree/96b30dc13593a244a5e59e84687309f53c375cfa
- Qwen3-8B at `b968826d9c46dd6066d109eabc6255188de91218` (bf16, Apache-2.0) · https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218
- Qwen3-8B-AWQ at `4da05a8edb55c6046cce958586c33b61da07bb79` (Apache-2.0) · https://huggingface.co/Qwen/Qwen3-8B-AWQ/tree/4da05a8edb55c6046cce958586c33b61da07bb79
- Qwen3-8B-FP8 at `220b46e3b2180893580a4454f21f22d3ebb187d3` (Apache-2.0) · https://huggingface.co/Qwen/Qwen3-8B-FP8/tree/220b46e3b2180893580a4454f21f22d3ebb187d3
- Modal pricing (L4 $0.000222/s) and budgets (checked 2026-10-13) · https://modal.com/pricing · https://modal.com/docs/guide/budgets
- Model sizes and licences: the Hugging Face model API, e.g. https://huggingface.co/api/models/Qwen/Qwen3-4B?blobs=true (checked 2026-10-11; Qwen3-8B AWQ and FP8 2026-10-13)
- vLLM 0.30.0, FP8 W8A8 docs · https://github.com/vllm-project/vllm/blob/v0.30.0/docs/features/quantization/llm_compressor/fp8.md
- NVIDIA L4 and L40S (Ada Lovelace) · https://www.nvidia.com/en-us/data-center/l4/ · https://www.nvidia.com/en-us/data-center/l40s/
