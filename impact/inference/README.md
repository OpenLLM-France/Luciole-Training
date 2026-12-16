# Luciole inference energy measurements

This folder contains **in-situ energy measurements of LLM inference** for the
Luciole model family. They were collected for the OpenLLM-France multicriteria
life cycle assessment (LCA) of the Luciole models, to quantify the
energy (and, through it, the environmental impact) of *running* the models, as
opposed to training them.

The data is raw and reusable: from it, anyone can recompute the per-token energy
costs and reproduce the inference scenarios of the study.

## What is measured

Each row is one **benchmark run**: a batch of identical requests sent to a model
on a given GPU, with fixed input and output lengths and a fixed batch size, while
the GPU energy is recorded. Running the same request with 1000 vs 4000 input
tokens, 1000 vs 2000 output tokens, and batch size 1 vs 64, lets us separate the
cost of reading input tokens from the cost of generating output tokens, and the
cost of a lightly loaded service from that of a saturated one.

- **Models.** `luciole-1b`, `luciole-8b`, `luciole-23b` (the three published
  Instruct models), plus `luciole-8b-kd-math` (a dense math-specialised variant).
  Note that `luciole-8b` is a *hybrid* architecture (Mamba + attention), while the
  1B, 23B and 8b-kd-math are *dense* transformers. This difference matters: the
  hybrid stays linear in output length, the dense models drift super-linear.
- **Hardware.** `jean-zay` = the Jean Zay supercomputer (IDRIS), NVIDIA A100 and
  H100 GPUs, representative of datacenter serving. `dgx-spark` = an NVIDIA DGX
  Spark (GB10), representative of local, single-user or small-group use.
- **Engines and precisions.** vLLM (BF16, FP8, FP4) and llama.cpp (Q4_K_M, used on
  the DGX Spark for realistic local use). Lower precision (quantization) reduces
  energy, so GB10 numbers are not directly comparable to BF16 datacenter numbers.

## Files

- [`measurements/`](measurements/) : raw per-run measurements, one CSV per
  machine / GPU / model / precision. Each configuration is measured twice (`rep`
  0 and 1) over a small grid of input length, output length and batch size.
- [`measurements/scaling_data/`](measurements/scaling_data/) : extra runs with
  longer inputs (up to 16000 tokens) and longer outputs, used to study how energy
  scales with length.
- [`summary_by_config.csv`](summary_by_config.csv) : an aggregated view (mean and
  standard deviation across repetitions) with one row per configuration and
  request shape. Convenient for a quick look without reprocessing the raw runs.

## Key columns (raw CSVs)

| Column | Meaning |
|---|---|
| `machine`, `gpu_arch`, `gpu_model`, `n_gpu` | where the run ran (n_gpu = 2 means tensor parallelism, used for the 23B) |
| `serving_engine`, `quant`, `model` | inference engine, numerical precision, model |
| `rep` | repetition index (each configuration is run twice) |
| `in_tokens`, `out_tokens` | input (prompt) and output (generated) tokens per request |
| `max_num_seqs` | batch size: 1 = single request (lightly loaded), 64 = saturated service |
| `n_prompts` | number of requests in the measured batch |
| `total_in_tokens`, `total_out_tokens` | input/output tokens summed over the batch |
| `wall_time_s`, `gpu_hours` | duration and GPU-hours of the run |
| `mean_power_W`, `max_power_W`, `idle_power_W` | average/peak GPU power, and idle baseline of the allocation |
| `mean_gpu_util_pct` | mean GPU utilisation during the run |
| `energy_B0_kWh` | GPU energy for the whole batch (primary measurement, from the GPU energy counter) |
| `energy_B0_marginal_kWh` | same, minus the idle baseline (dynamic energy only) |
| `PUE`, `energy_B2_kWh` | assumed datacenter Power Usage Effectiveness, and energy scaled by it |
| `energy_B1_kWh`, `node_power_W_ipmi` | node-level energy via IPMI when available (often empty) |
| `throughput_out_tok_s`, `req_s` | output tokens per second, requests per second |
| `Wh_per_1k_out_tokens`, `Wh_per_1k_total_tokens` | energy per 1000 output / total tokens (derived) |
| `boundary_notes` | how the energy boundaries B0/B1/B2 are defined |

Units: energy in kWh, power in W, time in seconds.

## How to use the measurements

**Per-request energy.** `energy_B0_kWh` is the energy of the *whole* batch of
`n_prompts` requests. The energy of one request is `energy_B0_kWh / n_prompts`.

**Energy boundaries.**
- `B0` is the GPU package energy (what the GPU itself drew).
- `B1`, when present, is node-level energy (GPU plus the rest of the server).
- `B2` applies a datacenter PUE (cooling, power delivery, etc.): `B2 = (B1 or B0) * PUE`.

**Separating input and output cost.** Reading input tokens (the "prefill" phase)
is processed in parallel and is cheap; generating output tokens (the "decode"
phase) happens one token at a time and dominates the cost. A simple linear model
captures this well:

```
E(request) = E0 + e_in * (input tokens) + e_out * (output tokens)
```

where `e_out` is the energy per output token (from the difference between runs
with 2000 and 1000 output tokens), `e_in` is the energy per input token (from the
difference between runs with 16000 and 1000 input tokens), and `E0` is a fixed
per-request term. `E0` is a fitted intercept, not a measured quantity, so when it
is close to zero it can come out slightly negative; only the total has physical
meaning. Likewise, at a saturated service (batch 64) the input cost is so small
that measurement noise can make `e_in` slightly negative; it should be read as
"indistinguishable from zero".

## Caveats

- Batch 64 is an idealised, fully saturated service: a lower bound on energy per
  token, probably below real-world continuous-batching conditions. Batch 1 is the
  opposite bound (one request at a time). Real usage sits between the two.
- The DGX Spark (GB10) is measured at batch 1 only (the llama.cpp setup used was
  run single-request) and in Q4_K_M quantization, so its lower energy reflects
  both local use and quantization, not GPU hardware alone.
- These are measurements on specific models, engines and driver versions at a
  point in time; absolute numbers will shift with software and hardware.

<!--
## Citation

If you use this data, please cite the OpenLLM-France environmental study of the
Luciole models (Leobet et al.). Add the final report reference here once it is
published.
-->

