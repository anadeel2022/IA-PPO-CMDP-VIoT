# IA-PPO-CMDP | Revision 08 reproducibility

This directory contains the expanded simulation evaluation associated with the revised manuscript, **Intent-Aware Risk-Constrained Reinforcement Learning for Request-Level Service Scheduling in Roadside-Unit-Assisted Vehicular Internet of Things**. The original repository files remain available for reproducing the original submission. Revision 08 refers to a frozen-policy evaluation, not a new model-training campaign.

## Reproduce the revised numerical results

Use Linux x86-64 with AVX2/FMA, Python 3.12, g++, and the pinned Python dependencies. From a cloned repository:

```bash
cd revision08
python -m pip install -r requirements.txt
python unpack_archives.py
python analyse.py
python draw.py
```

The unpacking script verifies SHA-256 hashes, restores the original paths and refuses to overwrite different existing files. The analysis checks the per-episode arrays against the archived cell means. The main result figures are generated from the numerical data. The supplied system diagram source and scripts are historical editing aids from the evaluation campaign, not the final author-edited manuscript Figure 1.

For a fresh simulation, first preserve the extracted `Raw/` directory outside revision08. Then run:

```bash
(cd Code && python build.py)
OPENBLAS_NUM_THREADS=1 python Code/run.py
python analyse.py
python draw.py
```

The full evaluation is computationally intensive. The compiled backend runs on CPU, uses NumPy's random and math libraries, and preserves the active random stream across terminal follow-up branches. The portable inference implementation was compared with the previous static campaign; see Data/replay_absolute_differences.csv.

## Contents

| Location | Contents |
| --- | --- |
| Code/ | Evaluation simulator, C++ kernel, build and evaluation entry points, configuration |
| Data/ | Cell and seed aggregates, contrasts, context table, numerical replay audit |
| archives/models_*.zip | All 264 float32 inference arrays: 11 trained variants for 24 seeds |
| archives/raw_*.zip | All 624 evaluation jobs (CSV means and NPZ episode arrays) |
| archives/evaluation_figures.zip | Revision 08 generated result figures (2–8 and S1), and historical system source |
| training/v04/, training/v05/ | Earlier training sources, protocol, selection and statistical tables |
| archives/v04_training_*.zip, archives/v05_training_*.zip | Original PyTorch states and training histories for the checkpoint families used by Revision 08 |

Training scripts have their own historical dependencies and instructions. The included training states cover the Revision 08 families; older exploratory runs and excluded pilot archives are not fully mirrored here. To rerun earlier campaigns, follow their protocol in a fresh working copy. Exact stochastic retraining may vary across platforms. Only load trusted PyTorch checkpoint files. Revision 08 evaluation uses NumPy arrays rather than PyTorch deserialization.

## Evaluation design

Scope and counts
This is frozen-policy evaluation. There was no retraining, model selection or retuning. Seeds 101 through 124 identify 24 paired replications. Evaluation streams use the same seed-derived population and common draws for all policies within each comparison. The 60 episodes within a cell are repeated measurements. The 624 jobs contain 267,840 policy episodes including repetitions used for consistency checks. They are not 267,840 independent samples.
Figures 2, 3 and 7 share the same nine static contexts, 300 active one-ms slots and 60 episodes. The additional variants use V04 weights. The other networks use V05 weights. Code/models supplies actor or Q-function arrays in float32. Dueling DDQN selects the highest feasible advantage, which has the same ranking as its Q-values. MaxWeight follows the original rule. DQNP-inspired and NA-ORL-inspired are dispatch-only adaptations under the shared simulator. The earlier model-based expected-gain Max-Weight diagnostic uses additional model information and remains separate from this nine-policy comparison.
Figure 4 uses the same actor and three intents under admission pressure. Open permits rejection of unadmitted requests. Budget checks the projected blocking limit. Eligibility checks class, urgency and load. Full combines these and checks projected service success. Never disables rejection. Figures 4 and 6 introduce 350 follow-up slots without arrivals. The simulator restores the active random stream after each follow-up branch. Completion and deadline exposure are different metrics. Late completion does not undo exposure.
Figure 5 uses the two submitted scenario sets. The profile changes after 150 decisions. The ten-step settling window uses the median of the last 30 post-switch values as reference. The 0.05 absolute tolerance and 10% relative criterion are implemented in viot_agentic_intent.py. Local violation uses cumulative counters. A policy's own settling time is descriptive.
Figure 8 uses balanced intent. Rates scaled by 24/N approximately normalize offered demand. Class rounding, random device parameters and initial queues prevent exact equality of offered bits. The nominal and impaired 24-vehicle runs use identical seed, device, arrival and action streams. The impaired scenario alters the channel mean, spread and interference over the middle 35% of the episode. The original separate-stream channel check was replaced by this paired comparison. The nominal 24-vehicle reference repeats the static balanced nominal cell and contributes no additional independent observations.
Only Figure S1 lengthens the active period to 1,500 slots, with 350 follow-up slots. This separate four-policy stress test retains 60 episodes per seed. The longer horizon is necessary for its 300-to-1,500-slot backlog diagnostic. The short admission-pressure shield test and the persistent-load benchmark target different questions.

Statistics
Within each seed, average episodes and weight contexts equally. The CVaR95 estimate is the mean of values at or above the empirical 95th percentile within each 60-episode cell, including ties. Data/contrasts.csv contains paired seed differences, 50,000-resample percentile intervals and exact two-sided sign-flip p values. Holm adjustment applies separately to the two inspired-policy violation tests and three component tests. Other contrasts are exploratory. Individual plot whiskers represent seed means with 95% bootstrap intervals. The static.csv and shield.csv summaries include arithmetic averages of numeric metadata such as k. Use the cells files for the actual intent index (0 balanced, 1 reliability, 2 latency). Empty fields denote outcomes that were not measured for that policy.


## Interpretation

The proposed method has the highest observed static completion, timely completion and throughput in the nine-policy benchmark; PPO-CMDP achieves the lowest average and upper-tail violation. The two literature-inspired dispatch policies are adaptations under the shared simulator, not exact reproductions of published numerical results. Component ablations do not establish isolated significant benefits. The full admission shield improves completion compared with open rejection in the specified same-checkpoint test, while a no-rejection rule gives better completion there. The synthetic evaluation does not establish real-world latency, universal superiority, or long-run queue stability.

## Separate historical CPU timing experiment (Version 02)

The revised manuscript's implementation-cost experiment is documented in [timing/README.md](timing/README.md). The [verified archive](timing/CAEE_Timing_Evidence_V02.zip) includes original decision-level timing data, historical sources and a summary verification script. It is distinct from the Version 08 service-outcome evaluation and uses the original five seeds.
