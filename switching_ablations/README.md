# Switching ablations for IA-PPO-CMDP

This exploratory evaluation adds held-out simulation streams to the previously trained policies. No learning or policy selection takes place. See the supplement, Section S10. All simulations use the repository's 24 seed sets. This extension is separate from the main benchmark.

## Download the experiment

Download all four ZIP files and extract them into one empty directory. The first ZIP includes the scripts and summary tables. Each ZIP contains the weights and episode data for six seeds. From this directory in a cloned repository, run

```bash
sha256sum -c SHA256SUMS.txt
mkdir run
for part in Switching_Ablations_*.zip; do unzip -q "$part" -d run; done
cd run
```

Preview the [policy means](means.csv) and [paired tests](tests.csv) for Supplementary Tables S13 and S14. Mean post-switch violation was 0.13719 with the full shield, 0.31360 with open rejection and 0.12984 when rejection was disabled. The other four contrasts had intervals that included zero.

## Check the saved results

Run from the extracted archive in a Python 3.12 environment with NumPy 2.3.5 and pandas 2.2.3. The included per-episode summaries are sufficient for analysis.

    python analyse_switches.py
    python verify.py

The analysis regenerates the means, the six paired contrasts, the condition summaries and the seed means. The independent check enumerates all 2^24 sign patterns and recomputes the intervals. Do not treat individual episodes as independent replications.

## Repeat the simulation

Use a fresh copy of the archive. Use Linux x86-64 with AVX2/FMA and g++ as for the main experiments. The Code folder contains the required sources and the 96 frozen inference arrays. These inputs correspond to the public evaluation package at https://github.com/anadeel2022/IA-PPO-CMDP-VIoT/tree/5c1ea110dc5062550fe33b13b751c3778b30db2b/revision08 . The switch experiment has its own driver.

    python -m pip install -r requirements.txt
    (cd Code && python build.py)
    OPENBLAS_NUM_THREADS=1 python evaluate_switches.py Code
    python analyse_switches.py
    python verify.py

The driver replaces the seed CSVs. It runs eight worker processes and requires a compatible CPU. Slight differences in compiled floating-point operations can change sampled actions. The main benchmark is not rerun by these instructions.

## Data definitions

Seed filenames indicate training replicates. Each has 7,560 rows. Intent codes 0, 1 and 2 mean balanced, reliability-first and latency-critical. The simulator uses population seed 321000 + training seed and streams 100 times that sum plus 10 times the scenario index plus the ordered transition index. See evaluate_switches.py for the order and the seed constants used by the simulator. The same population, scenario and traffic streams are used across variants within each comparison.

Full uses the trained actor and shield. Stale freezes only the actor input for intent at its initial value. Blind is trained without intent features. Memory omits the tail term but keeps 45-slot risk memory. Instant omits the tail term and uses instantaneous risk. Open and Never use the full actor throughout with rejection allowed for unadmitted requests or disabled, respectively.

The post field averages the five-component online violation over decisions 151 through 300. The counters are cumulative since episode start and are scored against the current intent. It is distinct from the episode-level weighted violation. The completion, timely and blocking fields are fractions of all arrivals by decision 300. No follow-up. The changed field measures the fraction of post-switch candidate-mode action indices differing from Full on the same stream. Later state divergence can also affect this fraction. No test of service benefit uses that field.

All mean differences subtract the second variant from the first. Intervals are pointwise. Holm correction applies jointly to the six two-sided tests on post. Scenario and transition breakdowns are descriptive. The file design.txt records the comparison plan used in this exploratory analysis.
