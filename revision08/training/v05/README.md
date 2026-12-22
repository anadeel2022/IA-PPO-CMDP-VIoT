# CAEE comparison campaign 05

Start with protocol.md, which documents the source algorithms, adaptation details, pilot correction and held-out plan. The report summarizes the numerical evidence. The archived submission, original names, V04 results and GitHub release are unchanged.

## Files
- base/ contains the original Python simulator and supporting modules. The common revision 04 kernel (fast.cpp) is included verbatim. build5.py generates modern.cpp; modern.py handles training and simulation for the two additional literature-inspired methods and retraining DQN, Dueling DDQN and PPO-Lagrangian.
- models/ contains the complete final trained states plus NA-ORL teacher-initialized checkpoints. Three original learned families use unchanged V04 state dictionaries (full, plain, fixed). Other states contain the exported C++ actor/action weights and optimizer learning rate. Training history columns are episode reward, last loss and exploration/dual statistic.
- pilot/ preserves the excluded initial development grid, its selected settings, source variants and allocated model states. It does not contain held-out results. It is not part of the final summary or test-set selection.
- dev/ and raw/ contain the final per-cell CSV summaries and NPZ arrays, the latter with the fields vector naming episode metric columns. On stress cells the *_devices arrays hold two groups of five quantities (active cutoff and final): arrivals, completions, rejected, delivered bits and timely completions. All rates are fractions unless a unit is specified.
- tables/ contains the regenerated seed-level, aggregate, profile and paired estimates. V is the unitless weighted violation. Tail is the mean above or equal to the 95th percentile within each cell. Timely_cut uses all arrivals at the static cutoff. Timely includes a 350-slot no-arrival follow-up in stress. J is delivered-bit fairness. Growth is requests/s.
- selection.json contains the two selected development settings. Raw mode keys dqnpA/dqnpB and naA/naB are mapped to DQNP-inspired and NA-ORL-inspired by analysis5.py (final names).
- verify5.log gives the regression tests, including 900 Python MaxWeight decisions and unchanged V04 masks, observations, outcomes and action traces.

## Verify
Use a Linux x86-64 environment with Python 3.12, torch CPU 2.7.1, numpy 2.3.5, pandas 2.2.3, matplotlib, reportlab and DejaVu fonts. Use sha256sum -c SHA256SUMS.txt immediately after extraction. Run python analysis5.py; python report5.py to regenerate the statistical tables and report from saved data without compiling. Only load trusted checkpoints. Exact stochastic training reproducibility can vary with platform.

## Reproduce training and evaluations
Use a fresh empty copy of the code, base directory and fast.cpp with no model/data outputs, or reuse these checkpoints for evaluation. Run bash reproduce.sh. The two compiled kernels link installed PyTorch and NumPy libraries. The development stage selects independently using equal-context mean validation V. There are 140 new training runs (20 final development plus 120 test-seed-trained models) and 72 existing trained V04 states in the final inventory. The reproduction script optionally retrains those 72 using the unchanged V04 core. Excluded pilot states are not used by reproduction. Main training and validation may take substantial CPU time. Do not change the primary metric or select methods based on held-out outcomes.
