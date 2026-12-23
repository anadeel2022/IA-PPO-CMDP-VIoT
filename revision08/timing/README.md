# Historical CPU timing benchmark (Version 02)

Separate from the Version 08 service-outcome simulation. The [archived timing summary](results/timing.csv) and [complete evidence package](CAEE_Timing_Evidence_V02.zip) support the reported implementation-cost results. Download and extract the ZIP, then run `python verify_timing.py` to verify the 18 groups (81,000 compiled decisions) and the original Python probe. The archive includes raw timing CSVs, source, environment and hash-verified instructions for restoring the original checkpoints from this repository. Timing varies by machine; the experiment does not establish an end-to-end 1-ms deadline guarantee.

SHA-256 of ZIP: `24373e5d96475f91f3bf0d5dd37da0b72d3a84fa67bb7a6779ae896190431b53`.
