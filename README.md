# IA-PPO-CMDP for vehicular service scheduling

[Reproduce the results](revision08/README.md) · [Evaluation data](revision08/Data/) · [CPU timing evidence](revision08/timing/README.md)

The study compares nine schedulers across 24 paired seeds. It evaluates frozen policies under changing traffic, channel conditions and service targets.

The [CPU benchmark](revision08/timing/results/timing.csv) uses five seeds. At 24 vehicles, the compiled scheduler took 10.96 µs per decision at the median and 63.58 µs at the 99th percentile. These measurements exclude sensor acquisition and radio dispatch.

## Earlier experiments

The [original five-seed instructions](https://github.com/anadeel2022/IA-PPO-CMDP-VIoT/blob/5d229c5fea258675d83a45391d7902de5310fea6/README.md#original-submission-historical) remain available. The original files are unchanged.

Public access does not grant additional reuse rights.
