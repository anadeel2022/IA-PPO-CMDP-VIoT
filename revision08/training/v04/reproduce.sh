#!/bin/bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p raw models tables
python build.py
bash compile.sh
python check.py
python core.py
python eval4.py 6
python extra.py
python extra_eval.py
python switch4.py
python follow.py
python analyse4.py
python strata.py
python audit.py
python report4.py
