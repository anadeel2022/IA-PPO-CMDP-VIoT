#!/bin/bash
set -eu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p models dev raw tables
python build5.py
bash compile.sh
sed -e 's/fast.cpp/modern.cpp/g' -e 's/fast.so/kernel5.so/g' compile.sh | bash
python verify5.py > verify5.log
python restore_v04.py
python modern.py dev --workers 7
python compare.py dev --workers 6
python originals.py
python run_new.py
python compare.py static --workers 6
python compare.py stress --workers 6
python analysis5.py
python report5.py
