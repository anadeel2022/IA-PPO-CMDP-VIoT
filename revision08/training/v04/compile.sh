set -eu
T=$(python -c 'from importlib.util import find_spec;print(next(iter(find_spec("torch").submodule_search_locations)))')
N=$(python -c 'import numpy;print(numpy.__path__[0])')
g++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared fast.cpp -I"$T/include" -L"$T/lib" -Wl,-rpath,"$T/lib" -ltorch_cpu -lc10 "$N/random/lib/libnpyrandom.a" "$N/_core/lib/libnpymath.a" -o next.so
mv next.so fast.so
