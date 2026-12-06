#!/bin/bash
# PH4-extra: build both architectures, run the PH4-extra section of each,
# and print the final comparison:
#   professor's matrix_mult_vector_4x32 (x86, via Rosetta 2)   [baseline]
#   vs matrix_mult_vector_neon_4x8      (native arm64)         [optimized]
# Both single-threaded, same machine, same sizes. Target: >= 1.20x.
#
# Usage: ./run_extra.sh          (run from PH4-extra/code, plugged in, quiet machine)
set -e
cd "$(dirname "$0")"

echo "== Building x86_64 (AVX2+FMA) and native arm64 binaries =="
clang -arch x86_64 -O3 -mavx2 -mfma -Wall -o matrix_mult_v2_x86 matrix_mult_v2.c -lm
clang -O3 -Wall -o matrix_mult_v2 matrix_mult_v2.c -lm

# answers: n=32, skip index/ptr_reg/ptr_no_reg/transpose/block/unroll/PH4,
# run PH4-extra, don't continue
ANSWERS='32\nn\nn\nn\nn\nn\nn\nn\ny\nn\n'

echo
echo "== Running x86 build under Rosetta 2 (this takes several minutes) =="
rm -f x86_extra.log
printf "$ANSWERS" | ROSETTA_ADVERTISE_AVX=1 arch -x86_64 ./matrix_mult_v2_x86 > x86_extra.log 2>&1
grep -E '=== PH4-extra|unroll_8 |4x32_|opt_|best x86' x86_extra.log | sed 's/^/  /'

echo
echo "== Running native arm64 build =="
rm -f native_extra.log
printf "$ANSWERS" | ./matrix_mult_v2 > native_extra.log 2>&1
grep -E '=== PH4-extra|unroll_8 |neon_4x8' native_extra.log | sed 's/^/  /'

echo
echo "== PH4-extra verdict: professor 4x32 (Rosetta) vs neon_4x8 (native) =="
base_times=$(awk -F'|' '/4x32_ported \(base\)/ {gsub(/ /,"",$2); print $2}' x86_extra.log)
opt_times=$(awk -F'|' '/neon_4x8 / {gsub(/ /,"",$2); print $2}' native_extra.log)

sizes=(1024 2048 4096)
i=0
all_met=1
paste <(echo "$base_times") <(echo "$opt_times") | while read tb to; do
    printf "  n=%-5s  4x32(Rosetta) %8s s   neon_4x8(native) %8s s   speedup %sx\n" \
        "${sizes[$i]}" "$tb" "$to" "$(echo "$tb $to" | awk '{printf "%.2f", $1/$2}')"
    i=$((i+1))
done
echo
echo "$base_times" | paste - <(echo "$opt_times") | awk '
    { s = $1/$2; if (s < 1.20) miss = 1; n++ }
    END {
        if (n == 3 && !miss) print "  TARGET >= 1.20x at all sizes: MET";
        else if (n != 3)     print "  WARNING: expected 3 sizes, parsed " n;
        else                 print "  TARGET >= 1.20x at all sizes: NOT MET";
    }'
