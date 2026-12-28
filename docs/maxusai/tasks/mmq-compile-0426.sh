#!/bin/bash
# GPU-free gate-3 check of 903 at the v0.40.26 fold (b13665 + 805 + 903), from mmq-compile-0426.sh. What moved: b13665 has a
# fifth CUDA config table, volta (llama.cpp 2cd6e67b0), and 903 guards it. The gate now requires the mutation to fail in all
# five, so a table that 903 does not list cannot pass unseen, as volta would have with the b13494 cut.
# What it checks is unchanged: mmq.cu compiles with the guard for sm_75 and sm_120a, and a mutation (the helper without
# its padding to nthreads ints) fails the build on the static_assert, naming config tables, with no syntax errors. Each
# gencode drives its own config table. A pass needs both halves: a compile that succeeds and a mutation that fails.
# Usage: A=<work dir holding clean-check, the pin + 805 + 903> mmq-compile-0426.sh
set -u
A=${A:?A=work dir holding clean-check, the pin + 805 + 903}; NVCC=/usr/local/cuda-13.0/bin/nvcc
WANT_TABLES=${WANT_TABLES:-ampere blackwell pascal_dp4a pascal_older volta}
echo "### MMQ-COMPILE-0426 start $(date '+%F %T')"
gate() {
  arch=$1; T=$A/tree-$arch; B=$A/build-mmq-$arch; H=$T/ggml/src/ggml-cuda/mmq-config.cuh
  rm -rf "${T:?}" && cp -r "$A/clean-check" "$T" && cp "$H" "$B.pristine" || return 1
  nice cmake -S "$T" -B "$B" -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_COMPILER=$NVCC -DCMAKE_CUDA_ARCHITECTURES="$arch" \
     -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=OFF -DCMAKE_BUILD_TYPE=Release > "$B.configure.log" 2>&1 \
     || { echo "### sm_$arch configure FAILED: $(tail -3 "$B.configure.log")"; return 1; }
  obj=$(cd "$B" && ninja -t targets all | grep -oE '^[^:]*/mmq\.cu\.o' | head -1)
  [ -n "$obj" ] || { echo "### sm_$arch no mmq.cu.o target"; return 1; }
  ( cd "$B" && nice ninja "$obj" > "$B.mmq.log" 2>&1 ); rc=$?
  echo "### sm_$arch compile rc=$rc ($(grep -c ': error' "$B.mmq.log") errors) $(date '+%T')"
  python3 - "$H" <<'PY' || return 1
import sys
p=sys.argv[1]; s=open(p).read()
old='    return GGML_PAD(config.J*sizeof(block_q8_1_mmq), config.nthreads*sizeof(int));'
assert s.count(old)==1, s.count(old); open(p,'w').write(s.replace(old,'    return config.J*sizeof(block_q8_1_mmq);'))
PY
  ( cd "$B" && NVCC_APPEND_FLAGS="-Xcudafe --error_limit=100000" nice ninja "$obj" > "$B.mut.log" 2>&1 ); mrc=$?
  cp "$B.pristine" "$H"
  sa=$(grep -c 'static assertion failed\|static_assert' "$B.mut.log"); syn=$(grep -cE 'error: expected|closing brace|identifier .* is undefined' "$B.mut.log")
  tabs=$(grep -oE 'config in the [a-z0-9_]+ table' "$B.mut.log" | sort -u | sed 's/config in the //;s/ table//' | tr '\n' ' ')
  echo "### sm_$arch mutation rc=$mrc static_assert lines=$sa syntax errors=$syn tables ($(echo $tabs | wc -w)): $tabs"
  if [ $rc = 0 ] && [ $mrc != 0 ] && [ "$sa" -gt 0 ] && [ "$syn" = 0 ] && [ "$(echo $tabs)" = "$WANT_TABLES" ]; then echo "### sm_$arch PASS"; else echo "### sm_$arch FAIL"; return 1; fi
}
gate 75 & p75=$!; gate 120a & p120=$!
wait $p75; r75=$?; wait $p120; r120=$?
echo "### MMQ-COMPILE-0426 DONE rc=$((r75 || r120)) $(date '+%F %T')"; exit $((r75 || r120))
