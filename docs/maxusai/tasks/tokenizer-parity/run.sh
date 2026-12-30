#!/bin/bash
# Do two llama.cpp versions give the same token ids? For a pin move that touches src/llama-vocab.cpp or the splitter
# (b13494..b13665 replaced std::regex with an engine of its own, llama.cpp #35021). CPU only, vocabularies only, a few
# minutes. Any difference is listed with the characters it involves; nothing here says which version is right.
# usage: OLD=<source tree> NEW=<source tree> WORK=<dir> run.sh <model.gguf>[:<architecture>] ...
# Give the architecture where the file carries an Ollama name that a plain llama.cpp does not know, e.g. a.gguf:qwen2vl.
set -u
HERE=$(cd "$(dirname "$0")" && pwd); : "${OLD:?}" "${NEW:?}" "${WORK:?}"; mkdir -p "$WORK"
build() { # <tree> <old|new>
  [ -x "$WORK/tokdump-$2" ] && return
  nice cmake -S "$1" -B "$WORK/b-$2" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_CUDA=OFF -DGGML_NATIVE=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_COMMON=OFF > "$WORK/$2.log" 2>&1 \
  && nice ninja -C "$WORK/b-$2" -j "${JOBS:-8}" llama >> "$WORK/$2.log" 2>&1 \
  && g++ -O2 -std=c++17 -I "$1/include" -I "$1/ggml/include" "$HERE/tokdump.cpp" -o "$WORK/tokdump-$2" \
       -Wl,--start-group $(find "$WORK/b-$2" -name '*.a') -Wl,--end-group -lpthread -ldl -fopenmp || { echo "### build $2 failed, see $WORK/$2.log"; exit 2; }
}
build "$OLD" old; build "$NEW" new
python3 "$HERE/corpus.py" "$HERE/../../../.." "$WORK/corpus.bin" || exit 2
rc=0; i=0
for m in "$@"; do
  f=${m%%:*}; arch=(); [ "$m" != "$f" ] && arch=("${m#*:}"); i=$((i+1))
  for v in old new; do "$WORK/tokdump-$v" "$f" "$WORK/corpus.bin" "$WORK/$i.$v" "${arch[@]}" > "$WORK/$i.$v.txt" 2> "$WORK/$i.$v.err" || { echo "### $m did not load ($v): $(tail -1 "$WORK/$i.$v.err")"; rc=2; continue 2; }; done
  if cmp -s "$WORK/$i.old" "$WORK/$i.new"; then echo "### SAME $m: $(cat "$WORK/$i.new.txt")"
  else echo "### DIFFER $m"; python3 "$HERE/compare.py" "$WORK/corpus.bin" "$WORK/$i.old" "$WORK/$i.new"; [ $rc = 0 ] && rc=1; fi
done
echo "### TOKENIZER-PARITY DONE rc=$rc"; exit $rc
