// tokdump <model.gguf> <corpus: NUL-separated texts> <out> [architecture override]: token ids of every text, vocabulary only
#include "llama.h"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
int main(int c, char ** v) {
    llama_log_set([](ggml_log_level l, const char * t, void *) { if (l == GGML_LOG_LEVEL_ERROR) fputs(t, stderr); }, nullptr);
    llama_backend_init();
    auto p = llama_model_default_params(); p.vocab_only = true; p.n_gpu_layers = 0;
    llama_model_kv_override kv[2] = {};
    if (c > 4) { kv[0].tag = LLAMA_KV_OVERRIDE_TYPE_STR; strcpy(kv[0].key, "general.architecture"); strncpy(kv[0].val_str, v[4], 127); p.kv_overrides = kv; }
    llama_model * m = llama_model_load_from_file(v[1], p); if (!m) return 2;
    const llama_vocab * voc = llama_model_get_vocab(m);
    std::ifstream in(v[2], std::ios::binary); std::stringstream ss; ss << in.rdbuf(); std::string all = ss.str();
    FILE * out = fopen(v[3], "wb"); size_t n = 0, total = 0;
    for (size_t i = 0; i < all.size();) {
        size_t e = all.find('\0', i); if (e == std::string::npos) e = all.size();
        for (int special = 0; special < 2; special++) {
            std::vector<llama_token> t(e - i + 16);
            int k = llama_tokenize(voc, all.data() + i, e - i, t.data(), t.size(), false, special);
            if (k < 0) { t.resize(-k); k = llama_tokenize(voc, all.data() + i, e - i, t.data(), t.size(), false, special); }
            fwrite(&k, 4, 1, out); fwrite(t.data(), 4, k, out); total += k;
        }
        n++; i = e + 1;
    }
    fclose(out); printf("%zu texts, %zu tokens\n", n, total);
}
