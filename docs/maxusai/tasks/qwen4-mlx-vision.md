# TASK: Qwen4 vision on the MLX runner

Claimed by the Metal host (`macbook-pro-m5-max-128GB/mlx-metal`) on 2026-12-05, at the maintainer's word. Status:
**claimed, not started.** This record is the claim. The code follows in this PR.

## Why

Upstream v0.40.21 serves Qwen4-35B-A3B on MLX through `mlxrunner/model/qwen4_exp`, which registers
`Qwen4MoeForConditionalGeneration` with **no vision module**. On Apple Silicon the MLX tag (`qwen4:35b-a3b-nvfp4`)
is therefore text only. CUDA, gfx1151 and Metal's GGUF path all run its vision tower through llama.cpp. No upstream
ollama PR adds it; checked 2026-12-05, and to be checked again before the work starts.

## What the model needs

Qwen4's vision tower is the Qwen3-VL ViT. llama.cpp converts it "as an unmodified Qwen3-VL ViT"
(`conversion/qwen4exp.py`), and the library's projector is `qwen3vl_merger`: patch 16, spatial merge 2, 27 blocks,
deepstack layers, `image_size` 768.

1. **The tower and the processor.** `mlxrunner/model/qwen3_5/` already has a Qwen-VL tower and processor in Go
   (`vision.go`, `process_image.go`). Reuse them; don't copy them. First check that they match Qwen4's projector:
   deepstack outputs, the merger, and the processor's resize and normalisation. Only the differences are new code.
2. **3D positions through the text model.** `qwen4_exp` already validates an interleaved MRoPE layout
   (`config.go`, `mrope_interleaved`, `mrope_section`), but its text path rotates in 1D. Image tokens need (t, h, w)
   positions in:
   - the full-attention layers;
   - **the QSA indexer**, which rotates each pooled 4-token key block at its first token's 3D position;
   - the caches, which must keep the positions across prefill chunks and into decode. mlx-lm keeps the last tokens'
     positions in the first attention layer's cache.

   `qwen3_5`'s `mropeCosSin` and `applyMRoPE` are the pattern. Its layout is `mrope_section` [11, 11, 10]; check
   whether it is sectioned or interleaved before reusing it.
3. **The text-only path stays byte-identical.** A request without an image must run the same code as today. The
   PLE n-gram hash reads token IDs, so check what an image placeholder contributes to it, against the reference.
4. **The fork's runner.** Media goes through the batch scheduler (#517), the restore floor before a non-causal image,
   and the image budget options. Qwen4's floor and limits follow mtmd's Qwen-VL defaults unless measured otherwise.

## References

| source | state | use |
|---|---|---|
| [ml-explore/mlx-lm#2141](https://github.com/ml-explore/mlx-lm/pull/2141), "Add image input to Qwen4 MoE" | open draft, stacked on mlx-lm#2140 (text) | **The primary reference.** The tower and processor follow transformers; 3D RoPE positions are kept across prefill calls. Verified with an image on the real `Qwen4-35B-A3B-4bit` |
| [Blaizzy/mlx-vlm#2897](https://github.com/Blaizzy/mlx-vlm/pull/2897), "Add Qwen4 and Qwen4-MoE support" | merged 2026-12-03 | dense and MoE Qwen4, image and video, both PLE layouts. Matches transformers on small random checkpoints only |
| [ml-explore/mlx-swift-lm#870](https://github.com/ml-explore/mlx-swift-lm/pull/870), "Add Qwen4 MoE (Qwen4-35B-A3B)" | open draft | MRoPE inside the QSA indexer, and the indexer cache storing (t, h, w) per token only after an image. Claims bit-for-bit agreement with mlx-lm |
| transformers `models/qwen4_moe` | upstream | the ground truth all three follow |

## Gates

1. **Unit tests against reference values.** A small random Qwen4 checkpoint run through transformers, as mlx-lm's
   and mlx-swift-lm's tests do: the tower's output, the merged image embeddings, the 3D position IDs, and the logits
   of a prompt with one image across chunked prefill and decode.
2. **The real model, against mlx-lm#2141.** The same image and prompt, greedy: the image token count, then the
   answer token for token.
3. **The text path is unchanged.** Every existing `qwen4_exp` test passes, and a text-only greedy answer is
   byte-identical to the build without the port.
4. **The vision suite.** The seven-cell think-off suite on the nvfp4 MLX tag, against the GGUF tag's cells on Metal
   (`metal-leg-0.40.21.md`, check Q7) as the baseline.
5. **MLX Go tests** on a real libmlx (`-p 1`, `OLLAMA_VISION_E2E=1`), with goldens for a Qwen4 image.

Models (`qwen4:35b-a3b-nvfp4` and `qwen4:35b-a3b-q4_K_M`) and any reference checkpoint are downloaded only with the
maintainer's OK.

## Out of scope

- Video. The references support it; the fork's MLX media path has no video input.
- Qwen4's open MLX bugs (ollama#20173, #20175, #20177, #19891). The Metal leg checks them
  (`metal-leg-0.40.21.md`); fixes are separate PRs.

## Base

The work starts on the v0.40.21 fold head, because it needs v0.40.21's `qwen4_exp`. **This PR is not part of the
fold.** It targets the fold branch only so that its diff shows the port alone. Once #523 merges, it retargets to
`main`.

`macbook-pro-m5-max-128GB/mlx-metal`
