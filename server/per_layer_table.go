package server

import (
	"log/slog"
	"os"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/fs/gguf"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/ml"
)

// perLayerTableFitsGPU reports whether to keep the model's per-layer embedding table in GPU
// memory instead of system RAM (see llm/per_layer_table.go). needed is the GPU memory the load is
// predicted to take without the table.
//
// It applies to one integrated ROCm GPU with memory of its own. Where the GPU shares system RAM,
// moving the table frees nothing. On a discrete GPU, llama-server can read the table from disk.
// The table never evicts another model: it takes only what is free, under the same 80% limit as
// the scheduler's pre-flight check, because placing it switches off llama-server's own fitting.
func perLayerTableFitsGPU(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, opts api.Options, f *gguf.Model, needed uint64) bool {
	table := llm.PerLayerTableSize(f)
	if table == 0 || len(gpus) != 1 || opts.NumGPU == 0 || explicitPartialGPUOffload(opts, f) {
		return false
	}
	gpu := gpus[0]
	if gpu.Library != "ROCm" || !gpu.Integrated || integratedPoolIsShared(systemInfo, gpu) {
		return false
	}

	fits := needed+table <= gpu.FreeMemory*80/100
	slog.Info("per-layer embedding table", "fits_gpu", fits, "size", format.HumanBytes2(table), "needed", format.HumanBytes2(needed), "gpu_free", format.HumanBytes2(gpu.FreeMemory))
	return fits
}

// companionFileSize is the size of the projector and draft model files, which load onto the GPU
// beside the model but are not part of llm.PredictServerVRAM.
func companionFileSize(m *Model) (size uint64) {
	paths := append(append([]string{m.DraftPath}, m.DraftShardPaths...), m.ProjectorPaths...)
	for _, path := range paths {
		if info, err := os.Stat(path); err == nil {
			size += uint64(info.Size())
		}
	}
	return size
}
