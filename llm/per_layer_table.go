package llm

import (
	"context"
	"fmt"
	"log/slog"
	"os"
	"time"

	"github.com/ollama/ollama/fs/gguf"
	"github.com/ollama/ollama/ml"
)

// MaxusAI fork: some models (gemma4 e2b and e4b, Qwen4) carry a per-layer embedding table of
// several GiB. llama.cpp treats it as an input tensor and keeps it off the GPU. On an integrated
// ROCm GPU the forced direct I/O (appendLoadModeArgs) rules out reading it from disk on demand,
// so the whole table sits in pinned system RAM. That is the scarce side of a host that sets most
// of its memory aside for the GPU: on a 96/32 GB split, Qwen4's 13 GiB table left about 1 GiB of
// RAM free.
//
// The scheduler decides whether the table fits on the GPU (perLayerTableFitsGPU in server). A
// tensor placement switches off llama-server's own --fit, so it is passed only then, and a launch
// that fails with it is repeated without it.

const (
	perLayerTableTensor    = "per_layer_token_embd."
	perLayerTablePattern   = `per_layer_token_embd\.weight`
	llamaArgOverrideTensor = "LLAMA_ARG_OVERRIDE_TENSOR"
)

// PerLayerTableSize returns the size of the model's per-layer embedding table, or 0 without one.
func PerLayerTableSize(f *gguf.Model) uint64 {
	return f.Tensors().Size(perLayerTableTensor)
}

// perLayerTableDevice returns llama-server's name for the GPU that should hold the table, or ""
// to leave it where llama-server puts it. The user's own placement or fit target wins: the flag
// would replace the first and make llama-server ignore the second.
func perLayerTableDevice(config LlamaServerConfig, gpus []ml.DeviceInfo, names map[ml.DeviceID]string) string {
	if !config.PerLayerTableOnGPU || len(gpus) != 1 {
		return ""
	}
	if os.Getenv(llamaArgOverrideTensor) != "" || os.Getenv(llamaArgFitTargetEnv) != "" {
		return ""
	}
	return names[gpus[0].DeviceID]
}

func appendPerLayerTableArgs(params []string, device string) []string {
	if device == "" {
		return params
	}
	return append(params, "--override-tensor", perLayerTablePattern+"="+device)
}

// waitUntilRunningWithTableFallback is WaitUntilRunning, except that a llama-server that dies or
// runs out of memory with the table on the GPU is started once more without that placement. This
// covers a fit that was judged wrongly and a table format the GPU cannot read, which aborts.
func (s *llamaServerRunner) waitUntilRunningWithTableFallback(ctx context.Context) error {
	err := s.WaitUntilRunning(ctx)
	if err == nil || ctx.Err() != nil || s.launch.perLayerTableDevice == "" {
		return err
	}
	select {
	case <-s.done:
	case <-time.After(time.Second):
		// Still running: a stalled load is not the table's doing.
		if !IsOutOfMemory(err) {
			return err
		}
	}

	slog.Warn("llama-server startup failed with the per-layer embedding table on the GPU; retrying with it in system memory", "model", s.modelPath, "error", err)
	s.launch.perLayerTableDevice = ""
	if stopErr := s.stopProcess(); stopErr != nil {
		return fmt.Errorf("%w; error stopping the failed process: %v", err, stopErr)
	}
	s.resetLoadAccounting()
	if startErr := s.startProcess(); startErr != nil {
		return fmt.Errorf("%w; error starting the retry: %v", err, startErr)
	}
	return s.WaitUntilRunning(ctx)
}
