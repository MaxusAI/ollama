package server

import (
	"bytes"
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/fs/gguf"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/ml"
)

const perLayerTestTable = 1 << 20

func perLayerTestModel(t *testing.T, table bool) (string, *gguf.Model) {
	t.Helper()
	tensors := []*gguftest.Tensor{{Name: "blk.0.attn.weight", Type: gguf.TensorTypeF32, Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))}}
	if table {
		tensors = append(tensors, &gguftest.Tensor{Name: "per_layer_token_embd.weight", Type: gguf.TensorTypeF32, Shape: []uint64{perLayerTestTable / 4}, WriterTo: bytes.NewReader(make([]byte, perLayerTestTable))})
	}
	p, _ := createBinFile(t, gguftest.KV{
		"general.architecture": "llama", "llama.context_length": uint32(32), "llama.embedding_length": uint32(4096), "llama.block_count": uint32(1),
		"llama.attention.head_count": uint32(32), "llama.attention.head_count_kv": uint32(32),
		"tokenizer.ggml.tokens": []string{" "}, "tokenizer.ggml.scores": []float32{0}, "tokenizer.ggml.token_type": []int32{0},
	}, tensors)
	f, err := llm.LoadModel(p, 0)
	require.NoError(t, err)
	return p, f
}

// A Strix Halo with 96 GiB set aside for the GPU and 31 GiB left as system RAM.
func carveOutHost() (ml.SystemInfo, ml.DeviceInfo) {
	return ml.SystemInfo{TotalMemory: 31 * format.GibiByte, HostTotalMemory: 31 * format.GibiByte, FreeMemory: 21 * format.GibiByte},
		ml.DeviceInfo{DeviceID: ml.DeviceID{Library: "ROCm", ID: "0"}, Name: "ROCm0", Integrated: true, TotalMemory: 96 * format.GibiByte, FreeMemory: 95 * format.GibiByte}
}

func TestPerLayerTableFitsGPU(t *testing.T) {
	_, with := perLayerTestModel(t, true)
	_, without := perLayerTestModel(t, false)
	sys, gpu := carveOutHost()
	auto := api.DefaultOptions()
	layers := func(n int) api.Options { o := api.DefaultOptions(); o.NumGPU = n; return o }
	change := func(fn func(*ml.DeviceInfo)) []ml.DeviceInfo { g := gpu; fn(&g); return []ml.DeviceInfo{g} }
	limit := gpu.FreeMemory * 80 / 100

	tests := []struct {
		name   string
		sys    ml.SystemInfo
		gpus   []ml.DeviceInfo
		opts   api.Options
		f      *gguf.Model
		needed uint64
		want   bool
	}{
		{"fits", sys, []ml.DeviceInfo{gpu}, auto, with, 40 * format.GibiByte, true},
		{"just fits", sys, []ml.DeviceInfo{gpu}, auto, with, limit - perLayerTestTable, true},
		{"just does not fit", sys, []ml.DeviceInfo{gpu}, auto, with, limit - perLayerTestTable + 1, false},
		{"a model without the table", sys, []ml.DeviceInfo{gpu}, auto, without, 0, false},
		{"GPU memory shared with system RAM", ml.SystemInfo{HostTotalMemory: 128 * format.GibiByte}, []ml.DeviceInfo{gpu}, auto, with, 0, false},
		{"unknown host total", ml.SystemInfo{}, []ml.DeviceInfo{gpu}, auto, with, 0, false},
		{"discrete GPU", sys, change(func(g *ml.DeviceInfo) { g.Integrated = false }), auto, with, 0, false},
		{"another backend", sys, change(func(g *ml.DeviceInfo) { g.Library = "Vulkan" }), auto, with, 0, false},
		{"two GPUs", sys, []ml.DeviceInfo{gpu, gpu}, auto, with, 0, false},
		{"no GPU", sys, nil, auto, with, 0, false},
		{"num_gpu 0", sys, []ml.DeviceInfo{gpu}, layers(0), with, 0, false},
		{"num_gpu below the layer count", sys, []ml.DeviceInfo{gpu}, layers(1), with, 0, false},
		{"num_gpu covers every layer", sys, []ml.DeviceInfo{gpu}, layers(99), with, 0, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			require.Equal(t, tt.want, perLayerTableFitsGPU(tt.sys, tt.gpus, tt.opts, tt.f, tt.needed))
		})
	}
}

// The scheduler must count what the prediction leaves out: the projector and the draft model.
func TestSchedLoadPlacesPerLayerTable(t *testing.T) {
	sys, gpu := carveOutHost()
	// The model needs under 20 MiB and gets the default batch, so 256 MiB free leaves room for the table.
	gpu.FreeMemory = 256 * format.MebiByte
	big := filepath.Join(t.TempDir(), "big.gguf")
	require.NoError(t, os.WriteFile(big, nil, 0o600))
	require.NoError(t, os.Truncate(big, 300*format.MebiByte))

	tests := []struct {
		name  string
		table bool
		model func(*Model)
		want  bool
	}{
		{"table and room", true, func(*Model) {}, true},
		{"no table", false, func(*Model) {}, false},
		{"projector leaves no room", true, func(m *Model) { m.ProjectorPaths = []string{big} }, false},
		{"draft model leaves no room", true, func(m *Model) { m.DraftPath = big }, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx, done := context.WithTimeout(t.Context(), schedTestTimeout(500*time.Millisecond))
			defer done()
			s := InitScheduler(ctx)
			path, _ := perLayerTestModel(t, tt.table)
			m := &Model{Name: "m", ModelPath: path}
			tt.model(m)
			opts := api.DefaultOptions()
			opts.NumCtx, opts.NumBatch = 32, 32
			req := &LlmRequest{ctx: ctx, model: m, opts: opts, successCh: make(chan *runnerRef, 1), errCh: make(chan error, 1), sessionDuration: &api.Duration{Duration: time.Second}}
			var got *llm.LlamaServerConfig
			s.newServerFn = func(_ ml.SystemInfo, _ []ml.DeviceInfo, _ string, _ *gguf.Model, _, _ []string, _ api.Options, _ int, config llm.LlamaServerConfig) (llm.LlamaServer, error) {
				got = &config
				return nil, context.Canceled
			}
			s.load(req, sys, []ml.DeviceInfo{gpu}, false)
			require.NotNil(t, got, "the runner was never created")
			require.Equal(t, tt.want, got.PerLayerTableOnGPU)
		})
	}
}
