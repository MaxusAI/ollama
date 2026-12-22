package llm

import (
	"context"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/fs/gguf"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
	"github.com/ollama/ollama/ml"
)

func TestPerLayerTableSize(t *testing.T) {
	_, with := writeTestGGUF(t, gguftest.KV{"general.architecture": "gemma4"}, []*gguftest.Tensor{
		testGGUFTensor("token_embd.weight", gguf.TensorTypeF32, []uint64{16}),
		testGGUFTensor("per_layer_token_embd.weight", gguf.TensorTypeF32, []uint64{64}),
		testGGUFTensor("blk.0.attn_q.weight", gguf.TensorTypeF32, []uint64{8}),
	})
	if got := PerLayerTableSize(with); got != 64*4 {
		t.Errorf("with a table: got %d, want %d", got, 64*4)
	}
	_, without := writeTestGGUF(t, gguftest.KV{"general.architecture": "gemma4"}, []*gguftest.Tensor{
		testGGUFTensor("token_embd.weight", gguf.TensorTypeF32, []uint64{16}),
		testGGUFTensor("blk.0.attn_q.weight", gguf.TensorTypeF32, []uint64{8}),
	})
	if got := PerLayerTableSize(without); got != 0 {
		t.Errorf("without a table: got %d, want 0", got)
	}
}

func TestPerLayerTableDevice(t *testing.T) {
	// The second GPU of the host is the only one the child sees, so the child calls it ROCm0.
	gpu := ml.DeviceInfo{DeviceID: ml.DeviceID{Library: "ROCm", ID: "1"}, Name: "ROCm1"}
	names := map[ml.DeviceID]string{gpu.DeviceID: "ROCm0"}
	on := LlamaServerConfig{PerLayerTableOnGPU: true}

	t.Run("uses the child's name for the GPU", func(t *testing.T) {
		if got := perLayerTableDevice(on, []ml.DeviceInfo{gpu}, names); got != "ROCm0" {
			t.Fatalf("got %q, want ROCm0", got)
		}
	})
	t.Run("off unless the scheduler asks", func(t *testing.T) {
		if got := perLayerTableDevice(LlamaServerConfig{}, []ml.DeviceInfo{gpu}, names); got != "" {
			t.Fatalf("got %q, want none", got)
		}
	})
	// A placement would replace the first and make llama-server ignore the second.
	for env, value := range map[string]string{"LLAMA_ARG_OVERRIDE_TENSOR": `per_layer_token_embd\.weight=CPU`, "LLAMA_ARG_FIT_TARGET": "4096"} {
		t.Run("the user's own "+env+" wins", func(t *testing.T) {
			t.Setenv(env, value)
			if got := perLayerTableDevice(on, []ml.DeviceInfo{gpu}, names); got != "" {
				t.Fatalf("got %q, want none", got)
			}
		})
	}
}

func TestAppendPerLayerTableArgs(t *testing.T) {
	if got, want := appendPerLayerTableArgs([]string{"base"}, "ROCm0"), []string{"base", "--override-tensor", `per_layer_token_embd\.weight=ROCm0`}; !slices.Equal(got, want) {
		t.Errorf("got %q, want %q", got, want)
	}
	if got, want := appendPerLayerTableArgs([]string{"base"}, ""), []string{"base"}; !slices.Equal(got, want) {
		t.Errorf("no device: got %q, want %q", got, want)
	}
}

// TestHelperLlamaServer is not a test: it is the llama-server that fakeLlamaServer installs. It
// records its arguments, then exits as a failed load would, or serves /health.
func TestHelperLlamaServer(t *testing.T) {
	log := os.Getenv("OLLAMA_TEST_LLAMA_SERVER_LOG")
	if log == "" {
		t.Skip("helper process")
	}
	args := os.Args[slices.Index(os.Args, "--")+1:]
	f, err := os.OpenFile(log, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o600)
	if err != nil {
		os.Exit(3)
	}
	fmt.Fprintln(f, strings.Join(args, " "))
	f.Close()

	if fail := os.Getenv("OLLAMA_TEST_LLAMA_SERVER_FAIL"); fail == "always" || (fail == "table" && slices.Contains(args, "--override-tensor")) {
		fmt.Fprintln(os.Stderr, "error: "+os.Getenv("OLLAMA_TEST_LLAMA_SERVER_MESSAGE"))
		os.Exit(1)
	}
	if os.Getenv("OLLAMA_TEST_LLAMA_SERVER_FAIL") == "hang" {
		select {}
	}
	port := args[slices.Index(args, "--port")+1]
	_ = http.ListenAndServe("127.0.0.1:"+port, http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { fmt.Fprint(w, `{"status":"ok"}`) }))
}

// fakeLlamaServer makes FindLlamaServer return this test binary and gives back a function that
// lists the arguments of each launch so far.
func fakeLlamaServer(t *testing.T, fail, message string) (launches func() []string) {
	t.Helper()
	if runtime.GOOS == "windows" {
		t.Skip("needs a shell script")
	}
	dir := t.TempDir()
	log := filepath.Join(dir, "launches")
	script := fmt.Sprintf("#!/bin/sh\nexec %q -test.run='^TestHelperLlamaServer$' -- \"$@\"\n", os.Args[0])
	if err := os.WriteFile(filepath.Join(dir, "llama-server"), []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	old := ml.LibOllamaPath
	ml.LibOllamaPath = dir
	t.Cleanup(func() { ml.LibOllamaPath = old })
	t.Setenv("OLLAMA_TEST_LLAMA_SERVER_LOG", log)
	t.Setenv("OLLAMA_TEST_LLAMA_SERVER_FAIL", fail)
	t.Setenv("OLLAMA_TEST_LLAMA_SERVER_MESSAGE", message)
	return func() []string {
		b, err := os.ReadFile(log)
		if err != nil {
			return nil
		}
		return strings.Split(strings.TrimSpace(string(b)), "\n")
	}
}

// loadWithTable starts a runner that was asked to put the table on the GPU and waits for it.
func loadWithTable(t *testing.T, ctx context.Context) error {
	t.Helper()
	path, model := writeTestGGUF(t, gguftest.KV{"general.architecture": "gemma4"}, []*gguftest.Tensor{
		testGGUFTensor("per_layer_token_embd.weight", gguf.TensorTypeF32, []uint64{64}),
		testGGUFTensor("blk.0.attn_q.weight", gguf.TensorTypeF32, []uint64{8}),
	})
	gpus := []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "ROCm", ID: "0"}, Name: "ROCm0", Integrated: true, TotalMemory: 96 << 30, FreeMemory: 95 << 30}}
	s, err := NewLlamaServerRunner(gpus, path, model, nil, nil, api.DefaultOptions(), 1, "", LlamaServerConfig{PerLayerTableOnGPU: true})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = s.Close() })
	_, err = s.Load(ctx, ml.SystemInfo{}, gpus, false)
	return err
}

func TestLoadPutsPerLayerTableOnGPU(t *testing.T) {
	launches := fakeLlamaServer(t, "", "")
	if err := loadWithTable(t, t.Context()); err != nil {
		t.Fatal(err)
	}
	got := launches()
	if len(got) != 1 || !strings.Contains(got[0], `--override-tensor per_layer_token_embd\.weight=ROCm0`) {
		t.Fatalf("launches = %q, want one with the table on ROCm0", got)
	}
}

func TestLoadFallsBackWhenPerLayerTableFailsOnGPU(t *testing.T) {
	for name, message := range map[string]string{
		"out of memory":      "unable to allocate ROCm0 buffer",
		"unsupported format": "pre-allocated tensor (per_layer_token_embd.weight) in a buffer (ROCm0) that cannot run the operation (GET_ROWS)",
	} {
		t.Run(name, func(t *testing.T) {
			launches := fakeLlamaServer(t, "table", message)
			if err := loadWithTable(t, t.Context()); err != nil {
				t.Fatalf("Load = %v, want the retry to succeed", err)
			}
			got := launches()
			if len(got) != 2 || !strings.Contains(got[0], "--override-tensor") || strings.Contains(got[1], "--override-tensor") {
				t.Fatalf("launches = %q, want one with the table on the GPU, then one without", got)
			}
		})
	}
}

func TestLoadRetriesPerLayerTableOnce(t *testing.T) {
	launches := fakeLlamaServer(t, "always", "failed to load model")
	if err := loadWithTable(t, t.Context()); err == nil || !strings.Contains(err.Error(), "failed to load model") {
		t.Fatalf("Load = %v, want the load error", err)
	}
	if got := launches(); len(got) != 2 {
		t.Fatalf("%d launches, want 2: %q", len(got), got)
	}
}

func TestLoadDoesNotRetryPerLayerTableAfterCancel(t *testing.T) {
	launches := fakeLlamaServer(t, "hang", "")
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if err := loadWithTable(t, ctx); err == nil {
		t.Fatal("Load succeeded, want the cancellation")
	}
	if got := launches(); len(got) > 1 {
		t.Fatalf("%d launches after a cancel, want at most 1", len(got))
	}
}

func TestLoadDoesNotRetryPerLayerTableAfterStall(t *testing.T) {
	launches := fakeLlamaServer(t, "hang", "")
	t.Setenv("OLLAMA_LOAD_TIMEOUT", "500ms")
	if err := loadWithTable(t, t.Context()); err == nil || !strings.Contains(err.Error(), "timed out") {
		t.Fatalf("Load = %v, want a timeout", err)
	}
	if got := launches(); len(got) != 1 {
		t.Fatalf("%d launches after a stalled load, want 1", len(got))
	}
}
