package discover

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ollama/ollama/ml"
)

const refreshTestMiB = 1024 * 1024

// setupRefresh puts one bootstrapped GPU in place, holding the free memory read
// while a model was still loaded, and answers every later read with probe. The
// llama-server fallback always fails, so probe alone decides what a read returns.
func setupRefresh(t *testing.T, probe func(ctx context.Context, attempt int) (uint64, error)) (attempts *atomic.Int32) {
	t.Helper()
	if runtime.GOOS == "windows" || (runtime.GOOS == "darwin" && runtime.GOARCH == "arm64") {
		t.Skip("needs a shell fake llama-server, and a platform that refreshes free memory")
	}

	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "llama-server"), []byte("#!/bin/sh\nexit 1\n"), 0o755); err != nil {
		t.Fatal(err)
	}

	deviceMu.Lock()
	defer deviceMu.Unlock()
	origLibPath, origDevices, origLibDirs := ml.LibOllamaPath, devices, libDirs
	origBootstrapped, origProbe, origTimeouts := bootstrapped, probeNativeDevices, refreshTimeouts
	// A read that misses its deadline is abandoned, not joined, so wait for it here.
	var reads sync.WaitGroup
	t.Cleanup(func() {
		reads.Wait()
		deviceMu.Lock()
		defer deviceMu.Unlock()
		ml.LibOllamaPath, devices, libDirs = origLibPath, origDevices, origLibDirs
		bootstrapped, probeNativeDevices, refreshTimeouts = origBootstrapped, origProbe, origTimeouts
	})

	// Same number of attempts as in production, a hundred times shorter.
	refreshTimeouts = nil
	for _, d := range origTimeouts {
		refreshTimeouts = append(refreshTimeouts, d/100)
	}

	attempts = new(atomic.Int32)
	ml.LibOllamaPath = dir
	libDirs = map[string]struct{}{"": {}}
	bootstrapped = true
	devices = []ml.DeviceInfo{{
		DeviceID:    ml.DeviceID{Library: "CUDA", ID: "0"},
		Name:        "CUDA0",
		Description: "GPU A",
		PCIID:       "0000:01:00.0",
		TotalMemory: 96000 * refreshTestMiB,
		FreeMemory:  58000 * refreshTestMiB,
		LibraryPath: []string{dir},
	}}
	probeNativeDevices = func(ctx context.Context, _ string, _ []string, _ map[string]string) ([]nativeProbeDevice, string, error) {
		reads.Add(1)
		defer reads.Done()
		free, err := probe(ctx, int(attempts.Add(1)))
		if err != nil {
			return nil, "", err
		}
		return []nativeProbeDevice{{
			Library:     "CUDA",
			Name:        "CUDA0",
			Description: "GPU A",
			DeviceID:    "0000:01:00.0",
			TotalMemory: 96000 * refreshTestMiB,
			FreeMemory:  free,
		}}, "", nil
	}
	return attempts
}

func wantFree(t *testing.T, got []ml.DeviceInfo, mib uint64) {
	t.Helper()
	if len(got) != 1 {
		t.Fatalf("got %d devices, want 1", len(got))
	}
	if got[0].FreeMemory != mib*refreshTestMiB {
		t.Errorf("free memory = %d MiB, want %d MiB", got[0].FreeMemory/refreshTestMiB, mib)
	}
}

// A busy host can miss the first deadline. The old value still counts the model
// that was just unloaded, so placing the next one on it splits a model that fits.
func TestGPUDevicesReadsAgainAfterATimeout(t *testing.T) {
	attempts := setupRefresh(t, func(ctx context.Context, attempt int) (uint64, error) {
		if attempt == 1 {
			<-ctx.Done()
			return 0, ctx.Err()
		}
		return 83000 * refreshTestMiB, nil
	})
	wantFree(t, GPUDevices(t.Context(), nil), 83000)
	if n := attempts.Load(); n != 2 {
		t.Errorf("read free memory %d times, want 2", n)
	}
}

// The probe can also fail at once, e.g. "CUDA error: out of memory" on a full card.
func TestGPUDevicesReadsAgainAfterAFailure(t *testing.T) {
	setupRefresh(t, func(_ context.Context, attempt int) (uint64, error) {
		if attempt == 1 {
			return 0, errors.New("CUDA error: out of memory")
		}
		return 83000 * refreshTestMiB, nil
	})
	wantFree(t, GPUDevices(t.Context(), nil), 83000)
}

// The second attempt has to outlast a host slow enough to miss the first one.
func TestGPUDevicesGivesTheSecondReadMoreTime(t *testing.T) {
	reads := make(chan time.Duration, 10)
	setupRefresh(t, func(ctx context.Context, _ int) (uint64, error) {
		deadline, _ := ctx.Deadline()
		reads <- time.Until(deadline)
		<-ctx.Done()
		return 0, ctx.Err()
	})
	GPUDevices(t.Context(), nil)
	if len(reads) != 2 {
		t.Fatalf("read free memory %d times, want 2", len(reads))
	}
	if first, second := <-reads, <-reads; second < 2*first {
		t.Errorf("second read may take %v, want at least twice the first's %v", second, first)
	}
}

func TestGPUDevicesReadsOnceWhenItWorks(t *testing.T) {
	attempts := setupRefresh(t, func(context.Context, int) (uint64, error) { return 83000 * refreshTestMiB, nil })
	wantFree(t, GPUDevices(t.Context(), nil), 83000)
	if n := attempts.Load(); n != 1 {
		t.Errorf("read free memory %d times, want 1", n)
	}
}

// Old values stay the last resort: a GPU that never answers must not stop a load.
func TestGPUDevicesKeepsOldValuesWhenEveryReadFails(t *testing.T) {
	setupRefresh(t, func(context.Context, int) (uint64, error) { return 0, errors.New("no answer") })
	wantFree(t, GPUDevices(t.Context(), nil), 58000)
}

// The scheduler polls with a deadline of its own while it waits for an unload.
func TestGPUDevicesDoesNotReadAgainPastTheCallersDeadline(t *testing.T) {
	attempts := setupRefresh(t, func(ctx context.Context, _ int) (uint64, error) {
		<-ctx.Done()
		return 0, ctx.Err()
	})
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Millisecond)
	defer cancel()
	wantFree(t, GPUDevices(ctx, nil), 58000)
	if n := attempts.Load(); n != 1 {
		t.Errorf("read free memory %d times, want 1", n)
	}
}

// cardRunner is a loaded model that answers for the first card from its own
// bookkeeping: what was free when it was loaded, minus what it uses itself.
type cardRunner struct{ free uint64 }

func (r cardRunner) GetPort() int { return 0 }

func (r cardRunner) HasExited() bool { return false }

func (r cardRunner) GetActiveDeviceIDs() []ml.DeviceID {
	return []ml.DeviceID{{Library: "CUDA", ID: "0"}}
}

func (r cardRunner) GetDeviceInfos(context.Context) []ml.DeviceInfo {
	return []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "CUDA", ID: "0"}, FreeMemory: r.free}}
}

// A loaded model's bookkeeping still counts models that were unloaded since, and
// misses the ones loaded since. When a card without a model makes the driver read
// every card, the driver's number has to replace the bookkeeping.
func TestGPUDevicesPrefersTheDriverOverARunnersBookkeeping(t *testing.T) {
	setupRefresh(t, func(context.Context, int) (uint64, error) { return 83000 * refreshTestMiB, nil })
	deviceMu.Lock()
	second := devices[0]
	second.DeviceID.ID, second.Name, second.Description, second.PCIID = "1", "CUDA1", "GPU B", "0000:02:00.0"
	devices = append(devices, second)
	probe := probeNativeDevices
	probeNativeDevices = func(ctx context.Context, dir string, dirs []string, env map[string]string) ([]nativeProbeDevice, string, error) {
		found, detail, err := probe(ctx, dir, dirs, env)
		if err == nil {
			b := found[0]
			b.Name, b.Description, b.DeviceID, b.FreeMemory = "CUDA1", "GPU B", "0000:02:00.0", 9000*refreshTestMiB
			found = append(found, b)
		}
		return found, detail, err
	}
	deviceMu.Unlock()

	got := GPUDevices(t.Context(), []ml.FilteredRunnerDiscovery{cardRunner{free: 58000 * refreshTestMiB}})
	if len(got) != 2 {
		t.Fatalf("got %d devices, want 2", len(got))
	}
	for i, want := range []uint64{83000, 9000} {
		if free := got[i].FreeMemory / refreshTestMiB; free != want {
			t.Errorf("GPU %d: free memory = %d MiB, want the driver's %d MiB", i, free, want)
		}
	}
}
