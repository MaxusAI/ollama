package server

import (
	"context"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/fs/gguf"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/ml"
)

// The unload waits for the reading taken before it, so that reading needs a
// deadline: a GPU that is slow to answer must not hold up the unload for longer
// than the scheduler is ready to wait for the memory itself.
func TestWaitForVRAMRecoveryBoundsTheReadingBeforeTheUnload(t *testing.T) {
	s := InitScheduler(t.Context())
	s.waitForRecovery = 50 * time.Millisecond

	reads := make(chan time.Duration, 100)
	s.getGpuFn = func(ctx context.Context, _ []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
		allowed := time.Duration(-1)
		if deadline, ok := ctx.Deadline(); ok {
			allowed = time.Until(deadline)
		}
		reads <- allowed
		return nil
	}

	gpu := ml.DeviceInfo{DeviceID: ml.DeviceID{Library: "CUDA", ID: "0"}}
	finished := s.waitForVRAMRecovery(&runnerRef{gpus: []ml.DeviceID{gpu.DeviceID}, discreteGPUs: true, vramSize: 1}, nil)

	if allowed := <-reads; allowed < 0 || allowed > s.waitForRecovery {
		t.Errorf("reading before the unload may take %v, want a deadline within %v", allowed, s.waitForRecovery)
	}
	<-finished
}

// oneGPUHost reads free memory the way discover.GPUDevices does on a host with one GPU: a runner that
// is loaded on it answers from its own bookkeeping, and the driver is asked only when there is none.
func oneGPUHost(gpu ml.DeviceInfo, driver func() uint64) func(context.Context, []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
	return func(_ context.Context, runners []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
		for _, r := range runners {
			if len(r.GetActiveDeviceIDs()) > 0 {
				gpu.FreeMemory = 20 * format.GibiByte
				return []ml.DeviceInfo{gpu}
			}
		}
		gpu.FreeMemory = driver()
		return []ml.DeviceInfo{gpu}
	}
}

func TestWaitForVRAMRecoveryOnAnIntegratedGPU(t *testing.T) {
	const released = 700 * time.Millisecond
	sys, carvedOut := carveOutHost()
	vulkan := carvedOut
	vulkan.Library = "Vulkan"
	sharedRAM := sys
	sharedRAM.HostTotalMemory = 128 * format.GibiByte

	// The model takes 40 GiB, and the driver counts them as used until they are released.
	lag := func(since time.Duration) uint64 {
		if since < released {
			return 55 * format.GibiByte
		}
		return 95 * format.GibiByte
	}

	tests := []struct {
		name   string
		sys    ml.SystemInfo
		gpu    ml.DeviceInfo
		driver func(since time.Duration) uint64
		waits  bool
	}{
		{"memory of its own", sys, carvedOut, lag, true},
		{"memory of its own, and another program takes some meanwhile", sys, carvedOut, func(since time.Duration) uint64 {
			if since > 100*time.Millisecond {
				return lag(since) - 5*format.GibiByte
			}
			return lag(since)
		}, true},
		{"memory shared with system RAM", sharedRAM, carvedOut, lag, false},
		{"another backend", sys, vulkan, lag, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				s := InitScheduler(t.Context())
				a := newScenarioRequest(t, t.Context(), "a", 40*format.GibiByte, nil, nil)
				s.newServerFn = a.newServer
				s.load(a.req, tt.sys, []ml.DeviceInfo{tt.gpu}, false)
				runner := <-a.req.successCh
				stays := &runnerRef{gpus: []ml.DeviceID{tt.gpu.DeviceID}}

				start := time.Now()
				s.getGpuFn = oneGPUHost(tt.gpu, func() uint64 { return tt.driver(time.Since(start)) })
				finished := s.waitForVRAMRecovery(runner, []ml.FilteredRunnerDiscovery{stays, runner})
				runner.unload()
				<-finished

				if waited := time.Since(start); !tt.waits {
					require.Zero(t, waited)
				} else {
					require.GreaterOrEqual(t, waited, released, "stopped before the memory was back")
					require.Less(t, waited, released+500*time.Millisecond, "kept waiting after the memory was back")
				}
			})
		})
	}
}

// A model that is reloaded must be placed on what is free once the old runner's memory is back.
func TestSchedReloadSeesTheReleasedMemoryOfAnIntegratedGPU(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		sys, gpu := carveOutHost()
		s := InitScheduler(t.Context())
		s.getSystemInfoFn = func() ml.SystemInfo { return sys }

		var loaded atomic.Bool
		s.getGpuFn = oneGPUHost(gpu, func() uint64 {
			if loaded.Load() {
				return 55 * format.GibiByte
			}
			return 95 * format.GibiByte
		})

		a := newScenarioRequest(t, t.Context(), "m", 40*format.GibiByte, &api.Duration{Duration: time.Hour}, nil)
		closing := make(chan struct{}, 1)
		a.srv.closeStarted = closing
		s.newServerFn = a.newServer
		s.pendingReqCh <- a.req
		s.Run(t.Context())
		<-a.req.successCh
		loaded.Store(true)
		a.ctxDone()
		go func() {
			<-closing
			time.AfterFunc(700*time.Millisecond, func() { loaded.Store(false) })
		}()

		b := newScenarioRequest(t, t.Context(), "m", 40*format.GibiByte, &api.Duration{Duration: time.Hour}, nil)
		reload := *a.req.model
		reload.AdapterPaths = []string{"new"}
		b.req.model = &reload
		var free uint64
		s.newServerFn = func(sys ml.SystemInfo, gpus []ml.DeviceInfo, model string, f *gguf.Model, adapters, projectors []string, opts api.Options, numParallel int, config llm.LlamaServerConfig) (llm.LlamaServer, error) {
			free = gpus[0].FreeMemory
			return b.newServer(sys, gpus, model, f, adapters, projectors, opts, numParallel, config)
		}
		s.pendingReqCh <- b.req
		<-b.req.successCh

		require.Equal(t, format.HumanBytes2(95*format.GibiByte), format.HumanBytes2(free))
	})
}
