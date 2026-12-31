package server

import (
	"context"
	"testing"
	"time"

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
