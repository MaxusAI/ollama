package mlxrunner

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"
)

// panickingRequest is a queuedRequest whose admission panics, standing in for
// an MLX evaluation that throws inside the scheduler's MLX section.
type panickingRequest struct{ fail func() }

func (p panickingRequest) context() context.Context { p.fail(); return context.Background() }
func (p panickingRequest) reject(error)             {}

// runPanicking feeds one panicking request to the batch scheduler and returns
// what runBatchRequests returned.
func runPanicking(t *testing.T, r *Runner, fail func()) error {
	t.Helper()
	r.Requests = make(chan queuedRequest, 1)
	r.Requests <- panickingRequest{fail: fail}
	done := make(chan error, 1)
	go func() { done <- r.runBatchRequests(context.Background()) }()
	select {
	case err := <-done:
		return err
	case <-time.After(10 * time.Second):
		t.Fatal("the scheduler did not stop after a panic")
		return nil
	}
}

// A panic while evaluating must reach the caller as an error and stop the
// runner. Before the fork's recovery it unwound past Run and killed the
// subprocess, so the client saw a dead runner and a Go stack instead of a
// reason. With upstream's batch scheduler the recovery sits in
// runBatchRequests.
func TestSchedulerRecoversPanic(t *testing.T) {
	err := runPanicking(t, &Runner{}, func() {
		panic("mlx: cudaMallocAsync(&data, size, stream) failed: out of memory")
	})
	if err == nil {
		t.Fatal("expected an error from a panicking evaluation, got nil")
	}
	var fatal fatalRunnerError
	if !errors.As(err, &fatal) {
		t.Errorf("expected fatalRunnerError so Run stops the runner, got %T", err)
	}
	if !strings.Contains(err.Error(), "out of memory") {
		t.Errorf("error should carry the original cause, got %q", err)
	}
	// The one thing a stack trace cannot tell an operator: what to change.
	if !strings.Contains(err.Error(), "num_ctx") {
		t.Errorf("an out-of-memory abort should say what to do, got %q", err)
	}
}

// Non-memory panics must still be reported and still stop the runner, but must
// not be dressed up with advice that does not apply.
func TestSchedulerRecoversNonMemoryPanic(t *testing.T) {
	err := runPanicking(t, &Runner{}, func() { panic("mlx: shape mismatch in matmul") })
	var fatal fatalRunnerError
	if !errors.As(err, &fatal) {
		t.Fatalf("expected fatalRunnerError, got %T (%v)", err, err)
	}
	if strings.Contains(err.Error(), "num_ctx") {
		t.Errorf("shape mismatch is not an OOM; advice must not be attached: %q", err)
	}
	if !strings.Contains(err.Error(), "shape mismatch") {
		t.Errorf("error should carry the original cause, got %q", err)
	}
}

// Cancellation is not a failure: the scheduler stops with the context's error,
// never a fatalRunnerError.
func TestSchedulerCancellationIsNotFatal(t *testing.T) {
	r := &Runner{Requests: make(chan queuedRequest)}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	err := r.runBatchRequests(ctx)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled, got %v", err)
	}
	var fatal fatalRunnerError
	if errors.As(err, &fatal) {
		t.Error("a cancelled scheduler must not report a fatal runner error")
	}
}

// Report first, stop second: every admitted caller gets the error, then its
// stream closes, so no handler waits on a runner that is about to exit.
func TestReportFatalDeliversToAdmittedCallers(t *testing.T) {
	responses := make(chan CompletionResponse, 8)
	slot := &batchSlot{request: &batchRequest{request: request{Responses: responses, Ctx: context.Background()}}}
	reportFatal([]*batchSlot{nil, slot}, fatalFromPanic("mlx: shape mismatch"))
	got, ok := <-responses
	if !ok || got.Error == nil || !strings.Contains(got.Error.ErrorMessage, "shape mismatch") {
		t.Fatalf("expected the fatal error first, got %+v (open=%v)", got, ok)
	}
	if _, ok := <-responses; ok {
		t.Fatal("the stream must close after the error")
	}
	if slot.request != nil {
		t.Error("the slot must be released")
	}
}
