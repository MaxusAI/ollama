package mlxrunner

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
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
// what its run returned.
func runPanicking(t *testing.T, r *Runner, fail func()) error {
	t.Helper()
	r.Requests = make(chan queuedRequest, 1)
	r.Requests <- panickingRequest{fail: fail}
	done := make(chan error, 1)
	go func() { done <- (&batchScheduler{r: r}).run(context.Background(), nil) }()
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
// batchScheduler.run.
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
	err := (&batchScheduler{r: r}).run(ctx, nil)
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

// Run must let admitted handlers write a fatal error before it cancels them
// and closes their connections, or the client sees a dropped connection
// instead of the reason.
func TestRunDrainsHandlersAfterFatal(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	host, port, err := net.SplitHostPort(ln.Addr().String())
	if err != nil {
		t.Fatal(err)
	}
	ln.Close()

	r := &Runner{Requests: make(chan queuedRequest)}
	mux := http.NewServeMux()
	mux.HandleFunc("GET /health", func(http.ResponseWriter, *http.Request) {})
	mux.HandleFunc("POST /completion", func(w http.ResponseWriter, req *http.Request) {
		r.Requests <- panickingRequest{fail: func() { panic("mlx: shape mismatch") }}
		// The scheduler has failed by now; a slow reader still gets its answer.
		select {
		case <-req.Context().Done():
		case <-time.After(200 * time.Millisecond):
			fmt.Fprint(w, "reported")
		}
	})
	done := make(chan error, 1)
	go func() { done <- r.Run(context.Background(), nil, host, port, mux) }()

	url := "http://" + net.JoinHostPort(host, port)
	for deadline := time.Now().Add(5 * time.Second); ; time.Sleep(10 * time.Millisecond) {
		resp, err := http.Get(url + "/health")
		if err == nil {
			resp.Body.Close()
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("runner did not start: %v", err)
		}
	}
	resp, err := http.Post(url+"/completion", "application/json", nil)
	if err != nil {
		t.Fatalf("the connection closed before the handler answered: %v", err)
	}
	defer resp.Body.Close()
	if body, err := io.ReadAll(resp.Body); err != nil || string(body) != "reported" {
		t.Fatalf("body = %q, error %v; want the handler's answer", body, err)
	}
	select {
	case err := <-done:
		var fatal fatalRunnerError
		if !errors.As(err, &fatal) {
			t.Fatalf("Run returned %v, want the fatal error", err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("Run did not stop after a fatal error")
	}
}
