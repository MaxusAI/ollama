package mlxrunner

import (
	"bytes"
	"context"
	"image"
	"image/color"
	"image/png"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxthread"
	"github.com/ollama/ollama/mlxrunner/model"
	sample "github.com/ollama/ollama/mlxrunner/sample"
)

// circlePNG synthesizes a fixture: a solid red circle on white, centered at
// (cx, cy) in a 384×512 landscape-free canvas.
func circlePNG(t *testing.T, w, h, cx, cy, r int) []byte {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			dx, dy := x-cx, y-cy
			if dx*dx+dy*dy <= r*r {
				img.SetRGBA(x, y, color.RGBA{R: 200, G: 30, B: 30, A: 255})
			} else {
				img.SetRGBA(x, y, color.RGBA{R: 255, G: 255, B: 255, A: 255})
			}
		}
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

// TestVisionEndToEnd loads a real gemma4 MLX checkpoint and asks it about a
// synthesized red circle. Gated on model availability: enable with
// OLLAMA_VISION_E2E=1 (model override via OLLAMA_VISION_E2E_MODEL).
func TestVisionEndToEnd(t *testing.T) {
	if os.Getenv("OLLAMA_VISION_E2E") == "" {
		t.Skip("set OLLAMA_VISION_E2E=1 to run the vision end-to-end smoke test")
	}
	modelName := os.Getenv("OLLAMA_VISION_E2E_MODEL")
	if modelName == "" {
		modelName = "gemma4:12b-nvfp4"
	}
	// v0.34.2 dropped Root.Close, which was a no-op; the open is still the
	// availability check this skip depends on.
	if _, err := model.Open(modelName); err != nil {
		t.Skipf("model %s not available: %v", modelName, err)
	}

	worker, err := mlxthread.Start("mlxrunner-test", func() error {
		if err := mlx.CheckInit(); err != nil {
			return err
		}
		if mlx.GPUIsAvailable() {
			mlx.SetDefaultDeviceGPU()
		}
		return nil
	})
	if err != nil {
		t.Skipf("MLX not available: %v", err)
	}
	defer worker.Stop(context.Background(), func() {
		// Scoped lifetimes (v0.34.1): the runner's arrays live in held scopes
		// that Close releases; only the allocator's free pool is left to clear.
		mlx.ClearCache()
	})

	r := &Runner{Requests: make(chan queuedRequest), mlxThread: worker}
	if err := worker.Do(context.Background(), func() error {
		return r.Load(modelName)
	}); err != nil {
		t.Fatalf("load %s: %v", modelName, err)
	}
	// Requests run through upstream's batch scheduler, as in the server.
	schedCtx, stopScheduler := context.WithCancel(context.Background())
	schedDone := make(chan error, 1)
	go func() { schedDone <- (&batchScheduler{r: r}).run(schedCtx, nil) }()
	defer func() { stopScheduler(); <-schedDone }()

	ask := func(t *testing.T, question string, imgData []byte) string {
		t.Helper()
		opts := api.DefaultOptions()
		opts.NumPredict = 12
		opts.Temperature = 0
		opts.ImageMaxTokens = 280 // one ladder rung down: faster, ample for a circle

		request := request{
			CompletionRequest: CompletionRequest{
				Prompt:  "<bos><|turn>user\n[img-0] " + question + "<turn|>\n<|turn>model\n",
				Options: opts,
				Media:   []llm.MediaData{{Data: imgData, ID: 0, Kind: llm.MediaKindImage}},
			},
			Responses: make(chan CompletionResponse, 8),
		}
		request.SamplerOpts = sample.Options{
			Temperature: opts.Temperature,
			TopP:        opts.TopP,
			MinP:        opts.MinP,
			TopK:        opts.TopK,
			Seed:        opts.Seed,
			UseSeed:     opts.Seed >= 0,
		}

		if err := r.Prepare(&request); err != nil {
			t.Fatalf("Prepare: %v", err)
		}
		if len(request.MediaItems) != 1 {
			t.Fatalf("expected 1 media item, got %d", len(request.MediaItems))
		}
		item := request.MediaItems[0]
		t.Logf("prompt tokens: %d, expansion: [%d, %d) (%d soft tokens + BOI/EOI)",
			len(request.Tokens), item.pos, item.pos+item.length, item.length-2)

		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
		defer cancel()
		request.Ctx = ctx

		var sb strings.Builder
		done := make(chan struct{})
		go func() {
			defer close(done)
			for resp := range request.Responses {
				sb.WriteString(resp.Content)
				if resp.Error != nil {
					t.Errorf("runner error: %v", resp.Error)
					return
				}
				if resp.Done {
					return
				}
			}
		}()

		select {
		case r.Requests <- request:
		case <-ctx.Done():
			t.Fatalf("queue: %v", ctx.Err())
		}
		<-done
		t.Logf("model output: %q", sb.String())
		return strings.ToLower(sb.String())
	}

	t.Run("shape", func(t *testing.T) {
		out := ask(t, "What shape is in this image? Answer with one word.",
			circlePNG(t, 384, 384, 192, 192, 120))
		if !strings.Contains(out, "circle") {
			t.Fatalf("expected the model to name the circle, got %q", out)
		}
	})

	// Left-of-center circle on a wide canvas: catches transposed position
	// tables or swapped RoPE axes, which a shape question survives.
	t.Run("spatial", func(t *testing.T) {
		out := ask(t, "Is the red circle in the left half or the right half of this image? Answer left or right.",
			circlePNG(t, 768, 384, 130, 192, 90))
		if !strings.Contains(out, "left") || strings.Contains(out, "right") {
			t.Fatalf("expected the model to place the circle on the left, got %q", out)
		}
	})
}
