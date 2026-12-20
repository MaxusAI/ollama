package mlxrunner

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	sampler "github.com/ollama/ollama/mlxrunner/sample"
)

// Stop sequences are upstream's since the v0.40.25 fold; the intermediate
// metrics are the fork's, on the same generationOutput. The routes layer's
// two-pass think+format flow depends on both: pass one stops at the think-close marker,
// and every chunk carries the counts so far because the pass is cancelled
// before its final response.
func TestGenerationOutputStopAndMetrics(t *testing.T) {
	sub := func(name string, fn func(t *mlxtest.T, newOutput func([]string, bool) *generationOutput, results func(...int32) []sampler.Result)) {
		mlxtest.RunSubtest(t, name, func(t *mlxtest.T) {
			tok := newTestTokenizer(t, []int32{7})
			r := &Runner{Tokenizer: tok}
			results := func(ids ...int32) []sampler.Result {
				out := make([]sampler.Result, len(ids))
				for i, id := range ids {
					out[i] = sampler.Result{Token: mlx.FromValues([]int32{id}, 1)}
				}
				return out
			}
			newOutput := func(stop []string, metrics bool) *generationOutput {
				opts := api.DefaultOptions()
				opts.NumPredict = 100
				opts.Stop = stop
				req := request{Tokens: []int32{0, 0, 0}}
				req.Options = opts
				req.IncludeIntermediateMetrics = metrics
				return newGenerationOutput(r, req, &cacheSession{}, 0)
			}
			fn(t, newOutput, results)
		})
	}

	sub("stop truncates and ends the stream", func(t *mlxtest.T, newOutput func([]string, bool) *generationOutput, results func(...int32) []sampler.Result) {
		o := newOutput([]string{"34"}, false)
		got, done := o.consume(results(1, 2, 3, 4, 5))
		if !done || joinContent(got) != "12" {
			t.Fatalf("got %q done=%v, want \"12\" done=true", joinContent(got), done)
		}
		if o.finish().DoneReason != 0 {
			t.Error("a stop match finishes as a stop, not a length cutoff")
		}
		if got := o.detok.flush(); got.Content != "" {
			t.Errorf("%q is still held back after a match", got.Content)
		}
	})

	sub("a held prefix is released at the end", func(t *mlxtest.T, newOutput func([]string, bool) *generationOutput, results func(...int32) []sampler.Result) {
		o := newOutput([]string{"34"}, false)
		got, done := o.consume(results(1, 2, 3))
		if done || joinContent(got) != "12" {
			t.Fatalf("got %q done=%v, want \"12\" with 3 held", joinContent(got), done)
		}
		// The limit ends the stream without a match, so the held text goes out.
		o.limit = 4
		got, done = o.consume(results(3))
		if !done || joinContent(got) != "33" {
			t.Fatalf("got %q done=%v at the limit, want \"33\" done=true", joinContent(got), done)
		}
	})

	sub("intermediate metrics stamp every chunk", func(t *mlxtest.T, newOutput func([]string, bool) *generationOutput, results func(...int32) []sampler.Result) {
		o := newOutput(nil, true)
		got, _ := o.consume(results(1, 2))
		if len(got) != 2 {
			t.Fatalf("got %d chunks, want 2", len(got))
		}
		for i, c := range got {
			if c.PromptEvalCount != 3 || c.EvalCount == 0 {
				t.Errorf("chunk %d: prompt %d eval %d, want 3 and >0", i, c.PromptEvalCount, c.EvalCount)
			}
		}
	})
}

func joinContent(rs []CompletionResponse) string {
	var sb strings.Builder
	for _, r := range rs {
		sb.WriteString(r.Content)
	}
	return sb.String()
}
