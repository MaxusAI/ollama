package mlxrunner

import (
	"bufio"
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"math/rand"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/logutil"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/kvsize"
	"github.com/ollama/ollama/types/model"
)

// Client wraps an MLX runner subprocess to implement llm.LlamaServer for LLM models.
type Client struct {
	port      int
	modelName string
	// contextLength is what the runner reports; softContextLength is the
	// num_ctx rung: a recommended limit when automatic, the window the runner
	// enforces when explicit (ADR 0050). Atomic because Load may clamp an
	// automatic rung down to what VRAM can hold while Ping reads it.
	contextLength     atomic.Int64
	softContextLength atomic.Int64
	// numCtxAuto records that num_ctx came from Ollama's VRAM-tier default
	// rather than from the request, the model or the environment. An automatic
	// rung is clamped to fit; an explicit one is refused. See admit.
	numCtxAuto bool
	memory     atomic.Uint64
	// embeddingDimensions holds the []int the runner reports for embedding
	// models (upstream #18820).
	embeddingDimensions atomic.Value
	// kvEstimate prices the model's per-layer caches at a context rung. Set
	// from the manifest's config.json in NewClient, nil when that could not be
	// read; tests substitute their own.
	kvEstimate func(numCtx int) kvsize.Estimate
	done       chan struct{}
	doneErr    error // valid after done is closed
	client     *http.Client
	status     *llm.StatusWriter
	mu         sync.Mutex
	cmd        *exec.Cmd
	stdin      io.WriteCloser
	closed     bool
}

var runnerShutdownTimeout = 5 * time.Second

var ErrRuntimeUnavailable = errors.New("MLX runtime is not available")

// NewClient prepares a new MLX runner client for LLM models.
// The subprocess is not started until Load() is called.
//
// numCtx is the context rung the request resolved to, and numCtxAuto reports
// whether it came from Ollama's automatic VRAM-tier default. Load needs both:
// the rung to price the KV cache, and its provenance to decide between clamping
// and refusing when it does not fit.
func NewClient(modelName string, numCtx int, numCtxAuto bool) (*Client, error) {
	if err := CheckRuntime(); err != nil {
		return nil, err
	}

	c := &Client{
		modelName:  modelName,
		numCtxAuto: numCtxAuto,
		done:       make(chan struct{}),
		client:     http.DefaultClient,
	}
	c.softContextLength.Store(int64(numCtx))

	modelManifest, err := manifest.ParseNamedManifest(model.ParseName(modelName))
	if err != nil {
		return nil, err
	}
	tensorBytes, err := modelGPUBytes(modelManifest)
	if err != nil {
		return nil, err
	}
	c.memory.Store(tensorBytes)

	// The geometry a KV estimate needs is in config.json, which the manifest
	// already carries; no weights are loaded to price a rung.
	config, err := modelManifest.ReadConfig("config.json")
	if err != nil {
		// Not fatal: admission falls back to weights only, which is what it
		// did before the estimator existed.
		slog.Warn("MLX admission cannot read config.json; pricing weights only",
			"model", modelName, "error", err)
		return c, nil
	}
	// draft/config.json is the default location a draft model's config lands
	// at (mlxrunner/model/root.go readDraftConfig); it is absent for most
	// models and a manifest may point elsewhere, in which case the draft's
	// caches go unpriced, which under-prices rather than over-refuses.
	draft, _ := modelManifest.ReadConfig("draft/config.json")
	c.kvEstimate = func(numCtx int) kvsize.Estimate { return kvsize.Model(config, draft, numCtx) }

	return c, nil
}

// CheckRuntime reports whether an MLX dynamic library was loaded successfully.
func CheckRuntime() error {
	if _, err := mlx.LoadedLibraryPath(); err != nil {
		return fmt.Errorf("%w: %v", ErrRuntimeUnavailable, err)
	}
	return nil
}

// WaitUntilRunning waits for the subprocess to be ready.
func (c *Client) WaitUntilRunning(ctx context.Context) error {
	timeout := time.After(envconfig.LoadTimeout())
	ticker := time.NewTicker(100 * time.Millisecond)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-c.done:
			if msg := c.status.LastError(); msg != "" {
				return fmt.Errorf("mlx runner failed: %s (exit: %v)", msg, c.doneErr)
			}
			return fmt.Errorf("mlx runner exited unexpectedly: %w", c.doneErr)
		case <-timeout:
			if msg := c.status.LastError(); msg != "" {
				return fmt.Errorf("timeout waiting for mlx runner: %s", msg)
			}
			return errors.New("timeout waiting for mlx runner to start")
		case <-ticker.C:
			if err := c.Ping(ctx); err == nil {
				slog.Info("mlx runner is ready", "port", c.port)
				return nil
			}
		}
	}
}

type CompletionRequest struct {
	Prompt   string
	Segments []llm.PromptSegment `json:",omitempty"` // Prompt split into markup and message content
	// Format carries the request's structured-output constraint to the
	// runner (ADR 0009); the handler compiles it at admission.
	Format                     json.RawMessage
	Media                      []llm.MediaData
	Options                    api.Options
	Logprobs                   bool
	TopLogprobs                int
	IncludeIntermediateMetrics bool
	// DraftLimit is the request's draft_num_predict (requestDraftLimit): nil
	// keeps the adaptive draft depth, 0 parks the drafter for this request,
	// N caps the depth at N. A zero-valued request is nil, so drafts as always.
	DraftLimit *int
	// Truncate and Shift decide what the runner does with a prompt longer
	// than an explicit num_ctx: cut it as llama-server's path does, or refuse
	// it (ADR 0050).
	Truncate bool
	Shift    bool
	// JSONDocument selects model-decoded content instead of a JSON sampling
	// grammar (upstream's document mode).
	JSONDocument bool
}

// requestDraftLimit maps draft_num_predict onto DraftLimit. The server sends
// -1 when neither the request nor the Modelfile set it (an MLX model's
// drafter is part of the model, so unset is not "off").
func requestDraftLimit(opts api.Options) *int {
	if opts.DraftNumPredict < 0 {
		return nil
	}
	n := opts.DraftNumPredict
	return &n
}

type CompletionResponse struct {
	Content    string
	Done       bool
	DoneReason int

	PromptEvalCount       int
	PromptEvalCachedCount *int
	PromptEvalDuration    time.Duration
	EvalCount             int
	EvalDuration          time.Duration

	Logprobs []llm.Logprob

	Error *api.StatusError
}

// Close asks the subprocess to stop, with a deadline for unresponsive runners.
func (c *Client) Close() error {
	c.mu.Lock()
	defer c.mu.Unlock()

	c.closed = true
	if c.cmd != nil && c.cmd.Process != nil {
		slog.Info("stopping mlx runner subprocess", "pid", c.cmd.Process.Pid)
		// EOF is a portable stop signal, including for Windows processes with
		// no console. It also notifies the runner when its parent exits.
		if c.stdin != nil {
			c.stdin.Close()
			c.stdin = nil
		}
		select {
		case <-c.done:
		case <-time.After(runnerShutdownTimeout):
			slog.Warn("mlx runner did not stop before deadline", "pid", c.cmd.Process.Pid)
			c.cmd.Process.Kill()
		}
		<-c.done
		c.cmd = nil
	}
	return nil
}

// maxWhitespaceRun bounds the whitespace a structured-output grammar will accept
// between two JSON tokens. xgrammar leaves this unset by default, which compiles
// every separator to "[ \n\t]*" — unbounded — so a model that stalls mid-object can
// emit newlines and indentation until the token budget or the request timeout is
// gone, having produced an answer that is never closed.
//
// Measured 2026-09-14 (gemma4:31b-nvfp4, a 4.5 KB document, a 15-field schema): the
// decode filled its 1500-token budget with 82% whitespace, the tail being "\n  "
// repeated to the end, and stopped mid-value. Six documents in a 174-document run
// were lost this way — four to the token cap and two to a 900-second timeout — while
// other documents of the same kind and size decoded in under a minute.
//
// 22 is the length of the longest run llama.cpp allows for a JSON schema on the GGUF
// path (two newlines and 20 spaces or tabs), so neither runner allows a longer run.
// The runners agree on that length only: max_whitespace_cnt counts any whitespace,
// so MLX accepts 22 spaces in one gap where llama.cpp allows one. 22 still fits a
// newline and ten levels of two-space indent (21 characters) and is far below a
// stall, which runs to thousands. It was 32 until 2026-10-12, when muse-glimmer
// answering after its message header in single pass padded the first and last slot
// of every object to the bound (ADR 0035).
const maxWhitespaceRun = 22

// requestGrammar returns the structural tag the runner decodes under: the
// API's format as a json_schema tag, with the whitespace between tokens
// bounded (see maxWhitespaceRun), behind the free thinking the response
// begins with when there is any.
func requestGrammar(req llm.CompletionRequest) json.RawMessage {
	if req.JSONDocument {
		return nil
	}
	schema := req.Format
	switch string(schema) {
	case ``, `null`, `""`:
		return nil
	case `"json"`:
		// The API documents "json" as producing a JSON object.
		schema = json.RawMessage(`{"type":"object"}`)
	}
	// The fork bounds whitespace runs inside the schema (maxWhitespaceRun);
	// upstream's v0.34.4 wrapping puts free thinking ahead of it. Both apply:
	// the bound belongs to the json_schema element wherever it sits, framed
	// (upstream cecac8bf1) or not.
	format := `{"type":"json_schema","max_whitespace_cnt":` + strconv.Itoa(maxWhitespaceRun) +
		`,"json_schema":` + string(schema) + `}`
	if frames := req.FormatFrames; frames != nil {
		var elements []string
		if frames.ThinkingClose != "" {
			excludes := make([]string, len(frames.ThinkingExcludes))
			for i, marker := range frames.ThinkingExcludes {
				excludes[i] = jsonString(marker)
			}
			body := `{"type":"any_text","excludes":[` + strings.Join(excludes, ",") + `]}`
			close := grammarLiteral(frames.ThinkingClose)
			if frames.ThinkingOpen == "" {
				elements = append(elements, body, close)
			} else {
				thought := grammarSequence(grammarLiteral(frames.ThinkingOpen), body, close)
				elements = append(elements, `{"type":"optional","content":`+thought+`}`)
			}
		}
		if frames.ContentOpen != "" {
			elements = append(elements, grammarLiteral(frames.ContentOpen))
		}
		format = grammarSequence(append(elements, format)...)
	} else if len(req.ThinkingClose) > 0 {
		excludes := make([]string, len(req.ThinkingClose))
		closings := make([]string, len(req.ThinkingClose))
		for i, closing := range req.ThinkingClose {
			excludes[i] = jsonString(closing)
			closings[i] = `{"type":"const_string","value":` + excludes[i] + `}`
		}
		closing := closings[0]
		if len(closings) > 1 {
			closing = `{"type":"or","elements":[` + strings.Join(closings, ",") + `]}`
		}
		// The tail is optional so EOS stays legal mid-thinking.
		format = `{"type":"sequence","elements":[{"type":"any_text","excludes":[` + strings.Join(excludes, ",") + `]},` +
			`{"type":"optional","content":{"type":"sequence","elements":[` + closing + `,` + format + `]}}]}`
	}
	return json.RawMessage(`{"type":"structural_tag","format":` + format + `}`)
}

func grammarLiteral(text string) string {
	return `{"type":"const_string","value":` + jsonString(text) + `}`
}

func grammarSequence(elements ...string) string {
	return `{"type":"sequence","elements":[` + strings.Join(elements, ",") + `]}`
}

// jsonString quotes s without escaping the HTML characters tags carry.
func jsonString(s string) string {
	var b strings.Builder
	enc := json.NewEncoder(&b)
	enc.SetEscapeHTML(false)
	_ = enc.Encode(s)
	return strings.TrimSuffix(b.String(), "\n")
}

// Completion implements llm.LlamaServer.
func (c *Client) Completion(ctx context.Context, req llm.CompletionRequest, fn func(llm.CompletionResponse)) error {
	creq := CompletionRequest{
		Prompt:                     req.Prompt,
		Segments:                   req.Segments,
		Media:                      req.Media,
		Format:                     requestGrammar(req),
		Logprobs:                   req.Logprobs,
		TopLogprobs:                req.TopLogprobs,
		IncludeIntermediateMetrics: req.IncludeIntermediateMetrics,
		Truncate:                   req.Truncate,
		Shift:                      req.Shift,
		JSONDocument:               req.JSONDocument,
	}
	if req.Options != nil {
		creq.Options = *req.Options
		creq.DraftLimit = requestDraftLimit(creq.Options)
	}

	body, err := json.Marshal(creq)
	if err != nil {
		return err
	}

	httpURL := fmt.Sprintf("http://127.0.0.1:%d/completion", c.port)
	httpReq, err := http.NewRequestWithContext(ctx, "POST", httpURL, strings.NewReader(string(body)))
	if err != nil {
		return err
	}
	httpReq.Header.Set("Content-Type", "application/json")

	resp, err := c.client.Do(httpReq)
	if err != nil {
		if errMsg := c.status.LastError(); errMsg != "" {
			return fmt.Errorf("mlx runner failed: %s", errMsg)
		}
		return err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		respBody, _ := io.ReadAll(resp.Body)
		return api.StatusError{StatusCode: resp.StatusCode, ErrorMessage: strings.TrimSpace(string(respBody))}
	}

	scanner := bufio.NewScanner(resp.Body)
	for scanner.Scan() {
		// The caller may cancel from inside fn (the structured-outputs
		// transition does); chunks already buffered must not keep
		// flowing after that.
		if err := ctx.Err(); err != nil {
			return err
		}

		var raw CompletionResponse
		if err := json.Unmarshal(scanner.Bytes(), &raw); err != nil {
			slog.Debug("mlx response parse error", "error", err)
			logutil.Trace("mlx response parse error", "line", string(scanner.Bytes()))
			continue
		}

		if raw.Error != nil {
			return *raw.Error
		}

		cresp := llm.CompletionResponse{
			Content:               raw.Content,
			Done:                  raw.Done,
			DoneReason:            llm.DoneReason(raw.DoneReason),
			PromptEvalCount:       raw.PromptEvalCount,
			PromptEvalCachedCount: raw.PromptEvalCachedCount,
			PromptEvalDuration:    raw.PromptEvalDuration,
			EvalCount:             raw.EvalCount,
			EvalDuration:          raw.EvalDuration,
			Logprobs:              raw.Logprobs,
		}

		fn(cresp)
		if cresp.Done {
			return nil
		}
	}

	if err := ctx.Err(); err != nil {
		return err
	}
	if err := scanner.Err(); err != nil {
		if errMsg := c.status.LastError(); errMsg != "" {
			return fmt.Errorf("mlx runner failed: %s", errMsg)
		}
		return err
	}
	return fmt.Errorf("mlx runner stream ended without a final response: %w", io.ErrUnexpectedEOF)
}

func (c *Client) Chat(ctx context.Context, req llm.ChatRequest, fn func(llm.ChatResponse)) error {
	return errors.New("MLX runner does not support native llama-server chat")
}

func (c *Client) ApplyChatTemplate(ctx context.Context, req llm.ChatRequest) (string, error) {
	return "", errors.New("MLX runner does not support native llama-server chat templates")
}

func (c *Client) ContextLength() int {
	return int(c.contextLength.Load())
}

// EnforcesContextLength reports whether the runner holds prompts to the
// context length it reports. An explicit num_ctx is passed to the runner as
// --ctx-size and enforced; the automatic VRAM-tier rung is not, and stays the
// advisory value it always was (ADR 0050).
func (c *Client) EnforcesContextLength() bool {
	return !c.numCtxAuto
}

// runnerArgs is the subprocess command line. Only an explicit num_ctx is
// passed, so a runner on the automatic rung keeps the model's own maximum.
func (c *Client) runnerArgs(port int) []string {
	args := []string{"runner", "--model", c.modelName, "--port", strconv.Itoa(port)}
	if c.EnforcesContextLength() {
		if numCtx := c.softContextLength.Load(); numCtx > 0 {
			args = append(args, "--ctx-size", strconv.FormatInt(numCtx, 10))
		}
	}
	return append(args, "--parent-pipe")
}

func (c *Client) reportedContextLength(modelContextLength int) int {
	soft := int(c.softContextLength.Load())
	if soft > 0 && (modelContextLength == 0 || soft < modelContextLength) {
		return soft
	}
	return modelContextLength
}

func (c *Client) parallelContextHint() int {
	// The VRAM-tier default is a soft limit. Only an explicitly configured
	// context should reduce the per-slot memory projection.
	if c.numCtxAuto {
		return 0
	}
	return int(c.softContextLength.Load())
}

// Detokenize implements llm.LlamaServer.
func (c *Client) Detokenize(ctx context.Context, tokens []int) (string, error) {
	ids32 := make([]int32, len(tokens))
	for i, t := range tokens {
		ids32[i] = int32(t)
	}
	var buf bytes.Buffer
	if err := json.NewEncoder(&buf).Encode(ids32); err != nil {
		return "", err
	}
	req, err := http.NewRequestWithContext(ctx, "POST",
		fmt.Sprintf("http://127.0.0.1:%d/v1/detokenize", c.port), &buf)
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := c.client.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		return "", api.StatusError{
			StatusCode:   resp.StatusCode,
			ErrorMessage: strings.TrimSpace(string(body)),
		}
	}

	var s string
	if err := json.NewDecoder(resp.Body).Decode(&s); err != nil {
		return "", err
	}
	return s, nil
}

func (c *Client) Embedding(ctx context.Context, input string, media [][]byte) ([]float32, int, error) {
	wire := embedWireRequest{Content: input}
	for _, blob := range media {
		wire.Media = append(wire.Media, base64.StdEncoding.EncodeToString(blob))
	}

	var buf bytes.Buffer
	if err := json.NewEncoder(&buf).Encode(wire); err != nil {
		return nil, 0, err
	}
	req, err := http.NewRequestWithContext(ctx, "POST",
		fmt.Sprintf("http://127.0.0.1:%d/v1/embeddings", c.port), &buf)
	if err != nil {
		return nil, 0, err
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := c.client.Do(req)
	if err != nil {
		return nil, 0, err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		return nil, 0, api.StatusError{
			StatusCode:   resp.StatusCode,
			ErrorMessage: strings.TrimSpace(string(body)),
		}
	}

	var er embedWireResponse
	if err := json.NewDecoder(resp.Body).Decode(&er); err != nil {
		return nil, 0, err
	}
	return er.Embedding, er.PromptEvalCount, nil
}

// GetDeviceInfos implements llm.LlamaServer.
func (c *Client) GetDeviceInfos(ctx context.Context) []ml.DeviceInfo {
	return nil
}

// GetPort implements llm.LlamaServer.
func (c *Client) GetPort() int {
	return c.port
}

// HasExited implements llm.LlamaServer.
func (c *Client) HasExited() bool {
	select {
	case <-c.done:
		return true
	default:
		return false
	}
}

// autoContextFloor is the lowest rung the automatic-num_ctx clamp will step
// down to. Below it a model is not usefully servable anyway, and refusing is
// more honest than serving a window nothing fits in.
const autoContextFloor = 2048

// admissionHeadroom is what a load needs beyond weights and KV: the prefill
// transient -- activations for one prefill chunk, the vision tower on an image
// request -- plus MLX's working buffers.
//
// Calibrated 2026-09-05 on the CUDA host against the runner's own `peak memory`
// line (docs/maxusai/vision-suite/preflight/runs/gpu276-calibration-2026-09-05.jsonl):
// five models, four rungs, one- and three-image requests. Two facts shape the
// rule. The peak was identical at num_ctx 8192, 16384, 32768 and 65536 for every
// model: the KV is consumed by tokens actually processed, so the rung is not
// where the memory goes. And the transient saturates once a prompt fills the
// 2048-token prefill chunk -- gemma4's one-image prompt (1122 tokens) is a partial
// chunk and costs 2.4 GiB on 12b, three images (3337 tokens) fill a chunk and
// cost 9.7 GiB; qwen's one image is already 2325 tokens, so one and three images
// cost the same. It is therefore a per-architecture constant, not a fraction of
// the load. Measured peak minus weights at a full chunk, and the value used:
//
//	gemma4   12b 9.7 / 26b 10.2 / 31b 13.1 GiB          -> 14.5 GiB
//	qwen3.5  dense 27b 9.2 GiB                           -> 10.5 GiB
//	qwen3.5  MoE 35b-a3b 14.3 GiB (28.6-36.3 GiB peaks   -> 16 GiB
//	         for the same prompt: it also moves with
//	         generation length)
//
// Unknown architectures get max(10 GiB, 5% of weights+KV): no vision model
// measured below 9 GiB at a full chunk, text-only models pay less. The former
// placeholder, max(512 MiB, 5%), was 10-25x too small. Lowering num_batch
// shrinks the transient (it bounds the chunk) and is not modelled here.
func admissionHeadroom(arch string, weightsPlusKV uint64) uint64 {
	const gib = uint64(1) << 30
	switch {
	case strings.Contains(arch, "Gemma4"):
		return 29 * gib / 2 // 14.5 GiB
	case strings.Contains(arch, "Qwen3_5Moe"):
		return 16 * gib
	case strings.Contains(arch, "Qwen3_5"), strings.Contains(arch, "Qwen3Next"):
		return 21 * gib / 2 // 10.5 GiB
	}
	if fraction := weightsPlusKV / 20; fraction > 10*gib {
		return fraction
	}
	return 10 * gib
}

// estimate prices the model's caches at numCtx, or reports an unknown estimate
// when no config was readable at construction.
func (c *Client) estimate(numCtx int) kvsize.Estimate {
	if c.kvEstimate == nil {
		return kvsize.Estimate{NumCtx: numCtx}
	}
	return c.kvEstimate(numCtx)
}

// needFor is what a load at numCtx is expected to occupy.
func (c *Client) needFor(weights uint64, numCtx int) (need, kv, headroom uint64, est kvsize.Estimate) {
	est = c.estimate(numCtx)
	if !est.Known {
		return weights, 0, 0, est
	}
	kv = est.Total()
	headroom = admissionHeadroom(est.Arch, weights+kv)
	return weights + kv + headroom, kv, headroom, est
}

// admit decides whether this model may load on the given devices and returns
// the byte budget to hand the runner subprocess.
//
// It prices weights + KV(num_ctx) + headroom, not weights alone. Before this,
// 8192 / 16384 / 32768 / 65536 all admitted identically on MLX and a rung that
// could not fit was accepted and then killed mid-prefill by cudaMallocAsync
// (docs/maxusai/mlx-admission-prices-weights-only.md).
func (c *Client) admit(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, requireFull bool) (uint64, error) {
	if len(gpus) == 0 {
		return 0, nil
	}

	weights := c.memory.Load()
	// We currently only use the first GPU with MLX
	available := gpus[0].FreeMemory
	// Upstream (v0.34.1): on an integrated GPU the device shares system memory
	// with every other loaded model, so a full load is bounded by what the
	// system has free, not by what the device reports. Inert on a discrete card.
	if requireFull && gpus[0].Integrated && systemInfo.FreeMemory > 0 && systemInfo.FreeMemory < available {
		available = systemInfo.FreeMemory
	}
	overhead := gpus[0].MinimumMemory() + envconfig.GpuOverhead()
	if available > overhead {
		available -= overhead
	} else {
		available = 0
	}

	// Budget handed to the runner so MLX caps its allocator at what is actually
	// free. MLX's own CUDA default comes from TOTAL device memory and therefore
	// overcommits whenever anything else is resident on the card.
	vramBudget := available
	if capped, overridden := budgetWithOverride(available, os.Getenv(MemoryLimitEnv)); overridden {
		vramBudget = capped
		slog.Info("MLX memory limit overridden from the environment",
			"requested", os.Getenv(MemoryLimitEnv),
			"derived", format.HumanBytes2(available),
			"using", format.HumanBytes2(vramBudget))
	}

	numCtx := int(c.softContextLength.Load())
	need, kv, headroom, est := c.needFor(weights, numCtx)
	if !est.Known {
		// No cache rule for this architecture, or a config.json the estimator
		// cannot read. Fall back to exactly what admission did before the
		// estimator existed rather than guessing: a wrong estimate refuses
		// loads that would have served. Say which, since an unreadable config
		// has no architecture to name.
		if est.Err != nil {
			slog.Warn("MLX admission is pricing weights only: config.json does not parse",
				"model", c.modelName, "num_ctx", numCtx, "error", est.Err)
		} else {
			slog.Warn("MLX admission is pricing weights only: no KV rule for this architecture",
				"architecture", est.Arch, "model", c.modelName, "num_ctx", numCtx)
		}
	}

	// An automatic rung was never asked for: it is Ollama's VRAM-tier default
	// (262144 on the CUDA host), so pricing it and refusing would refuse
	// everything. Step it down until it fits and serve the smaller window --
	// the same shape as reduceAutoNumCtxForLoadOOM on the llama.cpp path,
	// except done before the load rather than after an OOM.
	//
	// The clamp is sticky across retries: sched.go reuses this Client when an
	// eviction-and-retry follows ErrLoadRequiredFull, so a second Load starts
	// from the already-clamped rung and can only clamp further. That is the
	// wanted direction -- the derived default is a VRAM tier, not a request,
	// and the 262144 one costs ~25x decode speed on this host.
	if est.Known && c.numCtxAuto && need > vramBudget {
		fitted, ok := c.clampAutoContext(weights, vramBudget, numCtx)
		fittedNeed, fittedKV, fittedHeadroom, _ := c.needFor(weights, fitted)
		switch {
		case ok:
			slog.Info("MLX context clamped to fit VRAM",
				"model", c.modelName, "requested", numCtx, "using", fitted,
				"weights", format.HumanBytes2(weights),
				"kv", format.HumanBytes2(fittedKV),
				"headroom", format.HumanBytes2(fittedHeadroom),
				"budget", format.HumanBytes2(vramBudget))
			c.softContextLength.Store(int64(fitted))
			numCtx, need, kv, headroom = fitted, fittedNeed, fittedKV, fittedHeadroom
		default:
			// Even the floor does not fit. An automatic rung must not turn into
			// a refusal the user cannot act on, so admit on the weights alone
			// (today's behaviour) and let the runner's own ceiling bound it.
			slog.Warn("MLX auto context does not fit even at the floor; admitting on weights alone",
				"model", c.modelName, "requested", numCtx, "floor", autoContextFloor,
				"need", format.HumanBytes2(fittedNeed),
				"budget", format.HumanBytes2(vramBudget))
			c.softContextLength.Store(int64(autoContextFloor))
			// kv and headroom go back to zero so the admission line below
			// stays self-consistent (need == weights + kv + headroom); the
			// estimate that did not fit is in the warning above.
			numCtx, need, kv, headroom = autoContextFloor, weights, 0, 0
		}
	}

	// PHYSICAL shortfall: the card cannot hold the model. Evictable, so it
	// stays ErrLoadRequiredFull under requireFull -- freeing another runner
	// raises FreeMemory and a retry can succeed.
	if need > available {
		if requireFull {
			return 0, llm.ErrLoadRequiredFull
		}
		if !est.Known {
			return 0, fmt.Errorf("model requires %s but only %s are available (after %s overhead)", format.HumanBytes2(need), format.HumanBytes2(available), format.HumanBytes2(overhead))
		}
		return 0, fmt.Errorf("model requires %s (weights %s + KV cache %s at num_ctx %d + %s headroom) but only %s are available (after %s overhead); lower num_ctx or free VRAM on the device",
			format.HumanBytes2(need), format.HumanBytes2(weights), format.HumanBytes2(kv), numCtx,
			format.HumanBytes2(headroom), format.HumanBytes2(available), format.HumanBytes2(overhead))
	}

	// OPERATOR shortfall: it fits the card but not the ceiling the operator
	// set. This check has to exist separately, and it must NOT be
	// ErrLoadRequiredFull.
	//
	// Separately, because the check above reads `available` while the value
	// actually handed to the runner is `vramBudget`. Before the override
	// existed the two were the same number, so one check covered both; now
	// a cap below the model size is admitted and passed straight through to
	// the subprocess. Measured: model 18.29 GiB, 88 GiB free,
	// OLLAMA_MLX_MEMORY_LIMIT=8589934592 -> admitted even with
	// requireFull=true, ceiling 10.3 GiB under the weights. Nothing
	// downstream catches it either: runner.go evaluates the weights before
	// configureMemoryLimit runs, so the cap lands on an already-resident
	// model, and that function only guards upward.
	//
	// And NOT ErrLoadRequiredFull, because sched.go turns that into "evict a
	// runner and retry". Eviction raises FreeMemory; the operator's cap is a
	// constant that free memory cannot move, so every retry would recompute
	// the same budget and fail identically -- evicting every other model to
	// satisfy a constraint eviction cannot satisfy. A plain error naming the
	// variable is the only correct answer, and it tells the operator which
	// knob to turn.
	if need > vramBudget {
		return 0, fmt.Errorf("model requires %s but %s caps the MLX budget at %s", format.HumanBytes2(need), MemoryLimitEnv, format.HumanBytes2(vramBudget))
	}

	// The one line the GPU phase compares against the runner's `peak memory`.
	slog.Info("MLX admission priced the context rung",
		"model", c.modelName,
		"architecture", est.Arch,
		"num_ctx", numCtx,
		"num_ctx_auto", c.numCtxAuto,
		"weights", format.HumanBytes2(weights),
		"kv", format.HumanBytes2(kv),
		"headroom", format.HumanBytes2(headroom),
		"need", format.HumanBytes2(need),
		"available", format.HumanBytes2(available),
		"budget", format.HumanBytes2(vramBudget),
		"layers", est.Layers.Total(),
		"layers_full", est.Layers.Attention,
		"layers_sliding", est.Layers.Sliding,
		"layers_recurrent", est.Layers.Recurrent)

	return vramBudget, nil
}

// clampAutoContext halves the rung until the load fits the budget, stopping at
// autoContextFloor. It reports the rung and whether one was found that fits.
func (c *Client) clampAutoContext(weights, budget uint64, numCtx int) (int, bool) {
	rung := numCtx
	for rung > autoContextFloor {
		rung = max(rung/2, autoContextFloor)
		if need, _, _, _ := c.needFor(weights, rung); need <= budget {
			return rung, true
		}
	}
	return rung, false
}

// Load checks whether the model fits in GPU memory and starts the subprocess.
func (c *Client) Load(ctx context.Context, systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, requireFull bool) ([]ml.DeviceID, error) {
	vramBudget, err := c.admit(systemInfo, gpus, requireFull)
	if err != nil {
		return nil, err
	}

	// Find a free port
	port := 0
	if a, err := net.ResolveTCPAddr("tcp", "localhost:0"); err == nil {
		if l, err := net.ListenTCP("tcp", a); err == nil {
			port = l.Addr().(*net.TCPAddr).Port
			l.Close()
		}
	}
	if port == 0 {
		port = rand.Intn(65535-49152) + 49152
	}
	c.port = port

	// Get the current executable path
	exe, err := os.Executable()
	if err != nil {
		return nil, fmt.Errorf("unable to lookup executable path: %w", err)
	}
	if eval, err := filepath.EvalSymlinks(exe); err == nil {
		exe = eval
	}

	// Spawn subprocess: ollama runner --model <name> --port <port> [--ctx-size <num_ctx>] --parent-pipe
	cmd := exec.Command(exe, c.runnerArgs(port)...)
	cmd.Env = os.Environ()
	loadedLibraryPath, err := mlx.LoadedLibraryPath()
	if err != nil {
		return nil, fmt.Errorf("unable to determine loaded MLX library path: %w", err)
	}

	// Keep Metal weights resident between requests until MLX fixes idle eviction.
	if runtime.GOOS == "darwin" {
		if _, ok := os.LookupEnv("MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS"); !ok {
			setEnv(cmd, "MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS", "1000")
		}
	}

	// Cache JIT-compiled custom CUDA kernels on disk so later runner processes
	// skip recompiling them. MLX reads this through its config layer, which
	// consults the environment, so the runner subprocess must carry it.
	if runtime.GOOS != "darwin" {
		if _, ok := os.LookupEnv("MLX_CUDA_CACHE_CUSTOM_KERNELS"); !ok {
			setEnv(cmd, "MLX_CUDA_CACHE_CUSTOM_KERNELS", "1")
		}
	}

	// Set library path environment variable for MLX libraries
	// Linux: LD_LIBRARY_PATH, Windows: PATH
	var libPathEnvVar string
	switch runtime.GOOS {
	case "linux":
		libPathEnvVar = "LD_LIBRARY_PATH"
	case "windows":
		libPathEnvVar = "PATH"
	}

	if libPathEnvVar != "" {
		libraryPaths := mlx.LibraryPathsForLoadedLibrary(loadedLibraryPath)
		pathEnvVal := libraryPathEnv(libraryPaths, os.Getenv(libPathEnvVar))

		found := false
		for i := range cmd.Env {
			envName := cmd.Env[i]
			if runtime.GOOS == "windows" {
				envName = strings.ToUpper(envName)
			}
			if strings.HasPrefix(envName, libPathEnvVar+"=") {
				cmd.Env[i] = libPathEnvVar + "=" + pathEnvVal
				found = true
				break
			}
		}
		if !found {
			cmd.Env = append(cmd.Env, libPathEnvVar+"="+pathEnvVal)
		}
		slog.Debug("mlx subprocess library path", libPathEnvVar, pathEnvVal)
	}

	// Point MLX's JIT compiler at our bundled CUDA runtime headers.
	// MLX resolves headers via $CUDA_PATH/include/*.h (and checks CUDA_HOME first).
	// Always use bundled headers to avoid version mismatches with any
	// system-installed CUDA toolkit.
	if cudaPath, ok := mlx.CUDAToolkitDirForLoadedLibrary(loadedLibraryPath); ok {
		setEnv(cmd, "CUDA_PATH", cudaPath)
		setEnv(cmd, "CUDA_HOME", cudaPath)
		slog.Debug("mlx subprocess CUDA headers", "CUDA_PATH", cudaPath)
	}

	mlxRunnerEnvDefaults(cmd)
	pinAdmittedDevice(cmd, gpus)

	status := llm.NewStatusWriter(os.Stderr)
	// os/exec serializes Write calls when shared, which keeps the status writer
	// from seeing concurrent stdout/stderr fragments.
	cmd.Stdout = status
	cmd.Stderr = status

	if vramBudget > 0 {
		setEnv(cmd, MemoryLimitEnv, strconv.FormatUint(vramBudget, 10))
		slog.Debug("mlx subprocess memory budget", MemoryLimitEnv, format.HumanBytes2(vramBudget))
	}

	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return nil, errors.New("mlx runner client is closed")
	}
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, fmt.Errorf("create mlx runner control pipe: %w", err)
	}

	c.status = status
	slog.Info("starting mlx runner subprocess", "model", c.modelName, "port", c.port)
	if err := cmd.Start(); err != nil {
		stdin.Close()
		return nil, fmt.Errorf("failed to start mlx runner: %w", err)
	}
	if err := llm.AddRunnerToJob(cmd.Process.Pid); err != nil {
		stdin.Close()
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		return nil, fmt.Errorf("assign mlx runner to runner job: %w", err)
	}
	c.cmd = cmd
	c.stdin = stdin

	// Reap subprocess when it exits
	go func() {
		c.doneErr = cmd.Wait()
		close(c.done)
	}()

	return nil, nil
}

// ModelPath implements llm.LlamaServer.
func (c *Client) ModelPath() string {
	return c.modelName
}

// Pid implements llm.LlamaServer.
func (c *Client) Pid() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.cmd != nil && c.cmd.Process != nil {
		return c.cmd.Process.Pid
	}
	return -1
}

type statusResponse struct {
	Status        int
	Progress      int
	ContextLength int
	Memory        uint64

	// EmbeddingDimensions lists the model's trained matryoshka truncation
	// sizes, when it declares any.
	EmbeddingDimensions []int
}

// EmbeddingDimensions returns the runner's declared matryoshka set, cached
// from the last successful status response. Empty when the runner doesn't
// advertise one.
func (c *Client) EmbeddingDimensions() []int {
	if v := c.embeddingDimensions.Load(); v != nil {
		return v.([]int)
	}
	return nil
}

// Ping implements llm.LlamaServer.
func (c *Client) Ping(ctx context.Context) error {
	reqURL := fmt.Sprintf("http://127.0.0.1:%d/v1/status", c.port)
	req, err := http.NewRequestWithContext(ctx, "GET", reqURL, nil)
	if err != nil {
		return err
	}
	resp, err := c.client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("health check failed: %d", resp.StatusCode)
	}

	var status statusResponse
	if err := json.NewDecoder(resp.Body).Decode(&status); err != nil {
		return err
	}

	c.contextLength.Store(int64(c.reportedContextLength(status.ContextLength)))
	c.memory.Store(status.Memory)
	c.embeddingDimensions.Store(status.EmbeddingDimensions)

	return nil
}

// tokenizeRequest is a segmented /v1/tokenize body.
type tokenizeRequest struct {
	Prompt   string
	Segments []llm.PromptSegment
}

// Tokenize implements llm.LlamaServer.
func (c *Client) Tokenize(ctx context.Context, content string) ([]int, error) {
	return c.tokenize(ctx, "text/plain", strings.NewReader(content))
}

// TokenizeSegments implements llm.SegmentTokenizer.
func (c *Client) TokenizeSegments(ctx context.Context, prompt string, segments []llm.PromptSegment) ([]int, error) {
	body, err := json.Marshal(tokenizeRequest{Prompt: prompt, Segments: segments})
	if err != nil {
		return nil, err
	}
	return c.tokenize(ctx, "application/json", bytes.NewReader(body))
}

var _ llm.SegmentTokenizer = (*Client)(nil)

func (c *Client) tokenize(ctx context.Context, contentType string, body io.Reader) ([]int, error) {
	reqURL := fmt.Sprintf("http://127.0.0.1:%d/v1/tokenize", c.port)
	req, err := http.NewRequestWithContext(ctx, "POST", reqURL, body)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", contentType)

	resp, err := c.client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, err := io.ReadAll(resp.Body)
		if err != nil {
			return nil, err
		}
		return nil, api.StatusError{StatusCode: resp.StatusCode, ErrorMessage: strings.TrimSpace(string(body))}
	}

	var tokens []int
	if err := json.NewDecoder(resp.Body).Decode(&tokens); err != nil {
		return nil, err
	}

	return tokens, nil
}

func (c *Client) currentMemory() uint64 {
	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()
	c.Ping(ctx) //nolint:errcheck
	return c.memory.Load()
}

// MemorySize implements llm.LlamaServer.
func (c *Client) MemorySize() (total, vram uint64) {
	mem := c.currentMemory()
	return mem, mem
}

// VRAMByGPU implements llm.LlamaServer.
func (c *Client) VRAMByGPU(id ml.DeviceID) uint64 {
	return c.currentMemory()
}

var _ llm.LlamaServer = (*Client)(nil)

// CacheThrashingCheckEnv is MLX's own switch for the CUDA graph-cache
// "thrashing check" (ml-explore/mlx #2600). The fork turns it off for the
// runner unless the operator sets it; see mlxRunnerEnvDefaults.
const CacheThrashingCheckEnv = "MLX_ENABLE_CACHE_THRASHING_CHECK"

// mlxRunnerEnvDefaults applies the fork's defaults for MLX's own knobs to the
// runner environment. A non-empty value the operator set on the server is left
// alone, so the advisory below can be re-enabled by exporting the variable.
//
// WHY THE THRASHING CHECK IS OFF. MLX's CUDA backend keys a graph cache by
// shape, and the check is a LIFETIME miss counter that throws once misses pass
// 2 x MLX_CUDA_GRAPH_CACHE_SIZE (default 400). A throw out of graph commit is
// not something this runner can catch and continue from: the request dies,
// the deferred prefix-cache close then fails on the encoder the first throw
// left behind, and the log blames cudaGraphAddDependencies. A think-on decode
// reaches the threshold in ~700 distinct prefill lengths, on every image we
// ship; with the check off the LRU still evicts and nothing measurable
// changes (120/120 and 400/400 clean under the conditions that failed
// 120/120). It is a performance advisory, and an advisory that kills the
// request is the wrong default for a server. Measurements and mechanism:
// docs/maxusai/mlx-thrash-check-masks-as-cudagraph.md.
func mlxRunnerEnvDefaults(cmd *exec.Cmd) {
	if os.Getenv(CacheThrashingCheckEnv) == "" {
		setEnv(cmd, CacheThrashingCheckEnv, "0")
	}
}

// pinAdmittedDevice restricts the runner to the one GPU admit priced: gpus[0].
//
// The runner used to inherit every device the server sees. MLX's CUDA
// backend then sets up a memory pool and a stream per visible device and
// switches the thread's current device as it walks them; with a second CUDA
// GPU visible, requests die in mlx.FromValues with "cudaMemcpy(data,
// buf.data, buf.size, kind) failed: invalid argument" (CUDA host, RTX PRO
// 6000 + 2080 Ti: gemma4, qwen3.6 and qwen3.8 nvfp4 failed with both devices
// visible). llama-server is already filtered through ml.GetDevicesEnv; this
// is the same call for the device MLX runs on. A one-device list is always
// filtered, and FilterID keeps an operator's CUDA_VISIBLE_DEVICES numbering.
func pinAdmittedDevice(cmd *exec.Cmd, gpus []ml.DeviceInfo) {
	if len(gpus) == 0 {
		return
	}
	for k, v := range ml.GetDevicesEnv(gpus[:1]) {
		setEnv(cmd, k, v)
	}
}

// setEnv sets or replaces an environment variable in cmd.Env.
func setEnv(cmd *exec.Cmd, key, value string) {
	entry := key + "=" + value
	prefix := strings.ToUpper(key + "=")
	for i, e := range cmd.Env {
		if strings.HasPrefix(strings.ToUpper(e), prefix) {
			cmd.Env[i] = entry
			return
		}
	}
	cmd.Env = append(cmd.Env, entry)
}

// budgetWithOverride applies an operator-set OLLAMA_MLX_MEMORY_LIMIT on top of
// the budget derived from free device memory, returning the value to use and
// whether an override was applied.
//
// WHY AN OVERRIDE EXISTS AT ALL. setEnv REPLACES whatever the environment
// holds, so a limit set on the container was silently overwritten by the
// derivation and the knob did nothing. That is not merely inconvenient: MLX's
// allocator grows toward whatever ceiling it is given, so the ceiling is the
// main lever on steady-state footprint — and on a shared card an 18 GB model
// handed 82 GiB is a bad neighbour. It was also untestable: a sweep over
// 24/48/82 GiB produced three identical runs, all at 82, because nothing in the
// output revealed that the request had been discarded.
//
// AN OVERRIDE MAY ONLY ASK FOR LESS. Clamping to the derived value is what
// keeps this from reintroducing the overcommit that motivated deriving from
// FREE memory rather than MLX's own default, which comes from TOTAL device
// memory and overcommits whenever anything else is resident.
func budgetWithOverride(available uint64, env string) (uint64, bool) {
	v, ok := parseMemoryBudget(env)
	if !ok || v <= 0 {
		return available, false
	}
	if uint64(v) >= available {
		// Reported as an override so the log records that a request was seen
		// and what it resolved to; silently ignoring it is the behaviour this
		// function exists to remove.
		return available, true
	}
	return uint64(v), true
}

func libraryPathEnv(preferred []string, existing string) string {
	var paths []string
	seen := map[string]bool{}
	add := func(path string) {
		if path == "" {
			return
		}
		path = filepath.Clean(path)
		key := path
		if runtime.GOOS == "windows" {
			key = strings.ToUpper(key)
		}
		if !seen[key] {
			seen[key] = true
			paths = append(paths, path)
		}
	}

	for _, path := range preferred {
		add(path)
	}
	for _, path := range filepath.SplitList(existing) {
		add(path)
	}

	return strings.Join(paths, string(filepath.ListSeparator))
}
