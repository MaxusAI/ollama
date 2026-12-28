package mlxrunner

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"maps"
	"math"
	"net"
	"net/http"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"golang.org/x/sync/errgroup"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxthread"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	_ "github.com/ollama/ollama/mlxrunner/model/architectures"
	"github.com/ollama/ollama/mlxrunner/sample"
	"github.com/ollama/ollama/mlxrunner/tokenizer"
)

// request is a short-lived struct that carries a completion request through
// a channel from the HTTP handler to the runner goroutine. The ctx field
// must travel with the request so that cancellation propagates across the
// channel boundary.
type request struct {
	CompletionRequest
	Responses chan CompletionResponse

	Ctx         context.Context //nolint:containedctx // Queued requests carry caller cancellation to the runner.
	Tokens      []int32
	MediaItems  []mediaItem
	Layout      any // opaque PrepareMedia layout state, stamped on every batch
	SamplerOpts sample.Options
	Grammar     *grammarCompilation
}

func (r request) context() context.Context { return r.Ctx }

func (r request) reject(err error) {
	r.Grammar.close()
	if err != nil && !errors.Is(err, context.Canceled) && !errors.Is(err, context.DeadlineExceeded) {
		// An unadmitted request has no queued responses, so the production
		// buffer accepts this error without blocking scheduler teardown.
		select {
		case r.Responses <- CompletionResponse{Error: completionStatusError(err)}:
		default:
		}
	}
	close(r.Responses)
}

func completionStatusError(err error) *api.StatusError {
	var statusErr api.StatusError
	if !errors.As(err, &statusErr) {
		statusErr = api.StatusError{
			StatusCode:   http.StatusInternalServerError,
			ErrorMessage: err.Error(),
		}
	}
	return &statusErr
}

// An evaluation computes embeddings or decision scores from the supplied input without
// entering the token decode loop. Its callback runs on the MLX worker.
type evaluationRequest struct {
	ctx    context.Context //nolint:containedctx // Queued requests carry caller cancellation to the runner.
	tokens []int32
	items  []mediaItem
	open   func(*batchSlot, []*prefixCache) (*evaluationState, error)
	done   chan error
}

func (r *evaluationRequest) reject(err error) { r.done <- err }

func (r *evaluationRequest) context() context.Context { return r.ctx }

type speechRequest struct {
	ctx   context.Context //nolint:containedctx // Queued requests carry caller cancellation to the runner.
	input llm.SpeechRequest
	state model.SpeechState
	queue *audioQueue
	done  chan error
}

func (r *speechRequest) reject(err error) { r.done <- err }

func (r *speechRequest) context() context.Context { return r.ctx }

// All request types share admission and the same slot limit. Once admitted,
// the scheduler advances each type using its own model operations.
type queuedRequest interface {
	context() context.Context
	// reject releases a request that has not acquired a slot.
	reject(error)
}

type Runner struct {
	parallel         int
	parallelContext  int
	fullContextBytes int64 // Estimated per-client storage at the projected context size.
	Model            model.Model
	weights          *mlx.Scope
	Tokenizer        *tokenizer.Tokenizer
	Requests         chan queuedRequest
	Sampler          *sample.Sampler
	cache            *prefixCache
	contextLength    int
	// numCtx is the explicit num_ctx the runner was started with (--ctx-size),
	// 0 when none was given. It caps contextLength, the window Prepare holds
	// prompts to and the KV cache can grow to (ADR 0050).
	numCtx    int
	mlxThread *mlxthread.Thread
	// grammarEngine is the structured-output subsystem; nil when the grammar
	// library or vocabulary failed to load.
	grammarEngine *grammarEngine
	// spec is the speculative-decoding subsystem. Nil when the model ships no
	// draft head.
	spec             *speculation
	checkpoints      *runnerCheckpoints
	cacheLayout      cacheLayout
	restoreAllLayers bool

	// Last retention observation for new slots; accessed on the MLX worker.
	snapshotLimitBytes int64
}

func (r *Runner) Load(modelName string) error {
	weights, err := r.loadModel(modelName)
	if err != nil {
		return err
	}
	mlx.Eval(weights...)
	mlx.ClearCache()
	r.weights = mlx.NewScope()
	r.weights.Attach(weights...)
	configureWiredMemory()
	// After the weights are resident, so the "previous" it logs and any cache
	// it trims reflect a loaded model rather than an empty allocator.
	configureCacheLimit()
	r.configureParallelism()
	if r.cache != nil {
		r.checkpoints.open(r.cache)
	}
	return nil
}

func (r *Runner) loadModel(modelName string) (weights []*mlx.Array, err error) {
	weights = mlx.ScopedArrays(func() []*mlx.Array {
		root, e := model.Open(modelName)
		if e != nil {
			err = e
			return nil
		}

		m, e := model.New(root)
		if e != nil {
			err = e
			return nil
		}
		defer func() {
			if err != nil {
				if closer, ok := m.(interface{ Close() error }); ok {
					_ = closer.Close()
				}
			}
		}()

		var skippedTensors []string
		if s, ok := m.(model.SkippedTensorsModel); ok {
			skippedTensors = s.SkippedTensorNames()
		}
		tensors, e := loadTensorsFromManifest(root, skippedTensors)
		if e != nil {
			err = e
			return nil
		}

		// On Metal, materialize the loaded tensors with CPU reads before any
		// weight graph exists, so the weight eval never commits a command buffer
		// that waits on file data. CUDA loads read at dispatch and need no pre-pass.
		if mlx.MetalIsAvailable() {
			mlx.Eval(slices.Collect(maps.Values(tensors))...)
		}

		// Assign weights to model (model-specific logic). Target and draft weights
		// must be loaded before the load scope ends so tensors from a combined
		// manifest are not discarded before the draft model can retain them.
		if err = m.LoadWeights(tensors); err != nil {
			return nil
		}

		var draftModel model.DraftModel
		draft, e := model.NewDraft(root, m)
		if e != nil {
			err = e
			return nil
		}
		if draft != nil {
			if err = draft.LoadWeights(tensors); err != nil {
				return nil
			}
			draftModel = draft
		} else if sd, ok := m.(model.SelfDraft); ok {
			// Inline draft head: already loaded with the target; nil if none shipped.
			draftModel = sd.SelfDraft()
		}

		w := mlx.Collect(m)
		if draft != nil {
			draftArrays := mlx.Collect(draft)
			w = append(w, draftArrays...)
			if root.Draft != nil {
				slog.Info("Loaded draft model", "tensor_prefix", root.Draft.TensorPrefix, "config", root.Draft.Config, "arrays", len(draftArrays))
			} else {
				slog.Info("Loaded draft model", "arrays", len(draftArrays))
			}
		}

		r.Model = m
		r.checkpoints = newRunnerCheckpoints(root.Manifest)
		if r.checkpoints != nil {
			r.checkpoints.layout = r.cacheLayout
		}
		mlx.EnableCompile()
		// Speech-only models have no tokenizer; models that also chat need
		// the text pipeline.
		if _, ok := m.(model.SpeechModel); ok && m.Tokenizer() == nil {
			return w
		}
		r.Tokenizer = m.Tokenizer()
		r.contextLength = servedContextLength(r.numCtx, m.MaxContextLength())
		if r.numCtx > 0 {
			slog.Info("enforcing explicit num_ctx", "num_ctx", r.numCtx, "model_max", m.MaxContextLength(), "context_length", r.contextLength)
		}
		// Decision and embedding models read hidden states directly. They do
		// not need a text sampler or a synthetic generation forward for grammar.
		if _, ok := m.(model.Scorer); ok {
			return w
		}
		if _, ok := m.(interface{ EmbeddingDim() int }); ok {
			return w
		}
		caches := m.NewCaches()
		draftCaches := newDraftCaches(draftModel)
		r.cache = newPrefixCache(slices.Concat(caches, draftCaches))
		r.Sampler = sample.New(r.contextLength)
		r.spec = newSpeculation(r, pipelineSlot, draftModel, caches, draftCaches)
		var capacity int
		if r.parallel <= 0 && mlx.MetalIsAvailable() {
			capacity = parallelContextLength(r.contextLength, r.parallelContext)
		}
		width, fullContextBytes := modelShapes(m, draftModel, capacity)
		r.fullContextBytes = fullContextBytes
		r.grammarEngine = newGrammarEngine(width, r.Tokenizer)

		return w
	})
	return weights, err
}

// servedContextLength is the window a runner serves: an explicit num_ctx,
// capped at the model's maximum the way llama.cpp caps n_ctx at the trained
// context, or the maximum when no num_ctx was given.
func servedContextLength(numCtx, maxContext int) int {
	if numCtx <= 0 || (maxContext > 0 && numCtx > maxContext) {
		return maxContext
	}
	return numCtx
}

func (r *Runner) Close() {
	r.checkpoints.close()
	r.checkpoints = nil
	if closer, ok := r.Model.(interface{ Close() error }); ok {
		if err := closer.Close(); err != nil {
			slog.Warn("close model resources", "error", err)
		}
	}
	r.cache.close()
	r.cache = nil
	if r.grammarEngine != nil {
		r.grammarEngine.close()
		r.grammarEngine = nil
	}
	r.weights.Close()
	r.weights = nil
}

// newDraftCaches returns nil when the model ships no draft.
func newDraftCaches(draft model.DraftModel) []cache.Cache {
	if draft == nil {
		return nil
	}
	return draft.NewCaches()
}

// MemoryLimitEnv carries the parent's view of FREE device memory, in bytes, to
// the runner subprocess. Set by the MLX client, which computes it from
// ml.DeviceInfo.FreeMemory less the per-device minimum and OLLAMA_GPU_OVERHEAD.
const MemoryLimitEnv = "OLLAMA_MLX_MEMORY_LIMIT"

// configureMemoryLimit caps the allocator on backends with no wired-residency
// concept — everything except Metal.
//
// MLX is not uncapped on CUDA: it defaults the limit to a fraction of TOTAL
// device memory (measured 90.22 GiB on a 95.6 GiB card). That is the wrong
// denominator on a shared GPU. With other processes already holding tens of
// gigabytes, MLX still believes the whole card is its own, so a growing KV
// cache allocates past what is actually free and cudaMallocAsync fails. MLX
// aborts the process on a failed allocation rather than returning an error, so
// the runner dies and the request 500s.
//
// The parent already computes the right number and previously discarded it
// after an admission check. Prefer it; fall back to reporting MLX's own default
// so the ceiling is visible rather than assumed.
func configureMemoryLimit(active int, wsErr error) {
	limit, err := mlx.MemoryLimit()
	if err != nil {
		slog.Warn("Unable to query MLX recommended working set; using pageable memory",
			"error", wsErr, "memory_limit_error", err)
		return
	}

	budget, ok := parseMemoryBudget(os.Getenv(MemoryLimitEnv))
	if !ok {
		slog.Warn("Unable to query MLX recommended working set (Metal-only device key); "+
			"relying on the backend default, which is derived from TOTAL device memory",
			"error", wsErr,
			"active", mlx.PrettyBytes(active),
			"backend_limit", mlx.PrettyBytes(limit))
		return
	}

	// Never raise the backend's own ceiling — only lower it to what is free.
	if budget >= limit {
		slog.Debug("MLX memory budget is not below the backend limit; leaving it alone",
			"budget", mlx.PrettyBytes(budget), "backend_limit", mlx.PrettyBytes(limit))
		return
	}

	previous, err := mlx.SetMemoryLimit(budget)
	if err != nil {
		slog.Warn("Unable to apply MLX memory limit; keeping the backend default",
			"budget", mlx.PrettyBytes(budget), "error", err)
		return
	}
	slog.Info("Configured MLX memory limit from free device memory",
		"active", mlx.PrettyBytes(active),
		"limit", mlx.PrettyBytes(budget),
		"previous", mlx.PrettyBytes(previous))
}

// CacheLimitEnv bounds MLX's RETAINED buffer cache, in bytes. Unset leaves
// MLX's own limit in place; 0 means retain nothing. See configureCacheLimit for
// the measured trade and why there is no default.
const CacheLimitEnv = "OLLAMA_MLX_CACHE_LIMIT"

// configureCacheLimit bounds what MLX keeps after it is finished with it.
//
// The memory limit above caps TOTAL allocation and decides when an allocation
// FAILS. It does not make MLX give anything back, and MLX's allocator retains
// freed blocks for reuse. Measured on gemma4:31b-nvfp4, one 3072x1728 image:
// active 18.29 GiB against cache 13.16 GiB, for a 32.36 GiB process where
// llama.cpp does the identical work — same image, same num_ctx, same
// prompt_eval_count — in 23.03 GiB. The cache IS the difference.
//
// That matters beyond tidiness on a shared card: a large retained cache is a
// candidate cause of an out-of-memory abort seen on qwen3.6:35b-a3b-nvfp4 at
// the same geometry while nvidia-smi reported 85 GiB free, because the pool
// holds memory the driver can no longer hand to a big contiguous request.
//
// NO DEFAULT, ON MEASUREMENT. A bounded default was shipped and then withdrawn:
// the trade is sharp and has no comfortable middle. Measured n=3 on
// gemma4:31b-nvfp4, one 3072x1728 image, decode tok/s against peak footprint:
//
//	 4 GiB   29.44 tok/s   28,749 MiB    <- all of the footprint win
//	 8 GiB   34.73 tok/s   32,779 MiB
//	16 GiB   34.77 tok/s   33,295 MiB
//	90 GiB   34.98 tok/s   33,276 MiB    <- MLX's own default
//
// Throughput recovers fully by 8 GiB, but 8 GiB saves 497 MiB -- nothing. The
// entire 4.5 GB saving sits at 4 GiB, and 4 GiB costs 15.8% decode, because the
// transient working set is ~7 GiB (peak 25.37 against active 18.29) and a
// smaller cache makes the allocator round-trip to the driver inside every
// forward.
//
// So a default at 8 GiB would buy nothing while adding a surprise, and a default
// at 4 GiB would silently cost every user a sixth of their throughput to save
// memory most of them are not short of. Neither is worth doing on the operator's
// behalf. The knob is opt-in: set OLLAMA_MLX_CACHE_LIMIT when the footprint
// matters more than the speed -- a shared card, or a model that OOMs at large
// geometries -- and pay the cost knowingly.
//
// AND THE COST IS WORSE ON MULTI-IMAGE WORK THAN THE NUMBERS ABOVE SUGGEST.
// Every figure in the table is one 3072x1728 image. Starving the allocator from
// the other direction -- OLLAMA_MLX_MEMORY_LIMIT, full 12-test suite, n=2 --
// shows the penalty concentrating on the three-image cells:
//
//	cell                   24 GiB      82 GiB     delta
//	scene_single         30.46 t/s   30.87 t/s     +1%
//	multi_3img           28.46 t/s   29.19 t/s     +3%
//	bbox_contract_multi  17.71 t/s   27.21 t/s    +54%
//
// Peak footprint 33,536 MiB against 67,518 MiB. Stable across both reps on each
// side (17.73/17.71 vs 25.0/27.21), so the 54% is not noise.
//
// The lesson for anyone measuring this next: a single-image prompt CANNOT show
// it. Three separate sweeps over the allocator ceiling came back flat on
// scene_single and were reported as "no throughput effect" -- true of that cell,
// and not true of the workload the suite actually exists to measure.
func configureCacheLimit() {
	// Unset and malformed are different situations and only the first is
	// silent. parseCacheLimit folds unset, unparseable and out-of-range into one
	// `false`, and returning on all three reproduces the exact defect the
	// override work exists to remove: a request that is discarded without a
	// trace, so a sweep over several values yields identical runs and nothing in
	// the output says why. That is how the cap-0 bug hid -- it reported the
	// DEFAULT's footprint under the cap-0 label. The sibling knob already warns
	// (configureMemoryLimit), so this was also inconsistent within one file.
	//
	// The exposure is worse here: OLLAMA_MLX_MEMORY_LIMIT is machine-written by
	// the parent as a raw byte count, while this one is hand-typed by an
	// operator following a comment that tells them to set it -- so "8GiB" is a
	// plausible thing to type, and it parses as nothing.
	raw := os.Getenv(CacheLimitEnv)
	if raw == "" {
		return
	}
	limit, ok := parseCacheLimit(raw)
	if !ok {
		slog.Warn("Ignoring malformed "+CacheLimitEnv+"; it is a byte count in decimal digits, not a size suffix. Keeping the backend default",
			"value", raw)
		return
	}
	previous, err := mlx.SetCacheLimit(limit)
	if err != nil {
		slog.Warn("Unable to apply MLX cache limit; keeping the backend default",
			"limit", mlx.PrettyBytes(limit), "error", err)
		return
	}
	slog.Info("Configured MLX buffer cache limit",
		"limit", mlx.PrettyBytes(limit),
		"previous", mlx.PrettyBytes(previous),
		"memory", mlx.Memory{})
}

// parseCacheLimit is parseMemoryBudget with ZERO ADMITTED. The two look alike
// and mean different things: a memory budget of 0 is meaningless (it would
// forbid every allocation), so parseMemoryBudget rejects it, but a CACHE limit
// of 0 is the most useful value in the range -- "retain nothing", the setting
// that makes MLX return every freed buffer instead of holding it.
//
// Reusing parseMemoryBudget here silently discarded OLLAMA_MLX_CACHE_LIMIT=0
// and left the backend default in place, so a measurement of that setting
// reported the DEFAULT's footprint under the cap-0 label -- 33,134 MiB,
// byte-identical to the unset arm, which is what gave it away.
func parseCacheLimit(s string) (int, bool) {
	if s == "" {
		return 0, false
	}
	v, err := strconv.ParseUint(s, 10, 64)
	if err != nil || v > math.MaxInt {
		return 0, false
	}
	return int(v), true
}

func parseMemoryBudget(s string) (int, bool) {
	if s == "" {
		return 0, false
	}
	v, err := strconv.ParseUint(s, 10, 64)
	if err != nil || v == 0 || v > math.MaxInt {
		return 0, false
	}
	return int(v), true
}

// modelShapes inspects the existing one-token load graph without evaluating it.
// Cache dimensions come from the same forward used for inference, including the
// drafter, at the projected context size.
func modelShapes(m model.Model, draft model.DraftModel, tokens int) (width int, fullContextBytes int64) {
	mlx.Scoped(func() {
		caches := m.NewCaches()
		var draftCaches []cache.Cache
		if tokens > 0 {
			draftCaches = newDraftCaches(draft)
		}
		defer func() {
			for _, c := range slices.Concat(caches, draftCaches) {
				if c != nil {
					c.Free()
				}
			}
		}()
		b := &batch.Batch{
			InputIDs:     mlx.FromValues([]int32{0}, 1, 1),
			SeqOffsets:   []int32{0},
			SeqQueryLens: []int32{1},
		}
		hidden, aux := m.Forward(b, cache.Layers(caches))
		logits := m.Unembed(hidden)
		width = logits.Dim(logits.NumDims() - 1)
		if tokens <= 0 {
			return
		}
		if len(draftCaches) > 0 {
			if aux == nil {
				return
			}
			b.Hidden = aux
			draft.Forward(b, cache.Layers(caches), cache.Layers(draftCaches))
		}
		checkpoints := (tokens + prefillSnapshotInterval - 1) / prefillSnapshotInterval
		for _, c := range caches {
			bytes, ok := cache.EstimateMemory(c, tokens, checkpoints)
			if !ok || bytes > math.MaxInt64-fullContextBytes {
				fullContextBytes = 0
				return
			}
			fullContextBytes += bytes
		}
		if fullContextBytes == 0 {
			return
		}
		// Scoring keeps the target's hidden outputs and briefly holds both
		// sides of a growing concatenation. It does not run the drafter.
		hiddenBytes := int64(hidden.NumBytes())
		if hiddenBytes > (math.MaxInt64-fullContextBytes)/int64(tokens)/2 {
			fullContextBytes = 0
			return
		}
		scoreBytes := fullContextBytes + 2*hiddenBytes*int64(tokens)
		for _, c := range draftCaches {
			bytes, ok := cache.EstimateMemory(c, tokens, checkpoints)
			if !ok || bytes > math.MaxInt64-fullContextBytes {
				fullContextBytes = 0
				return
			}
			fullContextBytes += bytes
		}
		fullContextBytes = max(fullContextBytes, scoreBytes)
	})
	return width, fullContextBytes
}

func configureWiredMemory() {
	if !mlx.GPUIsAvailable() {
		return
	}

	active := mlx.ActiveMemory()
	maxRecommended, err := mlx.MaxRecommendedWorkingSetSize()
	if err != nil {
		// max_recommended_working_set_size is a Metal device key, and so is the
		// wired-residency concept it feeds. Returning here left non-Metal
		// backends with NO cap at all: on CUDA a growing KV cache allocated
		// until cudaMallocAsync failed, and MLX aborts the process on a failed
		// allocation rather than returning an error, so the runner died and the
		// request 500'd. Report the allocator limit that IS portable so the
		// backend's own ceiling is visible rather than assumed.
		configureMemoryLimit(active, err)
		return
	}

	limit := min(active, maxRecommended)
	previous, err := mlx.SetWiredLimit(limit)
	if err != nil {
		slog.Warn("Unable to configure MLX wired memory; using pageable memory",
			"active", mlx.PrettyBytes(active),
			"limit", mlx.PrettyBytes(limit),
			"error", err)
		return
	}

	if active > maxRecommended {
		slog.Warn("MLX model exceeds the recommended working set; performance may be degraded",
			"active", mlx.PrettyBytes(active),
			"recommended", mlx.PrettyBytes(maxRecommended))
	}
	// Limiting residency to the loaded model's active allocations avoids
	// reserving the remaining capacity for growing KV caches.
	slog.Debug("Configured MLX wired memory",
		"active", mlx.PrettyBytes(active),
		"limit", mlx.PrettyBytes(limit),
		"previous", mlx.PrettyBytes(previous))
}

// loadTensorsFromManifest loads tensor blobs into a flat map, excluding specified
// tensors, deduplicating by digest and remapping key suffixes.
//
// Uses a two-phase approach: first loads all raw tensors, then remaps
// .bias → _qbias with complete knowledge of which base names have .scale
// entries. This avoids a race condition where Go map iteration order could
// cause .bias to be processed before .scale within the same blob.
func loadTensorsFromManifest(root *model.Root, skippedTensors []string) (map[string]*mlx.Array, error) {
	skip := make(map[string]bool, len(skippedTensors))
	for _, name := range skippedTensors {
		skip[name] = true
	}
	skipped, skippedBytes := 0, 0
	layers := root.Manifest.TensorLayers()
	unique := layers[:0]
	var weightBytes int64
	seen := make(map[string]bool)
	for _, layer := range layers {
		if seen[layer.Digest] {
			continue
		}
		seen[layer.Digest] = true
		weightBytes += layer.Size
		unique = append(unique, layer)
	}
	load := mlx.Load
	if useUncachedMetalWeightReads(weightBytes) {
		load = mlx.LoadUncached
	}

	// Phase 1: Load all tensors raw from all blobs.
	rawTensors := make(map[string]*mlx.Array)
	for _, layer := range unique {
		blobPath, err := manifest.BlobsPath(layer.Digest)
		if err != nil {
			return nil, err
		}
		for name, arr := range load(blobPath) {
			// Native safetensors loads are lazy. Filter excluded arrays before
			// the Metal pre-pass materializes their payloads, including when a
			// blob also contains tensors needed by the target or draft model.
			if skip[name] {
				skipped++
				skippedBytes += arr.NumBytes()
				continue
			}
			rawTensors[name] = arr
		}
	}

	// Phase 2: Identify all base names that have .scale tensors and remap them
	scaleBaseNames := make(map[string]bool)
	allTensors := make(map[string]*mlx.Array, len(rawTensors))
	for name, arr := range rawTensors {
		if strings.HasSuffix(name, ".scale") {
			baseName := strings.TrimSuffix(name, ".scale")
			allTensors[baseName+"_scale"] = arr
			scaleBaseNames[baseName] = true
		}
	}

	// Phase 3: Process remaining tensors with complete scale knowledge
	for name, arr := range rawTensors {
		if strings.HasSuffix(name, ".scale") {
			continue // already handled
		}
		if strings.HasSuffix(name, ".bias") && !strings.HasSuffix(name, ".weight_qbias") {
			baseName := strings.TrimSuffix(name, ".bias")
			if scaleBaseNames[baseName] {
				allTensors[baseName+"_qbias"] = arr
			} else {
				allTensors[name] = arr
			}
		} else {
			allTensors[name] = arr
		}
	}

	slog.Info("Loaded tensors from manifest", "count", len(allTensors))
	if skipped > 0 {
		slog.Debug("Skipped tensors from manifest", "count", skipped, "bytes", skippedBytes)
	}
	return allTensors, nil
}

// fatalDrainTimeout bounds how long admitted handlers get to write a fatal
// error to their clients before the runner closes their connections.
const fatalDrainTimeout = 5 * time.Second

func (r *Runner) Run(ctx context.Context, stop <-chan struct{}, host, port string, mux http.Handler) error {
	// A process stop is a scheduler input, not an asynchronous cancellation of
	// the current forward. Once the scheduler accepts it at a round boundary,
	// errgroup cancels HTTP handlers and the rest of runner teardown together.
	g, ctx := errgroup.WithContext(ctx)
	var handlers sync.RWMutex // keeps model state alive until admitted handlers finish
	server := &http.Server{
		Addr: net.JoinHostPort(host, port),
		Handler: http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
			handlers.RLock()
			defer handlers.RUnlock()
			if ctx.Err() != nil {
				http.Error(w, "runner is shutting down", http.StatusServiceUnavailable)
				return
			}
			mux.ServeHTTP(w, req)
		}),
		BaseContext: func(net.Listener) context.Context { return ctx },
	}

	// Report first, stop second (fork): the scheduler recovers an MLX
	// evaluation failure, reports it to every admitted caller and returns it as
	// a fatalRunnerError. Returning it here cancels ctx, which cancels the
	// handlers and closes their connections, so drain them first: the error is
	// already on their channels, and a closed connection would hide it. The
	// scheduler then reloads a clean runner rather than this process continuing
	// on MLX state a failed evaluation abandoned.
	g.Go(func() error {
		err := (&batchScheduler{r: r}).run(ctx, stop)
		if fatal := (fatalRunnerError{}); errors.As(err, &fatal) {
			drain, cancel := context.WithTimeout(context.Background(), fatalDrainTimeout)
			defer cancel()
			if err := server.Shutdown(drain); err != nil {
				slog.Warn("MLX request handlers did not drain after a fatal error", "error", err)
			}
		}
		return err
	})

	g.Go(func() error {
		slog.Info("Starting HTTP server", "host", host, "port", port)
		err := server.ListenAndServe()
		if errors.Is(err, http.ErrServerClosed) {
			return nil
		}
		return err
	})
	g.Go(func() error {
		<-ctx.Done()
		slog.Info("stopping MLX runner")
		// Cancel stalled body reads as well as inference. Close alone does not
		// wait for handlers; preparation can still hold model/grammar state.
		err := server.Close()
		handlers.Lock()
		defer handlers.Unlock()
		slog.Debug("MLX request handlers stopped")
		return err
	})
	err := g.Wait()
	if errors.Is(err, context.Canceled) {
		return nil
	}
	return err
}

// fatalRunnerError marks a failure the runner must not continue past. MLX
// treats a failed graph evaluation as unrecoverable and mlxthread re-panics it
// onto the scheduler goroutine deliberately; recovering lets the callers be
// told what happened instead of reading a stack from a dead subprocess, but the
// runner still stops afterwards rather than serving on state MLX has abandoned.
type fatalRunnerError struct{ err error }

func (e fatalRunnerError) Error() string { return e.err.Error() }
func (e fatalRunnerError) Unwrap() error { return e.err }

// fatalFromPanic converts a recovered panic value into the error reported to
// callers. Allocation failures get the one thing a stack trace cannot give the
// operator: what to change.
func fatalFromPanic(v any) fatalRunnerError {
	msg := fmt.Sprint(v)
	wrapped := fmt.Errorf("mlx runner aborted: %s", msg)
	if strings.Contains(msg, "out of memory") {
		wrapped = fmt.Errorf("%w; the device ran out of memory during evaluation — "+
			"lower num_ctx or free VRAM on the device", wrapped)
	}
	slog.Error("Recovered a panic while evaluating a request; stopping the runner",
		"error", msg)
	return fatalRunnerError{err: wrapped}
}

// recoverRequest converts a panic raised while evaluating into an error. It
// must be called directly by a deferred function.
func recoverRequest(err *error) {
	if v := recover(); v != nil {
		*err = fatalFromPanic(v)
	}
}
