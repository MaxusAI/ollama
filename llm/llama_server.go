// llama_server.go wraps the llama-server binary as a subprocess
//
// Ollama uses two chat paths with llama-server. Models with explicit Ollama
// renderers/parsers, Harmony handling, MLX, or an enabled Go TEMPLATE layer
// still render prompts in Go and call /completion. Other GGUF chat models use
// llama-server's chat_template handling through /v1/chat/completions.
//
// For structured output, a JSON schema is passed to llama-server via its
// json_schema field and the "json" format as a builtin grammar via the grammar
// field. A format that applies after a response's thinking is sent as a
// grammar built around the GBNF llama-server itself derives from the schema.
//
// llama-server auto-detects GPU layers (-ngl), thread count (-t), and flash
// attention (--flash-attn).
package llm

import (
	"bufio"
	"bytes"
	"container/list"
	"context"
	crand "crypto/rand"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"image/png"
	"io"
	"log/slog"
	"math"
	"math/rand"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"golang.org/x/image/webp"
	"golang.org/x/sync/semaphore"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/fs/gguf"
	"github.com/ollama/ollama/ml"
)

// grammarJSON is format "json"'s grammar on the GGUF path. It has the shape of
// llama.cpp's grammars/json.gbnf: whitespace follows "{", "[", ":", "," and
// every value, and nothing puts it before "}" or "]", so no two ws rules are
// ever adjacent and no run is longer than one ws allows. It differs from
// json.gbnf in two places, both kept from the grammar before: the root object
// ends at its "}" (no trailing whitespace, so the grammar completes there),
// and there is no whitespace between a key and its ":".
var grammarJSON = `
root   ::= object
value  ::= (object | array | string | number | "true" | "false" | "null") ws
object ::=
  "{" ws (
         string ":" ws value
    ("," ws string ":" ws value)*
  )? "}"
array  ::=
  "[" ws (
            value
    ("," ws value)*
  )? "]"
string ::=
  "\"" (
    [^"\\\x7F\x00-\x1F] |
    "\\" (["\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]) # escapes
  )* "\""
number ::= ("-"? ([0-9] | [1-9] [0-9]*)) ("." [0-9]+)? ([eE] [-+]? [0-9]+)?
# Optional space: by convention, applied in this grammar after literal chars when allowed.
# Bounded as llama.cpp bounds it for a JSON schema (json-schema-to-grammar's SPACE_RULE): nothing,
# one space, or one or two newlines and up to 20 spaces or tabs. Unbounded, a model that
# degenerates into whitespace runs to num_predict or to llama-server's 100-repeat abort.
ws ::= (" " | "\n"{1,2} [ \t]{0,20})?
`

// DefaultEmbeddingNumBatch is the default NumBatch used for embedding models
// when neither the model nor the request specifies num_batch.
const (
	DefaultEmbeddingNumBatch             = 2048
	openEndedGenerationContextMultiplier = 10
)

const (
	llamaArgFitTargetEnv = "LLAMA_ARG_FIT_TARGET"
	bytesPerMiB          = 1 << 20

	// mmprojOffloadHeadroom leaves 1 GiB for backend buffers beyond projector weights.
	mmprojOffloadHeadroom = 1 << 30
)

// LlamaServerBatch resolves the batch size and extra memory allowance used
// when deciding whether to load a model alongside other models.
func LlamaServerBatch(f *gguf.Model, opts api.Options, completion bool) (int, uint64) {
	batch := opts.NumBatch
	// These decision heads read the whole prompt without a KV cache, so the
	// physical batch must hold the entire effective context.
	wholePrompt := f.KV().Uint("decision.block_count") > 0
	if wholePrompt {
		batch = opts.NumCtx
		if trainCtx := int(f.KV().ContextLength()); trainCtx > 0 {
			batch = min(batch, trainCtx)
		}
	}
	if !completion && !wholePrompt {
		return batch, 0
	}
	return batch, LlamaServerBatchMemory(batch)
}

// LlamaServerBatchMemory is the conservative extra memory allowance for a
// generation or whole-prompt decision batch above the default batch size.
func LlamaServerBatchMemory(batch int) uint64 {
	switch {
	case batch >= 2048:
		return 2 << 30
	case batch >= 1024:
		return 768 << 20
	default:
		return 0
	}
}

func boundedNumPredict(numPredict, numCtx int) int {
	if numCtx <= 0 {
		return numPredict
	}
	// Ollama's default num_predict=-1 means "generate until a stop condition".
	// llama-server still needs a finite request budget, so keep open-ended
	// generations bounded while allowing several full context windows.
	limit := openEndedGenerationContextMultiplier * numCtx
	if numPredict < 0 || numPredict > limit {
		return limit
	}
	return numPredict
}

// llamaServerRepeatLastN maps Ollama's repeat_last_n=-1 (the whole context)
// to the context size; llama-server rejects negative values.
func llamaServerRepeatLastN(repeatLastN, numCtx int) int {
	if repeatLastN < 0 {
		return numCtx
	}
	return repeatLastN
}

// llamaServerRunner wraps an upstream llama-server process and implements the LlamaServer interface.
// It communicates with llama-server over HTTP.
type llamaServerRunner struct {
	port    int
	cmd     *exec.Cmd
	done    chan struct{}
	doneErr error
	client  *http.Client
	// memoryMu guards memory estimates, layer counts, per-device maps, and
	// memoryParsingWriter state after the subprocess starts.
	memoryMu           sync.RWMutex
	memTotal           uint64 // logged buffers plus any projector estimate (bytes)
	memGPU             uint64 // logged GPU buffers plus any GPU projector estimate (bytes)
	memModelFileBacked uint64 // model weight bytes whose buffers mirror the on-disk file (mmap views + direct device copies); excludes repacked copies like CPU_REPACK
	memCPUMappedModel  uint64 // model weight bytes in mmap-backed CPU buffers (e.g. CPU_Mapped), parsed from llama-server logs
	memCPUProjector    uint64 // projector estimate when its loader uses the CPU backend
	memCPUDraft        uint64 // draft model and context buffers allocated on the CPU
	memCPUTargetExtras uint64 // target adapter, state, and auxiliary buffers allocated on the CPU
	gpuLayers          uint64 // model layers loaded on GPU, parsed from llama-server logs
	gpuLayerOverflow   int    // number of GPU-selected layers partially overflowed to CPU
	status             *StatusWriter
	options            api.Options
	modelPath          string
	// mediaMarker must match the LLAMA_MEDIA_MARKER value passed to llama-server.
	// llama.cpp randomizes this by default; Ollama renders stable [img-N] markers
	// and rewrites them before forwarding the request.
	mediaMarker string

	// Per-device VRAM tracking, populated from llama-server log parsing.
	// Keys are device names from llama-server output (e.g., "CUDA0", "ROCm0", "MTL0").
	vramByDevice map[string]uint64

	// System-reported free VRAM per device at model load time, parsed from
	// "using device CUDA0 ... - 15221 MiB free" log lines. This reflects
	// real system state including external VRAM consumers (on platforms where
	// the GPU driver reports accurately). Keys match vramByDevice (e.g., "CUDA0").
	systemFreeAtLoad map[string]uint64

	// gpus is the list of GPU devices assigned to this runner at creation time,
	// used to map DeviceIDs to device names for VRAMByGPU lookups.
	gpus []ml.DeviceInfo

	// deviceLogNames maps GPUs to llama-server's log names. Filtered devices
	// are renumbered from zero: CUDA1 alone logs as CUDA0.
	deviceLogNames map[ml.DeviceID]string

	metadata      *gguf.Model
	totalLayers   uint64 // maximum offloadable model layers
	loadStart     time.Time
	loadActivity  atomic.Int64
	loadTracking  atomic.Bool
	rawEmbeddings bool
	splitDirs     []string

	sem *semaphore.Weighted

	launch                  llamaServerLaunchConfig
	output                  *memoryParsingWriter
	mmprojOffloadOOMRetried bool

	specialOnce sync.Once
	special     *specialTokens
}

type llamaServerLaunchConfig struct {
	modelPath            string
	modelArch            string
	visionArch           string
	draftType            string
	projectors           []string
	mmprojMemory         uint64
	modelLayers          uint64
	adapters             []string
	opts                 api.Options
	numParallel          int
	kvCacheType          string
	embedding            bool
	decision             bool
	config               LlamaServerConfig
	gpus                 []ml.DeviceInfo
	gpuLibs              []string
	extraEnvs            map[string]string
	forceNoMMProjOffload bool
	perLayerTableDevice  string
}

func newLlamaServerHTTPClient() *http.Client {
	return &http.Client{
		Transport: &http.Transport{
			DisableKeepAlives: true,
			Proxy:             nil,
		},
	}
}

var defaultLlamaServerHTTPClient = newLlamaServerHTTPClient()

func (s *llamaServerRunner) httpClient() *http.Client {
	if s.client != nil {
		return s.client
	}
	return defaultLlamaServerHTTPClient
}

func (s *llamaServerRunner) ModelPath() string {
	return s.modelPath
}

func (s *llamaServerRunner) Pid() int {
	if s.cmd != nil && s.cmd.Process != nil {
		return s.cmd.Process.Pid
	}
	return 0
}

func (s *llamaServerRunner) GetPort() int {
	return s.port
}

func (s *llamaServerRunner) HasExited() bool {
	return s.cmd != nil && s.cmd.ProcessState != nil && s.cmd.ProcessState.ExitCode() >= 0
}

func (s *llamaServerRunner) llamaServerMediaMarker() string {
	if s.mediaMarker != "" {
		return s.mediaMarker
	}
	return "<__media__>"
}

func newLlamaServerMediaMarker() string {
	var b [16]byte
	if _, err := crand.Read(b[:]); err == nil {
		return fmt.Sprintf("<__ollama_media_%x__>", b)
	}

	return fmt.Sprintf("<__ollama_media_%d_%d__>", time.Now().UnixNano(), rand.Int63())
}

func (s *llamaServerRunner) completionPrompt(prompt, leadingBOS string) string {
	if s.tokenizerAddsBOS() {
		if leadingBOS != "" && strings.HasPrefix(prompt, leadingBOS) {
			return strings.TrimPrefix(prompt, leadingBOS)
		}

		if strings.HasPrefix(prompt, "<bos>") {
			return strings.TrimPrefix(prompt, "<bos>")
		}
	}

	return prompt
}

func (s *llamaServerRunner) tokenizerAddsBOS() bool {
	if s.metadata == nil {
		return false
	}

	kv := s.metadata.KV()

	// llama.cpp forces add_bos on for Gemma4 at load time, even for GGUFs
	// whose tokenizer.ggml.add_bos_token metadata is explicitly false. Some
	// GGUFs omit tokenizer.ggml.pre and are still treated as Gemma4 from
	// tokenizer.ggml.model.
	if kv.String("tokenizer.ggml.pre") == "gemma4" || kv.String("tokenizer.ggml.model") == "gemma4" {
		return true
	}

	// Elsewhere an explicit add_bos_token wins; the lfm2 pre-tokenizer only
	// changes llama.cpp's default when the GGUF does not set it.
	if kv.Has("tokenizer.ggml.add_bos_token") {
		return kv.Bool("tokenizer.ggml.add_bos_token")
	}
	return kv.String("tokenizer.ggml.pre") == "lfm2"
}

func (s *llamaServerRunner) completionPromptForRequest(ctx context.Context, req CompletionRequest) (any, error) {
	text := s.completionPrompt(req.Prompt, req.LeadingBOS)
	var prompt any = text
	if len(req.Media) == 0 {
		segmented, err := s.segmentedPrompt(ctx, req.Prompt, req.Segments, len(req.Prompt)-len(text))
		if err != nil {
			return nil, err
		}
		if segmented != nil {
			prompt = segmented
		}
	}
	noShift := s.requestDisablesShift(req.Shift)
	if !noShift && (!req.Truncate || len(req.Media) > 0 || s.options.NumCtx <= 1 || len(text) < s.options.NumCtx) {
		return prompt, nil
	}

	tokens, err := s.tokenize(ctx, prompt, true)
	if err != nil {
		return nil, err
	}

	if noShift {
		req.Options.NumPredict, err = noShiftNumPredict(req.Options.NumPredict, s.options.NumCtx, len(tokens))
		return tokens, err
	}

	fullPromptLimit := s.options.NumCtx - 1
	if len(tokens) <= fullPromptLimit {
		return prompt, nil
	}

	if !s.launch.config.ContextShift || !req.Shift {
		return nil, api.StatusError{StatusCode: http.StatusBadRequest, ErrorMessage: promptTooLongMessage}
	}

	nKeep := req.Options.NumKeep
	if nKeep < 0 {
		nKeep = len(tokens)
	}
	if s.tokenizerAddsBOS() {
		nKeep++
	}
	nKeep = min(nKeep, fullPromptLimit)

	limit := contextShiftPromptLimit(s.options.NumCtx, nKeep)
	discard := len(tokens) - limit
	truncated := make([]int, 0, limit)
	truncated = append(truncated, tokens[:nKeep]...)
	truncated = append(truncated, tokens[nKeep+discard:]...)

	slog.Warn("truncating input prompt", "limit", limit, "prompt", len(tokens), "keep", nKeep, "new", len(truncated))
	return truncated, nil
}

// segmentedPrompt returns the prompt as llama-server's mixed list: markup as
// text, content as the token IDs of its plain text. skip is the number of
// leading bytes completionPrompt dropped. It returns nil if no segment is
// content or the segments don't join to full.
func (s *llamaServerRunner) segmentedPrompt(ctx context.Context, full string, segments []PromptSegment, skip int) ([]any, error) {
	if !slices.ContainsFunc(segments, func(seg PromptSegment) bool { return seg.Content || seg.Tokens != nil }) {
		return nil, nil
	}
	var joined strings.Builder
	for _, seg := range segments {
		joined.WriteString(seg.Text)
	}
	if joined.String() != full {
		slog.Warn("prompt segments do not match the prompt; tokenizing it whole")
		return nil, nil
	}
	// Message text that spells no special token tokenizes the same either way.
	hasTokens := slices.ContainsFunc(segments, func(seg PromptSegment) bool { return seg.Tokens != nil })
	if special := s.specials(); !hasTokens && special != nil && !special.overlapsContent(segments) {
		return nil, nil
	}
	cut := make([]PromptSegment, 0, len(segments))
	var texts []string
	// Given IDs that cover the leading BOS text already hold the BOS.
	givenBOS := false
	for _, seg := range segments {
		n := min(skip, len(seg.Text))
		if n > 0 && seg.Tokens != nil {
			if n != skip {
				slog.Warn("leading BOS falls in prompt token IDs; tokenizing the prompt whole")
				return nil, nil
			}
			givenBOS = true
		}
		skip -= n
		if seg.Text = seg.Text[n:]; seg.Text == "" && seg.Tokens == nil {
			continue
		}
		cut = append(cut, seg)
		if seg.Content && seg.Tokens == nil {
			texts = append(texts, seg.Text)
		}
	}
	ids, err := s.tokenizeTexts(ctx, texts)
	if err != nil {
		return nil, err
	}
	var prompt []any
	for _, seg := range cut {
		if seg.Tokens != nil {
			for _, id := range seg.Tokens {
				prompt = append(prompt, id)
			}
			continue
		}
		if !seg.Content {
			prompt = append(prompt, seg.Text)
			continue
		}
		for _, id := range ids[0] {
			prompt = append(prompt, id)
		}
		ids = ids[1:]
	}
	// llama-server adds BOS only to a prompt that starts with text.
	if len(prompt) > 0 && !givenBOS {
		if _, ok := prompt[0].(string); !ok {
			prompt = append([]any{""}, prompt...)
		}
	}
	return prompt, nil
}

// requestDisablesShift reports whether a shift:false request must be enforced
// here because the runner was launched with context shift. llama-server
// disables context shift whenever a projector is loaded, so those runners
// (and the media prompts only they accept) never need it.
func (s *llamaServerRunner) requestDisablesShift(shift bool) bool {
	return s.launch.config.ContextShift && len(s.launch.projectors) == 0 && !shift && s.options.NumCtx > 1
}

// noShiftNumPredict caps numPredict so generation stops when the context is
// full, before llama-server would shift.
func noShiftNumPredict(numPredict, numCtx, promptTokens int) (int, error) {
	remaining := numCtx - promptTokens
	if remaining <= 0 {
		return 0, api.StatusError{StatusCode: http.StatusBadRequest, ErrorMessage: promptTooLongMessage}
	}
	if numPredict < 0 || numPredict > remaining {
		return remaining, nil
	}
	return numPredict, nil
}

func contextShiftPromptLimit(numCtx, numKeep int) int {
	if numCtx <= 1 {
		return 0
	}

	numKeep = max(0, min(numKeep, numCtx-1))

	// Match the old runners' first context shift: preserve num_keep, then free
	// roughly half of the remaining context before generation needs the slot.
	return numCtx - max((numCtx-numKeep)/2, 1)
}

func (s *llamaServerRunner) ContextLength() int {
	return s.options.NumCtx
}

// FindLlamaServer locates the llama-server binary in lib/ollama/.
// There is a single binary that dynamically loads GPU backends at runtime.
func FindLlamaServer() (string, error) {
	path, candidates, err := findLlamaCppBinary("llama-server", defaultLlamaCppBinarySearch())
	if err != nil {
		return "", fmt.Errorf("llama-server binary not found (checked: %s). Run 'cmake -S llama/server --preset cpu && cmake --build --preset cpu' first", strings.Join(candidates, ", "))
	}
	return path, nil
}

// startLlamaServer spawns the upstream llama-server process with appropriate CLI flags.
func startLlamaServer(launch llamaServerLaunchConfig, out io.Writer) (cmd *exec.Cmd, port int, err error) {
	exe, err := FindLlamaServer()
	if err != nil {
		return nil, 0, err
	}

	// Allocate a port
	port = 0
	if a, err := net.ResolveTCPAddr("tcp", "localhost:0"); err == nil {
		var l *net.TCPListener
		if l, err = net.ListenTCP("tcp", a); err == nil {
			port = l.Addr().(*net.TCPAddr).Port
			l.Close()
		}
	}
	if port == 0 {
		slog.Debug("ResolveTCPAddr failed, using random port")
		port = rand.Intn(65535-49152) + 49152
	}

	// Build CLI flags — minimal set, let llama-server auto-detect the rest
	params := []string{
		"--model", launch.modelPath,
		"--port", strconv.Itoa(port),
		"--host", "127.0.0.1",
		"--no-webui",
		"--offline",
		"-c", strconv.Itoa(launch.opts.NumCtx * launch.numParallel),
	}
	// The questions of a decision request share their prompt only while they
	// run in parallel slots. Their prompts rarely repeat across requests, and
	// at trace verbosity llama-server logs its whole prompt cache after each one.
	if launch.decision {
		params = append(params, "-np", "16", "--kv-unified", "--cache-ram", "0")
	} else {
		params = append(params, "-np", strconv.Itoa(launch.numParallel))
	}
	params = appendLlamaServerLogArgs(params)
	params = appendJinjaArgs(params, launch.config)

	params = appendMMProjArgs(params, launch)
	params = appendDraftArgs(params, launch.draftType, launch.config.DraftModelPath, launch.opts)

	params = append(params, visionServerArgs(launch.visionArch, launch.opts)...)

	for _, adapter := range launch.adapters {
		slog.Warn("LoRA adapters are deprecated and will be removed in a future release", "adapter", adapter)
		params = append(params, "--lora", adapter)
	}

	params = appendLoadModeArgs(params, launch.opts, launch.gpus)
	params = appendPerLayerTableArgs(params, launch.perLayerTableDevice)

	// KV cache type
	if launch.kvCacheType != "" {
		ctk, ctv := kvCacheFlagValues(launch.kvCacheType)
		params = append(params, "--cache-type-k", ctk, "--cache-type-v", ctv)
	}

	params = appendFlashAttentionArgs(params, launch.gpus)

	params = appendBatchArgs(params, launch.opts, launch.embedding, launch.numParallel)

	params = appendPromptCacheArgs(params, launch.opts)

	// GPU layer offloading — only pass if user explicitly set it (non-default).
	// Default behavior: let llama-server auto-detect via -ngl auto.
	if launch.opts.NumGPU > 0 {
		params = append(params, "-ngl", strconv.Itoa(launch.opts.NumGPU))
	} else if launch.opts.NumGPU == 0 {
		// Explicit 0 means CPU only
		params = append(params, "-ngl", "0")
	}
	// NumGPU == -1 (default): don't pass -ngl, let llama-server auto-detect

	// Thread count — only pass if user explicitly set it.
	// Default behavior: let llama-server auto-detect.
	if launch.opts.NumThread > 0 {
		params = append(params, "-t", strconv.Itoa(launch.opts.NumThread))
	}

	params = appendMainGPUArgs(params, launch.opts)

	params = appendContextShiftArgs(params, launch.opts, launch.config.ContextShift)

	// Set up library paths for GPU backend discovery
	cmd = exec.Command(exe, params...)

	if out != nil {
		// os/exec serializes Write calls when stdout and stderr share a writer.
		cmd.Stdout = out
		cmd.Stderr = out
	}
	cmd.SysProcAttr = LlamaServerSysProcAttr
	SetupLlamaServerCommandEnv(cmd, exe, launch.gpuLibs, launch.extraEnvsForStart())

	slog.Info("starting llama-server", "cmd", cmd)
	slog.Debug("subprocess", "", filteredEnv(cmd.Env))

	if err = cmd.Start(); err != nil {
		return nil, 0, err
	}

	if err = AddRunnerToJob(cmd.Process.Pid); err != nil {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		return nil, 0, fmt.Errorf("assign llama-server to runner job: %w", err)
	}
	return cmd, port, nil
}

// SetupLlamaServerCommandEnv configures the environment for a llama-server
// subprocess so discovery and real model runners use the same library search
// paths and GPU backend selection.
func SetupLlamaServerCommandEnv(cmd *exec.Cmd, exe string, gpuLibs []string, extraEnvs map[string]string) {
	cmd.Env = os.Environ()

	envUpdates := make(map[string]string, len(extraEnvs)+2)
	for k, v := range extraEnvs {
		envUpdates[k] = v
	}

	libraryPaths := llamaServerLibraryPaths(exe, gpuLibs, envUpdates)
	pathEnv := llamaServerLibraryPathEnv()
	envUpdates[pathEnv] = strings.Join(libraryPaths, string(filepath.ListSeparator))

	applied := make(map[string]bool, len(envUpdates))
	for i := range cmd.Env {
		key, _, ok := strings.Cut(cmd.Env[i], "=")
		if !ok {
			continue
		}
		for updateKey, updateVal := range envUpdates {
			if strings.EqualFold(key, updateKey) {
				cmd.Env[i] = updateKey + "=" + updateVal
				applied[updateKey] = true
			}
		}
	}
	for key, val := range envUpdates {
		if !applied[key] {
			cmd.Env = append(cmd.Env, key+"="+val)
		}
	}
}

func llamaServerLibraryPathEnv() string {
	switch runtime.GOOS {
	case "windows":
		return "PATH"
	case "darwin":
		return "DYLD_LIBRARY_PATH"
	default:
		return "LD_LIBRARY_PATH"
	}
}

func llamaServerLibraryPaths(exe string, gpuLibs []string, envUpdates map[string]string) []string {
	llamaDir := filepath.Dir(exe)
	seen := map[string]bool{}
	var libraryPaths []string
	addPath := func(path string) {
		if path == "" || seen[path] {
			return
		}
		seen[path] = true
		libraryPaths = append(libraryPaths, path)
	}

	// Library path ordering:
	// 1. llama-server's own directory — ggml-base, ggml-cpu, libllama
	// 2. GPU variant directories — cublas, cudart, backend DLL/.so
	// 3. User/system library path
	addPath(llamaDir)
	for _, dir := range gpuLibs {
		if dir == ml.LibOllamaPath || dir == llamaDir {
			continue
		}
		if envUpdates["GGML_BACKEND_PATH"] == "" {
			if backend := findLlamaServerGPUBackend(dir); backend != "" {
				envUpdates["GGML_BACKEND_PATH"] = backend
			}
		}
		addPath(dir)
	}
	if libraryPath, ok := os.LookupEnv(llamaServerLibraryPathEnv()); ok {
		for _, dir := range filepath.SplitList(libraryPath) {
			addPath(dir)
		}
	}
	return adjustPlatformLibraryPaths(libraryPaths, gpuLibs)
}

func findLlamaServerGPUBackend(dir string) string {
	patterns := []string{
		"libggml-*.so*",
		"libggml-*.dylib",
		"libggml-*.dll",
		"ggml-*.dll",
	}
	var candidates []string
	for _, pattern := range patterns {
		matches, _ := filepath.Glob(filepath.Join(dir, pattern))
		candidates = append(candidates, matches...)
	}
	slices.Sort(candidates)

	for _, match := range candidates {
		if isLlamaServerGPUBackend(match) {
			return match
		}
	}
	return ""
}

func isLlamaServerGPUBackend(path string) bool {
	name := strings.ToLower(filepath.Base(path))
	for _, prefix := range []string{
		"libggml-base",
		"ggml-base",
		"libggml-cpu",
		"ggml-cpu",
	} {
		if strings.HasPrefix(name, prefix) {
			return false
		}
	}
	return true
}

func embeddingBatchSize(opts api.Options, numParallel int) int {
	batchSize := opts.NumBatch
	if batchSize <= 0 {
		return 0
	}
	if opts.NumCtx > 0 {
		batchSize = min(batchSize, opts.NumCtx*max(numParallel, 1))
	}
	return batchSize
}

func appendLlamaServerLogArgs(params []string) []string {
	// Keep startup memory/offload lines visible for scheduler accounting.
	return append(params,
		"--log-verbosity", "4",
		"--no-log-prefix",
		"--no-log-timestamps",
	)
}

// appendPromptCacheArgs sizes llama-server's host-RAM prompt cache from the
// prompt_cache_ram option. Without it, it passes nothing, so llama.cpp's default
// (8192 MiB) applies, as upstream.
func appendPromptCacheArgs(params []string, opts api.Options) []string {
	if mib, ok := resolvePromptCacheRAM(opts.PromptCacheRAM); ok {
		return append(params, "--cache-ram", strconv.Itoa(mib))
	}
	return params
}

// resolvePromptCacheRAM is the --cache-ram a launch passes, from the per-model or
// per-request option, and false when there is none to pass. An option below -1 is
// ignored with a warning, so llama.cpp's default applies and a Modelfile typo
// cannot make the model unloadable (as resolveKVCacheType does).
func resolvePromptCacheRAM(opt *int) (int, bool) {
	if opt == nil {
		return 0, false
	}
	if *opt < -1 {
		slog.Warn("ignoring invalid prompt_cache_ram option, using llama.cpp's default", "prompt_cache_ram", *opt)
		return 0, false
	}
	return *opt, true
}

// NormalizePromptCacheRAM rewrites r's prompt-cache size in place to the value a
// launch would pass, or nil when it would pass none. The scheduler compares what
// a runner would be started with: an invalid option launches the same
// llama-server as an unset one, and must not reload the model.
func NormalizePromptCacheRAM(r *api.Runner) {
	if mib, ok := resolvePromptCacheRAM(r.PromptCacheRAM); ok {
		r.PromptCacheRAM = &mib
	} else {
		r.PromptCacheRAM = nil
	}
}

func appendBatchArgs(params []string, opts api.Options, embedding bool, numParallel int) []string {
	if embedding {
		params = append(params, "--embedding")
		if batchSize := embeddingBatchSize(opts, numParallel); batchSize > 0 {
			params = append(params, "-b", strconv.Itoa(batchSize), "-ub", strconv.Itoa(batchSize))
		}
		return params
	}

	if opts.NumBatch > 0 {
		params = append(params, "-b", strconv.Itoa(opts.NumBatch), "-ub", strconv.Itoa(opts.NumBatch))
	}
	return params
}

// LlamaServerFlashAttention resolves the flash-attention mode passed to llama-server.
func LlamaServerFlashAttention(gpus []ml.DeviceInfo) ml.FlashAttentionType {
	enabled := envconfig.FlashAttention(false)
	userSet := enabled == envconfig.FlashAttention(true)
	if userSet {
		if enabled {
			return ml.FlashAttentionEnabled
		}
		return ml.FlashAttentionDisabled
	}

	if !ml.FlashAttentionSupported(gpus) {
		return ml.FlashAttentionDisabled
	}
	return ml.FlashAttentionAuto
}

// kvCacheFlagValues maps a resolved kv cache type onto llama-server's two
// independent flags: a plain type applies to both K and V, a "K/V" pair
// (e.g. "q8_0/f16") sets them separately.
func kvCacheFlagValues(kvct string) (ctk, ctv string) {
	if k, v, ok := strings.Cut(kvct, "/"); ok {
		return k, v
	}
	return kvct, kvct
}

func appendFlashAttentionArgs(params []string, gpus []ml.DeviceInfo) []string {
	switch LlamaServerFlashAttention(gpus) {
	case ml.FlashAttentionEnabled:
		return append(params, "--flash-attn", "on")
	case ml.FlashAttentionDisabled:
		return append(params, "--flash-attn", "off")
	default:
		return append(params, "--flash-attn", "auto")
	}
}

// appendLoadModeArgs selects llama-server's single model loading mode. Integrated
// GPUs share memory with the CPU: Linux CUDA/ROCm use direct I/O to skip the page
// cache, Windows CUDA/ROCm skip the pinned host buffer, and Vulkan uses mmap
// because non-mmap loads place CPU-resident tensors in a host buffer drawn from
// the same device budget as the weights.
//
// MaxusAI fork: OLLAMA_IGPU_DIRECT_IO=0 skips the forced direct I/O on Linux,
// leaving the mmap preference below and llama.cpp's own "auto" mode in charge.
// Default on.
func appendLoadModeArgs(params []string, opts api.Options, gpus []ml.DeviceInfo) []string {
	for _, g := range gpus {
		if !g.Integrated {
			continue
		}
		if strings.EqualFold(g.Library, "Vulkan") {
			return append(params, "--load-mode", "mmap")
		}
		if strings.EqualFold(g.Library, "CUDA") || strings.EqualFold(g.Library, "ROCm") {
			if runtime.GOOS == "linux" && envconfig.IntegratedGPUDirectIO(true) {
				return append(params, "--load-mode", "dio")
			}
			// On Windows an iGPU's device buffers and pinned host buffers
			// (cudaMallocHost/hipHostMalloc) both come out of the same WDDM
			// shared-memory budget (about half of system RAM). llama-server
			// disables mmap for iGPUs and places CPU-side weights in pinned
			// host memory, which --fit does not count, so a partially
			// offloaded model overflows the budget and the KV cache or
			// compute buffer allocation fails ("unable to allocate ROCm0
			// buffer"). Keep CPU-side weights in ordinary pageable memory.
			if runtime.GOOS == "windows" {
				params = append(params, "--no-host")
			}
			break
		}
	}

	if opts.UseMMap != nil && !*opts.UseMMap {
		return append(params, "--load-mode", "none")
	}

	return params
}

func appendMainGPUArgs(params []string, opts api.Options) []string {
	if opts.MainGPU == nil {
		return params
	}

	return append(params, "--split-mode", "none", "--main-gpu", strconv.Itoa(*opts.MainGPU))
}

func appendMMProjArgs(params []string, launch llamaServerLaunchConfig) []string {
	if len(launch.projectors) == 0 {
		return params
	}

	params = append(params, "--mmproj", launch.projectors[0])
	if disable, reason := launch.mmprojOffloadDisabled(); disable {
		slog.Info("disabling multimodal projector offload", "reason", reason, "model", launch.modelPath, "projector", launch.projectors[0])
		params = append(params, "--no-mmproj-offload")
	}

	return params
}

func (launch llamaServerLaunchConfig) mmprojOffloadDisabled() (bool, string) {
	if launch.requiresMMProjGPUOffload() {
		return false, ""
	}
	if launch.forceNoMMProjOffload {
		return true, "startup-oom-retry"
	}
	return shouldDisableMMProjOffload(launch.opts, launch.gpus, launch.modelLayers, launch.mmprojMemory)
}

func (launch llamaServerLaunchConfig) requiresMMProjGPUOffload() bool {
	// Gemma3n's MobileNetV5 projector silently produces corrupted image
	// embeddings when it runs on the CPU backend, so keep it on the GPU
	// whenever one is in play.
	return launch.modelArch == "gemma3n" && launch.opts.NumGPU != 0 && len(launch.gpus) > 0
}

func shouldDisableMMProjOffload(opts api.Options, gpus []ml.DeviceInfo, modelLayers, mmprojMemory uint64) (bool, string) {
	if opts.NumGPU == 0 {
		return true, "cpu-only"
	}
	if opts.NumGPU > 0 && modelLayers > 0 && uint64(opts.NumGPU) < modelLayers {
		return true, "partial-text-offload"
	}

	requiredMemory := mmprojMemory + mmprojOffloadHeadroom

	for _, gpu := range gpus {
		memory := gpu.FreeMemory
		if memory == 0 || (gpu.TotalMemory > 0 && gpu.TotalMemory < memory) {
			memory = gpu.TotalMemory
		}
		if memory > 0 && memory < requiredMemory {
			return true, "limited-vram"
		}
	}

	return false, ""
}

func (launch llamaServerLaunchConfig) extraEnvsForStart() map[string]string {
	pad, ok := launch.mmprojFitTargetMiB()
	if !ok {
		return launch.extraEnvs
	}

	if existing, ok := launch.extraEnvs[llamaArgFitTargetEnv]; ok {
		existingTarget, err := strconv.ParseUint(existing, 10, 64)
		if err != nil {
			slog.Warn("invalid llama-server fit target", "env", llamaArgFitTargetEnv, "value", existing, "error", err)
			return launch.extraEnvs
		}

		envs := cloneStringMap(launch.extraEnvs)
		envs[llamaArgFitTargetEnv] = strconv.FormatUint(existingTarget+pad, 10)
		return envs
	}

	if _, ok := os.LookupEnv(llamaArgFitTargetEnv); ok {
		// Preserve an inherited user override. SetupLlamaServerCommandEnv
		// will pass it through unless extraEnvs overrides it.
		return launch.extraEnvs
	}

	envs := cloneStringMap(launch.extraEnvs)
	envs[llamaArgFitTargetEnv] = strconv.FormatUint(pad, 10)
	return envs
}

func (launch llamaServerLaunchConfig) mmprojFitTargetMiB() (uint64, bool) {
	if len(launch.projectors) == 0 || launch.mmprojMemory == 0 {
		return 0, false
	}
	if disable, _ := launch.mmprojOffloadDisabled(); disable {
		return 0, false
	}

	requiredMemory := launch.mmprojMemory + mmprojOffloadHeadroom
	return (requiredMemory + bytesPerMiB - 1) / bytesPerMiB, true
}

// mmprojMemoryRequirement is a stopgap until fit accounts for mmproj memory directly.
func mmprojMemoryRequirement(modelPath string, f *gguf.Model, projectors []string) (uint64, error) {
	if len(projectors) == 0 {
		return 0, nil
	}

	if projectors[0] == modelPath {
		if f == nil {
			return 0, errors.New("read inline mmproj metadata: missing model metadata")
		}
		size := f.Tensors().Size("v.", "mm.", "a.")
		if size == 0 {
			return 0, errors.New("read inline mmproj metadata: no projector tensors found")
		}
		return size, nil
	}

	projector, err := LoadModel(projectors[0], 1024)
	if err != nil {
		return 0, fmt.Errorf("read mmproj metadata %q: %w", projectors[0], err)
	}
	size := projector.Tensors().Size()
	if size == 0 {
		return 0, fmt.Errorf("read mmproj metadata %q: no projector tensors found", projectors[0])
	}
	return size, nil
}

func appendJinjaArgs(params []string, config LlamaServerConfig) []string {
	if config.DisableJinja {
		// Go-rendered chat paths send already-rendered prompts through completion
		// endpoints. Override any GGUF chat template so llama-server startup
		// does not parse an unused model template. llama-server still requires a
		// template name, so chatml is a startup-only placeholder and must not be
		// used for request routing.
		return append(params, "--no-jinja", "--chat-template", "chatml")
	}

	return params
}

func appendContextShiftArgs(params []string, opts api.Options, enabled bool) []string {
	if !enabled {
		return params
	}

	params = append(params, "--context-shift")
	if opts.NumKeep > 0 {
		params = append(params, "--keep", strconv.Itoa(opts.NumKeep))
	}

	return params
}

const (
	draftTypeMTP    = "draft-mtp"
	draftTypeEagle3 = "draft-eagle3"
)

func appendDraftArgs(params []string, draftType, draftModelPath string, opts api.Options) []string {
	if draftType == "" && draftModelPath == "" {
		return params
	}
	if opts.DraftNumPredict <= 0 {
		return params
	}

	if draftType != "" {
		params = append(params, "--spec-type", draftType)
	}
	params = append(params, "--spec-draft-n-max", strconv.Itoa(opts.DraftNumPredict))
	if draftType == draftTypeMTP {
		params = append(params, "--spec-draft-backend-sampling")
	}
	if draftModelPath != "" {
		params = append(params, "--spec-draft-model", draftModelPath)
	}
	return params
}

func externalDraftType(path string, shards ...string) (string, error) {
	f, err := LoadModel(path, 1, shards...)
	if err != nil {
		return "", fmt.Errorf("load draft model metadata: %w", err)
	}
	if hasMTPDraft(f) {
		return draftTypeMTP, nil
	}
	if f.KV().Architecture() == "eagle3" {
		return draftTypeEagle3, nil
	}
	return "", nil
}

func hasMTPDraft(f *gguf.Model) bool {
	if f.KV().Uint("nextn_predict_layers") > 0 {
		return true
	}
	return hasLegacyQwenMTPDraft(f.KV().Architecture(), f.Tensors().Items("mtp."))
}

func hasLegacyQwenMTPDraft(arch string, tensors []gguf.TensorInfo) bool {
	switch arch {
	case "qwen35", "qwen35moe":
		return len(tensors) > 0
	default:
		return false
	}
}

// Older Ollama-format GGUFs store vision tensors (v.*, mm.*) inline in
// the main model file rather than in a separate projector layer. When
// the arch has a llama/compat clip handler, we can point --mmproj at
// the same file and the in-process shim translates the two views.
//
// If we auto-enable --mmproj for an arch whose clip handler doesn't
// exist yet, upstream's clip loader sees un-translated Ollama tensors
// and aborts model load. So gate on an explicit allowlist that mirrors
// the compat layer's clip-side coverage in llama/compat/.
var compatClipArches = map[string]bool{
	"gemma3":          true,
	"gemma4":          true,
	"qwen35":          true,
	"qwen35moe":       true,
	"qwen25vl":        true,
	"qwen3vl":         true,
	"qwen3vlmoe":      true,
	"mistral3":        true,
	"deepseekocr":     true,
	"glmocr":          true,
	"llama4":          true,
	"nemotron_h_omni": true,
	// Add entries as llama/compat grows clip handlers.
}

// InlineVisionArch reports whether modelArch is one of the Ollama-format
// architectures whose vision tensors may live inline in the main GGUF blob
// with no projector layer at all — the arches NewLlamaServerRunner
// self-references as --mmproj via the llama/compat clip shim. Callers that
// gate image handling on ProjectorPaths must also consider these arches.
func InlineVisionArch(modelArch string) bool {
	return compatClipArches[modelArch]
}

// NewLlamaServerRunner creates a new llama-server runner that wraps the upstream llama-server binary.
func NewLlamaServerRunner(
	gpus []ml.DeviceInfo,
	modelPath string,
	f *gguf.Model,
	adapters, projectors []string,
	opts api.Options,
	numParallel int,
	kvCacheType string,
	config LlamaServerConfig,
) (LlamaServer, error) {
	// Check if this is an embedding model
	arch := f.KV().Architecture()
	isEmbedding := f.KV().Has("pooling_type")
	decisionType := f.KV().String("decision.type")

	if len(projectors) == 0 &&
		len(f.Tensors().Items("v.")) > 0 &&
		compatClipArches[arch] {
		projectors = []string{modelPath}
	}
	mmprojMemory, err := mmprojMemoryRequirement(modelPath, f, projectors)
	if err != nil {
		return nil, err
	}
	if config.DraftModelPath == "" && hasMTPDraft(f) {
		config.EnableMTP = true
	}

	draftType := ""
	if config.EnableMTP {
		draftType = draftTypeMTP
	}
	if config.DraftModelPath != "" {
		draftType, err = externalDraftType(config.DraftModelPath, config.DraftModelShardPaths...)
		if err != nil {
			return nil, err
		}
	}
	splitModel, err := materializeSplitModels(f.Files(), projectors, config)
	if err != nil {
		return nil, err
	}
	config.DraftModelPath = splitModel.draftModelPath

	gpuLibs := ml.LibraryPaths(gpus)
	status := NewStatusWriter(os.Stderr)

	// memWriter wraps the status writer and parses buffer size lines from llama-server logs
	memWriter := &memoryParsingWriter{inner: status}

	mediaMarker := newLlamaServerMediaMarker()
	extraEnvs := ml.GetDevicesEnv(gpus)
	serverEnvs := make(map[string]string, len(extraEnvs)+1)
	for k, v := range extraEnvs {
		serverEnvs[k] = v
	}
	serverEnvs["LLAMA_MEDIA_MARKER"] = mediaMarker
	applyArchServerEnvs(serverEnvs, arch)

	launch := llamaServerLaunchConfig{
		modelPath:    splitModel.modelPath,
		modelArch:    arch,
		visionArch:   VisionBudgetArch(arch, externalProjectorType(modelPath, projectors)),
		draftType:    draftType,
		projectors:   slices.Clone(splitModel.projectors),
		mmprojMemory: mmprojMemory,
		modelLayers:  f.KV().BlockCount() + 1,
		adapters:     slices.Clone(adapters),
		opts:         opts,
		numParallel:  numParallel,
		kvCacheType:  kvCacheType,
		embedding:    isEmbedding,
		decision:     decisionType != "",
		config:       config,
		gpus:         slices.Clone(gpus),
		gpuLibs:      slices.Clone(gpuLibs),
		extraEnvs:    cloneStringMap(serverEnvs),
	}
	deviceLogNames := runnerDeviceLogNames(gpus, extraEnvs)
	launch.perLayerTableDevice = perLayerTableDevice(config, gpus, deviceLogNames)

	s := &llamaServerRunner{
		client:           newLlamaServerHTTPClient(),
		status:           status,
		options:          opts,
		modelPath:        modelPath,
		splitDirs:        splitModel.dirs,
		mediaMarker:      mediaMarker,
		vramByDevice:     make(map[string]uint64),
		systemFreeAtLoad: make(map[string]uint64),
		gpus:             gpus,
		deviceLogNames:   deviceLogNames,
		metadata:         f,
		totalLayers:      f.KV().BlockCount() + 1,
		rawEmbeddings:    legacyEmbeddingsWereRaw(f.KV()),
		sem:              semaphore.NewWeighted(int64(numParallel)),
		launch:           launch,
		output:           memWriter,
	}
	// Point the memory parsing writer at this runner so values are updated as logs stream in
	memWriter.runner = s

	if err := s.startProcess(); err != nil {
		_ = s.removeSplitDirs()
		msg := s.lastErrMsg()
		return nil, fmt.Errorf("error starting llama-server: %v %s", err, msg)
	}

	return s, nil
}

func cloneStringMap(src map[string]string) map[string]string {
	dst := make(map[string]string, len(src))
	for k, v := range src {
		dst[k] = v
	}
	return dst
}

func legacyEmbeddingsWereRaw(kv *gguf.Metadata) bool {
	arch := kv.Architecture()
	if !kv.Has("pooling_type") {
		return false
	}

	// Legacy /api/embeddings returned runner output, so preserve only old raw embed paths.
	switch arch {
	case "bert":
		if kv.String("tokenizer.ggml.model", "bert") != "bert" {
			return true
		}
		return !kv.Bool("normalize_embeddings", true)
	case "nomic-bert", "nomic-bert-moe":
		return !kv.Bool("normalize_embeddings", false)
	case "gemma3", "gemma-embedding", "qwen3":
		return false
	default:
		return false
	}
}

func (s *llamaServerRunner) startProcess() error {
	cmd, port, err := startLlamaServer(s.launch, s.output)
	if err != nil {
		return err
	}

	s.cmd = cmd
	s.port = port
	s.done = make(chan struct{})
	s.doneErr = nil
	s.loadStart = time.Now()
	s.startLoadTracking(s.loadStart)

	// Reap subprocess when it exits.
	go func(cmd *exec.Cmd, done chan struct{}) {
		err := cmd.Wait()
		s.doneErr = err
		if msg := s.lastErrMsg(); err != nil && msg != "" {
			slog.Error("llama-server terminated", "error", err, "exit", ExitStatusFromError(err))
			s.doneErr = errors.New(msg)
		}
		close(done)
	}(s.cmd, s.done)

	return nil
}

// ggmlCublasComputeTypeEnv is stock ggml's process-wide cuBLAS compute-type
// override (ggml-cuda.cu, honored at pin b10488 for CUDA and HIP). Without
// it, f16-weight mul_mats run with compute_type = src0->type, i.e. fp16
// accumulation.
const ggmlCublasComputeTypeEnv = "GGML_CUDA_CUBLAS_COMPUTE_TYPE"

// applyArchServerEnvs adds per-architecture environment overrides for the
// llama-server subprocess. Each runner serves one model, so a process-wide
// ggml knob is effectively model-scoped here.
//
// qwen2vl, qwen25vl: the mtmd/clip vision tower/merger runs its f16-weight
// matmuls as fp16-accumulate cuBLAS GEMMs on CUDA/HIP, and the partial sums
// overflow on specific images — qwen2.5vl:3b returns '?'x31 garbage and
// poisons the runner slot — while the CPU backend always accumulates in fp32
// and serves the same image correctly. Forcing f32 compute keeps every cuBLAS
// GEMM in fp32 accumulation, matching CPU numerics. Text-side cost is
// negligible for quantized tags (MMQ/MMVQ carry the quantized matmuls and the
// f16 decode vector kernels already accumulate in fp32); -fp16 text tags pay
// an fp32-GEMM prefill cost. Diagnosis:
// docs/maxusai/qwen25vl-3b-poison-image-garbage-decode.md (PR #214); knob
// details: docs/maxusai/qwen25vl-cublas-f32-env.md.
//
// Both spellings are listed because general.architecture records who
// converted the file, not which model it holds. llama.cpp's converter
// registers Qwen2VLForConditionalGeneration, Qwen2_5_VLForConditionalGeneration
// and Qwen2_5OmniModel on one Qwen2VLModel whose model_arch is
// MODEL_ARCH.QWEN2VL, so every self-converted file in that family reads
// "qwen2vl"; Ollama's registry conversion of Qwen2.5-VL reads "qwen25vl".
// Keying on "qwen25vl" alone therefore left self-converted Qwen2.5-VL on
// stock fp16 accumulation, which is the exposure PR #214 exists to close.
// Read off a local conversion of allenai/olmOCR-2-7B-1025: its GGUF says
// general.architecture = "qwen2vl" while its mmproj says
// clip.projector_type = "qwen2.5vl_merger". Community
// richardyoung/olmocr2:7b-q8 is reported the same.
//
// This supersedes the earlier "qwen2vl stays stock" choice, which read the
// string as denoting Qwen2-VL and rested on that model having no measured
// trigger. The string cannot carry that distinction, so genuine Qwen2-VL is
// gated too, deliberately: clip.cpp builds both through the same
// clip_graph_qwen2vl, so it is the same fp16-accumulate stage, and the
// diagnosis doc's correction is that trigger sets are per-graph and disjoint —
// an unprobed member of the class is unmeasured, not clean. The price is
// bounded and reversible (f32 vision-encode GEMMs, plus fp32 prefill on -fp16
// text tags; operators can set =f16 per deployment), against a failure mode
// that is garbage output and a poisoned slot. (Converter facts and the graph
// dispatch read at pin b10864: conversion/qwenvl.py, tools/mtmd/clip.cpp.)
//
// The arch switches below list both spellings too, but that is not why they
// are listed here: a token floor is right for either family, while this one
// changes numerics and had to be argued on the class above.
//
// An operator-set GGML_CUDA_CUBLAS_COMPUTE_TYPE always wins: without this
// guard SetupLlamaServerCommandEnv would overwrite the inherited value with
// ours, and =f16 is the documented way to reproduce stock behavior.
func applyArchServerEnvs(serverEnvs map[string]string, modelArch string) {
	switch modelArch {
	case "qwen2vl", "qwen25vl":
		if _, ok := os.LookupEnv(ggmlCublasComputeTypeEnv); !ok {
			serverEnvs[ggmlCublasComputeTypeEnv] = "f32"
		}
	}
}

// VisionBudgetArch returns the architecture whose image-token budget rules
// apply to a model, given its text architecture and the projector type of a
// separate projector file ("" when there is none, or when the vision tensors
// are inline).
//
// It differs from modelArch in one case. v0.40.2 converts a legacy
// nemotron_h_omni GGUF into a llamacpp child (compatmigrate/nemotron3.go): a
// text model with general.architecture nemotron_h_moe (or nemotron_h) and a
// separate clip projector of type nemotron_v2_vl. The payload's dynamic
// resolution keys on that projector type (llama/compat/002), so the budget
// flags stay live, but every switch here keyed on nemotron_h_omni and the
// converted child launched without them (MaxusAI/ollama#480). A text-only
// nemotron_h_moe has no projector and keeps its own architecture.
//
// nemotron_omni, the projector of Nemotron 3.5 Super and Bolt, sizes images with
// the same dyn_size preprocessor and 32 px grid, between the 256 and 3328 tokens
// its metadata declares. Since b13494 llama.cpp caps it at 2116 unless a custom
// max is passed, so it needs the flags too.
func VisionBudgetArch(modelArch, projectorType string) string {
	if modelArch == "nemotron_h" || modelArch == "nemotron_h_moe" {
		switch projectorType {
		case "nemotron_v2_vl", "nemotron_omni":
			return "nemotron_h_omni"
		}
	}
	return modelArch
}

// externalProjectorType reads clip.vision.projector_type from the first
// projector when it is a separate file. An inline projector (the model file
// itself) and an unreadable one both report "", which leaves VisionBudgetArch
// on the text architecture.
func externalProjectorType(modelPath string, projectors []string) string {
	if len(projectors) == 0 || projectors[0] == modelPath {
		return ""
	}
	projector, err := LoadModel(projectors[0], 1024)
	if err != nil {
		slog.Debug("read projector type", "projector", projectors[0], "error", err)
		return ""
	}
	return projector.KV().String("vision.projector_type")
}

func visionServerArgs(modelArch string, opts api.Options) []string {
	switch modelArch {
	case "qwen2vl", "qwen25vl", "qwen3vl", "qwen3vlmoe", "qwen35", "qwen35moe":
		// Upstream mtmd warns that Qwen-VL needs at least 1024 image tokens for
		// correct grounding/counting behavior; the GGUF metadata default is too low.
		//
		// qwen35/qwen35moe belong here too: llama/compat's handle_qwen35_like_clip()
		// sets clip.projector_type = "qwen3vl_merger", so they load as
		// PROJECTOR_TYPE_QWEN3VL — the same branch that calls
		// set_limit_image_tokens(8, 4096) and then logs the "requires at minimum 1024
		// image tokens" warning because 8*1024 px is far below its 1024-token
		// threshold. Without this they were the only vision arches in
		// compatClipArches that llama-server never heard the floor for.
		//
		// The ceiling is explicit since b13494: 489b7443e (llama.cpp #33377) caps
		// an image at 46*46 = 2116 tokens unless a custom max is passed, which
		// would shrink every image above ~1.66 Mpx (qwen2.5vl) or ~2.17 Mpx
		// (qwen3vl) and leave MaxImageTokens and ImageTokensForSize counting
		// tokens nobody sends. Each arch gets the ceiling it was served at
		// before b13494 (qwenVLImageMaxTokensFor): 16384 for qwen3vl and
		// qwen3vlmoe, 4096 for the others.
		return []string{
			"--image-min-tokens", strconv.Itoa(qwenVLImageMinTokens),
			"--image-max-tokens", strconv.Itoa(qwenVLImageMaxTokensFor(modelArch)),
		}
	case "qwen4exp":
		// The same default cap (2116 for its Qwen3-VL projector), restored to
		// the projector's own 4096. The floor is the one the MLX runner applies
		// to this model; llama.cpp's own is 8 tokens.
		return []string{
			"--image-min-tokens", strconv.Itoa(qwen4ImageMinTokens),
			"--image-max-tokens", strconv.Itoa(llamaCppImageMaxTokens),
		}
	case "glmocr", "muse-glimmer":
		// The same default cap (2116 for glmocr, 1024 for muse-glimmer),
		// restored to the projectors' own 4096. No floor: neither had one
		// before b13494.
		return []string{"--image-max-tokens", strconv.Itoa(llamaCppImageMaxTokens)}
	case "gemma4":
		// Gemma 4 vision (gemma4v projector) image-token budget. llama.cpp's
		// own defaults are set_limit_image_tokens(70, 1120) since b10864, and
		// (40, 280) before; we expose both bounds as api.Options so they can
		// be tuned per request (defaults in api.DefaultImageMin/MaxTokens,
		// ADR 0008). With the fork's 004-llama-cpp-gemma4-budget-fill.patch
		// the payload snaps max down to the supported ladder and fills to it,
		// and min is a no-op; the flags are still passed verbatim so an
		// unpatched payload degrades to the old behavior rather than failing.
		// These are Runner options, so changing them reloads the runner.
		minTok, maxTok := gemma4ImageTokenBudget(opts)
		return []string{
			"--image-min-tokens", strconv.Itoa(minTok),
			"--image-max-tokens", strconv.Itoa(maxTok),
		}
	case "nemotron_h_omni":
		// Nemotron 3 Nano Omni vision budget. Stock llama.cpp encodes every
		// image at a structural 256 tokens; the fork's
		// llama/compat/002-llama-cpp-nemotron-dynres.patch switches the
		// projector to native-aspect dynamic resolution with
		// set_limit_image_tokens(256, 3328), which makes these flags live. On
		// an unpatched payload llama-server parses them but the projector
		// never consumes them, so they are harmless there.
		minTok, maxTok := nemotronImageTokenBudget(opts)
		return []string{
			"--image-min-tokens", strconv.Itoa(minTok),
			"--image-max-tokens", strconv.Itoa(maxTok),
		}
	case "gemma-embedding2":
		// The reference processor resizes every image to its 280-token budget;
		// mtmd's Gemma 4 default keeps small images as small as 70 tokens.
		return []string{"--image-min-tokens", "280", "--image-max-tokens", "280"}
	default:
		return nil
	}
}

// gemma4ImageTokenBudget resolves the Gemma 4 vision image-token budget from
// opts, falling back to the defaults when unset (<= 0) and clamping min down to
// max — llama-server refuses to load when image_max_pixels < image_min_pixels.
func gemma4ImageTokenBudget(opts api.Options) (minTok, maxTok int) {
	minTok, maxTok = opts.ImageMinTokens, opts.ImageMaxTokens
	if minTok <= 0 {
		minTok = api.DefaultImageMinTokens
	}
	if maxTok <= 0 {
		maxTok = api.DefaultImageMaxTokens
	}
	if minTok > maxTok {
		minTok = maxTok
	}
	return minTok, maxTok
}

// Nemotron 3 Nano Omni's native visual-token budget: 1024…13312 pre-merge
// 16px patches per image = 256…3328 tokens after the 2×2 merge.
const (
	defaultNemotronImageMinTokens = 256
	defaultNemotronImageMaxTokens = 3328
)

// nemotronImageTokenBudget resolves the nemotron_h_omni image-token budget
// from opts. Unset arrives as 0 (server/routes.go zeroes a budget neither the
// request nor the Modelfile set), and <= 0 takes this arch's native bounds.
// Any explicit value is honoured -- gemma4's 70/1120 included, which before
// stood for "unset" here and could not be requested. A client that explicitly
// sends 256/3328 does not force a reload against an unset request:
// ResolvedImageTokenBudget normalizes both to the flags they launch before the
// scheduler compares them. Min is clamped down to max like gemma4's resolver.
func nemotronImageTokenBudget(opts api.Options) (minTok, maxTok int) {
	minTok, maxTok = opts.ImageMinTokens, opts.ImageMaxTokens
	if minTok <= 0 {
		minTok = defaultNemotronImageMinTokens
	}
	if maxTok <= 0 {
		maxTok = defaultNemotronImageMaxTokens
	}
	// 3328 is the model's trained ceiling (13312 pre-merge patches); raising
	// it buys nothing, and values >= 2,097,152 would overflow the int32 pixel
	// math in llama.cpp's set_limit_image_tokens.
	if maxTok > defaultNemotronImageMaxTokens {
		maxTok = defaultNemotronImageMaxTokens
	}
	if minTok > maxTok {
		minTok = maxTok
	}
	return minTok, maxTok
}

const (
	// imageMarkerTokens is the begin/end marker token pair mtmd wraps around
	// each image's embeddings; measured prompt_eval_count is the embedding
	// grid product plus this constant across the budgeted arches.
	imageMarkerTokens = 2

	// qwenVLImageMinTokens is the floor visionServerArgs always passes for
	// the qwen VL projector family via --image-min-tokens, overriding
	// llama.cpp's set_limit_image_tokens(8, 4096) default floor.
	qwenVLImageMinTokens = 1024

	// qwenVLImageMaxTokens is the ceiling of qwen2vl, qwen25vl, qwen35 and
	// qwen35moe: llama.cpp's set_limit_image_tokens(8, 4096) for their
	// projectors, passed as --image-max-tokens since b13494. Not tunable
	// through ImageMaxTokens.
	qwenVLImageMaxTokens = 4096

	// qwen3VLImageMaxTokens is the ceiling of qwen3vl and qwen3vlmoe.
	// llama/compat's handle_qwen3vl_clip copies the file's vision.longest_edge
	// into clip.vision.image_max_pixels and uses 16777216 when the key is
	// missing; 16777216 px over a 32×32 px token is 16384 tokens. That is the
	// default of Qwen3-VL's own preprocessor, and the value the served
	// qwen3-vl files declare, so a constant gives what those files ask for. A
	// file that declares a lower maximum is raised to it, because the flag
	// overrides the file. The served files got 16384 until b13494. At 4096, a
	// 3840×2160 image fell from 8160 tokens to 4080, and qwen3-vl:30b read 76
	// of 180 small codes on 4K pages against 124 at 16384
	// (tasks/upstream-sync-0.40.25.md, gfx1151).
	qwen3VLImageMaxTokens = 16384

	// qwen4ImageMinTokens is the floor visionServerArgs passes for qwen4exp:
	// visionMinPixels (65536 px, mlxrunner/model/qwen3_5/process_image.go) over a
	// 32×32 px token, so a small image is scaled up alike on both runtimes.
	qwen4ImageMinTokens = 64

	// llamaCppImageMaxTokens is the ceiling qwen4exp's, glmocr's and
	// muse-glimmer's projectors set with set_limit_image_tokens, before llama.cpp's default
	// cap lowers it.
	llamaCppImageMaxTokens = 4096

	// gemma3ImageTokens is gemma3's structural per-image cost: the fixed-size
	// preprocessor squashes every image to 896², giving (896/14)²/4² = 256
	// embeddings regardless of input size or opts.
	gemma3ImageTokens = 256

	// defaultImageTokensEstimate is the historical clip heuristic charged for
	// arches with no known budget.
	defaultImageTokensEstimate = 768
)

// qwenVLImageMaxTokensFor returns the --image-max-tokens ceiling of a qwen VL
// arch: qwen3VLImageMaxTokens for qwen3vl and qwen3vlmoe, whose files declare
// their own, and qwenVLImageMaxTokens for the rest of the family.
// visionServerArgs, MaxImageTokens and ImageTokensForSize all read it, so the
// flag and the Go-side token counts cannot drift apart.
func qwenVLImageMaxTokensFor(modelArch string) int {
	switch modelArch {
	case "qwen3vl", "qwen3vlmoe":
		return qwen3VLImageMaxTokens
	default:
		return qwenVLImageMaxTokens
	}
}

// MaxImageTokens returns a conservative worst-case estimate of the context
// cost of one image for modelArch, for the server-side truncation heuristics.
// It charges the ceiling the projector enforces (resolved from opts exactly as
// visionServerArgs resolves the flags it passes) plus the image begin/end
// markers, so a chat that passes the Go-side context-fit check cannot
// overflow llama-server. Actual cost is size-dependent and usually lower —
// use ImageTokensForSize when the image dimensions are known. On a payload
// without llama/compat/002-llama-cpp-nemotron-dynres.patch, nemotron_h_omni
// images cost a flat 256 and both functions deliberately over-charge.
func MaxImageTokens(modelArch string, opts api.Options) int {
	switch modelArch {
	case "qwen2vl", "qwen25vl", "qwen3vl", "qwen3vlmoe", "qwen35", "qwen35moe":
		return qwenVLImageMaxTokensFor(modelArch) + imageMarkerTokens
	case "gemma3":
		return gemma3ImageTokens + imageMarkerTokens
	case "gemma4":
		// The 004 budget-fill payload snaps the requested ceiling down to the
		// supported ladder, so the delivered maximum is the snapped value.
		_, maxTok := gemma4ImageTokenBudget(opts)
		return gemma4SnapBudget(maxTok) + imageMarkerTokens
	case "nemotron_h_omni":
		_, maxTok := nemotronImageTokenBudget(opts)
		return maxTok + imageMarkerTokens
	case "mistral3":
		// Pixtral charges the embedding grid (≤ 1024 by the token budget)
		// plus one [IMG_BREAK] per row except the last and a trailing
		// [IMG_END]; rows ≤ grid, so the worst case is a one-column strip:
		// 1024 grid + 1023 breaks + 1 end = 2 × the budget.
		return 2 * pixtralImageMaxTokens
	case "glmocr":
		return glmocrImageMaxTokens + imageMarkerTokens
	case "llama4":
		// Worst grid is 3×3 tiles plus the overview image, 144 each.
		return llama4TileTokens*(llama4MaxTilesPerSide*llama4MaxTilesPerSide+1) + imageMarkerTokens
	case "deepseekocr":
		// Worst fused-row layout is the 1×9 grid (9 single-tile rows), on
		// top of the global view and the single "\n" end marker.
		return deepseekocrGlobalViewTokens + deepseekocrMaxTiles*deepseekocrRowTokens(1) + 1
	default:
		return defaultImageTokensEstimate
	}
}

// Grid alignment (patch_size × n_merge pixels per token-grid cell) for the
// arches whose preprocessing ImageTokensForSize replicates.
const (
	qwen2VLImageAlign  = 28 // ViT patch 14 × spatial merge 2 (qwen2vl, qwen25vl)
	qwen3VLImageAlign  = 32 // ViT patch 16 × spatial merge 2 (qwen3vl family, incl. qwen35 via qwen3vl_merger)
	gemma4ImageAlign   = 48 // ViT patch 16 × pooling kernel 3
	nemotronImageAlign = 32 // ViT patch 16 × pixel-shuffle merge 2
)

// mistral3 loads as PROJECTOR_TYPE_PIXTRAL (llama/compat's
// handle_mistral3_clip), whose dyn_size preprocessor runs smart_resize under
// set_limit_image_tokens(8, 1024) on a patch 14 × spatial-merge 2 grid
// (Mistral Small 3.x GGUFs carry mistral3.vision.patch_size=14 and
// mistral3.spatial_merge_size=2). Unlike the other dyn_size arches, pixtral's
// clip_n_output_tokens adds one [IMG_BREAK] embedding per grid row except the
// last, and mtmd appends a lone [IMG_END] text token with no image-begin
// marker — so the per-image cost is grid + rows, not grid + 2.
const (
	pixtralImageAlign     = 28
	pixtralImageMinTokens = 8
	pixtralImageMaxTokens = 1024
)

// glmocr loads as PROJECTOR_TYPE_GLM4V (handle_glmocr_clip): dyn_size
// smart_resize under set_limit_image_tokens(8, 4096), patch 14 × merge 2
// (convert_glmocr.go defaults). Counted like the qwen family, but with the
// stock floor of 8 — visionServerArgs passes no --image-min-tokens for it.
const (
	glmocrImageAlign     = 28
	glmocrImageMinTokens = 8
	glmocrImageMaxTokens = 4096
)

// llama4 uses llava_uhd tiling over image_size² = 336² tiles: each tile (and
// the trailing 336² overview image) costs (336/14 patches)² / 2² pixel-shuffle
// = 144 embeddings, and the tile grid is chosen from the
// set_llava_uhd_res_candidates(3) list — (x·336, y·336) for x,y in 1..3 minus
// the 1×1 entry. At b10091 the MTMD_SLICE_TMPL_LLAMA4 separators are gone
// from mtmd.cpp's dispatch, so only the <|image_start|>/<|image_end|> pair
// wraps the embeddings.
const (
	llama4TileSize        = 336
	llama4TileTokens      = 144
	llama4MaxTilesPerSide = 3
)

// deepseekocr's geometry is hardcoded in clip.cpp's PROJECTOR_TYPE_DEEPSEEKOCR
// branch (patch 16, base 1024, tile 640, 2..9 tiles) and its preprocessor
// fuses each tile row into one image. The 1024² global view costs
// 16·(16+1)+1 = 273 embeddings (16² grid + one image-newline per row + view
// separator); a fused row of gridW tiles costs (10·gridW + 1)·10 (10 = 640 /
// (16 patch × 4 SAM downsample)). mtmd emits no image-begin marker and a
// single "\n" as the image-end text token.
const (
	deepseekocrTileSize         = 640
	deepseekocrGlobalViewTokens = 273
	deepseekocrMinTiles         = 2
	deepseekocrMaxTiles         = 9
	deepseekocrRowSideTokens    = 10
)

// ImageTokensForSize returns the exact context cost of one width×height image
// for modelArch — embedding grid or tile layout plus that arch's marker and
// separator text tokens — replicating the llama.cpp b10091 preprocessing. For
// the budgeted dyn_size arches the budget is resolved from opts exactly as
// visionServerArgs resolves the flags it passes, so the result matches what
// llama-server will charge. Returns ok=false for arches whose preprocessing
// is not replicated here (callers should fall back to MaxImageTokens) and for
// non-positive dimensions.
func ImageTokensForSize(modelArch string, opts api.Options, width, height int) (n int, ok bool) {
	if width <= 0 || height <= 0 {
		return 0, false
	}
	switch modelArch {
	case "qwen2vl", "qwen25vl":
		return smartResizeTokens(width, height, qwen2VLImageAlign, qwenVLImageMinTokens, qwenVLImageMaxTokens) + imageMarkerTokens, true
	case "qwen3vl", "qwen3vlmoe", "qwen35", "qwen35moe":
		return smartResizeTokens(width, height, qwen3VLImageAlign, qwenVLImageMinTokens, qwenVLImageMaxTokensFor(modelArch)) + imageMarkerTokens, true
	case "gemma4":
		// 004 budget-fill sizing: every image is scaled (up or down) to fill
		// the ladder-snapped ceiling; the min bound is a no-op.
		_, maxTok := gemma4ImageTokenBudget(opts)
		return budgetFillTokens(width, height, gemma4ImageAlign, maxTok) + imageMarkerTokens, true
	case "nemotron_h_omni":
		minTok, maxTok := nemotronImageTokenBudget(opts)
		return smartResizeTokens(width, height, nemotronImageAlign, minTok, maxTok) + imageMarkerTokens, true
	case "mistral3":
		cols, rows := smartResizeGrid(width, height, pixtralImageAlign, pixtralImageMinTokens, pixtralImageMaxTokens)
		// grid + (rows-1) [IMG_BREAK] embeddings + the [IMG_END] text token.
		return cols*rows + rows, true
	case "glmocr":
		return smartResizeTokens(width, height, glmocrImageAlign, glmocrImageMinTokens, glmocrImageMaxTokens) + imageMarkerTokens, true
	case "llama4":
		return llama4ImageTokens(width, height) + imageMarkerTokens, true
	case "deepseekocr":
		// Only the "\n" image-end text token; there is no begin marker.
		return deepseekocrImageTokens(width, height) + 1, true
	default:
		return 0, false
	}
}

// llama4ImageTokens replicates mtmd_image_preprocessor_llava_uhd for the
// llama4 projector: an image within one 336² tile costs just the overview
// image; anything larger picks a tile grid via llama4BestGrid and costs one
// tile per grid cell plus the trailing overview.
func llama4ImageTokens(width, height int) int {
	if width <= llama4TileSize && height <= llama4TileSize {
		return llama4TileTokens
	}
	gridW, gridH := llama4BestGrid(width, height)
	return llama4TileTokens * (gridW*gridH + 1)
}

// llama4BestGrid replicates select_best_resolution over the
// set_llava_uhd_res_candidates(3) list: candidates (x·336, y·336) for x,y in
// 1..3 minus 1×1, scanned in x-major order. The candidate with the highest
// effective resolution (aspect-fitted area, capped at the original area)
// wins; ties go to the least wasted candidate area, with the earliest
// candidate kept on exact ties, mirroring the C++ strict comparisons and
// float32 arithmetic.
func llama4BestGrid(width, height int) (gridW, gridH int) {
	bestEff, bestWaste := -1, 0
	for x := 1; x <= llama4MaxTilesPerSide; x++ {
		for y := 1; y <= llama4MaxTilesPerSide; y++ {
			if x == 1 && y == 1 {
				continue
			}
			cw, ch := x*llama4TileSize, y*llama4TileSize
			scale := min(float32(cw)/float32(width), float32(ch)/float32(height))
			eff := min(int(float32(width)*scale)*int(float32(height)*scale), width*height)
			waste := cw*ch - eff
			if eff > bestEff || (eff == bestEff && waste < bestWaste) {
				bestEff, bestWaste = eff, waste
				gridW, gridH = x, y
			}
		}
	}
	return gridW, gridH
}

// deepseekocrRowTokens is the embedding cost of one fused tile row: gridW
// tiles of 10×10 output cells concatenated side by side, plus one
// image-newline per output row.
func deepseekocrRowTokens(gridW int) int {
	return (deepseekocrRowSideTokens*gridW + 1) * deepseekocrRowSideTokens
}

// deepseekocrImageTokens replicates mtmd_image_preprocessor_deepseekocr: the
// padded 1024² global view is always charged, and images larger than one 640²
// tile in either dimension add gridH fused tile rows of gridW tiles each.
func deepseekocrImageTokens(width, height int) int {
	n := deepseekocrGlobalViewTokens
	if width > deepseekocrTileSize || height > deepseekocrTileSize {
		gridW, gridH := deepseekocrBestGrid(width, height)
		n += gridH * deepseekocrRowTokens(gridW)
	}
	return n
}

// deepseekocrBestGrid replicates find_closest_aspect_ratio over every grid
// with 2..9 tiles, generated in the C++ nesting order and sorted ascending by
// tile count: the grid whose aspect ratio is float32-closest to the image's
// wins, and on exact ties a later (larger) grid replaces the incumbent when
// the image area exceeds half that grid's pixel area. (The C++ sort is
// unstable for equal tile counts; a stable sort only diverges when two
// equal-area grids tie on aspect distance to float32 precision, which real
// image sizes do not hit.)
func deepseekocrBestGrid(width, height int) (gridW, gridH int) {
	type grid struct{ w, h int }
	var candidates []grid
	seen := make(map[grid]bool)
	for n := deepseekocrMinTiles; n <= deepseekocrMaxTiles; n++ {
		for w := 1; w <= n; w++ {
			for h := 1; h <= n; h++ {
				g := grid{w, h}
				if w*h < deepseekocrMinTiles || w*h > deepseekocrMaxTiles || seen[g] {
					continue
				}
				seen[g] = true
				candidates = append(candidates, g)
			}
		}
	}
	slices.SortStableFunc(candidates, func(a, b grid) int {
		return a.w*a.h - b.w*b.h
	})

	aspect := float32(width) / float32(height)
	area := float32(width) * float32(height)
	best := grid{1, 1}
	bestDiff := float32(math.MaxFloat32)
	for _, g := range candidates {
		diff := aspect - float32(g.w)/float32(g.h)
		if diff < 0 {
			diff = -diff
		}
		if diff < bestDiff {
			bestDiff = diff
			best = g
		} else if diff == bestDiff {
			target := float32(deepseekocrTileSize) * float32(deepseekocrTileSize) * float32(g.w*g.h)
			if area > 0.5*target {
				best = g
			}
		}
	}
	return best.w, best.h
}

// smartResizeTokens replicates img_tool::calc_size_preserved_ratio (the
// "smart_resize" in tools/mtmd/mtmd-image.cpp): the image is aspect-preserved
// resized so that minTokens ≤ pixels/align² ≤ maxTokens with both dimensions
// aligned to multiples of align, and the token count is the resulting grid
// product. Like the original, degenerate aspect ratios can exceed maxTokens:
// the per-dimension floor of one align unit is applied after the pixel budget.
func smartResizeTokens(width, height, align, minTokens, maxTokens int) int {
	cols, rows := smartResizeGrid(width, height, align, minTokens, maxTokens)
	return cols * rows
}

// smartResizeGrid is smartResizeTokens' underlying token grid, exposed as
// (cols, rows) for arches whose per-row separator tokens make the row count
// part of the cost (pixtral). Arithmetic mirrors the C++ float32 operations
// so grid-boundary rounding matches llama-server exactly.
func smartResizeGrid(width, height, align, minTokens, maxTokens int) (cols, rows int) {
	minPixels := minTokens * align * align
	maxPixels := maxTokens * align * align

	roundBy := func(x float32) int { return int(math.Round(float64(x/float32(align)))) * align }
	ceilBy := func(x float32) int { return int(math.Ceil(float64(x/float32(align)))) * align }
	floorBy := func(x float32) int { return int(math.Floor(float64(x/float32(align)))) * align }

	hBar := max(align, roundBy(float32(height)))
	wBar := max(align, roundBy(float32(width)))

	if hBar*wBar > maxPixels {
		beta := float32(math.Sqrt(float64(float32(height*width) / float32(maxPixels))))
		hBar = max(align, floorBy(float32(height)/beta))
		wBar = max(align, floorBy(float32(width)/beta))
	} else if hBar*wBar < minPixels {
		beta := float32(math.Sqrt(float64(float32(minPixels) / float32(height*width))))
		hBar = ceilBy(float32(height) * beta)
		wBar = ceilBy(float32(width) * beta)
		// Mirrors compat/005: with pinned budgets (min ~= max) the ceil can
		// overshoot maxPixels; the budget is a hard ceiling, so floor just
		// under min instead — keeping this estimate equal to what the patched
		// payload delivers.
		if hBar*wBar > maxPixels {
			hBar = max(align, floorBy(float32(height)*beta))
			wBar = max(align, floorBy(float32(width)*beta))
		}
	}

	// llama.cpp's limit_long_edge (15f00d216, b13494): the short edge of a very
	// thin image is raised to align, which can leave the area above maxPixels.
	if hBar*wBar > maxPixels {
		if wBar > hBar {
			wBar = max(align, maxPixels/hBar/align*align)
		} else {
			hBar = max(align, maxPixels/wBar/align*align)
		}
	}

	return wBar / align, hBar / align
}

// gemma4Ladder is Gemma 4's supported visual-token budget ladder
// (ai.google.dev/gemma/docs/core/model_card_4). The model's box_2d grounding
// is only accurate on patch grids reachable at one of these budgets; see
// docs/maxusai/gemma4-bbox-investigation-findings.md.
var gemma4Ladder = [...]int{70, 140, 280, 560, 1120}

// gemma4SnapBudget snaps a requested token ceiling DOWN to the nearest ladder
// rung; requests below the lowest rung clamp up to it. Mirrors the snap in
// llama/compat/004-llama-cpp-gemma4-budget-fill.patch exactly.
func gemma4SnapBudget(maxTokens int) int {
	budget := gemma4Ladder[0]
	for _, rung := range gemma4Ladder {
		if rung <= maxTokens {
			budget = rung
		}
	}
	return budget
}

// BudgetFillSize replicates img_tool::calc_size_budget_fill from the 004
// patch: snap the ceiling to the ladder, scale the image (up or down) by
// sqrt(budget_px/source_px), floor each axis to a multiple of align, and shave
// the long axis while the align clamp holds the grid over budget. float64
// mirrors the C++ double arithmetic so grid boundaries match llama-server
// exactly. Exported for the MLX runner's preprocessor, which must land on the
// same ladder grids (ADR 0008).
func BudgetFillSize(width, height, align, maxTokens int) (int, int) {
	budget := gemma4SnapBudget(maxTokens)
	pxPerToken := align * align
	factor := math.Sqrt(float64(budget*pxPerToken) / (float64(width) * float64(height)))
	wBar := max(align, int(math.Floor(float64(width)*factor/float64(align)))*align)
	hBar := max(align, int(math.Floor(float64(height)*factor/float64(align)))*align)
	for (wBar/align)*(hBar/align) > budget {
		if wBar >= hBar {
			wBar -= align
		} else {
			hBar -= align
		}
	}
	return wBar, hBar
}

func budgetFillTokens(width, height, align, maxTokens int) int {
	wBar, hBar := BudgetFillSize(width, height, align, maxTokens)
	return (wBar / align) * (hBar / align)
}

// Gemma4ImageBudget exposes the gemma4 image-token budget resolution
// (request options with ADR 0008 defaults) for the MLX runner.
func Gemma4ImageBudget(opts api.Options) (minTok, maxTok int) {
	return gemma4ImageTokenBudget(opts)
}

// ResolvedImageTokenBudget reports the image-token bounds visionServerArgs
// will actually pass for modelArch under opts, and whether those flags derive
// from opts at all.
//
// The budget options are arch-agnostic, and an unset one arrives as 0
// (server/routes.go), which each arch resolves to its own bounds. So equal
// flags do not imply equal options: on nemotron an unset budget and an
// explicit 256/3328 launch the identical runner, as an unset budget and an
// explicit 70/1120 do on gemma4. Resolving before comparing is what lets the
// scheduler tell "same launch" from "same request".
// derived is false for arches whose vision flags ignore the options (a fixed
// floor, or none at all), where the bounds cannot affect the launch.
func ResolvedImageTokenBudget(modelArch string, opts api.Options) (minTok, maxTok int, derived bool) {
	switch modelArch {
	case "gemma4":
		minTok, maxTok = gemma4ImageTokenBudget(opts)
		return minTok, maxTok, true
	case "nemotron_h_omni":
		minTok, maxTok = nemotronImageTokenBudget(opts)
		return minTok, maxTok, true
	default:
		return 0, 0, false
	}
}

// NormalizeImageTokenBudget rewrites r's image-token bounds in place to the
// values modelArch will launch with, so two requests that produce identical
// llama-server flags compare equal. Arches that do not derive their flags
// from these options have both bounds zeroed, since no value can change the
// launch.
func NormalizeImageTokenBudget(modelArch string, r *api.Runner) {
	if r == nil {
		return
	}
	minTok, maxTok, derived := ResolvedImageTokenBudget(modelArch, api.Options{Runner: *r})
	if !derived {
		r.ImageMinTokens, r.ImageMaxTokens = 0, 0
		return
	}
	r.ImageMinTokens, r.ImageMaxTokens = minTok, maxTok
}

// Gemma4ImageAlign is the pixel edge of one gemma4 soft token
// (ViT patch 16 × pooling kernel 3).
const Gemma4ImageAlign = gemma4ImageAlign

// Load waits for llama-server to finish loading the model. llama-server loads
// the model at startup and auto-detects GPU layers, so this just waits for
// health to report ready. The scheduler handles full-fit preflight for
// llama-server before this point.
func (s *llamaServerRunner) Load(ctx context.Context, systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, _ bool) ([]ml.DeviceID, error) {
	slog.Info("loading model via llama-server", "model", s.modelPath)

	if err := s.waitUntilRunningWithTableFallback(ctx); err != nil {
		retried, retryErr := s.retryWithMMProjCPUOffload(err)
		if retryErr != nil {
			return nil, retryErr
		}
		if !retried {
			return nil, err
		}
		if err := s.WaitUntilRunning(ctx); err != nil {
			return nil, fmt.Errorf("llama-server startup failed after projector CPU offload retry: %w", err)
		}
	}
	if err := s.removeSplitDirs(); err != nil {
		slog.Debug("split GGUF alias cleanup deferred until runner shutdown", "error", err)
	}

	// Verify that buffer size parsing captured GPU allocations.
	// If parsing failed (e.g., llama-server log format changed), warn so the
	// issue is visible in logs when users report problems.
	if len(s.gpus) > 0 && !s.hasParsedVRAM() {
		slog.Warn("llama-server VRAM tracking: no per-device buffer sizes were parsed from "+
			"llama-server logs. VRAM accounting will be inaccurate. This may indicate a "+
			"change in llama-server's log format — check for 'buffer size' lines in the output.",
			"model", s.modelPath, "gpus", len(s.gpus))
	}

	if s.options.MainGPU != nil && *s.options.MainGPU >= 0 && *s.options.MainGPU < len(gpus) {
		return []ml.DeviceID{gpus[*s.options.MainGPU].DeviceID}, nil
	}

	// Return device IDs for all GPUs when llama-server manages layer placement itself.
	deviceIDs := make([]ml.DeviceID, len(gpus))
	for i, g := range gpus {
		deviceIDs[i] = g.DeviceID
	}

	return deviceIDs, nil
}

func (s *llamaServerRunner) retryWithMMProjCPUOffload(loadErr error) (bool, error) {
	if !s.shouldRetryMMProjCPUOffload(loadErr) {
		return false, nil
	}

	slog.Warn("llama-server startup failed with projector GPU offload; retrying with projector CPU offload", "model", s.modelPath, "error", loadErr)
	s.mmprojOffloadOOMRetried = true
	s.launch.forceNoMMProjOffload = true

	if err := s.stopProcess(); err != nil {
		return false, fmt.Errorf("llama-server startup failed before projector CPU offload retry: %w; error stopping failed process: %v", loadErr, err)
	}
	s.resetLoadAccounting()

	if err := s.startProcess(); err != nil {
		return false, fmt.Errorf("llama-server startup failed before projector CPU offload retry: %w; error starting retry: %v", loadErr, err)
	}
	return true, nil
}

func (s *llamaServerRunner) shouldRetryMMProjCPUOffload(err error) bool {
	if err == nil || s.mmprojOffloadOOMRetried || !IsOutOfMemory(err) || len(s.launch.projectors) == 0 {
		return false
	}
	if s.launch.requiresMMProjGPUOffload() {
		return false
	}
	// llama-server --fit can select a text-layer placement that fits before
	// mtmd/CLIP allocates the multimodal projector. Retry once with the
	// projector on CPU so the scheduler can keep the text model placement.
	disabled, _ := s.launch.mmprojOffloadDisabled()
	return !disabled
}

func (s *llamaServerRunner) resetLoadAccounting() {
	s.memoryMu.Lock()
	defer s.memoryMu.Unlock()
	if s.output != nil {
		s.output.resetLocked()
	}

	s.memTotal = 0
	s.memGPU = 0
	s.memModelFileBacked = 0
	s.memCPUMappedModel = 0
	s.memCPUProjector = 0
	s.memCPUDraft = 0
	s.memCPUTargetExtras = 0
	s.gpuLayers = 0
	s.gpuLayerOverflow = 0
	for k := range s.vramByDevice {
		delete(s.vramByDevice, k)
	}
	for k := range s.systemFreeAtLoad {
		delete(s.systemFreeAtLoad, k)
	}
	if s.status != nil {
		s.status.SetLastError("")
	}
}

func (s *llamaServerRunner) hasParsedVRAM() bool {
	s.memoryMu.RLock()
	defer s.memoryMu.RUnlock()

	return len(s.vramByDevice) > 0
}

func (s *llamaServerRunner) startLoadTracking(t time.Time) {
	if s == nil {
		return
	}
	s.loadTracking.Store(true)
	s.noteLoadActivity(t)
}

func (s *llamaServerRunner) stopLoadTracking() {
	if s == nil {
		return
	}
	s.loadTracking.Store(false)
}

func (s *llamaServerRunner) noteLoadActivity(t time.Time) {
	if s == nil || t.IsZero() {
		return
	}
	if !s.loadTracking.Load() {
		return
	}

	ns := t.UnixNano()
	for {
		prev := s.loadActivity.Load()
		if ns <= prev {
			return
		}
		if s.loadActivity.CompareAndSwap(prev, ns) {
			return
		}
	}
}

func (s *llamaServerRunner) lastLoadActivity() time.Time {
	if s == nil {
		return time.Time{}
	}
	if ns := s.loadActivity.Load(); ns > 0 {
		return time.Unix(0, ns)
	}
	return time.Time{}
}

// getServerStatus checks llama-server's /health endpoint.
// llama-server returns {"status":"ok"}, {"status":"loading model"}, or {"status":"error"}.
func (s *llamaServerRunner) getServerStatus(ctx context.Context) (ServerStatus, error) {
	if s.cmd.ProcessState != nil {
		msg := s.lastErrMsg()
		if s.cmd.ProcessState.ExitCode() == -1 {
			slog.Warn("llama-server process no longer running", "sys", s.cmd.ProcessState.Sys(), "string", s.cmd.ProcessState)
		}
		return ServerStatusError, fmt.Errorf("llama-server process no longer running: %s %s", ExitStatus(s.cmd.ProcessState.ExitCode()), msg)
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, fmt.Sprintf("http://127.0.0.1:%d/health", s.port), nil)
	if err != nil {
		return ServerStatusError, fmt.Errorf("error creating health request: %v", err)
	}

	resp, err := s.httpClient().Do(req)
	if err != nil {
		if errors.Is(err, context.DeadlineExceeded) {
			return ServerStatusNotResponding, errors.New("server not responding")
		}
		if strings.Contains(err.Error(), "connection refused") {
			return ServerStatusNotResponding, errors.New("connection refused")
		}
		return ServerStatusError, fmt.Errorf("health resp: %w", err)
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return ServerStatusError, fmt.Errorf("read health response: %w", err)
	}

	// llama-server returns {"status":"ok"}, {"status":"loading model"}, {"status":"error", ...}
	var result struct {
		Status string `json:"status"`
		Error  *struct {
			Message string `json:"message"`
		} `json:"error"`
	}
	if err := json.Unmarshal(body, &result); err != nil {
		return ServerStatusError, fmt.Errorf("health unmarshal: %w", err)
	}

	switch result.Status {
	case "ok":
		return ServerStatusReady, nil
	case "loading model":
		return ServerStatusLoadingModel, nil
	case "no slot available":
		return ServerStatusNoSlotsAvailable, nil
	default:
		if result.Error != nil {
			switch strings.ToLower(strings.TrimSpace(result.Error.Message)) {
			case "loading model":
				return ServerStatusLoadingModel, nil
			case "no slot available":
				return ServerStatusNoSlotsAvailable, nil
			}
		}
		return ServerStatusError, fmt.Errorf("llama-server error: %s", string(body))
	}
}

func (s *llamaServerRunner) getServerStatusRetry(ctx context.Context) (ServerStatus, error) {
	var retries int
	for {
		status, err := s.getServerStatus(ctx)
		if err != nil {
			return status, err
		}
		if status == ServerStatusNoSlotsAvailable {
			if retries >= 10 {
				return status, fmt.Errorf("no slots available after %d retries", retries)
			}
			time.Sleep(5 * time.Millisecond)
			retries++
			continue
		}
		return status, nil
	}
}

func (s *llamaServerRunner) Ping(ctx context.Context) error {
	_, err := s.getServerStatus(ctx)
	if err != nil {
		slog.Debug("llama-server unhealthy", "error", err)
	}
	return err
}

func (s *llamaServerRunner) WaitUntilRunning(ctx context.Context) error {
	s.startLoadTracking(time.Now())
	defer s.stopLoadTracking()

	stallTimeout := envconfig.LoadTimeout()
	lastActivity := s.lastLoadActivity()
	if lastActivity.IsZero() {
		lastActivity = s.loadStart
	}
	if lastActivity.IsZero() {
		lastActivity = time.Now()
	}
	loadDeadline := lastActivity.Add(stallTimeout)

	slog.Info("waiting for llama-server to start responding")
	var lastStatus ServerStatus = -1

	for {
		select {
		case <-ctx.Done():
			slog.Warn("client connection closed before llama-server finished loading, aborting load")
			return fmt.Errorf("timed out waiting for llama-server to start: %w", ctx.Err())
		case <-s.done:
			if msg := s.lastErrMsg(); msg != "" {
				if s.doneErr == nil {
					return fmt.Errorf("llama-server process has terminated: %s", msg)
				}
				if s.cmd != nil && s.cmd.ProcessState != nil && s.cmd.ProcessState.ExitCode() >= 0 {
					return fmt.Errorf("llama-server process has terminated: %s: %s", ExitStatus(s.cmd.ProcessState.ExitCode()), msg)
				}
				if exit := ExitStatusFromError(s.doneErr); exit.Known() {
					return fmt.Errorf("llama-server process has terminated: %s: %s", exit, msg)
				}
				return fmt.Errorf("llama-server process has terminated: %w: %s", s.doneErr, msg)
			}
			if s.doneErr == nil {
				if s.cmd != nil && s.cmd.ProcessState != nil {
					return fmt.Errorf("llama-server process has terminated: %s", ExitStatus(s.cmd.ProcessState.ExitCode()))
				}
				return errors.New("llama-server process has terminated")
			}
			if exit := ExitStatusFromError(s.doneErr); exit.Known() {
				return fmt.Errorf("llama-server process has terminated: %s", exit)
			}
			return fmt.Errorf("llama-server process has terminated: %w", s.doneErr)
		default:
		}

		if activity := s.lastLoadActivity(); activity.After(lastActivity) {
			lastActivity = activity
			loadDeadline = lastActivity.Add(stallTimeout)
		}

		if time.Now().After(loadDeadline) {
			msg := s.lastErrMsg()
			return fmt.Errorf("timed out waiting for llama-server to start - %s", msg)
		}

		if s.cmd.ProcessState != nil {
			msg := s.lastErrMsg()
			return fmt.Errorf("llama-server process no longer running: %s %s", ExitStatus(s.cmd.ProcessState.ExitCode()), msg)
		}

		pollCtx, cancel := context.WithTimeout(ctx, 200*time.Millisecond)
		status, statusErr := s.getServerStatus(pollCtx)
		cancel()

		statusChanged := lastStatus != status
		if statusChanged && status != ServerStatusReady {
			slog.Info("waiting for llama-server to become available", "status", status)
		}
		if statusChanged && status == ServerStatusLoadingModel {
			lastActivity = time.Now()
			loadDeadline = lastActivity.Add(stallTimeout)
		}

		switch status {
		case ServerStatusReady:
			if s.status != nil {
				s.status.SetLastError("")
			}
			slog.Info(fmt.Sprintf("llama-server started in %0.2f seconds", time.Since(s.loadStart).Seconds()))
			return nil
		case ServerStatusError:
			msg := s.lastErrMsg()
			if isRecoverableOutOfMemoryMessage(msg) || isRecoverableOutOfMemory(statusErr) {
				lastStatus = status
				time.Sleep(time.Millisecond * 250)
				continue
			}
			if IsOutOfMemoryMessage(msg) {
				return fmt.Errorf("llama-server reported out-of-memory during startup: %s", msg)
			}
			if IsOutOfMemory(statusErr) {
				return fmt.Errorf("llama-server reported out-of-memory during startup: %w", statusErr)
			}
			lastStatus = status
			time.Sleep(time.Millisecond * 250)
		default:
			lastStatus = status
			time.Sleep(time.Millisecond * 250)
		}
	}
}

func (s *llamaServerRunner) lastErrMsg() string {
	if s.status == nil {
		return ""
	}
	return s.status.LastError()
}

// llamaServerCompletionRequest is the request format for llama-server's POST /completion endpoint.
type llamaServerCompletionRequest struct {
	Prompt          any             `json:"prompt"`
	Stream          bool            `json:"stream"`
	CachePrompt     bool            `json:"cache_prompt"`
	NPredict        int             `json:"n_predict,omitempty"`
	NKeep           int             `json:"n_keep,omitempty"`
	Temperature     float32         `json:"temperature"`
	TopK            int             `json:"top_k"`
	TopP            float32         `json:"top_p"`
	MinP            float32         `json:"min_p"`
	Stop            []string        `json:"stop,omitempty"`
	RepeatPenalty   float32         `json:"repeat_penalty"`
	RepeatLastN     int             `json:"repeat_last_n"`
	FreqPenalty     float32         `json:"frequency_penalty"`
	PresPenalty     float32         `json:"presence_penalty"`
	TypicalP        float32         `json:"typical_p,omitempty"`
	Seed            int             `json:"seed"`
	Grammar         string          `json:"grammar,omitempty"`
	JsonSchema      json.RawMessage `json:"json_schema,omitempty"`
	NProbs          int             `json:"n_probs,omitempty"`
	PreservedTokens []string        `json:"preserved_tokens,omitempty"`
	TimingsPerToken bool            `json:"timings_per_token,omitempty"`
}

// applyCompletionFormat sets grammar constraining on the llama-server request:
// a JSON grammar or schema for Format, or a raw grammar passthrough.
func applyCompletionFormat(req CompletionRequest, lsReq *llamaServerCompletionRequest) error {
	if len(req.Format) > 0 {
		switch string(req.Format) {
		case `null`, `""`:
			// not set
		case `"json"`:
			lsReq.Grammar = grammarJSON
		default:
			if req.Format[0] == '{' {
				lsReq.JsonSchema = req.Format
			} else {
				return fmt.Errorf("invalid format: %q; expected \"json\" or a valid JSON Schema object", req.Format)
			}
		}
	}
	return nil
}

// schemaGrammars caches the grammars llama-server derives from JSON schemas,
// most recently used first. The conversion depends only on the llama-server
// build, which is fixed for the process, so entries are shared by every
// runner and never expire.
var schemaGrammars = struct {
	sync.Mutex
	entries map[string]*list.Element
	order   list.List
}{entries: map[string]*list.Element{}}

const schemaGrammarsSize = 64

type schemaGrammar struct {
	schema, grammar string
}

// schemaGrammar converts a JSON schema to GBNF with llama-server's own
// converter. An empty completion evaluates and generates nothing, but its
// final response still reports the grammar the schema was converted to.
func (s *llamaServerRunner) schemaGrammar(ctx context.Context, schema json.RawMessage) (string, error) {
	key := string(schema)
	schemaGrammars.Lock()
	if e, ok := schemaGrammars.entries[key]; ok {
		schemaGrammars.order.MoveToFront(e)
		schemaGrammars.Unlock()
		return e.Value.(*schemaGrammar).grammar, nil
	}
	schemaGrammars.Unlock()

	body, err := json.Marshal(struct {
		Prompt         [][]int         `json:"prompt"`
		NPredict       int             `json:"n_predict"`
		JsonSchema     json.RawMessage `json:"json_schema"`
		ResponseFields []string        `json:"response_fields"`
	}{Prompt: [][]int{{}}, JsonSchema: schema, ResponseFields: []string{"generation_settings/grammar"}})
	if err != nil {
		return "", fmt.Errorf("failed to marshal grammar request: %v", err)
	}
	endpoint := fmt.Sprintf("http://127.0.0.1:%d/completion", s.port)
	serverReq, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(body))
	if err != nil {
		return "", fmt.Errorf("error creating grammar request: %v", err)
	}
	serverReq.Header.Set("Content-Type", "application/json")
	res, err := s.httpClient().Do(serverReq)
	if err != nil {
		return "", fmt.Errorf("llama-server grammar request failed: %v", err)
	}
	defer res.Body.Close()
	resBody, err := io.ReadAll(res.Body)
	if err != nil {
		return "", fmt.Errorf("failed reading llama-server grammar response: %w", err)
	}
	if res.StatusCode >= 400 {
		return "", api.StatusError{StatusCode: res.StatusCode, ErrorMessage: s.statusErrorMessage(resBody)}
	}
	var lsRes struct {
		Grammar string `json:"generation_settings/grammar"`
	}
	if err := json.Unmarshal(resBody, &lsRes); err != nil {
		return "", fmt.Errorf("error unmarshalling llama-server grammar response: %v", err)
	}
	if lsRes.Grammar == "" {
		return "", errors.New("llama-server returned no grammar for the schema")
	}

	schemaGrammars.Lock()
	defer schemaGrammars.Unlock()
	if _, ok := schemaGrammars.entries[key]; !ok {
		if schemaGrammars.order.Len() == schemaGrammarsSize {
			oldest := schemaGrammars.order.Back()
			delete(schemaGrammars.entries, oldest.Value.(*schemaGrammar).schema)
			schemaGrammars.order.Remove(oldest)
		}
		schemaGrammars.entries[key] = schemaGrammars.order.PushFront(&schemaGrammar{schema: key, grammar: lsRes.Grammar})
	}
	return lsRes.Grammar, nil
}

func llamaServerPreservedTokens(parserTokens []string, toolCallTag string) []string {
	tokens := append([]string{}, parserTokens...)
	tokens = append(tokens, llamaServerPreservedTokensForToolTag(toolCallTag)...)
	return tokens
}

// llama-server only preserves strings that tokenize to one special token. Some
// Go templates use a parser tag like "[TOOL_CALLS][", where the first segment
// is the special token and the trailing "[" is regular JSON punctuation.
func llamaServerPreservedTokensForToolTag(tag string) []string {
	if tag == "" || tag == "{" || tag == "[" {
		return nil
	}

	if token := leadingSpecialTokenCandidate(tag); token != "" {
		return []string{token}
	}

	return []string{tag}
}

func leadingSpecialTokenCandidate(tag string) string {
	if len(tag) == 0 {
		return ""
	}

	var close byte
	switch tag[0] {
	case '[':
		close = ']'
	case '<':
		close = '>'
	default:
		return ""
	}

	end := strings.IndexByte(tag, close)
	if end <= 0 {
		return ""
	}

	return tag[:end+1]
}

// llamaServerMultimodalPrompt is used when images are present.
// llama-server's /completion endpoint accepts this as the "prompt" field.
type llamaServerMultimodalPrompt struct {
	PromptString   string   `json:"prompt_string"`
	MultimodalData []string `json:"multimodal_data"`
}

// llamaServerCompletionResponse is the response format from llama-server's /completion endpoint.
type llamaServerCompletionResponse struct {
	Content                 string                 `json:"content"`
	Stop                    bool                   `json:"stop"`
	StopType                string                 `json:"stop_type"`
	StoppingWord            string                 `json:"stopping_word"`
	Timings                 llamaServerTimings     `json:"timings"`
	CompletionProbabilities []llamaServerTokenProb `json:"completion_probabilities"`
	Error                   any                    `json:"error"`
}

type llamaServerChatChoice struct {
	Delta struct {
		Content          string `json:"content"`
		ReasoningContent string `json:"reasoning_content"`
		ToolCalls        []struct {
			Index    int    `json:"index"`
			ID       string `json:"id"`
			Type     string `json:"type"`
			Function struct {
				Name      string `json:"name"`
				Arguments string `json:"arguments"`
			} `json:"function"`
		} `json:"tool_calls"`
	} `json:"delta"`
	FinishReason *string `json:"finish_reason"`
	Logprobs     struct {
		Content []llamaServerTokenProb `json:"content"`
	} `json:"logprobs"`
}

type llamaServerChatResponse struct {
	Choices []llamaServerChatChoice `json:"choices"`
	Timings llamaServerTimings      `json:"timings"`
	Error   any                     `json:"error"`
}

type llamaServerTimings struct {
	CacheN    *int    `json:"cache_n"`
	PromptN   int     `json:"prompt_n"`
	PromptMS  float64 `json:"prompt_ms"`
	PredictN  int     `json:"predicted_n"`
	PredictMS float64 `json:"predicted_ms"`
}

func (t llamaServerTimings) promptEvalCount() int {
	if t.CacheN == nil {
		return t.PromptN
	}
	return *t.CacheN + t.PromptN
}

type llamaServerApplyTemplateResponse struct {
	Prompt string `json:"prompt"`
	Error  any    `json:"error"`
}

type llamaServerTokenProb struct {
	Token       string                 `json:"token"`
	Logprob     float64                `json:"logprob"`
	Prob        float64                `json:"prob"`
	TopLogprobs []llamaServerTokenProb `json:"top_logprobs"`
	TopProbs    []llamaServerTokenProb `json:"top_probs"`
}

func (s *llamaServerRunner) Completion(ctx context.Context, req CompletionRequest, fn func(CompletionResponse)) error {
	slog.Debug("llama-server completion request", "media", len(req.Media), "prompt_len", len(req.Prompt))

	if req.Options == nil {
		opts := api.DefaultOptions()
		req.Options = &opts
	}

	if err := s.sem.Acquire(ctx, 1); err != nil {
		if errors.Is(err, context.Canceled) {
			slog.Info("aborting completion request due to client closing the connection")
		}
		return err
	}
	defer s.sem.Release(1)

	req.Options.NumPredict = boundedNumPredict(req.Options.NumPredict, s.options.NumCtx)

	status, err := s.getServerStatusRetry(ctx)
	if err != nil {
		return err
	} else if status != ServerStatusReady {
		return fmt.Errorf("unexpected server status: %s", status)
	}

	prompt, err := s.completionPromptForRequest(ctx, req)
	if err != nil {
		return err
	}

	result, err := s.runCompletionPhase(ctx, req, llamaServerCompletionPhase{prompt: prompt}, fn)
	if err != nil {
		return err
	}

	if result.finished {
		fn(result.final)
	}
	return nil
}

// llamaServerCompletionPhase is one /completion request within a completion.
type llamaServerCompletionPhase struct {
	prompt any // string, or []int for prompts truncated by context shift
}

type llamaServerPhaseResult struct {
	final    CompletionResponse // the done response; not delivered to fn
	finished bool               // whether the stream produced a done response
}

// runCompletionPhase issues a single /completion request and streams
// intermediate chunks to fn. The final done response is returned rather than
// delivered so the caller can either forward it or continue with another
// phase.
func (s *llamaServerRunner) runCompletionPhase(ctx context.Context, req CompletionRequest, phase llamaServerCompletionPhase, fn func(CompletionResponse)) (result llamaServerPhaseResult, _ error) {
	lsReq := llamaServerCompletionRequest{
		Prompt:          phase.prompt,
		Stream:          true,
		CachePrompt:     true,
		NPredict:        req.Options.NumPredict,
		NKeep:           req.Options.NumKeep,
		Temperature:     req.Options.Temperature,
		TopK:            req.Options.TopK,
		TopP:            req.Options.TopP,
		MinP:            req.Options.MinP,
		Stop:            req.Options.Stop,
		RepeatPenalty:   req.Options.RepeatPenalty,
		RepeatLastN:     llamaServerRepeatLastN(req.Options.RepeatLastN, s.options.NumCtx),
		FreqPenalty:     req.Options.FrequencyPenalty,
		PresPenalty:     req.Options.PresencePenalty,
		TypicalP:        req.Options.TypicalP,
		Seed:            req.Options.Seed,
		PreservedTokens: llamaServerPreservedTokens(req.PreservedTokens, req.ToolCallTag),
		// Only the two-pass think+format flow (OLLAMA_FORMAT_TWO_PASS, ADR 0004)
		// sets this: its first pass is cancelled before a final response, so
		// every chunk must carry the metrics. Single pass never does.
		TimingsPerToken: req.IncludeIntermediateMetrics,
	}

	if req.Logprobs {
		lsReq.NProbs = max(req.TopLogprobs, 1)
	}

	if err := applyCompletionFormat(req, &lsReq); err != nil {
		return result, err
	}

	// A format on a thinking response applies after the closing string, which
	// only a grammar of our own can express, so a schema is converted first.
	if len(req.ThinkingClose) > 0 && (lsReq.Grammar != "" || lsReq.JsonSchema != nil) {
		if lsReq.Grammar == "" {
			grammar, err := s.schemaGrammar(ctx, lsReq.JsonSchema)
			if err != nil {
				// upstream's block returns bare err; here it runs inside the
				// fork's runCompletionPhase, which returns (result, err).
				return result, err
			}
			lsReq.Grammar, lsReq.JsonSchema = grammar, nil
		}
		lsReq.Grammar = thinkingGrammar(req.ThinkingClose, lsReq.Grammar)
	}

	// Convert media: replace Ollama's stable [img-N] markers with the per-process
	// llama-server media marker and package the matching payloads as base64.
	if len(req.Media) > 0 {
		promptStr, ok := lsReq.Prompt.(string)
		if !ok {
			return result, api.StatusError{StatusCode: http.StatusBadRequest, ErrorMessage: "model does not support media in tokenized prompts"}
		}
		// llama-server matches them by order, but a renderer can move messages.
		at := make(map[int]int)
		for _, media := range req.Media {
			at[media.ID] = strings.Index(promptStr, fmt.Sprintf("[img-%d]", media.ID))
		}
		ordered := slices.Clone(req.Media)
		slices.SortStableFunc(ordered, func(a, b MediaData) int { return at[a.ID] - at[b.ID] })
		var mediaData []string
		for _, media := range ordered {
			marker := fmt.Sprintf("[img-%d]", media.ID)
			promptStr = strings.Replace(promptStr, marker, s.llamaServerMediaMarker(), 1)
			data, err := llamaServerMediaBytes(media.Data)
			if err != nil {
				return result, err
			}
			mediaData = append(mediaData, base64.StdEncoding.EncodeToString(data))
		}
		lsReq.Prompt = llamaServerMultimodalPrompt{
			PromptString:   promptStr,
			MultimodalData: mediaData,
		}
	}

	buffer := &bytes.Buffer{}
	enc := json.NewEncoder(buffer)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(lsReq); err != nil {
		return result, fmt.Errorf("failed to marshal completion request: %v", err)
	}

	endpoint := fmt.Sprintf("http://127.0.0.1:%d/completion", s.port)
	serverReq, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, buffer)
	if err != nil {
		return result, fmt.Errorf("error creating completion request: %v", err)
	}
	serverReq.Header.Set("Content-Type", "application/json")

	res, err := s.httpClient().Do(serverReq)
	if err != nil {
		if errors.Is(err, context.Canceled) {
			return result, err
		}
		slog.Error("llama-server completion error", "error", err)
		if msg := s.lastErrMsg(); msg != "" {
			return result, fmt.Errorf("model runner has unexpectedly stopped, this may be due to resource limitations or an internal error, check ollama server logs for details: %s", msg)
		}
		return result, errors.New("model runner has unexpectedly stopped, this may be due to resource limitations or an internal error, check ollama server logs for details")
	}
	defer res.Body.Close()

	if res.StatusCode >= 400 {
		bodyBytes, err := io.ReadAll(res.Body)
		if err != nil {
			return result, fmt.Errorf("failed reading llama-server error response: %w", err)
		}

		return result, api.StatusError{StatusCode: res.StatusCode, ErrorMessage: s.statusErrorMessage(bodyBytes)}
	}

	// Parse SSE stream from llama-server. The final Done response is returned
	// after the response body is closed (not delivered to fn) because callers
	// may tokenize from that callback to build the final Generate context.
	scanner := bufio.NewScanner(res.Body)
	buf := make([]byte, 0, llamaServerStreamInitialBufferSize)
	scanner.Buffer(buf, llamaServerStreamMaxBufferSize)

	var lastToken string
	var tokenRepeat int

	for scanner.Scan() {
		select {
		case <-ctx.Done():
			return result, ctx.Err()
		default:
			line := scanner.Bytes()
			if len(line) == 0 {
				continue
			}
			if bytes.HasPrefix(line, []byte(":")) {
				continue
			}

			evt, ok := bytes.CutPrefix(line, []byte("data: "))
			if !ok {
				evt = line
			}

			var lsResp llamaServerCompletionResponse
			if err := json.Unmarshal(evt, &lsResp); err != nil {
				return result, fmt.Errorf("error unmarshalling llama-server response: %v", err)
			}
			if lsResp.Error != nil {
				return result, llamaServerStreamEventError("completion", evt)
			}

			// Token repeat detection
			switch {
			case strings.TrimSpace(lsResp.Content) == lastToken:
				tokenRepeat++
			default:
				lastToken = strings.TrimSpace(lsResp.Content)
				tokenRepeat = 0
			}
			if tokenRepeat > 100 {
				slog.Debug("prediction aborted, token repeat limit reached")
				return result, fmt.Errorf("prediction aborted, token repeat limit reached")
			}

			if lsResp.Content != "" && !lsResp.Stop {
				resp := CompletionResponse{Content: lsResp.Content}
				if req.IncludeIntermediateMetrics {
					resp.PromptEvalCount = lsResp.Timings.promptEvalCount()
					resp.PromptEvalCachedCount = lsResp.Timings.CacheN
					resp.PromptEvalDuration = time.Duration(lsResp.Timings.PromptMS * float64(time.Millisecond))
					resp.EvalCount = lsResp.Timings.PredictN
					resp.EvalDuration = time.Duration(lsResp.Timings.PredictMS * float64(time.Millisecond))
				}
				resp.Logprobs = convertLogprobs(lsResp.CompletionProbabilities, req.TopLogprobs > 0)
				fn(resp)
			}

			if lsResp.Stop {
				doneReason := DoneReasonStop
				if lsResp.StopType == "limit" {
					doneReason = DoneReasonLength
				}

				result.final = CompletionResponse{
					Content:               lsResp.Content,
					Done:                  true,
					DoneReason:            doneReason,
					PromptEvalCount:       lsResp.Timings.promptEvalCount(),
					PromptEvalCachedCount: lsResp.Timings.CacheN,
					PromptEvalDuration:    time.Duration(lsResp.Timings.PromptMS * float64(time.Millisecond)),
					EvalCount:             lsResp.Timings.PredictN,
					EvalDuration:          time.Duration(lsResp.Timings.PredictMS * float64(time.Millisecond)),
				}
				result.finished = true
			}
		}

		if result.finished {
			break
		}
	}

	if result.finished {
		for scanner.Scan() {
		}

		if err := scanner.Err(); err != nil {
			if err := llamaServerStreamLimitError("response", err); err != nil {
				return result, err
			}
			return result, fmt.Errorf("error reading llama-server response: %v", err)
		}

		if err := res.Body.Close(); err != nil {
			return result, fmt.Errorf("error closing llama-server response: %v", err)
		}

		return result, nil
	}

	return result, s.streamIncompleteError(ctx, "response", scanner)
}

func (s *llamaServerRunner) streamIncompleteError(ctx context.Context, label string, scanner *bufio.Scanner) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := scanner.Err(); err != nil {
		if err := llamaServerStreamLimitError(label, err); err != nil {
			return err
		}
		if strings.Contains(err.Error(), "unexpected EOF") || strings.Contains(err.Error(), "forcibly closed") {
			s.Close()
			msg := s.lastErrMsg()
			if msg == "" {
				msg = err.Error()
			}
			return fmt.Errorf("an error was encountered while running the model: %s", msg)
		}
		return fmt.Errorf("error reading llama-server %s: %v", label, err)
	}

	// Report the incomplete stream without attaching logs that may belong
	// to another request.
	return errors.New("llama-server stream ended without a final response")
}

func llamaServerStreamEventError(operation string, event []byte) error {
	msg := extractLlamaServerErrorMessage(event)
	if msg == "" {
		msg = string(event)
	}
	return fmt.Errorf("llama-server %s error: %s", operation, msg)
}

func llamaServerStreamLimitError(label string, err error) error {
	if !strings.Contains(err.Error(), "token too long") {
		return nil
	}

	return fmt.Errorf("llama-server %s stream event exceeded %d MB limit", label, llamaServerStreamMaxBufferSize/(1000*1000))
}

func (s *llamaServerRunner) statusErrorMessage(body []byte) string {
	errMsg := extractLlamaServerErrorMessage(body)
	if errMsg == "" {
		errMsg = strings.TrimSpace(string(body))
	}
	statusMsg := s.lastErrMsg()
	if statusMsg == "" {
		return errMsg
	}

	if IsOutOfMemoryMessage(statusMsg) && !strings.Contains(strings.ToLower(errMsg), strings.ToLower(statusMsg)) {
		return strings.TrimSpace(errMsg + "\n" + statusMsg)
	}

	return errMsg
}

// convertLogprobs converts llama-server's completion_probabilities to Ollama's Logprob format.
// includeTop controls whether top alternatives are included in the output.
func convertLogprobs(probs []llamaServerTokenProb, includeTop bool) []Logprob {
	if len(probs) == 0 {
		return nil
	}
	result := make([]Logprob, len(probs))
	for i, p := range probs {
		// llama-server uses "logprob" for log-probs mode, "prob" for sampling-probs mode
		logprob := p.Logprob
		if logprob == 0 && p.Prob != 0 {
			logprob = p.Prob // Use whichever is set
		}
		result[i] = Logprob{
			TokenLogprob: TokenLogprob{
				Token:   p.Token,
				Logprob: logprob,
			},
		}

		if !includeTop {
			continue
		}

		// Convert top logprobs (could be top_logprobs or top_probs depending on mode)
		topProbs := p.TopLogprobs
		if len(topProbs) == 0 {
			topProbs = p.TopProbs
		}
		for _, tp := range topProbs {
			tl := tp.Logprob
			if tl == 0 && tp.Prob != 0 {
				tl = tp.Prob
			}
			result[i].TopLogprobs = append(result[i].TopLogprobs, TokenLogprob{
				Token:   tp.Token,
				Logprob: tl,
			})
		}
	}
	return result
}

func (s *llamaServerRunner) ApplyChatTemplate(ctx context.Context, req ChatRequest) (string, error) {
	data, err := s.llamaServerChatRequest(req, false)
	if err != nil {
		return "", err
	}

	body, err := json.Marshal(data)
	if err != nil {
		return "", fmt.Errorf("failed to marshal chat template request: %v", err)
	}

	endpoint := fmt.Sprintf("http://127.0.0.1:%d/apply-template", s.port)
	serverReq, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(body))
	if err != nil {
		return "", fmt.Errorf("error creating chat template request: %v", err)
	}
	serverReq.Header.Set("Content-Type", "application/json")

	res, err := s.httpClient().Do(serverReq)
	if err != nil {
		if errors.Is(err, context.Canceled) {
			return "", err
		}
		return "", fmt.Errorf("llama-server apply-template error: %w", err)
	}
	defer res.Body.Close()

	bodyBytes, err := io.ReadAll(res.Body)
	if err != nil {
		return "", fmt.Errorf("failed reading llama-server template response: %w", err)
	}
	if res.StatusCode >= 400 {
		return "", api.StatusError{StatusCode: res.StatusCode, ErrorMessage: s.statusErrorMessage(bodyBytes)}
	}

	var lsResp llamaServerApplyTemplateResponse
	if err := json.Unmarshal(bodyBytes, &lsResp); err != nil {
		return "", fmt.Errorf("error unmarshalling llama-server template response: %v", err)
	}
	if lsResp.Error != nil {
		return "", fmt.Errorf("llama-server template error: %v", lsResp.Error)
	}

	return lsResp.Prompt, nil
}

func (s *llamaServerRunner) Chat(ctx context.Context, req ChatRequest, fn func(ChatResponse)) error {
	slog.Debug("llama-server chat request", "messages", len(req.Messages), "tools", len(req.Tools))

	if req.Options == nil {
		opts := api.DefaultOptions()
		req.Options = &opts
	}

	if err := s.sem.Acquire(ctx, 1); err != nil {
		if errors.Is(err, context.Canceled) {
			slog.Info("aborting chat request due to client closing the connection")
		}
		return err
	}
	defer s.sem.Release(1)

	req.Options.NumPredict = boundedNumPredict(req.Options.NumPredict, s.options.NumCtx)

	status, err := s.getServerStatusRetry(ctx)
	if err != nil {
		return err
	} else if status != ServerStatusReady {
		return fmt.Errorf("unexpected server status: %s", status)
	}

	if s.requestDisablesShift(req.Shift) {
		prompt, err := s.ApplyChatTemplate(ctx, req)
		if err != nil {
			return err
		}
		tokens, err := s.tokenize(ctx, prompt, true)
		if err != nil {
			return err
		}
		req.Options.NumPredict, err = noShiftNumPredict(req.Options.NumPredict, s.options.NumCtx, len(tokens))
		if err != nil {
			return err
		}
	}

	lsReq, err := s.llamaServerChatRequest(req, true)
	if err != nil {
		return err
	}

	buffer := &bytes.Buffer{}
	enc := json.NewEncoder(buffer)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(lsReq); err != nil {
		return fmt.Errorf("failed to marshal chat request: %v", err)
	}

	endpoint := fmt.Sprintf("http://127.0.0.1:%d/v1/chat/completions", s.port)
	serverReq, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, buffer)
	if err != nil {
		return fmt.Errorf("error creating chat request: %v", err)
	}
	serverReq.Header.Set("Content-Type", "application/json")

	res, err := s.httpClient().Do(serverReq)
	if err != nil {
		if errors.Is(err, context.Canceled) {
			return err
		}
		slog.Error("llama-server chat error", "error", err)
		if msg := s.lastErrMsg(); msg != "" {
			return fmt.Errorf("model runner has unexpectedly stopped, this may be due to resource limitations or an internal error, check ollama server logs for details: %s", msg)
		}
		return errors.New("model runner has unexpectedly stopped, this may be due to resource limitations or an internal error, check ollama server logs for details")
	}
	defer res.Body.Close()

	if res.StatusCode >= 400 {
		bodyBytes, err := io.ReadAll(res.Body)
		if err != nil {
			return fmt.Errorf("failed reading llama-server error response: %w", err)
		}

		return api.StatusError{StatusCode: res.StatusCode, ErrorMessage: s.statusErrorMessage(bodyBytes)}
	}

	scanner := bufio.NewScanner(res.Body)
	buf := make([]byte, 0, llamaServerStreamInitialBufferSize)
	scanner.Buffer(buf, llamaServerStreamMaxBufferSize)

	toolCalls := map[int]*llamaServerToolCallAccumulator{}
	var finalResp ChatResponse
	var hasFinalResp bool

	for scanner.Scan() {
		select {
		case <-ctx.Done():
			return ctx.Err()
		default:
			line := scanner.Bytes()
			if len(line) == 0 {
				continue
			}
			if bytes.HasPrefix(line, []byte(":")) {
				continue
			}

			evt, ok := bytes.CutPrefix(line, []byte("data: "))
			if !ok {
				evt = line
			}
			if bytes.Equal(evt, []byte("[DONE]")) {
				continue
			}

			var lsResp llamaServerChatResponse
			if err := json.Unmarshal(evt, &lsResp); err != nil {
				return fmt.Errorf("error unmarshalling llama-server chat response: %v", err)
			}
			if lsResp.Error != nil {
				return llamaServerStreamEventError("chat", evt)
			}
			if len(lsResp.Choices) == 0 {
				continue
			}

			choice := lsResp.Choices[0]
			resp := ChatResponse{
				Message: api.Message{
					Role:     "assistant",
					Content:  choice.Delta.Content,
					Thinking: choice.Delta.ReasoningContent,
				},
				Logprobs: convertLogprobs(choice.Logprobs.Content, req.TopLogprobs > 0),
			}

			for _, tc := range choice.Delta.ToolCalls {
				acc := toolCalls[tc.Index]
				if acc == nil {
					acc = &llamaServerToolCallAccumulator{index: tc.Index}
					toolCalls[tc.Index] = acc
				}
				acc.id += tc.ID
				if tc.Function.Name != "" {
					acc.name += tc.Function.Name
				}
				acc.arguments += tc.Function.Arguments
			}

			if choice.FinishReason != nil {
				doneReason := DoneReasonStop
				if *choice.FinishReason == "length" {
					doneReason = DoneReasonLength
				}

				resp.Done = true
				resp.DoneReason = doneReason
				resp.PromptEvalCount = lsResp.Timings.promptEvalCount()
				resp.PromptEvalCachedCount = lsResp.Timings.CacheN
				resp.PromptEvalDuration = time.Duration(lsResp.Timings.PromptMS * float64(time.Millisecond))
				resp.EvalCount = lsResp.Timings.PredictN
				resp.EvalDuration = time.Duration(lsResp.Timings.PredictMS * float64(time.Millisecond))
				toolCalls, err := accumulatedToolCalls(toolCalls)
				if err != nil {
					return err
				}
				resp.Message.ToolCalls = toolCalls
				finalResp = resp
				hasFinalResp = true
				break
			}

			if resp.Message.Content != "" || resp.Message.Thinking != "" || len(resp.Logprobs) > 0 {
				fn(resp)
			}
		}

		if hasFinalResp {
			break
		}
	}

	if hasFinalResp {
		for scanner.Scan() {
		}

		if err := scanner.Err(); err != nil {
			if err := llamaServerStreamLimitError("chat response", err); err != nil {
				return err
			}
			return fmt.Errorf("error reading llama-server chat response: %v", err)
		}

		if err := res.Body.Close(); err != nil {
			return fmt.Errorf("error closing llama-server chat response: %v", err)
		}

		fn(finalResp)
		return nil
	}

	return s.streamIncompleteError(ctx, "chat response", scanner)
}

type llamaServerToolCallAccumulator struct {
	index     int
	id        string
	name      string
	arguments string
}

type llamaServerChatToolCall struct {
	ID       string `json:"id,omitempty"`
	Index    int    `json:"index"`
	Type     string `json:"type"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

func accumulatedToolCalls(accs map[int]*llamaServerToolCallAccumulator) ([]api.ToolCall, error) {
	if len(accs) == 0 {
		return nil, nil
	}

	maxIndex := 0
	for index := range accs {
		maxIndex = max(maxIndex, index)
	}

	toolCalls := make([]api.ToolCall, 0, len(accs))
	for index := 0; index <= maxIndex; index++ {
		acc := accs[index]
		if acc == nil {
			continue
		}

		var args api.ToolCallFunctionArguments
		if strings.TrimSpace(acc.arguments) != "" {
			if err := json.Unmarshal([]byte(acc.arguments), &args); err != nil {
				return nil, fmt.Errorf("llama-server returned invalid tool call arguments for %q: %w", acc.name, err)
			}
		}

		toolCalls = append(toolCalls, api.ToolCall{
			ID: acc.id,
			Function: api.ToolCallFunction{
				Index:     acc.index,
				Name:      acc.name,
				Arguments: args,
			},
		})
	}

	return toolCalls, nil
}

func (s *llamaServerRunner) llamaServerChatRequest(req ChatRequest, stream bool) (map[string]any, error) {
	if req.Options == nil {
		opts := api.DefaultOptions()
		req.Options = &opts
	}

	messages := make([]map[string]any, 0, len(req.Messages))
	for _, msg := range req.Messages {
		converted, err := llamaServerChatMessage(MessageFromAPI(msg))
		if err != nil {
			return nil, err
		}
		messages = append(messages, converted)
	}

	body := map[string]any{
		"messages":          messages,
		"stream":            stream,
		"cache_prompt":      true,
		"n_predict":         req.Options.NumPredict,
		"n_keep":            req.Options.NumKeep,
		"temperature":       req.Options.Temperature,
		"top_k":             req.Options.TopK,
		"top_p":             req.Options.TopP,
		"min_p":             req.Options.MinP,
		"stop":              req.Options.Stop,
		"repeat_penalty":    req.Options.RepeatPenalty,
		"repeat_last_n":     llamaServerRepeatLastN(req.Options.RepeatLastN, s.options.NumCtx),
		"frequency_penalty": req.Options.FrequencyPenalty,
		"presence_penalty":  req.Options.PresencePenalty,
		"typical_p":         req.Options.TypicalP,
		"seed":              req.Options.Seed,
	}
	if len(req.Tools) > 0 {
		body["tools"] = req.Tools
	}
	if req.Logprobs {
		body["logprobs"] = true
		body["top_logprobs"] = max(req.TopLogprobs, 1)
	}
	if kwargs := llamaServerChatTemplateKwargs(req.Think); kwargs != nil {
		body["chat_template_kwargs"] = kwargs
	}
	if format, err := llamaServerChatResponseFormat(req.Format); err != nil {
		return nil, err
	} else if format != nil {
		body["response_format"] = format
	}

	return body, nil
}

func llamaServerChatTemplateKwargs(think *api.ThinkValue) map[string]any {
	if think == nil {
		return nil
	}

	kwargs := map[string]any{
		"enable_thinking": think.Bool(),
	}
	if think.IsString() {
		if effort := think.String(); effort != "" {
			kwargs["reasoning_effort"] = effort
		}
	}
	return kwargs
}

func llamaServerChatMessage(msg Message) (map[string]any, error) {
	converted := map[string]any{
		"role": msg.Role,
	}
	if msg.ToolCallID != "" {
		converted["tool_call_id"] = msg.ToolCallID
	}
	if msg.ToolName != "" {
		converted["name"] = msg.ToolName
	}
	if len(msg.ToolCalls) > 0 {
		toolCalls, err := llamaServerChatToolCalls(msg.ToolCalls)
		if err != nil {
			return nil, err
		}
		converted["tool_calls"] = toolCalls
	}

	if len(msg.Media) == 0 {
		converted["content"] = msg.Content
		return converted, nil
	}

	parts := make([]map[string]any, 0, len(msg.Media)+1)
	if msg.Content != "" {
		parts = append(parts, map[string]any{
			"type": "text",
			"text": msg.Content,
		})
	}
	for _, media := range msg.Media {
		part, err := llamaServerChatMediaPart(media)
		if err != nil {
			return nil, err
		}
		parts = append(parts, part)
	}
	converted["content"] = parts
	return converted, nil
}

func llamaServerChatMediaPart(media MediaData) (map[string]any, error) {
	if format, ok := AudioFormat(media.Data); ok {
		return map[string]any{
			"type": "input_audio",
			"input_audio": map[string]any{
				"data":   base64.StdEncoding.EncodeToString(media.Data),
				"format": format,
			},
		}, nil
	}

	data, err := llamaServerMediaBytes(media.Data)
	if err != nil {
		return nil, err
	}
	mime := http.DetectContentType(data)
	if !strings.HasPrefix(mime, "image/") {
		mime = "image/jpeg"
	}
	return map[string]any{
		"type": "image_url",
		"image_url": map[string]any{
			"url": "data:" + mime + ";base64," + base64.StdEncoding.EncodeToString(data),
		},
	}, nil
}

func llamaServerMediaBytes(data []byte) ([]byte, error) {
	if http.DetectContentType(data) != "image/webp" {
		return data, nil
	}

	img, err := webp.Decode(bytes.NewReader(data))
	if err != nil {
		return nil, fmt.Errorf("decode WebP image: %w", err)
	}

	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		return nil, fmt.Errorf("encode WebP image as PNG: %w", err)
	}
	return buf.Bytes(), nil
}

func llamaServerChatToolCalls(tcs []api.ToolCall) ([]llamaServerChatToolCall, error) {
	toolCalls := make([]llamaServerChatToolCall, len(tcs))
	for i, tc := range tcs {
		toolCalls[i].ID = tc.ID
		toolCalls[i].Index = tc.Function.Index
		toolCalls[i].Type = "function"
		toolCalls[i].Function.Name = tc.Function.Name

		args, err := json.Marshal(tc.Function.Arguments)
		if err != nil {
			return nil, fmt.Errorf("failed to marshal tool call arguments for %q: %w", tc.Function.Name, err)
		}
		toolCalls[i].Function.Arguments = string(args)
	}

	return toolCalls, nil
}

func llamaServerChatResponseFormat(format json.RawMessage) (map[string]any, error) {
	if len(format) == 0 {
		return nil, nil
	}

	switch string(format) {
	case `null`, `""`:
		return nil, nil
	case `"json"`:
		return map[string]any{"type": "json_object"}, nil
	default:
		if format[0] != '{' {
			return nil, fmt.Errorf("invalid format: %q; expected \"json\" or a valid JSON Schema object", format)
		}

		var schema map[string]any
		if err := json.Unmarshal(format, &schema); err != nil {
			return nil, fmt.Errorf("invalid format: %q; expected \"json\" or a valid JSON Schema object", format)
		}

		return map[string]any{
			"type": "json_schema",
			"json_schema": map[string]any{
				"name":   "schema",
				"schema": schema,
			},
		}, nil
	}
}

func (s *llamaServerRunner) Embedding(ctx context.Context, input string, media [][]byte) ([]float32, int, error) {
	if err := s.sem.Acquire(ctx, 1); err != nil {
		return nil, 0, err
	}
	defer s.sem.Release(1)

	var prompt any = input
	if len(media) > 0 {
		if len(s.launch.projectors) == 0 {
			return nil, 0, api.StatusError{StatusCode: http.StatusNotImplemented, ErrorMessage: "model does not support media embeddings"}
		}
		multimodal := llamaServerMultimodalPrompt{PromptString: input + strings.Repeat(s.llamaServerMediaMarker(), len(media))}
		for _, m := range media {
			data, err := llamaServerMediaBytes(m)
			if err != nil {
				return nil, 0, api.StatusError{StatusCode: http.StatusBadRequest, ErrorMessage: err.Error()}
			}
			multimodal.MultimodalData = append(multimodal.MultimodalData, base64.StdEncoding.EncodeToString(data))
		}
		prompt = multimodal
	}

	status, err := s.getServerStatusRetry(ctx)
	if err != nil {
		return nil, 0, err
	} else if status != ServerStatusReady {
		return nil, 0, fmt.Errorf("unexpected server status: %s", status)
	}

	// Use "input" field (not "content") to get the OAI-compatible response format
	// which includes tokens_evaluated for prompt token counting
	req := map[string]any{"input": prompt}
	if s.rawEmbeddings {
		req["embd_normalize"] = -1
	}
	data, err := json.Marshal(req)
	if err != nil {
		return nil, 0, fmt.Errorf("error marshaling embed data: %w", err)
	}

	// Use /v1/embeddings (OAI-compatible) to get tokens_evaluated in the response
	r, err := http.NewRequestWithContext(ctx, http.MethodPost, fmt.Sprintf("http://127.0.0.1:%d/v1/embeddings", s.port), bytes.NewBuffer(data))
	if err != nil {
		return nil, 0, fmt.Errorf("error creating embed request: %w", err)
	}
	r.Header.Set("Content-Type", "application/json")

	resp, err := s.httpClient().Do(r)
	if err != nil {
		return nil, 0, fmt.Errorf("do embedding request: %w", err)
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, 0, fmt.Errorf("error reading embed response: %w", err)
	}

	if resp.StatusCode >= 400 {
		statusCode, errMsg := normalizeEmbeddingError(resp.StatusCode, body)
		return nil, 0, api.StatusError{StatusCode: statusCode, ErrorMessage: errMsg}
	}

	// With "input" field, llama-server returns OAI-compatible format:
	//   {"data": [{"embedding": [0.1, ...], "tokens_evaluated": N}], "usage": {"prompt_tokens": N}}
	// With "content" field, it returns:
	//   [{"embedding": [[0.1, ...]], "index": 0}]
	var oaiResp struct {
		Data []struct {
			Embedding       json.RawMessage `json:"embedding"`
			TokensEvaluated int             `json:"tokens_evaluated"`
		} `json:"data"`
		Usage struct {
			PromptTokens int `json:"prompt_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(body, &oaiResp); err == nil && len(oaiResp.Data) > 0 {
		var embedding []float32
		if err := json.Unmarshal(oaiResp.Data[0].Embedding, &embedding); err != nil {
			return nil, 0, fmt.Errorf("unmarshal embedding values: %w", err)
		}
		promptTokens := oaiResp.Usage.PromptTokens
		if promptTokens == 0 {
			promptTokens = oaiResp.Data[0].TokensEvaluated
		}
		return embedding, promptTokens, nil
	}

	// Fallback: non-OAI array format [{"embedding": [[0.1, ...]], "index": 0}]
	var results []struct {
		Embedding json.RawMessage `json:"embedding"`
	}
	if err := json.Unmarshal(body, &results); err != nil {
		return nil, 0, fmt.Errorf("unmarshal embedding response: %w", err)
	}
	if len(results) == 0 {
		return nil, 0, fmt.Errorf("empty embedding response")
	}

	var embedding []float32
	if err := json.Unmarshal(results[0].Embedding, &embedding); err != nil {
		var nested [][]float32
		if err2 := json.Unmarshal(results[0].Embedding, &nested); err2 != nil {
			return nil, 0, fmt.Errorf("unmarshal embedding values: %w (also tried nested: %w)", err, err2)
		}
		if len(nested) > 0 {
			embedding = nested[0]
		}
	}

	return embedding, 0, nil
}

func normalizeEmbeddingError(statusCode int, body []byte) (int, string) {
	raw := strings.TrimSpace(string(body))
	errMsg := extractLlamaServerErrorMessage(body)
	if errMsg == "" {
		errMsg = raw
	}

	if isEmbeddingInputLimitError(errMsg) || isEmbeddingInputLimitError(raw) {
		// 413 (Request Entity Too Large) distinguishes "input too long" from
		// other 400s so the server's truncate-and-retry path can tell a real
		// length problem apart from unrelated validation.
		return http.StatusRequestEntityTooLarge, "the input length exceeds the context length"
	}

	return statusCode, errMsg
}

func extractLlamaServerErrorMessage(body []byte) string {
	var resp struct {
		Error json.RawMessage `json:"error"`
	}
	if err := json.Unmarshal(body, &resp); err != nil || len(resp.Error) == 0 {
		return ""
	}

	var msg string
	if err := json.Unmarshal(resp.Error, &msg); err == nil {
		return strings.TrimSpace(msg)
	}

	var nested struct {
		Message string `json:"message"`
	}
	if err := json.Unmarshal(resp.Error, &nested); err == nil {
		return strings.TrimSpace(nested.Message)
	}

	return ""
}

const promptTooLongMessage = "the prompt is longer than the context length currently available to the model; shorten the prompt, adjust the context length in settings, or use a model with a longer context length"

func isEmbeddingInputLimitError(errMsg string) bool {
	msg := strings.ToLower(errMsg)
	return strings.Contains(msg, "too large") ||
		strings.Contains(msg, "context size") ||
		strings.Contains(msg, "context length") ||
		strings.Contains(msg, "physical batch size") ||
		strings.Contains(msg, "exceeds the available context")
}

func (s *llamaServerRunner) tokenize(ctx context.Context, content any, addSpecial bool) ([]int, error) {
	return s.tokenizeRequest(ctx, content, addSpecial, nil)
}

// textSeparator splits the texts of one /tokenize request: llama-server
// passes token IDs through, and text never tokenizes to a negative ID.
const textSeparator = -1

// tokenizeTexts tokenizes each text with special tokens off.
func (s *llamaServerRunner) tokenizeTexts(ctx context.Context, texts []string) ([][]int, error) {
	if len(texts) == 0 {
		return nil, nil
	}
	content := make([]any, 0, 2*len(texts))
	for i, text := range texts {
		if i > 0 {
			content = append(content, textSeparator)
		}
		content = append(content, text)
	}
	parseSpecial := false
	tokens, err := s.tokenizeRequest(ctx, content, false, &parseSpecial)
	if err != nil {
		return nil, err
	}
	out := make([][]int, 0, len(texts))
	start := 0
	for i, token := range tokens {
		if token == textSeparator {
			out = append(out, tokens[start:i])
			start = i + 1
		}
	}
	out = append(out, tokens[start:])
	if len(out) != len(texts) {
		return nil, fmt.Errorf("tokenize returned %d texts, want %d", len(out), len(texts))
	}
	return out, nil
}

func (s *llamaServerRunner) tokenizeRequest(ctx context.Context, content any, addSpecial bool, parseSpecial *bool) ([]int, error) {
	req := struct {
		Content      any   `json:"content"`
		AddSpecial   bool  `json:"add_special,omitempty"`
		ParseSpecial *bool `json:"parse_special,omitempty"`
	}{
		Content:      content,
		AddSpecial:   addSpecial,
		ParseSpecial: parseSpecial,
	}

	data, err := json.Marshal(req)
	if err != nil {
		return nil, err
	}

	r, err := http.NewRequestWithContext(ctx, http.MethodPost, fmt.Sprintf("http://127.0.0.1:%d/tokenize", s.port), bytes.NewBuffer(data))
	if err != nil {
		return nil, err
	}
	r.Header.Set("Content-Type", "application/json")

	resp, err := s.httpClient().Do(r)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}

	if resp.StatusCode >= 400 {
		return nil, fmt.Errorf("tokenize error: %s", body)
	}

	var result struct {
		Tokens []int `json:"tokens"`
	}
	if err := json.Unmarshal(body, &result); err != nil {
		return nil, err
	}

	return result.Tokens, nil
}

// TokenizeSegments returns the tokens a completion of prompt would use.
func (s *llamaServerRunner) TokenizeSegments(ctx context.Context, prompt string, segments []PromptSegment) ([]int, error) {
	segmented, err := s.segmentedPrompt(ctx, prompt, segments, 0)
	if err != nil {
		return nil, err
	}
	if segmented == nil {
		return s.Tokenize(ctx, prompt)
	}
	return s.tokenize(ctx, segmented, false)
}

var _ SegmentTokenizer = (*llamaServerRunner)(nil)

// Tokenize calls llama-server's /tokenize endpoint.
func (s *llamaServerRunner) Tokenize(ctx context.Context, content string) ([]int, error) {
	return s.tokenize(ctx, content, false)
}

// Detokenize calls llama-server's /detokenize endpoint.
func (s *llamaServerRunner) Detokenize(ctx context.Context, tokens []int) (string, error) {
	data, err := json.Marshal(map[string][]int{"tokens": tokens})
	if err != nil {
		return "", err
	}

	r, err := http.NewRequestWithContext(ctx, http.MethodPost, fmt.Sprintf("http://127.0.0.1:%d/detokenize", s.port), bytes.NewBuffer(data))
	if err != nil {
		return "", err
	}
	r.Header.Set("Content-Type", "application/json")

	resp, err := s.httpClient().Do(r)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", err
	}

	if resp.StatusCode >= 400 {
		return "", fmt.Errorf("detokenize error: %s", body)
	}

	var result struct {
		Content string `json:"content"`
	}
	if err := json.Unmarshal(body, &result); err != nil {
		return "", err
	}

	return result.Content, nil
}

func (s *llamaServerRunner) Close() error {
	return errors.Join(s.stopProcess(), s.removeSplitDirs())
}

func (s *llamaServerRunner) stopProcess() error {
	if s.cmd != nil && s.cmd.Process != nil {
		if s.cmd.ProcessState != nil {
			return nil
		}
		slog.Debug("stopping llama-server", "pid", s.Pid())
		if err := s.cmd.Process.Kill(); err != nil && !errors.Is(err, os.ErrProcessDone) {
			return err
		}
		if s.done != nil {
			slog.Debug("waiting for llama-server to exit", "pid", s.Pid())
			<-s.done
		}
		slog.Debug("llama-server stopped", "pid", s.Pid())
	}
	return nil
}

// GetDeviceInfos returns device info for GPUs used by this runner, with FreeMemory
// updated to reflect actual usage. Uses the minimum of:
//   - Our accounting: TotalMemory minus tracked VRAM allocations
//   - System-reported: free VRAM from llama-server at load time minus our allocations
//
// The min-of-two approach handles both our own usage (accurate) and external
// consumers (system-reported, may be optimistic on some platforms).
func (s *llamaServerRunner) GetDeviceInfos(ctx context.Context) []ml.DeviceInfo {
	if len(s.gpus) == 0 {
		return nil
	}
	s.memoryMu.RLock()
	defer s.memoryMu.RUnlock()

	infos := make([]ml.DeviceInfo, len(s.gpus))
	for i, gpu := range s.gpus {
		infos[i] = gpu
		name := s.deviceLogName(gpu)
		used := s.vramByDevice[name]

		// Our accounting: total minus what we allocated
		var accountedFree uint64
		if used < gpu.TotalMemory {
			accountedFree = gpu.TotalMemory - used
		}

		// System-reported: what the GPU said was free at load time, minus what
		// we've allocated since. This captures external consumers on platforms
		// where the driver reports accurately.
		systemFree := accountedFree // default to our accounting
		if sysFree, ok := s.systemFreeAtLoad[name]; ok {
			if used < sysFree {
				systemFree = sysFree - used
			} else {
				systemFree = 0
			}
		}

		// Take the minimum — never optimistic
		infos[i].FreeMemory = min(accountedFree, systemFree)
	}
	return infos
}

// MemorySize returns total and GPU memory usage parsed from llama-server's
// post-load log output. Full text-layer offload can still leave CPU draft,
// projector, adapter, state, or auxiliary buffers.
func (s *llamaServerRunner) MemorySize() (total, vram uint64) {
	s.memoryMu.RLock()
	memTotal := s.memTotal
	memGPU := s.memGPU
	memModelFileBacked := s.memModelFileBacked
	memCPUMappedModel := s.memCPUMappedModel
	memCPUProjector := s.memCPUProjector
	memCPUDraft := s.memCPUDraft
	memCPUTargetExtras := s.memCPUTargetExtras
	totalLayers := s.totalLayers
	gpuLayers := s.gpuLayers
	gpuLayerOverflow := s.gpuLayerOverflow
	s.memoryMu.RUnlock()

	if memTotal > 0 {
		total, vram = memTotal, memGPU
		// With mmap, llama-server reports each CPU_Mapped model buffer as the
		// file-offset span of its CPU-resident tensors. During partial offload
		// that span covers nearly the whole file (the first and last tensors
		// stay on CPU), re-counting weights already held in device buffers.
		// Only buffers that mirror the on-disk file can overlap this way;
		// repacked copies such as CPU_REPACK are separate real allocations and
		// must be left intact. Weights cannot exceed the model file on disk, so
		// trim that overlap from the mmap-backed (reclaimable page cache) portion.
		if memCPUMappedModel > 0 {
			if modelSize := modelFileSize(s.modelPath, s.metadata); modelSize > 0 && memModelFileBacked > modelSize {
				total -= min(memCPUMappedModel, memModelFileBacked-modelSize)
			}
		}
		if totalLayers > 0 && gpuLayers >= totalLayers && gpuLayerOverflow == 0 {
			// Full target offload does not cover other live CPU components.
			total = vram + memCPUProjector + memCPUDraft + memCPUTargetExtras
		}
		return total, vram
	}
	// Fallback: use model file size as a rough proxy
	slog.Debug("llama-server buffer sizes not available, falling back to file size estimate", "model", s.modelPath)
	if modelSize := modelFileSize(s.modelPath, s.metadata); modelSize > 0 {
		total = modelSize
		vram = total
	}
	return total, vram
}

// PredictServerVRAM estimates VRAM usage for a model without spawning llama-server.
// Uses model file size, less the input tensors llama-server keeps on the CPU,
// as a proxy for weights plus a rough KV cache estimate.
// This is intentionally conservative — it overestimates to avoid VRAM contention.
func PredictServerVRAM(modelPath string, f *gguf.Model, numCtx int) uint64 {
	weights := modelFileSize(modelPath, f)
	weights -= min(weights, cpuInputTensorSize(f))

	// KV cache: 2 (K+V) * layers * kv_heads * head_dim * context * 2 bytes (f16)
	layers := f.KV().BlockCount()
	kvHeads := f.KV().HeadCountKVMin()
	if kvHeads == 0 {
		kvHeads = 1
	}
	headDim := uint64(0)
	if f.KV().HeadCountMax() > 0 {
		headDim = f.KV().EmbeddingLength() / f.KV().HeadCountMax()
	}
	kvCache := 2 * layers * kvHeads * headDim * uint64(numCtx) * 2

	return weights + kvCache
}

// cpuInputTensorSize returns the size of the input-layer tensors that
// llama-server always keeps on the CPU, however many layers are offloaded.
// token_embd only counts when the model has its own output tensor; tied models
// also load it onto the GPU as the output layer.
func cpuInputTensorSize(f *gguf.Model) uint64 {
	tensors := f.Tensors()
	size := tensors.Size("per_layer_token_embd.")
	if len(tensors.Items("output.")) > 0 {
		size += tensors.Size("token_embd.")
	}
	return size
}

// memoryParsingWriter wraps an io.Writer and parses llama-server log output
// for buffer size lines. It updates the runner's per-device VRAM tracking.
//
// Parsed line formats (all backends):
//
//	CUDA0 model buffer size =   852.89 MiB
//	CUDA0 KV buffer size =  1920.00 MiB
//	CUDA0 compute buffer size =   378.04 MiB
//	CPU_Mapped model buffer size =   308.23 MiB
//	CUDA_Host compute buffer size =   268.05 MiB
//	MTL0_Mapped model buffer size =  1918.35 MiB
//	ROCm0 model buffer size =  1918.35 MiB
//	llama_context:         CUDA0 layer input buffer size =     4.00 MiB (16 layers)
//	init_rotation:         CUDA0 rotation buffer size =    23.04 MiB
//	h_nextn_dev_alloc: MTL0 h_nextn buffer size =    16.01 MiB
type memoryParsingWriter struct {
	inner           io.Writer
	runner          *llamaServerRunner
	buffers         map[memoryBufferKey]memoryBuffer
	line            []byte
	discardLine     bool
	projectorDevice string

	// currentModel attributes buffer lines to the target or speculative
	// draft being loaded; the projector estimate is keyed separately.
	currentModel string
}

type memoryBufferKey struct {
	model     string // owning model: target, draft, projector
	component string
	backend   string
	kind      string
}

type memoryBuffer struct {
	bytes uint64
}

// Model attribution for buffers parsed from the subprocess stream.
const (
	memoryModelTarget    = "target"
	memoryModelDraft     = "draft"
	memoryModelProjector = "projector"

	// memoryBackendProjector marks the projector's estimate, which names
	// no device; the loader's backend lines determine GPU attribution.
	memoryBackendProjector = "(projector)"
	// Bound memory retained from a malformed or unterminated native log line.
	// Ordinary llama-server diagnostics are much shorter than 64 KiB.
	maxMemoryLogLine = 64 << 10
)

// mmprojMemoryRegex matches the projector's worst-case memory estimate:
//
//	srv  load_model: [mtmd] estimated worst-case memory usage of mmproj is 1700.98 MiB (took 36.34 ms)
var mmprojMemoryRegex = regexp.MustCompile(`^srv\s+load_model:\s+\[mtmd\] estimated worst-case memory usage of mmproj is ([\d.]+)\s*MiB`)

// llama.cpp has logged the projector's backend as clip_ctx, then mtmd_subcontext,
// then mtmd_backends (b12973).
var mmprojBackendRegex = regexp.MustCompile(`^(?:clip_ctx: CLIP|mtmd_(?:subcontext|backends):) using (\S+) backend`)

// llama-server can log request text after startup. Only loader events may
// change which model owns subsequent buffer lines.
var serverLoadModelEventRegex = regexp.MustCompile(`^srv\s+load_model:\s+(.+)$`)

// deviceFreeRegex matches per-device free VRAM reported at model load time:
//
//	using device CUDA0 (NVIDIA GeForce RTX 4060 Ti) (0000:01:00.0) - 15221 MiB free
//	using device MTL0 (Apple M5 Max) (unknown id) - 110100 MiB free
//	using device ROCm0 (AMD Radeon RX 6800) (0000:06:00.0) - 16196 MiB free
var deviceFreeRegex = regexp.MustCompile(`using device (\S+)\s+\(.*\)\s+-\s+(\d+)\s+MiB free`)

// bufferSizeRegex matches llama-server buffer size lines and captures the
// component so repeated fit/probe values can be replaced by the final load.
// DSV4 state and LoRA are separate live allocations; the projector estimate
// already includes CLIP compute buffers.
var bufferSizeRegex = regexp.MustCompile(`^(llama_[A-Za-z0-9_]+|llm_load_tensors|load_tensors|sched_reserve|alloc_compute_meta|reserve_compute_meta|mtmd_context|init_rotation|h_nextn_dev_alloc):\s+(\S+)\s+(layer input|rotation|h_nextn|model|KV|compute|output|RS|LoRA|DSV4 \S+ state)\s+buffer size\s*=\s*([\d.]+)\s*MiB`)

var (
	offloadedLayersRegex      = regexp.MustCompile(`^(?:llm_)?load_tensors: offloaded\s+(\d+)/(\d+)\s+layers to GPU`)
	fitOverflowingLayersRegex = regexp.MustCompile(`^common_params_fit_impl:\s+-\s+.+:\s+\d+\s+layers\s+\(\s*(\d+)\s+overflowing\)`)
)

// isGPUBuffer returns true if the backend buffer name represents GPU memory.
// CPU, BLAS, and host-pinned buffers (*_Host) are not GPU memory.
// Device-mapped buffers (e.g., MTL0_Mapped) ARE GPU memory — they're model
// weights in device-accessible memory. Only CPU_Mapped is CPU memory.
func isGPUBuffer(name string) bool {
	if name == "CPU" || name == "BLAS" || strings.HasPrefix(name, "CPU_") {
		return false
	}
	if strings.HasSuffix(name, "_Host") {
		return false
	}
	return true
}

// deviceName returns the base device name for per-device VRAM tracking.
// Strips suffixes like _Mapped, _REPACK so that e.g. "MTL0_Mapped" is
// tracked under "MTL0" alongside "MTL0 KV buffer" and "MTL0 compute buffer".
func deviceName(backendName string) string {
	for _, suffix := range []string{"_Mapped", "_REPACK", "_Private"} {
		if strings.HasSuffix(backendName, suffix) {
			return strings.TrimSuffix(backendName, suffix)
		}
	}
	return backendName
}

func (w *memoryParsingWriter) Write(b []byte) (int, error) {
	if w.runner != nil {
		if len(b) > 0 && w.runner.loadTracking.Load() {
			w.runner.noteLoadActivity(time.Now())
		}

		w.runner.memoryMu.Lock()
		w.parseChunkLocked(b)
		w.runner.memoryMu.Unlock()
	}
	return w.inner.Write(b)
}

// parseChunkLocked keeps incomplete lines across writes. os/exec forwards
// arbitrary chunks, including ones that split model attribution markers.
func (w *memoryParsingWriter) parseChunkLocked(b []byte) {
	for len(b) > 0 {
		i := bytes.IndexByte(b, '\n')
		if i < 0 {
			if !w.discardLine && len(w.line)+len(b) <= maxMemoryLogLine {
				w.line = append(w.line, b...)
			} else {
				w.line = w.line[:0]
				w.discardLine = true
			}
			return
		}
		if !w.discardLine && len(w.line)+i <= maxMemoryLogLine {
			w.line = append(w.line, b[:i]...)
			w.parseLineLocked(w.line)
		}
		w.line = w.line[:0]
		w.discardLine = false
		b = b[i+1:]
	}
}

// resetLocked discards allocations from a failed subprocess before an offload
// retry starts another subprocess with the same writer.
func (w *memoryParsingWriter) resetLocked() {
	w.buffers = nil
	w.line = w.line[:0]
	w.discardLine = false
	w.currentModel = ""
	w.projectorDevice = ""
}

// discardDraftLocked removes allocations released when speculative setup fails.
// Caller holds runner.memoryMu.
func (w *memoryParsingWriter) discardDraftLocked() {
	for key := range w.buffers {
		if key.model == memoryModelDraft {
			delete(w.buffers, key)
		}
	}
	w.currentModel = memoryModelTarget
	w.updateRunnerMemoryLocked()
}

// parseLineLocked parses a single llama-server log line for memory tracking.
// Caller holds runner.memoryMu.
func (w *memoryParsingWriter) parseLineLocked(line []byte) {
	if event := serverLoadModelEventRegex.FindSubmatch(line); event != nil {
		if bytes.HasPrefix(event[1], []byte("failed to initialize speculative decoding context")) ||
			bytes.HasPrefix(event[1], []byte("speculative decoding not supported by this context")) {
			w.discardDraftLocked()
			return
		}
		if bytes.HasPrefix(event[1], []byte("speculative decoding context initialized")) {
			w.currentModel = memoryModelTarget
			return
		}
	}
	if bytes.HasPrefix(line, []byte("common_speculative_init_result: loading draft model")) ||
		bytes.HasPrefix(line, []byte("common_speculative_init_result: creating MTP draft context")) {
		w.currentModel = memoryModelDraft
		return
	}
	if bytes.HasPrefix(line, []byte("sched_reserve: reserving")) {
		for key := range w.buffers {
			if key.model == w.model() && key.component == "sched_reserve" {
				delete(w.buffers, key)
			}
		}
		w.updateRunnerMemoryLocked()
		return
	}
	if bytes.HasPrefix(line, []byte("load_tensors: loading model tensors")) {
		// A new tensor-load pass supersedes the current model's previous
		// buffers (e.g. a fit probe); other models' buffers are kept.
		for key := range w.buffers {
			if key.model == w.model() {
				delete(w.buffers, key)
			}
		}
		w.updateRunnerMemoryLocked()
		return
	}

	if match := deviceFreeRegex.FindSubmatch(line); match != nil {
		devName := string(match[1])
		if mib, err := strconv.ParseUint(string(match[2]), 10, 64); err == nil {
			if _, ok := w.runner.systemFreeAtLoad[devName]; !ok {
				w.runner.systemFreeAtLoad[devName] = mib * 1024 * 1024
			}
		}
	}
	if match := mmprojBackendRegex.FindSubmatch(line); match != nil {
		if backend := string(match[1]); isGPUBuffer(backend) {
			w.projectorDevice = deviceName(backend)
			w.updateRunnerMemoryLocked()
		}
	}
	if match := offloadedLayersRegex.FindSubmatch(line); match != nil {
		// Only the target's counts drive offload status; the draft
		// prints its own (e.g. "offloaded 6/6").
		if w.model() == memoryModelTarget {
			loaded, loadedErr := strconv.ParseUint(string(match[1]), 10, 64)
			total, totalErr := strconv.ParseUint(string(match[2]), 10, 64)
			if loadedErr == nil && totalErr == nil {
				w.runner.gpuLayers = loaded
				w.runner.totalLayers = total
			}
		}
	}
	if match := fitOverflowingLayersRegex.FindSubmatch(line); match != nil {
		overflowing, err := strconv.ParseUint(string(match[1]), 10, 64)
		if w.model() == memoryModelTarget && err == nil && overflowing > 0 {
			w.runner.gpuLayerOverflow += int(overflowing)
		}
	}
	if match := mmprojMemoryRegex.FindSubmatch(line); match != nil {
		if mib, err := strconv.ParseFloat(string(match[1]), 64); err == nil {
			w.setBufferLocked(memoryBufferKey{
				model:     memoryModelProjector,
				component: "mtmd",
				backend:   memoryBackendProjector,
				kind:      "model",
			}, uint64(mib*1024*1024), false)
		}
	}
	if match := bufferSizeRegex.FindSubmatch(line); match != nil {
		if mib, err := strconv.ParseFloat(string(match[4]), 64); err == nil {
			component := string(match[1])
			// The projector's compute buffers: mtmd_context at b12973.
			isProjector := component == "reserve_compute_meta" || component == "mtmd_context"
			if isProjector {
				// The mtmd estimate already includes its compute buffers.
				if _, ok := w.buffers[memoryBufferKey{model: memoryModelProjector, component: "mtmd", backend: memoryBackendProjector, kind: "model"}]; ok {
					return
				}
			}
			model := w.model()
			if isProjector {
				model = memoryModelProjector
			}
			// Model and KV lines can name several live same-key buffers.
			// Each scheduler reservation replaces the preceding reservation.
			accumulate := component != "sched_reserve"
			w.setBufferLocked(memoryBufferKey{
				model:     model,
				component: component,
				backend:   string(match[2]),
				kind:      string(match[3]),
			}, uint64(mib*1024*1024), accumulate)
		}
	}
}

// model returns the model currently being loaded in the subprocess stream.
func (w *memoryParsingWriter) model() string {
	if w.currentModel == "" {
		return memoryModelTarget
	}
	return w.currentModel
}

func (w *memoryParsingWriter) setBufferLocked(key memoryBufferKey, bytes uint64, accumulate bool) {
	if w.buffers == nil {
		w.buffers = make(map[memoryBufferKey]memoryBuffer)
	}
	if accumulate {
		bytes += w.buffers[key].bytes
	}
	w.buffers[key] = memoryBuffer{bytes: bytes}
	w.updateRunnerMemoryLocked()
}

func (w *memoryParsingWriter) updateRunnerMemoryLocked() {
	var total, gpu, modelFileBacked, cpuMappedModel, projector, cpuDraft, cpuTargetExtras uint64
	byDevice := w.runner.vramByDevice
	if byDevice == nil {
		byDevice = make(map[string]uint64)
	}
	clear(byDevice)

	for key, buffer := range w.buffers {
		total += buffer.bytes
		if key.backend == memoryBackendProjector {
			projector += buffer.bytes
			continue
		}
		if key.model == memoryModelDraft && !isGPUBuffer(key.backend) && !strings.HasSuffix(key.backend, "_Host") {
			cpuDraft += buffer.bytes
		}
		if key.model == memoryModelTarget && !isGPUBuffer(key.backend) && !strings.HasSuffix(key.backend, "_Host") &&
			(key.kind == "LoRA" || key.kind == "layer input" || key.kind == "rotation" || key.kind == "h_nextn" ||
				strings.HasPrefix(key.kind, "DSV4 ")) {
			cpuTargetExtras += buffer.bytes
		}
		if key.kind == "model" && key.model == memoryModelTarget {
			onGPU := isGPUBuffer(key.backend)
			mmapBacked := strings.HasSuffix(key.backend, "_Mapped")
			// Device copies and mmap views mirror the on-disk weights, so their
			// spans can overlap and double-count on partial offload. Repacked or
			// host-pinned CPU copies (e.g. CPU_REPACK) are separate real
			// allocations that never overlap the file, so keep them out of the base.
			if onGPU || mmapBacked {
				modelFileBacked += buffer.bytes
			}
			if !onGPU && mmapBacked {
				cpuMappedModel += buffer.bytes
			}
		}
		if isGPUBuffer(key.backend) {
			gpu += buffer.bytes
			byDevice[deviceName(key.backend)] += buffer.bytes
		}
	}

	if projector > 0 && w.projectorDevice != "" {
		// The estimate includes projector weights and compute memory.
		// Attribute it only after the loader reports a GPU backend; CPU
		// projector offload must not inflate GPU usage. If modalities use
		// different backends, charge the full estimate to the observed GPU
		// as a conservative bound: the estimate has no per-device breakdown.
		gpu += projector
		byDevice[w.projectorDevice] += projector
	}

	w.runner.memTotal = total
	w.runner.memGPU = gpu
	w.runner.memModelFileBacked = modelFileBacked
	w.runner.memCPUMappedModel = cpuMappedModel
	w.runner.memCPUDraft = cpuDraft
	w.runner.memCPUTargetExtras = cpuTargetExtras
	if w.projectorDevice == "" {
		w.runner.memCPUProjector = projector
	} else {
		w.runner.memCPUProjector = 0
	}
	w.runner.vramByDevice = byDevice
}

// deviceLogName returns llama-server's log name for gpu.
func (s *llamaServerRunner) deviceLogName(gpu ml.DeviceInfo) string {
	if name, ok := s.deviceLogNames[gpu.DeviceID]; ok {
		return name
	}
	return gpu.Name
}

// visibleDevicesEnvVars: per library, env vars that renumber child devices.
var visibleDevicesEnvVars = map[string][]string{
	"CUDA":   {"CUDA_VISIBLE_DEVICES"},
	"ROCm":   {"ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"},
	"Vulkan": {"GGML_VK_VISIBLE_DEVICES"},
}

// runnerDeviceLogNames maps GPUs to log names: filtered libraries renumber
// from zero in gpus order; unfiltered keep discovery names. The environment
// must be built with ml.GetDevicesEnv(gpus) so its visible-device lists follow
// the same slice order as the child's device numbering.
func runnerDeviceLogNames(gpus []ml.DeviceInfo, env map[string]string) map[ml.DeviceID]string {
	names := make(map[ml.DeviceID]string, len(gpus))
	ordinals := map[string]int{}
	for _, gpu := range gpus {
		prefix := strings.TrimRight(gpu.Name, "0123456789")
		filtered := false
		for _, key := range visibleDevicesEnvVars[gpu.Library] {
			if env[key] != "" {
				filtered = true
				break
			}
		}
		if !filtered || prefix == "" || prefix == gpu.Name {
			names[gpu.DeviceID] = gpu.Name
			continue
		}
		names[gpu.DeviceID] = prefix + strconv.Itoa(ordinals[prefix])
		ordinals[prefix]++
	}
	return names
}

// VRAMByGPU returns the VRAM used by this runner on the specified device.
// The values are parsed from llama-server's buffer size log output during model load
// (model tensors + KV cache + compute buffers).
func (s *llamaServerRunner) VRAMByGPU(id ml.DeviceID) uint64 {
	s.memoryMu.RLock()
	defer s.memoryMu.RUnlock()

	// Device filtering can renumber the child's log names, so use the
	// mapping built for this runner's launch environment.
	for _, gpu := range s.gpus {
		if gpu.DeviceID == id {
			return s.vramByDevice[s.deviceLogName(gpu)]
		}
	}
	return 0
}
