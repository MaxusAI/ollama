package server

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/google/go-cmp/cmp"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/fs/gguf"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/model/parsers"
	"github.com/ollama/ollama/openai"
	ollamatemplate "github.com/ollama/ollama/template"
	"github.com/ollama/ollama/types/model"
)

// testPropsMap creates a ToolPropertiesMap from a map (convenience function for tests)
func testPropsMap(m map[string]api.ToolProperty) *api.ToolPropertiesMap {
	props := api.NewToolPropertiesMap()
	for k, v := range m {
		props.Set(k, v)
	}
	return props
}

// testArgs creates ToolCallFunctionArguments from a map (convenience function for tests)
func testArgs(m map[string]any) api.ToolCallFunctionArguments {
	args := api.NewToolCallFunctionArguments()
	for k, v := range m {
		args.Set(k, v)
	}
	return args
}

// argsComparer provides cmp options for comparing ToolCallFunctionArguments by value
var argsComparer = cmp.Comparer(func(a, b api.ToolCallFunctionArguments) bool {
	return cmp.Equal(a.ToMap(), b.ToMap())
})

type mockRunner struct {
	llm.LlamaServer

	// CompletionRequest is only valid until the next call to Completion
	llm.CompletionRequest
	llm.CompletionResponse
	CompletionFn func(context.Context, llm.CompletionRequest, func(llm.CompletionResponse)) error
	ChatRequest  llm.ChatRequest
	ChatResponse llm.ChatResponse
	ChatFn       func(context.Context, llm.ChatRequest, func(llm.ChatResponse)) error
	Template     string
	TemplateFn   func(context.Context, llm.ChatRequest) (string, error)
	DetokenizeFn func(context.Context, []int) (string, error)
	// TokenizeSegmentsFn, if set, tokenizes segmented prompts; otherwise
	// they are tokenized whole.
	TokenizeSegmentsFn func(context.Context, string, []llm.PromptSegment) ([]int, error)
	contextLength      int
}

func (m *mockRunner) TokenizeSegments(ctx context.Context, prompt string, segments []llm.PromptSegment) ([]int, error) {
	if m.TokenizeSegmentsFn != nil {
		return m.TokenizeSegmentsFn(ctx, prompt, segments)
	}
	return m.Tokenize(ctx, prompt)
}

func (m *mockRunner) Completion(ctx context.Context, r llm.CompletionRequest, fn func(r llm.CompletionResponse)) error {
	m.CompletionRequest = r
	if m.CompletionFn != nil {
		return m.CompletionFn(ctx, r, fn)
	}
	fn(m.CompletionResponse)
	return nil
}

func (m *mockRunner) Chat(ctx context.Context, r llm.ChatRequest, fn func(llm.ChatResponse)) error {
	m.ChatRequest = r
	if m.ChatFn != nil {
		return m.ChatFn(ctx, r, fn)
	}
	fn(m.ChatResponse)
	return nil
}

func (m *mockRunner) ApplyChatTemplate(ctx context.Context, r llm.ChatRequest) (string, error) {
	m.ChatRequest = r
	if m.TemplateFn != nil {
		return m.TemplateFn(ctx, r)
	}
	return m.Template, nil
}

func (m *mockRunner) Detokenize(ctx context.Context, tokens []int) (string, error) {
	if m.DetokenizeFn != nil {
		return m.DetokenizeFn(ctx, tokens)
	}
	return "", nil
}

func (mockRunner) Tokenize(_ context.Context, s string) (tokens []int, err error) {
	for range strings.Fields(s) {
		tokens = append(tokens, len(tokens))
	}

	return tokens, err
}

func (mockRunner) Ping(_ context.Context) error { return nil }

func (m mockRunner) ContextLength() int { return m.contextLength }

func TestLlamaServerConfigForModelSplitPaths(t *testing.T) {
	m := &Model{
		Digest:          strings.Repeat("a", 64),
		DraftPath:       "draft-00001-of-00002.gguf",
		DraftShardPaths: []string{"draft-00002-of-00002.gguf"},
	}

	got := llamaServerConfigForModel(m)
	if got.ManifestDigest != m.Digest {
		t.Fatalf("manifest digest = %q, want %q", got.ManifestDigest, m.Digest)
	}
	if got.DraftModelPath != m.DraftPath {
		t.Fatalf("draft model path = %q, want %q", got.DraftModelPath, m.DraftPath)
	}
	if !slices.Equal(got.DraftModelShardPaths, m.DraftShardPaths) {
		t.Fatalf("draft shard paths = %q, want %q", got.DraftModelShardPaths, m.DraftShardPaths)
	}

	got.DraftModelShardPaths[0] = "changed"
	if m.DraftShardPaths[0] == "changed" {
		t.Fatal("llama-server config aliases model shard slices")
	}
}

func TestOptionsForPromptUsesEffectiveContextLength(t *testing.T) {
	opts := &api.Options{Runner: api.Runner{NumCtx: 4096}}

	got := optionsForPrompt(opts, &mockRunner{contextLength: 2048})
	if got == opts {
		t.Fatal("expected copied options")
	}
	if got.NumCtx != 2048 {
		t.Fatalf("NumCtx = %d, want 2048", got.NumCtx)
	}
	if opts.NumCtx != 4096 {
		t.Fatalf("original NumCtx mutated to %d", opts.NumCtx)
	}
}

func TestOptionsForPromptLeavesLargerRunnerContext(t *testing.T) {
	opts := &api.Options{Runner: api.Runner{NumCtx: 2048}}

	got := optionsForPrompt(opts, &mockRunner{contextLength: 4096})
	if got != opts {
		t.Fatal("expected original options when runner context is larger")
	}
}

func newMockServer(mock *mockRunner) func(ml.SystemInfo, []ml.DeviceInfo, string, *gguf.Model, []string, []string, api.Options, int, llm.LlamaServerConfig) (llm.LlamaServer, error) {
	return func(_ ml.SystemInfo, _ []ml.DeviceInfo, _ string, _ *gguf.Model, _, _ []string, _ api.Options, _ int, _ llm.LlamaServerConfig) (llm.LlamaServer, error) {
		return mock, nil
	}
}

func newServerWithMockRunner(t *testing.T, mock *mockRunner) *Server {
	t.Helper()

	s := &Server{
		sched: &Scheduler{
			pendingReqCh:    make(chan *LlmRequest, 1),
			finishedReqCh:   make(chan *LlmRequest, 1),
			expiredCh:       make(chan *runnerRef, 1),
			unloadedCh:      make(chan any, 1),
			loaded:          make(map[string]*runnerRef),
			newServerFn:     newMockServer(mock),
			getGpuFn:        getGpuFn,
			getSystemInfoFn: getSystemInfoFn,
			waitForRecovery: 250 * time.Millisecond,
			loadFn: func(req *LlmRequest, _ ml.SystemInfo, _ []ml.DeviceInfo, _ bool) bool {
				req.successCh <- &runnerRef{llama: mock}
				return false
			},
		},
	}
	go s.sched.Run(t.Context())

	return s
}

func TestOpenAICompletionsStreamRunnerError(t *testing.T) {
	gin.SetMode(gin.TestMode)
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	createParserModel(t, &Server{}, "stream-error", "")

	const partial = "partial text"
	const failure = "runner failed during generation"
	for _, tc := range []struct {
		name        string
		sendPartial bool
		status      int
		contentType string
	}{
		{"before output", false, http.StatusInternalServerError, "application/json"},
		{"after partial output", true, http.StatusOK, "text/event-stream"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			mock := &mockRunner{
				CompletionFn: func(_ context.Context, _ llm.CompletionRequest, yield func(llm.CompletionResponse)) error {
					if tc.sendPartial {
						yield(llm.CompletionResponse{Content: partial})
					}
					return errors.New(failure)
				},
			}
			s := newServerWithMockRunner(t, mock)
			routes, err := s.GenerateRoutes()
			if err != nil {
				t.Fatal(err)
			}
			srv := httptest.NewServer(routes)
			defer srv.Close()

			req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, srv.URL+"/v1/completions",
				strings.NewReader(`{"model":"stream-error","prompt":"test","stream":true}`))
			if err != nil {
				t.Fatal(err)
			}
			req.Header.Set("Content-Type", "application/json")
			resp, err := srv.Client().Do(req)
			if err != nil {
				t.Fatal(err)
			}
			defer resp.Body.Close()

			body, err := io.ReadAll(resp.Body)
			if err != nil {
				t.Fatal(err)
			}
			if resp.StatusCode != tc.status || !strings.HasPrefix(resp.Header.Get("Content-Type"), tc.contentType) {
				t.Fatalf("status = %d, Content-Type = %q, body = %q", resp.StatusCode, resp.Header.Get("Content-Type"), body)
			}

			payload := string(body)
			if tc.sendPartial {
				frames := strings.Split(strings.TrimSpace(payload), "\n\n")
				if len(frames) != 3 || frames[2] != "data: [DONE]" {
					t.Fatalf("expected content, error, and [DONE] frames, got %q", frames)
				}
				content, contentOK := strings.CutPrefix(frames[0], "data: ")
				eventError, errorOK := strings.CutPrefix(frames[1], "data: ")
				if !contentOK || !errorOK {
					t.Fatalf("expected SSE data frames, got %q", frames)
				}
				var chunk openai.CompletionChunk
				if err := json.Unmarshal([]byte(content), &chunk); err != nil {
					t.Fatal(err)
				}
				if len(chunk.Choices) != 1 || chunk.Choices[0].Text != partial {
					t.Fatalf("expected partial text %q, got %+v", partial, chunk.Choices)
				}
				payload = eventError
			}

			var envelope openai.ErrorResponse
			if err := json.Unmarshal([]byte(payload), &envelope); err != nil {
				t.Fatal(err)
			}
			if envelope.Error.Type != "api_error" || envelope.Error.Message != failure {
				t.Fatalf("expected api_error with message %q, got %+v", failure, envelope.Error)
			}
		})
	}
}

func TestEmbeddingHandlersUseRunnerSelection(t *testing.T) {
	gin.SetMode(gin.TestMode)
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	writeShowManifestVariant(t, "embed-ggml", manifest.RunnerGGML, manifest.FormatGGUF, model.ConfigV2{
		ModelFormat:  manifest.FormatGGUF,
		Capabilities: []string{string(model.CapabilityEmbedding)},
	}, map[string]any{
		"general.architecture": "llama",
	})
	writeShowManifestVariant(t, "embed-mlx", manifest.RunnerMLX, manifest.FormatSafetensors, model.ConfigV2{
		ModelFormat:  manifest.FormatSafetensors,
		Capabilities: []string{string(model.CapabilityEmbedding)},
	}, nil)
	writeManifestListFixture(t, "Embed-List",
		manifestListFixtureChild{name: "embed-ggml", runner: manifest.RunnerGGML, format: manifest.FormatGGUF},
		manifestListFixtureChild{name: "embed-mlx", runner: manifest.RunnerMLX, format: manifest.FormatSafetensors},
	)

	tests := []struct {
		name    string
		handler func(*Server) func(*gin.Context)
		body    any
	}{
		{
			name:    "embed",
			handler: func(s *Server) func(*gin.Context) { return s.EmbedHandler },
			body: api.EmbedRequest{
				Model:  "embed-list",
				Runner: manifest.RunnerMLX,
				Input:  "",
			},
		},
		{
			name:    "embeddings",
			handler: func(s *Server) func(*gin.Context) { return s.EmbeddingsHandler },
			body: api.EmbeddingRequest{
				Model:  "embed-list",
				Runner: manifest.RunnerMLX,
				Prompt: "",
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			selectedRunner := make(chan string, 1)
			mock := &mockRunner{}
			s := &Server{
				sched: &Scheduler{
					pendingReqCh:    make(chan *LlmRequest, 1),
					finishedReqCh:   make(chan *LlmRequest, 1),
					expiredCh:       make(chan *runnerRef, 1),
					unloadedCh:      make(chan any, 1),
					loaded:          make(map[string]*runnerRef),
					newServerFn:     newMockServer(mock),
					getGpuFn:        getGpuFn,
					getSystemInfoFn: getSystemInfoFn,
					waitForRecovery: 250 * time.Millisecond,
					loadFn: func(req *LlmRequest, _ ml.SystemInfo, _ []ml.DeviceInfo, _ bool) bool {
						selectedRunner <- req.model.Runner
						req.successCh <- &runnerRef{llama: mock}
						return false
					},
				},
			}
			go s.sched.Run(t.Context())

			w := createRequest(t, tt.handler(s), tt.body)
			if w.Code != http.StatusOK {
				t.Fatalf("status = %d, want %d: %s", w.Code, http.StatusOK, w.Body.String())
			}

			select {
			case got := <-selectedRunner:
				if got != manifest.RunnerMLX {
					t.Fatalf("scheduled runner = %q, want %q", got, manifest.RunnerMLX)
				}
			case <-time.After(time.Second):
				t.Fatal("timed out waiting for scheduler")
			}
		})
	}
}

func createMinimalGGUFModel(t *testing.T, s *Server, name string, kv gguftest.KV, tmpl string, info map[string]any) {
	t.Helper()

	base := gguftest.KV{
		"general.architecture":          "llama",
		"llama.block_count":             uint32(1),
		"llama.context_length":          uint32(8192),
		"llama.embedding_length":        uint32(4096),
		"llama.attention.head_count":    uint32(32),
		"llama.attention.head_count_kv": uint32(8),
		"tokenizer.ggml.tokens":         []string{""},
		"tokenizer.ggml.scores":         []float32{0},
		"tokenizer.ggml.token_type":     []int32{0},
	}
	for k, v := range kv {
		base[k] = v
	}

	_, digest := createBinFile(t, base, []*gguftest.Tensor{
		{Name: "token_embd.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
	})

	w := createRequest(t, s.CreateHandler, api.CreateRequest{
		Model:    name,
		Files:    map[string]string{"file.gguf": digest},
		Template: tmpl,
		Info:     info,
		Stream:   &stream,
	})
	if w.Code != http.StatusOK {
		t.Fatalf("expected status 200 creating model, got %d: %s", w.Code, w.Body.String())
	}
}

func TestChatModeForModel(t *testing.T) {
	t.Setenv("OLLAMA_GO_TEMPLATE", "")
	if got := chatModeForModel(&Model{HasChatTemplate: true, HasGoTemplate: true}); got != chatExecutionModeRendered {
		t.Fatalf("chatModeForModel with default go template env = %v, want rendered", got)
	}

	t.Setenv("OLLAMA_GO_TEMPLATE", "0")
	if got := chatModeForModel(&Model{HasChatTemplate: true, HasGoTemplate: true}); got != chatExecutionModeNative {
		t.Fatalf("chatModeForModel with go template env disabled = %v, want chat_template route", got)
	}

	t.Setenv("OLLAMA_GO_TEMPLATE", "1")
	if got := chatModeForModel(&Model{HasChatTemplate: true, HasGoTemplate: true}); got != chatExecutionModeRendered {
		t.Fatalf("chatModeForModel with go template env enabled = %v, want rendered", got)
	}

	t.Setenv("OLLAMA_GO_TEMPLATE", "1")
	if got := chatModeForModel(&Model{HasChatTemplate: true, HasGoTemplate: true, PreferChatTemplate: true}); got != chatExecutionModeRendered {
		t.Fatalf("chatModeForModel with explicit go template env and chat_template preference = %v, want rendered", got)
	}

	t.Setenv("OLLAMA_GO_TEMPLATE", "")
	if got := chatModeForModel(&Model{HasChatTemplate: true, HasGoTemplate: true, PreferChatTemplate: true}); got != chatExecutionModeNative {
		t.Fatalf("chatModeForModel with default go template env and chat_template preference = %v, want chat_template route", got)
	}

	t.Setenv("OLLAMA_GO_TEMPLATE", "0")
	parserModel := &Model{Config: model.ConfigV2{Parser: "gemma4"}, HasChatTemplate: true}
	if got := chatModeForModel(parserModel); got != chatExecutionModeRendered {
		t.Fatalf("chatModeForModel with parser = %v, want rendered", got)
	}
	if got := llamaServerConfigForModel(parserModel); !got.DisableJinja {
		t.Fatalf("llamaServerConfigForModel with parser should disable jinja")
	}

	rendererModel := &Model{Config: model.ConfigV2{Renderer: "gemma3"}, HasChatTemplate: true}
	if got := chatModeForModel(rendererModel); got != chatExecutionModeRendered {
		t.Fatalf("chatModeForModel with renderer = %v, want rendered", got)
	}
	if got := llamaServerConfigForModel(rendererModel); !got.DisableJinja {
		t.Fatalf("llamaServerConfigForModel with renderer should disable jinja")
	}

	if got := chatModeForModel(&Model{Config: model.ConfigV2{ModelFormat: "safetensors"}, HasChatTemplate: true}); got != chatExecutionModeRendered {
		t.Fatalf("chatModeForModel with MLX = %v, want rendered", got)
	}

	harmonyTemplate, err := ollamatemplate.Parse("<|start|><|end|>")
	if err != nil {
		t.Fatal(err)
	}
	if got := chatModeForModel(&Model{Config: model.ConfigV2{ModelFamily: "gptoss"}, Template: harmonyTemplate, HasChatTemplate: true}); got != chatExecutionModeRendered {
		t.Fatalf("chatModeForModel with harmony = %v, want rendered", got)
	}

	t.Setenv("OLLAMA_GO_TEMPLATE", "")
	if got := chatModeForModel(&Model{Config: model.ConfigV2{ModelFamily: "unknown"}, HasChatTemplate: true}); got != chatExecutionModeNative {
		t.Fatalf("chatModeForModel without Go TEMPLATE = %v, want chat_template route", got)
	}
	if got := llamaServerConfigForModel(&Model{Config: model.ConfigV2{ModelFamily: "unknown"}, HasChatTemplate: true}); got.DisableJinja {
		t.Fatalf("llamaServerConfigForModel with GGUF chat_template should not disable jinja")
	}

	goTemplateModel := &Model{Config: model.ConfigV2{ModelFamily: "unknown"}, HasGoTemplate: true}
	if got := chatModeForModel(goTemplateModel); got != chatExecutionModeRendered {
		t.Fatalf("chatModeForModel with generic Go TEMPLATE = %v, want rendered", got)
	}
	if got := llamaServerConfigForModel(goTemplateModel); !got.DisableJinja {
		t.Fatalf("llamaServerConfigForModel with Go TEMPLATE should disable jinja")
	}
}

func TestChatHandlerChatTemplateRoute(t *testing.T) {
	t.Setenv("OLLAMA_CONTEXT_LENGTH", "4096")
	t.Setenv("OLLAMA_GO_TEMPLATE", "")
	gin.SetMode(gin.TestMode)

	mock := mockRunner{
		ChatFn: func(_ context.Context, req llm.ChatRequest, fn func(llm.ChatResponse)) error {
			fn(llm.ChatResponse{
				Message:               api.Message{Role: "assistant", Content: "chat template response"},
				Done:                  true,
				DoneReason:            llm.DoneReasonStop,
				PromptEvalCount:       2,
				PromptEvalCachedCount: testIntPtr(1),
				PromptEvalDuration:    time.Millisecond,
				EvalCount:             2,
				EvalDuration:          2 * time.Millisecond,
			})
			return nil
		},
	}
	s := newServerWithMockRunner(t, &mock)
	createMinimalGGUFModel(t, s, "chat-template", gguftest.KV{
		"tokenizer.chat_template": "{{ messages[0]['content'] }}",
	}, "", nil)

	stream := false
	w := createRequest(t, s.ChatHandler, api.ChatRequest{
		Model: "chat-template",
		Messages: []api.Message{
			{Role: "user", Content: "hello"},
		},
		Stream: &stream,
	})
	if w.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d: %s", w.Code, w.Body.String())
	}

	var actual api.ChatResponse
	if err := json.Unmarshal(w.Body.Bytes(), &actual); err != nil {
		t.Fatal(err)
	}
	if actual.Message.Content != "chat template response" {
		t.Fatalf("expected chat template response, got %q", actual.Message.Content)
	}
	if actual.PromptEvalCount != 2 || actual.PromptEvalCachedCount == nil || *actual.PromptEvalCachedCount != 1 {
		t.Errorf("prompt counts = (%d, %v), want (2, 1)", actual.PromptEvalCount, actual.PromptEvalCachedCount)
	}
	if len(mock.ChatRequest.Messages) != 1 || mock.ChatRequest.Messages[0].Content != "hello" {
		t.Fatalf("chat_template request messages = %#v", mock.ChatRequest.Messages)
	}
	if !mock.ChatRequest.Shift {
		t.Fatal("expected chat_template route to preserve default cache_prompt shift")
	}
}

func TestChatHandlerChatTemplateRouteTruncatesMessages(t *testing.T) {
	t.Setenv("OLLAMA_CONTEXT_LENGTH", "4096")
	t.Setenv("OLLAMA_GO_TEMPLATE", "")
	gin.SetMode(gin.TestMode)

	mock := mockRunner{
		contextLength: 6,
		TemplateFn: func(_ context.Context, req llm.ChatRequest) (string, error) {
			var b strings.Builder
			for _, msg := range req.Messages {
				b.WriteString(msg.Role)
				b.WriteByte(' ')
				b.WriteString(msg.Content)
				b.WriteByte(' ')
			}
			return b.String(), nil
		},
		ChatFn: func(_ context.Context, req llm.ChatRequest, fn func(llm.ChatResponse)) error {
			fn(llm.ChatResponse{
				Message:    api.Message{Role: "assistant", Content: "ok"},
				Done:       true,
				DoneReason: llm.DoneReasonStop,
			})
			return nil
		},
	}
	s := newServerWithMockRunner(t, &mock)
	createMinimalGGUFModel(t, s, "chat-template-truncate", gguftest.KV{
		"tokenizer.chat_template": "{{ messages[0]['content'] }}",
	}, "", nil)

	stream := false
	w := createRequest(t, s.ChatHandler, api.ChatRequest{
		Model: "chat-template-truncate",
		Messages: []api.Message{
			{Role: "system", Content: "sys"},
			{Role: "user", Content: "old one two three four"},
			{Role: "assistant", Content: "old answer one two"},
			{Role: "user", Content: "new ask"},
		},
		Stream: &stream,
		Options: map[string]any{
			"num_ctx": 6,
		},
	})
	if w.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d: %s", w.Code, w.Body.String())
	}

	if len(mock.ChatRequest.Messages) != 2 {
		t.Fatalf("chat_template request messages = %#v", mock.ChatRequest.Messages)
	}
	if !cmp.Equal(mock.ChatRequest.Messages[0], api.Message{Role: "system", Content: "sys"}) {
		t.Fatalf("first message = %#v", mock.ChatRequest.Messages[0])
	}
	if !cmp.Equal(mock.ChatRequest.Messages[1], api.Message{Role: "user", Content: "new ask"}) {
		t.Fatalf("second message = %#v", mock.ChatRequest.Messages[1])
	}
}

func TestChatHandlerTemplateEnvUsesRenderedRoute(t *testing.T) {
	t.Setenv("OLLAMA_CONTEXT_LENGTH", "4096")
	t.Setenv("OLLAMA_GO_TEMPLATE", "1")
	gin.SetMode(gin.TestMode)

	mock := mockRunner{
		CompletionResponse: llm.CompletionResponse{
			Content:    "go template response",
			Done:       true,
			DoneReason: llm.DoneReasonStop,
		},
	}
	s := newServerWithMockRunner(t, &mock)
	createMinimalGGUFModel(t, s, "go-template", gguftest.KV{
		"tokenizer.chat_template": "{{ messages[0]['content'] }}",
	}, "{{ range .Messages }}{{ .Role }}: {{ .Content }}\n{{ end }}", nil)

	stream := false
	w := createRequest(t, s.ChatHandler, api.ChatRequest{
		Model: "go-template",
		Messages: []api.Message{
			{Role: "user", Content: "hello"},
		},
		Stream: &stream,
	})
	if w.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d: %s", w.Code, w.Body.String())
	}
	if mock.ChatRequest.Messages != nil {
		t.Fatalf("expected rendered route, chat_template request was recorded: %#v", mock.ChatRequest)
	}
	if !strings.Contains(mock.CompletionRequest.Prompt, "user: hello") {
		t.Fatalf("expected rendered prompt, got %q", mock.CompletionRequest.Prompt)
	}
}

func TestChatHandlerFallbackParserKeepsTextAndToolCalls(t *testing.T) {
	gin.SetMode(gin.TestMode)
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	t.Setenv("OLLAMA_CONTEXT_LENGTH", "4096")
	t.Setenv("OLLAMA_GO_TEMPLATE", "1")

	const content = "Let me check the weather. "
	mock := mockRunner{CompletionResponse: llm.CompletionResponse{
		Content:    content + `<tool_call>{"name":"get_weather","arguments":{"location":"Paris"}}</tool_call>`,
		Done:       true,
		DoneReason: llm.DoneReasonStop,
	}}
	s := newServerWithMockRunner(t, &mock)
	createMinimalGGUFModel(t, s, "tagged-tools", nil, `{{if .Tools}}{{.Tools}}{{end}}
{{range .Messages}}{{.Content}}{{if .ToolCalls}}<tool_call>{{range .ToolCalls}}{"name":"{{.Function.Name}}","arguments":{{.Function.Arguments}}}{{end}}</tool_call>{{end}}{{end}}`, nil)

	for _, tt := range []struct {
		name   string
		stream bool
	}{{"streaming", true}, {"non-streaming", false}} {
		t.Run(tt.name, func(t *testing.T) {
			w := createRequest(t, s.ChatHandler, api.ChatRequest{
				Model:    "tagged-tools",
				Messages: []api.Message{{Role: "user", Content: "Weather in Paris?"}},
				Tools:    getTestTools()[:1],
				Stream:   &tt.stream,
			})
			if w.Code != http.StatusOK {
				t.Fatalf("status = %d, want 200: %s", w.Code, w.Body.String())
			}
			var response api.ChatResponse
			if err := json.NewDecoder(w.Body).Decode(&response); err != nil {
				t.Fatal(err)
			}
			if got := response.Message.Content; got != content {
				t.Errorf("content = %q, want %q", got, content)
			}
			calls := response.Message.ToolCalls
			if len(calls) != 1 || calls[0].ID == "" || calls[0].Function.Name != "get_weather" {
				t.Fatalf("tool calls = %+v, want a get_weather call with an ID", calls)
			}
			if got, _ := calls[0].Function.Arguments.Get("location"); got != "Paris" {
				t.Errorf("location = %v, want Paris", got)
			}
		})
	}
}

func TestChatHandlerHarmonyPreservesStructuralTokens(t *testing.T) {
	t.Setenv("OLLAMA_CONTEXT_LENGTH", "4096")
	t.Setenv("OLLAMA_GO_TEMPLATE", "")
	gin.SetMode(gin.TestMode)

	mock := mockRunner{
		CompletionResponse: llm.CompletionResponse{
			Done:       true,
			DoneReason: llm.DoneReasonStop,
		},
	}
	s := newServerWithMockRunner(t, &mock)
	createMinimalGGUFModel(t, s, "gpt-oss-harmony", nil, "<|start|><|end|>{{ range .Messages }}{{ .Content }}{{ end }}", map[string]any{
		"model_family": "gptoss",
		"capabilities": []any{"completion", "tools", "thinking"},
	})

	stream := false
	w := createRequest(t, s.ChatHandler, api.ChatRequest{
		Model: "gpt-oss-harmony",
		Messages: []api.Message{
			{Role: "user", Content: "hello"},
		},
		Tools: []api.Tool{{
			Type: "function",
			Function: api.ToolFunction{
				Name:        "get_weather",
				Description: "Get weather",
				Parameters: api.ToolFunctionParameters{
					Type: "object",
					Properties: testPropsMap(map[string]api.ToolProperty{
						"location": {Type: api.PropertyType{"string"}},
					}),
				},
			},
		}},
		Stream: &stream,
	})
	if w.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d: %s", w.Code, w.Body.String())
	}
	for _, token := range []string{"<|start|>", "<|message|>", "<|channel|>", "<|constrain|>"} {
		if !slices.Contains(mock.CompletionRequest.PreservedTokens, token) {
			t.Fatalf("expected preserved tokens to contain %q, got %#v", token, mock.CompletionRequest.PreservedTokens)
		}
	}
	if slices.Contains(mock.CompletionRequest.PreservedTokens, "<|call|>") {
		t.Fatalf("expected preserved tokens not to contain Harmony call terminator, got %#v", mock.CompletionRequest.PreservedTokens)
	}
	if mock.CompletionRequest.Options != nil && slices.Contains(mock.CompletionRequest.Options.Stop, "<|call|>") {
		t.Fatalf("expected stop sequences not to be patched with Harmony call terminator, got %#v", mock.CompletionRequest.Options)
	}
}

func TestParserNameForModelDoesNotChangeConfig(t *testing.T) {
	tmpl, err := ollamatemplate.Parse("<|start|><|end|>")
	if err != nil {
		t.Fatal(err)
	}
	m := &Model{Config: model.ConfigV2{ModelFamily: "gptoss"}, Template: tmpl}
	if got := parserNameForModel(m); got != "harmony" {
		t.Fatalf("parser = %q, want harmony", got)
	}
	if m.Config.Parser != "" {
		t.Fatalf("model parser changed to %q", m.Config.Parser)
	}
	m.Config.Parser = "gemma4"
	if got := parserNameForModel(m); got != "gemma4" {
		t.Fatalf("explicit parser = %q, want gemma4", got)
	}
}

func TestGenerateHandlerChatTemplateRoute(t *testing.T) {
	t.Setenv("OLLAMA_CONTEXT_LENGTH", "4096")
	t.Setenv("OLLAMA_GO_TEMPLATE", "")
	gin.SetMode(gin.TestMode)

	t.Run("uses GGUF chat_template when no Go TEMPLATE exists", func(t *testing.T) {
		mock := mockRunner{
			TemplateFn: func(_ context.Context, req llm.ChatRequest) (string, error) {
				if len(req.Messages) != 1 || req.Messages[0].Role != "user" || req.Messages[0].Content != "hello" {
					t.Fatalf("chat template messages = %#v", req.Messages)
				}
				return "native-template: hello", nil
			},
			CompletionResponse: llm.CompletionResponse{
				Content:            "ok",
				Done:               true,
				DoneReason:         llm.DoneReasonStop,
				PromptEvalCount:    1,
				PromptEvalDuration: time.Millisecond,
				EvalCount:          1,
				EvalDuration:       time.Millisecond,
			},
		}
		s := newServerWithMockRunner(t, &mock)
		createMinimalGGUFModel(t, s, "generate-chat-template", gguftest.KV{
			"tokenizer.chat_template": "{{ messages[0]['content'] }}",
		}, "", nil)

		stream := false
		w := createRequest(t, s.GenerateHandler, api.GenerateRequest{
			Model:  "generate-chat-template",
			Prompt: "hello",
			Stream: &stream,
		})
		if w.Code != http.StatusOK {
			t.Fatalf("expected status 200, got %d: %s", w.Code, w.Body.String())
		}
		if mock.CompletionRequest.Prompt != "native-template: hello" {
			t.Fatalf("completion prompt = %q, want native chat_template prompt", mock.CompletionRequest.Prompt)
		}
		if mock.CompletionRequest.LeadingBOS != "" {
			t.Fatalf("native chat_template prompt should not add leading BOS, got %q", mock.CompletionRequest.LeadingBOS)
		}
	})

	t.Run("uses preferred GGUF chat_template over Go TEMPLATE", func(t *testing.T) {
		mock := mockRunner{
			TemplateFn: func(_ context.Context, req llm.ChatRequest) (string, error) {
				if len(req.Messages) != 1 || req.Messages[0].Content != "hello" {
					t.Fatalf("chat template messages = %#v", req.Messages)
				}
				return "preferred-native-template: hello", nil
			},
		}
		s := newServerWithMockRunner(t, &mock)
		createMinimalGGUFModel(t, s, "generate-preferred-chat-template", gguftest.KV{
			"tokenizer.chat_template": "{% if tools %}{{ tools }}{% endif %}{{ messages[0]['content'] }}",
		}, "{{ range .Messages }}go-template: {{ .Content }}{{ end }}", nil)

		w := createRequest(t, s.GenerateHandler, api.GenerateRequest{
			Model:           "generate-preferred-chat-template",
			Prompt:          "hello",
			DebugRenderOnly: true,
		})
		if w.Code != http.StatusOK {
			t.Fatalf("expected status 200, got %d: %s", w.Code, w.Body.String())
		}

		var actual api.GenerateResponse
		if err := json.Unmarshal(w.Body.Bytes(), &actual); err != nil {
			t.Fatal(err)
		}
		if actual.DebugInfo == nil || actual.DebugInfo.RenderedTemplate != "preferred-native-template: hello" {
			t.Fatalf("rendered template = %#v, want preferred native chat_template", actual.DebugInfo)
		}
	})

	t.Run("falls back to default raw-like template without chat_template", func(t *testing.T) {
		mock := mockRunner{
			TemplateFn: func(context.Context, llm.ChatRequest) (string, error) {
				t.Fatal("native chat template should not be used without tokenizer.chat_template")
				return "", nil
			},
		}
		s := newServerWithMockRunner(t, &mock)
		createMinimalGGUFModel(t, s, "generate-no-chat-template", nil, "", nil)

		w := createRequest(t, s.GenerateHandler, api.GenerateRequest{
			Model:           "generate-no-chat-template",
			Prompt:          "plain prompt",
			DebugRenderOnly: true,
		})
		if w.Code != http.StatusOK {
			t.Fatalf("expected status 200, got %d: %s", w.Code, w.Body.String())
		}

		var actual api.GenerateResponse
		if err := json.Unmarshal(w.Body.Bytes(), &actual); err != nil {
			t.Fatal(err)
		}
		if actual.DebugInfo == nil || actual.DebugInfo.RenderedTemplate != "plain prompt" {
			t.Fatalf("rendered template = %#v, want raw-like default template", actual.DebugInfo)
		}
	})

	t.Run("prepends deprecated context to native chat template prompt", func(t *testing.T) {
		mock := mockRunner{
			TemplateFn: func(_ context.Context, req llm.ChatRequest) (string, error) {
				if len(req.Messages) != 1 || req.Messages[0].Content != "next" {
					t.Fatalf("chat template messages = %#v", req.Messages)
				}
				return "native-template: next", nil
			},
			DetokenizeFn: func(_ context.Context, tokens []int) (string, error) {
				if !slices.Equal(tokens, []int{1, 2}) {
					t.Fatalf("detokenize tokens = %#v", tokens)
				}
				return "prior context ", nil
			},
			CompletionResponse: llm.CompletionResponse{
				Content:    "ok",
				Done:       true,
				DoneReason: llm.DoneReasonStop,
			},
		}
		s := newServerWithMockRunner(t, &mock)
		createMinimalGGUFModel(t, s, "generate-chat-template-context", gguftest.KV{
			"tokenizer.chat_template": "{{ messages[0]['content'] }}",
		}, "", nil)

		stream := false
		w := createRequest(t, s.GenerateHandler, api.GenerateRequest{
			Model:   "generate-chat-template-context",
			Prompt:  "next",
			Context: []int{1, 2},
			Stream:  &stream,
		})
		if w.Code != http.StatusOK {
			t.Fatalf("expected status 200, got %d: %s", w.Code, w.Body.String())
		}
		if mock.CompletionRequest.Prompt != "prior context native-template: next" {
			t.Fatalf("completion prompt = %q, want context-prefixed native chat_template prompt", mock.CompletionRequest.Prompt)
		}
	})

	t.Run("keeps generate media markers with native chat template", func(t *testing.T) {
		image1 := []byte("image-one")
		image2 := []byte("image-two")
		mock := mockRunner{
			TemplateFn: func(_ context.Context, req llm.ChatRequest) (string, error) {
				if len(req.Messages) != 1 {
					t.Fatalf("chat template messages = %#v", req.Messages)
				}
				if len(req.Messages[0].Images) != 0 {
					t.Fatalf("native generate render request should carry image markers, not image payloads: %#v", req.Messages[0])
				}
				return req.Messages[0].Content, nil
			},
			CompletionResponse: llm.CompletionResponse{
				Content:    "ok",
				Done:       true,
				DoneReason: llm.DoneReasonStop,
			},
		}
		s := newServerWithMockRunner(t, &mock)
		createMinimalGGUFModel(t, s, "generate-chat-template-images", gguftest.KV{
			"tokenizer.chat_template": "{{ messages[0]['content'] }}",
			// Image requests require the vision capability; this test is about
			// marker preservation, not capability policy.
			"llama.vision.block_count": uint32(1),
		}, "", nil)

		stream := false
		w := createRequest(t, s.GenerateHandler, api.GenerateRequest{
			Model:  "generate-chat-template-images",
			Prompt: "compare [img] and [img]",
			Images: []api.ImageData{image1, image2},
			Stream: &stream,
		})
		if w.Code != http.StatusOK {
			t.Fatalf("expected status 200, got %d: %s", w.Code, w.Body.String())
		}
		if mock.CompletionRequest.Prompt != "compare [img-0] and [img-1]" {
			t.Fatalf("completion prompt = %q, want image marker prompt", mock.CompletionRequest.Prompt)
		}
		if len(mock.CompletionRequest.Media) != 2 {
			t.Fatalf("completion media = %#v, want two images", mock.CompletionRequest.Media)
		}
		if mock.CompletionRequest.Media[0].ID != 0 || !bytes.Equal(mock.CompletionRequest.Media[0].Data, image1) {
			t.Fatalf("first image media = %#v", mock.CompletionRequest.Media[0])
		}
		if mock.CompletionRequest.Media[1].ID != 1 || !bytes.Equal(mock.CompletionRequest.Media[1].Data, image2) {
			t.Fatalf("second image media = %#v", mock.CompletionRequest.Media[1])
		}
	})
}

func TestGenerateInklingImageAfterContext(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	const name = "inkling-generate"
	const prefix = "prior 🖼\x00<|content_image|>[img-0]<|end_message|>"
	mock := mockRunner{
		DetokenizeFn:       func(context.Context, []int) (string, error) { return prefix, nil },
		CompletionResponse: llm.CompletionResponse{Done: true, DoneReason: llm.DoneReasonStop},
	}
	s := newServerWithMockRunner(t, &mock)
	createSafetensorsTestModel(t, name, model.ConfigV2{
		ModelFormat: "safetensors", Renderer: "inkling2", Capabilities: []string{"completion", "vision"},
	}, nil)
	w := createRequest(t, s.GenerateHandler, api.GenerateRequest{
		Model: name, Prompt: "look[img]", Images: []api.ImageData{{1}}, Context: []int{1}, Stream: new(false),
	})
	if w.Code != http.StatusOK {
		t.Fatalf("generate status %d: %s", w.Code, w.Body)
	}
	got := mock.CompletionRequest
	want := strings.LastIndex(got.Prompt, "[img-0]")
	if !strings.HasPrefix(got.Prompt, prefix) || want < len(prefix) || len(got.Media) != 1 || !slices.Equal(got.Media[0].TagOffsets, []int{want}) {
		t.Fatalf("generate prompt %q, media %+v; want attachment only at %d", got.Prompt, got.Media, want)
	}
}

func TestGenerateChatRemote(t *testing.T) {
	gin.SetMode(gin.TestMode)

	rs := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			t.Errorf("Expected POST request, got %s", r.Method)
		}
		if r.URL.Path != "/api/chat" {
			t.Errorf("Expected path '/api/chat', got %s", r.URL.Path)
		}

		w.WriteHeader(http.StatusOK)
		w.Header().Set("Content-Type", "application/json")
		resp := api.ChatResponse{
			Model:      "test",
			Done:       true,
			DoneReason: "load",
		}
		if err := json.NewEncoder(w).Encode(&resp); err != nil {
			t.Fatal(err)
		}
	}))
	defer rs.Close()

	p, err := url.Parse(rs.URL)
	if err != nil {
		t.Fatal(err)
	}

	t.Setenv("OLLAMA_REMOTES", p.Hostname())
	s := Server{}
	w := createRequest(t, s.CreateHandler, api.CreateRequest{
		Model:      "test-cloud",
		RemoteHost: rs.URL,
		From:       "test",
		Info: map[string]any{
			"capabilities": []string{"completion", "thinking"},
		},
		Stream: &stream,
	})

	if w.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d", w.Code)
	}

	t.Run("missing messages", func(t *testing.T) {
		w := createRequest(t, s.ChatHandler, api.ChatRequest{
			Model: "test-cloud",
		})
		if w.Code != http.StatusOK {
			t.Errorf("expected status 200, got %d", w.Code)
		}

		var actual api.ChatResponse
		if err := json.NewDecoder(w.Body).Decode(&actual); err != nil {
			t.Fatal(err)
		}

		if actual.Model != "test-cloud" {
			t.Errorf("expected model test-cloud, got %s", actual.Model)
		}

		if actual.RemoteModel != "test" {
			t.Errorf("expected remote model test, got %s", actual.RemoteModel)
		}

		if actual.RemoteHost != rs.URL {
			t.Errorf("expected remote host '%s', got %s", rs.URL, actual.RemoteHost)
		}

		if !actual.Done {
			t.Errorf("expected done true, got false")
		}

		if actual.DoneReason != "load" {
			t.Errorf("expected done reason load, got %s", actual.DoneReason)
		}
	})
}

func TestGenerateChat(t *testing.T) {
	t.Setenv("OLLAMA_CONTEXT_LENGTH", "4096")
	t.Setenv("OLLAMA_GO_TEMPLATE", "1")
	gin.SetMode(gin.TestMode)

	mock := mockRunner{
		CompletionResponse: llm.CompletionResponse{
			Done:                  true,
			DoneReason:            llm.DoneReasonStop,
			PromptEvalCount:       2,
			PromptEvalCachedCount: testIntPtr(1),
			PromptEvalDuration:    1,
			EvalCount:             1,
			EvalDuration:          1,
		},
	}

	s := Server{
		sched: &Scheduler{
			pendingReqCh:    make(chan *LlmRequest, 1),
			finishedReqCh:   make(chan *LlmRequest, 1),
			expiredCh:       make(chan *runnerRef, 1),
			unloadedCh:      make(chan any, 1),
			loaded:          make(map[string]*runnerRef),
			newServerFn:     newMockServer(&mock),
			getGpuFn:        getGpuFn,
			getSystemInfoFn: getSystemInfoFn,
			waitForRecovery: 250 * time.Millisecond,
			loadFn: func(req *LlmRequest, _ ml.SystemInfo, _ []ml.DeviceInfo, _ bool) bool {
				// add small delay to simulate loading
				time.Sleep(time.Millisecond)
				req.successCh <- &runnerRef{
					llama: &mock,
				}
				return false
			},
		},
	}

	go s.sched.Run(t.Context())

	_, digest := createBinFile(t, gguftest.KV{
		"general.architecture":          "llama",
		"llama.block_count":             uint32(1),
		"llama.context_length":          uint32(8192),
		"llama.embedding_length":        uint32(4096),
		"llama.attention.head_count":    uint32(32),
		"llama.attention.head_count_kv": uint32(8),
		"tokenizer.ggml.tokens":         []string{""},
		"tokenizer.ggml.scores":         []float32{0},
		"tokenizer.ggml.token_type":     []int32{0},
	}, []*gguftest.Tensor{
		{Name: "token_embd.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.attn_norm.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.ffn_down.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.ffn_gate.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.ffn_up.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.ffn_norm.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.attn_k.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.attn_output.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.attn_q.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.attn_v.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "output.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
	})

	w := createRequest(t, s.CreateHandler, api.CreateRequest{
		Model: "test",
		Files: map[string]string{"file.gguf": digest},
		Template: `
{{- if .Tools }}
{{ .Tools }}
{{ end }}
{{- range .Messages }}
{{- .Role }}: {{ .Content }}
{{- range .ToolCalls }}{"name": "{{ .Function.Name }}", "arguments": {{ .Function.Arguments }}}
{{- end }}
{{ end }}`,
		Stream: &stream,
	})

	if w.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d", w.Code)
	}

	t.Run("missing body", func(t *testing.T) {
		w := createRequest(t, s.ChatHandler, nil)
		if w.Code != http.StatusBadRequest {
			t.Errorf("expected status 400, got %d", w.Code)
		}

		if diff := cmp.Diff(w.Body.String(), `{"error":"model is required"}`); diff != "" {
			t.Errorf("mismatch (-got +want):\n%s", diff)
		}
	})

	t.Run("missing thinking capability", func(t *testing.T) {
		think := true
		w := createRequest(t, s.ChatHandler, api.ChatRequest{
			Model: "test",
			Messages: []api.Message{
				{Role: "user", Content: "Hello!"},
			},
			Think: &api.ThinkValue{Value: think},
		})

		if w.Code != http.StatusBadRequest {
			t.Errorf("expected status 400, got %d", w.Code)
		}

		if diff := cmp.Diff(w.Body.String(), `{"error":"\"test\" does not support thinking"}`); diff != "" {
			t.Errorf("mismatch (-got +want):\n%s", diff)
		}
	})

	t.Run("model can't think but think set false", func(t *testing.T) {
		think := false
		w := createRequest(t, s.ChatHandler, api.ChatRequest{
			Model: "test",
			Messages: []api.Message{
				{Role: "user", Content: "Hello!"},
			},
			Think: &api.ThinkValue{Value: think},
		})

		if w.Code != http.StatusOK {
			t.Errorf("expected status 200, got %d", w.Code)
		}
	})

	t.Run("missing model", func(t *testing.T) {
		w := createRequest(t, s.ChatHandler, api.ChatRequest{})
		if w.Code != http.StatusBadRequest {
			t.Errorf("expected status 400, got %d", w.Code)
		}

		if diff := cmp.Diff(w.Body.String(), `{"error":"model is required"}`); diff != "" {
			t.Errorf("mismatch (-got +want):\n%s", diff)
		}
	})

	t.Run("missing capabilities chat", func(t *testing.T) {
		_, digest := createBinFile(t, gguftest.KV{
			"general.architecture": "bert",
			"bert.pooling_type":    uint32(0),
		}, []*gguftest.Tensor{})
		w := createRequest(t, s.CreateHandler, api.CreateRequest{
			Model:  "bert",
			Files:  map[string]string{"bert.gguf": digest},
			Stream: &stream,
		})

		if w.Code != http.StatusOK {
			t.Fatalf("expected status 200, got %d", w.Code)
		}

		w = createRequest(t, s.ChatHandler, api.ChatRequest{
			Model: "bert",
		})

		if w.Code != http.StatusBadRequest {
			t.Errorf("expected status 400, got %d", w.Code)
		}

		if diff := cmp.Diff(w.Body.String(), `{"error":"\"bert\" does not support chat"}`); diff != "" {
			t.Errorf("mismatch (-got +want):\n%s", diff)
		}
	})

	t.Run("load model", func(t *testing.T) {
		w := createRequest(t, s.ChatHandler, api.ChatRequest{
			Model: "test",
		})

		if w.Code != http.StatusOK {
			t.Errorf("expected status 200, got %d", w.Code)
		}

		var actual api.ChatResponse
		if err := json.NewDecoder(w.Body).Decode(&actual); err != nil {
			t.Fatal(err)
		}

		if actual.Model != "test" {
			t.Errorf("expected model test, got %s", actual.Model)
		}

		if !actual.Done {
			t.Errorf("expected done true, got false")
		}

		if actual.DoneReason != "load" {
			t.Errorf("expected done reason load, got %s", actual.DoneReason)
		}
	})

	checkChatResponse := func(t *testing.T, body io.Reader, model, content string) {
		t.Helper()

		var actual api.ChatResponse
		if err := json.NewDecoder(body).Decode(&actual); err != nil {
			t.Fatal(err)
		}

		if actual.Model != model {
			t.Errorf("expected model test, got %s", actual.Model)
		}

		if !actual.Done {
			t.Errorf("expected done false, got true")
		}

		if actual.DoneReason != "stop" {
			t.Errorf("expected done reason stop, got %s", actual.DoneReason)
		}

		if diff := cmp.Diff(actual.Message, api.Message{
			Role:    "assistant",
			Content: content,
		}); diff != "" {
			t.Errorf("mismatch (-got +want):\n%s", diff)
		}

		if actual.PromptEvalCount == 0 {
			t.Errorf("expected prompt eval count > 0, got 0")
		}
		if actual.PromptEvalCachedCount == nil || *actual.PromptEvalCachedCount != 1 {
			t.Errorf("expected cached prompt eval count 1, got %v", actual.PromptEvalCachedCount)
		}

		if actual.PromptEvalDuration == 0 {
			t.Errorf("expected prompt eval duration > 0, got 0")
		}

		if actual.EvalCount == 0 {
			t.Errorf("expected eval count > 0, got 0")
		}

		if actual.EvalDuration == 0 {
			t.Errorf("expected eval duration > 0, got 0")
		}

		if actual.LoadDuration == 0 {
			t.Errorf("expected load duration > 0, got 0")
		}

		if actual.TotalDuration == 0 {
			t.Errorf("expected total duration > 0, got 0")
		}
	}

	mock.CompletionResponse.Content = "Hi!"
	t.Run("messages", func(t *testing.T) {
		w := createRequest(t, s.ChatHandler, api.ChatRequest{
			Model: "test",
			Messages: []api.Message{
				{Role: "user", Content: "Hello!"},
			},
			Stream: &stream,
		})

		if w.Code != http.StatusOK {
			t.Errorf("expected status 200, got %d", w.Code)
		}

		if diff := cmp.Diff(mock.CompletionRequest.Prompt, "user: Hello!\n"); diff != "" {
			t.Errorf("mismatch (-got +want):\n%s", diff)
		}

		checkChatResponse(t, w.Body, "test", "Hi!")
	})

	w = createRequest(t, s.CreateHandler, api.CreateRequest{
		Model:  "test-system",
		From:   "test",
		System: "You are a helpful assistant.",
	})

	if w.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d", w.Code)
	}

	t.Run("messages with model system", func(t *testing.T) {
		w := createRequest(t, s.ChatHandler, api.ChatRequest{
			Model: "test-system",
			Messages: []api.Message{
				{Role: "user", Content: "Hello!"},
			},
			Stream: &stream,
		})

		if w.Code != http.StatusOK {
			t.Errorf("expected status 200, got %d", w.Code)
		}

		if diff := cmp.Diff(mock.CompletionRequest.Prompt, "system: You are a helpful assistant.\nuser: Hello!\n"); diff != "" {
			t.Errorf("mismatch (-got +want):\n%s", diff)
		}

		checkChatResponse(t, w.Body, "test-system", "Hi!")
	})

	mock.CompletionResponse.Content = "Abra kadabra!"
	t.Run("messages with system", func(t *testing.T) {
		w := createRequest(t, s.ChatHandler, api.ChatRequest{
			Model: "test-system",
			Messages: []api.Message{
				{Role: "system", Content: "You can perform magic tricks."},
				{Role: "user", Content: "Hello!"},
			},
			Stream: &stream,
		})

		if w.Code != http.StatusOK {
			t.Errorf("expected status 200, got %d", w.Code)
		}

		if diff := cmp.Diff(mock.CompletionRequest.Prompt, "system: You can perform magic tricks.\nuser: Hello!\n"); diff != "" {
			t.Errorf("mismatch (-got +want):\n%s", diff)
		}

		checkChatResponse(t, w.Body, "test-system", "Abra kadabra!")
	})

	t.Run("messages with interleaved system", func(t *testing.T) {
		w := createRequest(t, s.ChatHandler, api.ChatRequest{
			Model: "test-system",
			Messages: []api.Message{
				{Role: "user", Content: "Hello!"},
				{Role: "assistant", Content: "I can help you with that."},
				{Role: "system", Content: "You can perform magic tricks."},
				{Role: "user", Content: "Help me write tests."},
			},
			Stream: &stream,
		})

		if w.Code != http.StatusOK {
			t.Errorf("expected status 200, got %d", w.Code)
		}

		if diff := cmp.Diff(mock.CompletionRequest.Prompt, "system: You are a helpful assistant.\nuser: Hello!\nassistant: I can help you with that.\nsystem: You can perform magic tricks.\nuser: Help me write tests.\n"); diff != "" {
			t.Errorf("mismatch (-got +want):\n%s", diff)
		}

		checkChatResponse(t, w.Body, "test-system", "Abra kadabra!")
	})

	t.Run("messages with tools (non-streaming)", func(t *testing.T) {
		if w.Code != http.StatusOK {
			t.Fatalf("failed to create test-system model: %d", w.Code)
		}

		tools := []api.Tool{
			{
				Type: "function",
				Function: api.ToolFunction{
					Name:        "get_weather",
					Description: "Get the current weather",
					Parameters: api.ToolFunctionParameters{
						Type:     "object",
						Required: []string{"location"},
						Properties: testPropsMap(map[string]api.ToolProperty{
							"location": {
								Type:        api.PropertyType{"string"},
								Description: "The city and state",
							},
							"unit": {
								Type: api.PropertyType{"string"},
								Enum: []any{"celsius", "fahrenheit"},
							},
						}),
					},
				},
			},
		}

		mock.CompletionResponse = llm.CompletionResponse{
			Content:            `{"name":"get_weather","arguments":{"location":"Seattle, WA","unit":"celsius"}}`,
			Done:               true,
			DoneReason:         llm.DoneReasonStop,
			PromptEvalCount:    1,
			PromptEvalDuration: 1,
			EvalCount:          1,
			EvalDuration:       1,
		}

		streamRequest := true

		w := createRequest(t, s.ChatHandler, api.ChatRequest{
			Model: "test-system",
			Messages: []api.Message{
				{Role: "user", Content: "What's the weather in Seattle?"},
			},
			Tools:  tools,
			Stream: &streamRequest,
		})

		if w.Code != http.StatusOK {
			var errResp struct {
				Error string `json:"error"`
			}
			if err := json.NewDecoder(w.Body).Decode(&errResp); err != nil {
				t.Logf("Failed to decode error response: %v", err)
			} else {
				t.Logf("Error response: %s", errResp.Error)
			}
		}

		if w.Code != http.StatusOK {
			t.Errorf("expected status 200, got %d", w.Code)
		}

		var resp api.ChatResponse
		if err := json.NewDecoder(w.Body).Decode(&resp); err != nil {
			t.Fatal(err)
		}

		if resp.Message.ToolCalls == nil {
			t.Error("expected tool calls, got nil")
		}

		gotToolCall := resp.Message.ToolCalls[0]
		if gotToolCall.ID == "" {
			t.Error("expected tool call ID to be populated")
		}
		if !strings.HasPrefix(gotToolCall.ID, "call_") {
			t.Errorf("expected tool call ID to have call_ prefix, got %q", gotToolCall.ID)
		}

		expectedToolCall := api.ToolCall{
			Function: api.ToolCallFunction{
				Name: "get_weather",
				Arguments: testArgs(map[string]any{
					"location": "Seattle, WA",
					"unit":     "celsius",
				}),
			},
		}

		expectedToolCall.ID = gotToolCall.ID
		if diff := cmp.Diff(gotToolCall, expectedToolCall, argsComparer); diff != "" {
			t.Errorf("tool call mismatch (-got +want):\n%s", diff)
		}
	})

	t.Run("messages with tools (streaming)", func(t *testing.T) {
		tools := []api.Tool{
			{
				Type: "function",
				Function: api.ToolFunction{
					Name:        "get_weather",
					Description: "Get the current weather",
					Parameters: api.ToolFunctionParameters{
						Type:     "object",
						Required: []string{"location"},
						Properties: testPropsMap(map[string]api.ToolProperty{
							"location": {
								Type:        api.PropertyType{"string"},
								Description: "The city and state",
							},
							"unit": {
								Type: api.PropertyType{"string"},
								Enum: []any{"celsius", "fahrenheit"},
							},
						}),
					},
				},
			},
		}

		// Simulate streaming response with multiple chunks
		var wg sync.WaitGroup
		wg.Add(1)

		mock.CompletionFn = func(ctx context.Context, r llm.CompletionRequest, fn func(r llm.CompletionResponse)) error {
			defer wg.Done()

			// Send chunks with small delays to simulate streaming
			responses := []llm.CompletionResponse{
				{
					Content:            `{"name":"get_`,
					Done:               false,
					PromptEvalCount:    1,
					PromptEvalDuration: 1,
				},
				{
					Content:            `weather","arguments":{"location":"Seattle`,
					Done:               false,
					PromptEvalCount:    2,
					PromptEvalDuration: 1,
				},
				{
					Content:            `, WA","unit":"celsius"}}`,
					Done:               true,
					DoneReason:         llm.DoneReasonStop,
					PromptEvalCount:    3,
					PromptEvalDuration: 1,
				},
			}

			for _, resp := range responses {
				select {
				case <-ctx.Done():
					return ctx.Err()
				default:
					fn(resp)
					time.Sleep(10 * time.Millisecond) // Small delay between chunks
				}
			}
			return nil
		}

		w := createRequest(t, s.ChatHandler, api.ChatRequest{
			Model: "test-system",
			Messages: []api.Message{
				{Role: "user", Content: "What's the weather in Seattle?"},
			},
			Tools:  tools,
			Stream: &stream,
		})

		wg.Wait()

		if w.Code != http.StatusOK {
			t.Errorf("expected status 200, got %d", w.Code)
		}

		// Read and validate the streamed responses
		decoder := json.NewDecoder(w.Body)
		var finalToolCall api.ToolCall

		for {
			var resp api.ChatResponse
			if err := decoder.Decode(&resp); err == io.EOF {
				break
			} else if err != nil {
				t.Fatal(err)
			}

			if len(resp.Message.ToolCalls) > 0 {
				for _, call := range resp.Message.ToolCalls {
					if call.ID == "" {
						t.Fatal("expected streaming tool call to have an ID")
					}
					if !strings.HasPrefix(call.ID, "call_") {
						t.Fatalf("expected streaming tool call ID to have call_ prefix, got %q", call.ID)
					}
				}
			}

			if resp.Done {
				if len(resp.Message.ToolCalls) != 1 {
					t.Errorf("expected 1 tool call in final response, got %d", len(resp.Message.ToolCalls))
				}
				finalToolCall = resp.Message.ToolCalls[0]
			}
		}

		expectedToolCall := api.ToolCall{
			Function: api.ToolCallFunction{
				Name: "get_weather",
				Arguments: testArgs(map[string]any{
					"location": "Seattle, WA",
					"unit":     "celsius",
				}),
			},
		}

		if finalToolCall.ID == "" {
			t.Fatal("expected final tool call to have an ID")
		}
		if !strings.HasPrefix(finalToolCall.ID, "call_") {
			t.Fatalf("expected final tool call ID to have call_ prefix, got %q", finalToolCall.ID)
		}

		expectedToolCall.ID = finalToolCall.ID
		if diff := cmp.Diff(finalToolCall, expectedToolCall, argsComparer); diff != "" {
			t.Errorf("final tool call mismatch (-got +want):\n%s", diff)
		}
	})

	t.Run("messages with tools and logprobs (streaming)", func(t *testing.T) {
		tools := []api.Tool{
			{
				Type: "function",
				Function: api.ToolFunction{
					Name: "get_weather",
					Parameters: api.ToolFunctionParameters{
						Type: "object",
						Properties: testPropsMap(map[string]api.ToolProperty{
							"location": {Type: api.PropertyType{"string"}},
						}),
					},
				},
			},
		}

		var wg sync.WaitGroup
		wg.Add(1)

		mock.CompletionFn = func(ctx context.Context, r llm.CompletionRequest, fn func(r llm.CompletionResponse)) error {
			defer wg.Done()

			// Simulate a response where logprobs are sent while the tool call is being buffered
			responses := []llm.CompletionResponse{
				{
					Content:  `{ "name": "get_weather"`,
					Done:     false,
					Logprobs: []llm.Logprob{{}},
				},
				{
					Content:  `,"arguments":{"location":"Seattle, WA","unit":"celsius"}}`,
					Done:     false,
					Logprobs: []llm.Logprob{{}},
				},
				{
					Content:    ``,
					Done:       true,
					DoneReason: llm.DoneReasonStop,
					Logprobs:   nil,
				},
			}

			for _, resp := range responses {
				select {
				case <-ctx.Done():
					return ctx.Err()
				default:
					fn(resp)
					time.Sleep(10 * time.Millisecond)
				}
			}
			return nil
		}

		w := createRequest(t, s.ChatHandler, api.ChatRequest{
			Model: "test-system",
			Messages: []api.Message{
				{Role: "user", Content: "Weather?"},
			},
			Tools:  tools,
			Stream: &stream,
		})

		wg.Wait()

		if w.Code != http.StatusOK {
			t.Errorf("expected status 200, got %d", w.Code)
		}

		decoder := json.NewDecoder(w.Body)
		var totalLogprobs int

		for {
			var resp api.ChatResponse
			if err := decoder.Decode(&resp); err == io.EOF {
				break
			} else if err != nil {
				t.Fatal(err)
			}

			totalLogprobs += len(resp.Logprobs)
		}

		expectedLogprobs := 2
		if totalLogprobs != expectedLogprobs {
			t.Errorf("expected %d logprobs, got %d", expectedLogprobs, totalLogprobs)
		}
	})

	t.Run("status error non-streaming", func(t *testing.T) {
		mock.CompletionFn = func(ctx context.Context, r llm.CompletionRequest, fn func(r llm.CompletionResponse)) error {
			return api.StatusError{
				StatusCode:   http.StatusServiceUnavailable,
				Status:       "Service Unavailable",
				ErrorMessage: "model is overloaded",
			}
		}

		stream := false
		w := createRequest(t, s.ChatHandler, api.ChatRequest{
			Model: "test",
			Messages: []api.Message{
				{Role: "user", Content: "Hello!"},
			},
			Stream: &stream,
		})

		if w.Code != http.StatusServiceUnavailable {
			t.Errorf("expected status 503, got %d", w.Code)
		}

		if diff := cmp.Diff(w.Body.String(), `{"error":"model is overloaded"}`); diff != "" {
			t.Errorf("mismatch (-got +want):\n%s", diff)
		}
	})

	t.Run("status error streaming", func(t *testing.T) {
		mock.CompletionFn = func(ctx context.Context, r llm.CompletionRequest, fn func(r llm.CompletionResponse)) error {
			return api.StatusError{
				StatusCode:   http.StatusTooManyRequests,
				Status:       "Too Many Requests",
				ErrorMessage: "rate limit exceeded",
			}
		}

		w := createRequest(t, s.ChatHandler, api.ChatRequest{
			Model: "test",
			Messages: []api.Message{
				{Role: "user", Content: "Hello!"},
			},
		})

		if w.Code != http.StatusTooManyRequests {
			t.Errorf("expected status 429, got %d", w.Code)
		}

		if diff := cmp.Diff(w.Body.String(), `{"error":"rate limit exceeded"}`); diff != "" {
			t.Errorf("mismatch (-got +want):\n%s", diff)
		}
	})
}

func TestGenerate(t *testing.T) {
	t.Setenv("OLLAMA_CONTEXT_LENGTH", "4096")
	gin.SetMode(gin.TestMode)

	mock := mockRunner{
		CompletionResponse: llm.CompletionResponse{
			Done:               true,
			DoneReason:         llm.DoneReasonStop,
			PromptEvalCount:    1,
			PromptEvalDuration: 1,
			EvalCount:          1,
			EvalDuration:       1,
		},
	}

	s := Server{
		sched: &Scheduler{
			pendingReqCh:    make(chan *LlmRequest, 1),
			finishedReqCh:   make(chan *LlmRequest, 1),
			expiredCh:       make(chan *runnerRef, 1),
			unloadedCh:      make(chan any, 1),
			loaded:          make(map[string]*runnerRef),
			newServerFn:     newMockServer(&mock),
			getGpuFn:        getGpuFn,
			getSystemInfoFn: getSystemInfoFn,
			waitForRecovery: 250 * time.Millisecond,
			loadFn: func(req *LlmRequest, _ ml.SystemInfo, _ []ml.DeviceInfo, _ bool) bool {
				// add small delay to simulate loading
				time.Sleep(time.Millisecond)
				req.successCh <- &runnerRef{
					llama: &mock,
				}
				return false
			},
		},
	}

	go s.sched.Run(t.Context())

	_, digest := createBinFile(t, gguftest.KV{
		"general.architecture":          "llama",
		"llama.block_count":             uint32(1),
		"llama.context_length":          uint32(8192),
		"llama.embedding_length":        uint32(4096),
		"llama.attention.head_count":    uint32(32),
		"llama.attention.head_count_kv": uint32(8),
		"tokenizer.ggml.tokens":         []string{""},
		"tokenizer.ggml.scores":         []float32{0},
		"tokenizer.ggml.token_type":     []int32{0},
	}, []*gguftest.Tensor{
		{Name: "token_embd.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.attn_norm.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.ffn_down.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.ffn_gate.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.ffn_up.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.ffn_norm.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.attn_k.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.attn_output.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.attn_q.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.attn_v.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "output.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
	})

	w := createRequest(t, s.CreateHandler, api.CreateRequest{
		Model: "test",
		Files: map[string]string{"file.gguf": digest},
		Template: `
{{- if .System }}System: {{ .System }} {{ end }}
{{- if .Prompt }}User: {{ .Prompt }} {{ end }}
{{- if .Response }}Assistant: {{ .Response }} {{ end }}
`,
		Stream: &stream,
	})

	if w.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d", w.Code)
	}

	t.Run("missing body", func(t *testing.T) {
		w := createRequest(t, s.GenerateHandler, nil)
		if w.Code != http.StatusNotFound {
			t.Errorf("expected status 404, got %d", w.Code)
		}

		if diff := cmp.Diff(w.Body.String(), `{"error":"model '' not found"}`); diff != "" {
			t.Errorf("mismatch (-got +want):\n%s", diff)
		}
	})

	t.Run("missing model", func(t *testing.T) {
		w := createRequest(t, s.GenerateHandler, api.GenerateRequest{})
		if w.Code != http.StatusNotFound {
			t.Errorf("expected status 404, got %d", w.Code)
		}

		if diff := cmp.Diff(w.Body.String(), `{"error":"model '' not found"}`); diff != "" {
			t.Errorf("mismatch (-got +want):\n%s", diff)
		}
	})

	t.Run("missing capabilities generate", func(t *testing.T) {
		_, digest := createBinFile(t, gguftest.KV{
			"general.architecture": "bert",
			"bert.pooling_type":    uint32(0),
		}, []*gguftest.Tensor{})

		w := createRequest(t, s.CreateHandler, api.CreateRequest{
			Model:  "bert",
			Files:  map[string]string{"file.gguf": digest},
			Stream: &stream,
		})

		if w.Code != http.StatusOK {
			t.Fatalf("expected status 200, got %d", w.Code)
		}

		w = createRequest(t, s.GenerateHandler, api.GenerateRequest{
			Model: "bert",
		})

		if w.Code != http.StatusBadRequest {
			t.Errorf("expected status 400, got %d", w.Code)
		}

		if diff := cmp.Diff(w.Body.String(), `{"error":"\"bert\" does not support generate"}`); diff != "" {
			t.Errorf("mismatch (-got +want):\n%s", diff)
		}
	})

	t.Run("missing capabilities suffix", func(t *testing.T) {
		w := createRequest(t, s.GenerateHandler, api.GenerateRequest{
			Model:  "test",
			Prompt: "def add(",
			Suffix: "    return c",
		})

		if w.Code != http.StatusBadRequest {
			t.Errorf("expected status 400, got %d", w.Code)
		}

		if diff := cmp.Diff(w.Body.String(), `{"error":"registry.ollama.ai/library/test:latest does not support insert"}`); diff != "" {
			t.Errorf("mismatch (-got +want):\n%s", diff)
		}
	})

	t.Run("deprecated option passes through", func(t *testing.T) {
		w := createRequest(t, s.GenerateHandler, api.GenerateRequest{
			Model:   "test",
			Prompt:  "Hello!",
			Options: map[string]any{"typical_p": 0.5},
			Stream:  &stream,
		})

		if w.Code != http.StatusOK {
			t.Errorf("expected status 200, got %d: %s", w.Code, w.Body.String())
		}
		if mock.CompletionRequest.Options.TypicalP != 0.5 {
			t.Errorf("typical_p = %v, want 0.5", mock.CompletionRequest.Options.TypicalP)
		}
	})

	t.Run("load model", func(t *testing.T) {
		w := createRequest(t, s.GenerateHandler, api.GenerateRequest{
			Model: "test",
		})

		if w.Code != http.StatusOK {
			t.Errorf("expected status 200, got %d", w.Code)
		}

		var actual api.GenerateResponse
		if err := json.NewDecoder(w.Body).Decode(&actual); err != nil {
			t.Fatal(err)
		}

		if actual.Model != "test" {
			t.Errorf("expected model test, got %s", actual.Model)
		}

		if !actual.Done {
			t.Errorf("expected done true, got false")
		}

		if actual.DoneReason != "load" {
			t.Errorf("expected done reason load, got %s", actual.DoneReason)
		}
	})

	checkGenerateResponse := func(t *testing.T, body io.Reader, model, content string) {
		t.Helper()

		var actual api.GenerateResponse
		if err := json.NewDecoder(body).Decode(&actual); err != nil {
			t.Fatal(err)
		}

		if actual.Model != model {
			t.Errorf("expected model test, got %s", actual.Model)
		}

		if !actual.Done {
			t.Errorf("expected done false, got true")
		}

		if actual.DoneReason != "stop" {
			t.Errorf("expected done reason stop, got %s", actual.DoneReason)
		}

		if actual.Response != content {
			t.Errorf("expected response %s, got %s", content, actual.Response)
		}

		if actual.Context == nil {
			t.Errorf("expected context not nil")
		}

		if actual.PromptEvalCount == 0 {
			t.Errorf("expected prompt eval count > 0, got 0")
		}

		if actual.PromptEvalDuration == 0 {
			t.Errorf("expected prompt eval duration > 0, got 0")
		}

		if actual.EvalCount == 0 {
			t.Errorf("expected eval count > 0, got 0")
		}

		if actual.EvalDuration == 0 {
			t.Errorf("expected eval duration > 0, got 0")
		}

		if actual.LoadDuration == 0 {
			t.Errorf("expected load duration > 0, got 0")
		}

		if actual.TotalDuration == 0 {
			t.Errorf("expected total duration > 0, got 0")
		}
	}

	mock.CompletionResponse.Content = "Hi!"
	t.Run("prompt", func(t *testing.T) {
		w := createRequest(t, s.GenerateHandler, api.GenerateRequest{
			Model:  "test",
			Prompt: "Hello!",
			Stream: &stream,
		})

		if w.Code != http.StatusOK {
			t.Errorf("expected status 200, got %d", w.Code)
		}

		if diff := cmp.Diff(mock.CompletionRequest.Prompt, "User: Hello! "); diff != "" {
			t.Errorf("mismatch (-got +want):\n%s", diff)
		}

		checkGenerateResponse(t, w.Body, "test", "Hi!")
	})

	w = createRequest(t, s.CreateHandler, api.CreateRequest{
		Model:  "test-system",
		From:   "test",
		System: "You are a helpful assistant.",
	})

	if w.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d", w.Code)
	}

	t.Run("prompt with model system", func(t *testing.T) {
		w := createRequest(t, s.GenerateHandler, api.GenerateRequest{
			Model:  "test-system",
			Prompt: "Hello!",
			Stream: &stream,
		})

		if w.Code != http.StatusOK {
			t.Errorf("expected status 200, got %d", w.Code)
		}

		if diff := cmp.Diff(mock.CompletionRequest.Prompt, "System: You are a helpful assistant. User: Hello! "); diff != "" {
			t.Errorf("mismatch (-got +want):\n%s", diff)
		}

		checkGenerateResponse(t, w.Body, "test-system", "Hi!")
	})

	mock.CompletionResponse.Content = "Abra kadabra!"
	t.Run("prompt with system", func(t *testing.T) {
		w := createRequest(t, s.GenerateHandler, api.GenerateRequest{
			Model:  "test-system",
			Prompt: "Hello!",
			System: "You can perform magic tricks.",
			Stream: &stream,
		})

		if w.Code != http.StatusOK {
			t.Errorf("expected status 200, got %d", w.Code)
		}

		if diff := cmp.Diff(mock.CompletionRequest.Prompt, "System: You can perform magic tricks. User: Hello! "); diff != "" {
			t.Errorf("mismatch (-got +want):\n%s", diff)
		}

		checkGenerateResponse(t, w.Body, "test-system", "Abra kadabra!")
	})

	t.Run("prompt with template", func(t *testing.T) {
		w := createRequest(t, s.GenerateHandler, api.GenerateRequest{
			Model:  "test-system",
			Prompt: "Help me write tests.",
			System: "You can perform magic tricks.",
			Template: `{{- if .System }}{{ .System }} {{ end }}
{{- if .Prompt }}### USER {{ .Prompt }} {{ end }}
{{- if .Response }}### ASSISTANT {{ .Response }} {{ end }}`,
			Stream: &stream,
		})

		if w.Code != http.StatusOK {
			t.Errorf("expected status 200, got %d", w.Code)
		}

		if diff := cmp.Diff(mock.CompletionRequest.Prompt, "You can perform magic tricks. ### USER Help me write tests. "); diff != "" {
			t.Errorf("mismatch (-got +want):\n%s", diff)
		}

		checkGenerateResponse(t, w.Body, "test-system", "Abra kadabra!")
	})

	w = createRequest(t, s.CreateHandler, api.CreateRequest{
		Model: "test-suffix",
		Template: `{{- if .Suffix }}<PRE> {{ .Prompt }} <SUF>{{ .Suffix }} <MID>
{{- else }}{{ .Prompt }}
{{- end }}`,
		From: "test",
	})

	if w.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d", w.Code)
	}

	t.Run("prompt with suffix", func(t *testing.T) {
		w := createRequest(t, s.GenerateHandler, api.GenerateRequest{
			Model:  "test-suffix",
			Prompt: "def add(",
			Suffix: "    return c",
		})

		if w.Code != http.StatusOK {
			t.Errorf("expected status 200, got %d", w.Code)
		}

		if diff := cmp.Diff(mock.CompletionRequest.Prompt, "<PRE> def add( <SUF>    return c <MID>"); diff != "" {
			t.Errorf("mismatch (-got +want):\n%s", diff)
		}
	})

	t.Run("prompt without suffix", func(t *testing.T) {
		w := createRequest(t, s.GenerateHandler, api.GenerateRequest{
			Model:  "test-suffix",
			Prompt: "def add(",
		})

		if w.Code != http.StatusOK {
			t.Errorf("expected status 200, got %d", w.Code)
		}

		if diff := cmp.Diff(mock.CompletionRequest.Prompt, "def add("); diff != "" {
			t.Errorf("mismatch (-got +want):\n%s", diff)
		}
	})

	t.Run("raw", func(t *testing.T) {
		w := createRequest(t, s.GenerateHandler, api.GenerateRequest{
			Model:  "test-system",
			Prompt: "Help me write tests.",
			Raw:    true,
			Stream: &stream,
		})

		if w.Code != http.StatusOK {
			t.Errorf("expected status 200, got %d", w.Code)
		}

		if diff := cmp.Diff(mock.CompletionRequest.Prompt, "Help me write tests."); diff != "" {
			t.Errorf("mismatch (-got +want):\n%s", diff)
		}
	})

	t.Run("status error non-streaming", func(t *testing.T) {
		mock.CompletionFn = func(ctx context.Context, r llm.CompletionRequest, fn func(r llm.CompletionResponse)) error {
			return api.StatusError{
				StatusCode:   http.StatusServiceUnavailable,
				Status:       "Service Unavailable",
				ErrorMessage: "model is overloaded",
			}
		}

		streamRequest := false
		w := createRequest(t, s.GenerateHandler, api.GenerateRequest{
			Model:  "test",
			Prompt: "Hello!",
			Stream: &streamRequest,
		})

		if w.Code != http.StatusServiceUnavailable {
			t.Errorf("expected status 503, got %d", w.Code)
		}

		if diff := cmp.Diff(w.Body.String(), `{"error":"model is overloaded"}`); diff != "" {
			t.Errorf("mismatch (-got +want):\n%s", diff)
		}
	})

	t.Run("status error streaming", func(t *testing.T) {
		mock.CompletionFn = func(ctx context.Context, r llm.CompletionRequest, fn func(r llm.CompletionResponse)) error {
			return api.StatusError{
				StatusCode:   http.StatusTooManyRequests,
				Status:       "Too Many Requests",
				ErrorMessage: "rate limit exceeded",
			}
		}

		w := createRequest(t, s.GenerateHandler, api.GenerateRequest{
			Model:  "test",
			Prompt: "Hello!",
			Stream: &stream,
		})

		if w.Code != http.StatusTooManyRequests {
			t.Errorf("expected status 429, got %d", w.Code)
		}

		if diff := cmp.Diff(w.Body.String(), `{"error":"rate limit exceeded"}`); diff != "" {
			t.Errorf("mismatch (-got +want):\n%s", diff)
		}
	})
}

func TestGenerateLogprobs(t *testing.T) {
	t.Run("invalid top_logprobs negative", func(t *testing.T) {
		gin.SetMode(gin.TestMode)
		s := Server{}
		w := createRequest(t, s.GenerateHandler, api.GenerateRequest{
			Model:       "test",
			Prompt:      "Hello",
			TopLogprobs: -1,
		})

		if w.Code != http.StatusBadRequest {
			t.Errorf("expected status 400, got %d", w.Code)
		}

		if diff := cmp.Diff(w.Body.String(), `{"error":"top_logprobs must be between 0 and 20"}`); diff != "" {
			t.Errorf("mismatch (-got +want):\n%s", diff)
		}
	})

	t.Run("invalid top_logprobs too high", func(t *testing.T) {
		gin.SetMode(gin.TestMode)
		s := Server{}
		w := createRequest(t, s.GenerateHandler, api.GenerateRequest{
			Model:       "test",
			Prompt:      "Hello",
			TopLogprobs: 21,
		})

		if w.Code != http.StatusBadRequest {
			t.Errorf("expected status 400, got %d", w.Code)
		}

		if diff := cmp.Diff(w.Body.String(), `{"error":"top_logprobs must be between 0 and 20"}`); diff != "" {
			t.Errorf("mismatch (-got +want):\n%s", diff)
		}
	})

	t.Run("returns logprob bytes when requested", func(t *testing.T) {
		gin.SetMode(gin.TestMode)

		mock := &mockRunner{}
		expectedPrimary := llm.TokenLogprob{
			Token:   "Hi",
			Logprob: -0.01,
		}
		expectedAlternatives := []llm.TokenLogprob{
			{
				Token:   "Hello",
				Logprob: -0.25,
			},
			{
				Token:   "Hey",
				Logprob: -0.5,
			},
		}

		mock.CompletionFn = func(ctx context.Context, r llm.CompletionRequest, fn func(llm.CompletionResponse)) error {
			fn(llm.CompletionResponse{
				Content:            "Hi",
				Done:               true,
				DoneReason:         llm.DoneReasonStop,
				PromptEvalCount:    1,
				PromptEvalDuration: 1,
				EvalCount:          1,
				EvalDuration:       1,
				Logprobs: []llm.Logprob{
					{
						TokenLogprob: expectedPrimary,
						TopLogprobs:  expectedAlternatives,
					},
				},
			})
			return nil
		}

		s := &Server{
			sched: &Scheduler{
				pendingReqCh:    make(chan *LlmRequest, 1),
				finishedReqCh:   make(chan *LlmRequest, 1),
				expiredCh:       make(chan *runnerRef, 1),
				unloadedCh:      make(chan any, 1),
				loaded:          make(map[string]*runnerRef),
				newServerFn:     newMockServer(mock),
				getGpuFn:        getGpuFn,
				getSystemInfoFn: getSystemInfoFn,
				waitForRecovery: 250 * time.Millisecond,
				loadFn: func(req *LlmRequest, _ ml.SystemInfo, _ []ml.DeviceInfo, _ bool) bool {
					req.successCh <- &runnerRef{llama: mock}
					return false
				},
			},
		}

		go s.sched.Run(t.Context())

		_, digest := createBinFile(t, gguftest.KV{
			"general.architecture":          "llama",
			"llama.block_count":             uint32(1),
			"llama.context_length":          uint32(8192),
			"llama.embedding_length":        uint32(4096),
			"llama.attention.head_count":    uint32(32),
			"llama.attention.head_count_kv": uint32(8),
			"tokenizer.ggml.tokens":         []string{""},
			"tokenizer.ggml.scores":         []float32{0},
			"tokenizer.ggml.token_type":     []int32{0},
		}, []*gguftest.Tensor{
			{Name: "token_embd.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
			{Name: "blk.0.attn_norm.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
			{Name: "blk.0.ffn_down.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
			{Name: "blk.0.ffn_gate.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
			{Name: "blk.0.ffn_up.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
			{Name: "blk.0.ffn_norm.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
			{Name: "blk.0.attn_k.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
			{Name: "blk.0.attn_output.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
			{Name: "blk.0.attn_q.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
			{Name: "blk.0.attn_v.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
			{Name: "output.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		})

		if w := createRequest(t, s.CreateHandler, api.CreateRequest{
			Model:    "test-logprob-bytes",
			Files:    map[string]string{"file.gguf": digest},
			Template: `{{ .Prompt }}`,
			Stream:   &stream,
		}); w.Code != http.StatusOK {
			t.Fatalf("expected status 200, got %d", w.Code)
		}

		stream := false
		w := createRequest(t, s.GenerateHandler, api.GenerateRequest{
			Model:       "test-logprob-bytes",
			Prompt:      "Hi",
			Stream:      &stream,
			Logprobs:    true,
			TopLogprobs: len(expectedAlternatives),
		})

		if w.Code != http.StatusOK {
			t.Fatalf("expected status 200, got %d", w.Code)
		}

		var resp api.GenerateResponse
		if err := json.NewDecoder(w.Body).Decode(&resp); err != nil {
			t.Fatalf("failed to decode response: %v", err)
		}

		if len(resp.Logprobs) != 1 {
			t.Fatalf("expected 1 logprob entry, got %d", len(resp.Logprobs))
		}

		expectedPrimaryBytes := stringToByteInts(expectedPrimary.Token)
		expectedAlternativesBytes := make([][]int, len(expectedAlternatives))
		for i, alternative := range expectedAlternatives {
			expectedAlternativesBytes[i] = stringToByteInts(alternative.Token)
		}
		if diff := cmp.Diff(expectedPrimaryBytes, resp.Logprobs[0].Bytes); diff != "" {
			t.Fatalf("primary token bytes mismatch (-want +got):\n%s", diff)
		}

		if len(resp.Logprobs[0].TopLogprobs) != len(expectedAlternatives) {
			t.Fatalf("expected %d top logprobs, got %d", len(expectedAlternatives), len(resp.Logprobs[0].TopLogprobs))
		}

		for i, top := range resp.Logprobs[0].TopLogprobs {
			if diff := cmp.Diff(expectedAlternativesBytes[i], top.Bytes); diff != "" {
				t.Fatalf("top logprob[%d] bytes mismatch (-want +got):\n%s", i, diff)
			}
		}
	})
}

func TestGenerateLogprobsWithBuiltinParser(t *testing.T) {
	gin.SetMode(gin.TestMode)

	mock := mockRunner{}
	mock.CompletionFn = func(ctx context.Context, r llm.CompletionRequest, fn func(r llm.CompletionResponse)) error {
		responses := []llm.CompletionResponse{
			{
				Content:  "h",
				Logprobs: []llm.Logprob{{TokenLogprob: llm.TokenLogprob{Token: "h", Logprob: -0.1}}},
			},
			{
				Content:  "i</think>Hello",
				Logprobs: []llm.Logprob{{TokenLogprob: llm.TokenLogprob{Token: "hi", Logprob: -0.2}}},
			},
			{
				Content:    " world",
				Done:       true,
				DoneReason: llm.DoneReasonStop,
				Logprobs:   []llm.Logprob{{TokenLogprob: llm.TokenLogprob{Token: " world", Logprob: -0.3}}},
			},
		}

		for _, resp := range responses {
			select {
			case <-ctx.Done():
				return ctx.Err()
			default:
				fn(resp)
			}
		}

		return nil
	}

	s := Server{
		sched: &Scheduler{
			pendingReqCh:    make(chan *LlmRequest, 1),
			finishedReqCh:   make(chan *LlmRequest, 1),
			expiredCh:       make(chan *runnerRef, 1),
			unloadedCh:      make(chan any, 1),
			loaded:          make(map[string]*runnerRef),
			newServerFn:     newMockServer(&mock),
			getGpuFn:        getGpuFn,
			getSystemInfoFn: getSystemInfoFn,
			waitForRecovery: 250 * time.Millisecond,
			loadFn: func(req *LlmRequest, _ ml.SystemInfo, _ []ml.DeviceInfo, _ bool) bool {
				req.successCh <- &runnerRef{llama: &mock}
				return false
			},
		},
	}

	go s.sched.Run(t.Context())

	_, digest := createBinFile(t, gguftest.KV{
		"general.architecture":          "llama",
		"llama.block_count":             uint32(1),
		"llama.context_length":          uint32(8192),
		"llama.embedding_length":        uint32(4096),
		"llama.attention.head_count":    uint32(32),
		"llama.attention.head_count_kv": uint32(8),
		"tokenizer.ggml.tokens":         []string{""},
		"tokenizer.ggml.scores":         []float32{0},
		"tokenizer.ggml.token_type":     []int32{0},
	}, []*gguftest.Tensor{
		{Name: "token_embd.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.attn_norm.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.ffn_down.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.ffn_gate.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.ffn_up.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.ffn_norm.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.attn_k.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.attn_output.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.attn_q.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.attn_v.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "output.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
	})

	if w := createRequest(t, s.CreateHandler, api.CreateRequest{
		Model:    "test-generate-logprob-parser",
		Files:    map[string]string{"file.gguf": digest},
		Parser:   "deepseek3",
		Template: `{{ .Prompt }}`,
		Stream:   &stream,
	}); w.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d: %s", w.Code, w.Body.String())
	}

	noStream := false
	w := createRequest(t, s.GenerateHandler, api.GenerateRequest{
		Model:    "test-generate-logprob-parser",
		Prompt:   "Why is the sky blue?",
		Stream:   &noStream,
		Logprobs: true,
		Options: map[string]any{
			"temperature": 0,
		},
	})

	if w.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d: %s", w.Code, w.Body.String())
	}

	var resp api.GenerateResponse
	if err := json.NewDecoder(w.Body).Decode(&resp); err != nil {
		t.Fatalf("failed to decode response: %v", err)
	}

	if got := len(resp.Logprobs); got != 3 {
		t.Fatalf("expected 3 logprob entries, got %d", got)
	}
}

func TestChatLogprobs(t *testing.T) {
	t.Run("invalid top_logprobs negative", func(t *testing.T) {
		gin.SetMode(gin.TestMode)
		s := Server{}
		w := createRequest(t, s.ChatHandler, api.ChatRequest{
			Model: "test",
			Messages: []api.Message{
				{Role: "user", Content: "Hello"},
			},
			TopLogprobs: -1,
		})

		if w.Code != http.StatusBadRequest {
			t.Errorf("expected status 400, got %d", w.Code)
		}

		if diff := cmp.Diff(w.Body.String(), `{"error":"top_logprobs must be between 0 and 20"}`); diff != "" {
			t.Errorf("mismatch (-got +want):\n%s", diff)
		}
	})

	t.Run("invalid top_logprobs too high", func(t *testing.T) {
		gin.SetMode(gin.TestMode)
		s := Server{}
		w := createRequest(t, s.ChatHandler, api.ChatRequest{
			Model: "test",
			Messages: []api.Message{
				{Role: "user", Content: "Hello"},
			},
			TopLogprobs: 21,
		})

		if w.Code != http.StatusBadRequest {
			t.Errorf("expected status 400, got %d", w.Code)
		}

		if diff := cmp.Diff(w.Body.String(), `{"error":"top_logprobs must be between 0 and 20"}`); diff != "" {
			t.Errorf("mismatch (-got +want):\n%s", diff)
		}
	})

	t.Run("returns logprob bytes when requested", func(t *testing.T) {
		t.Setenv("OLLAMA_GO_TEMPLATE", "1")
		gin.SetMode(gin.TestMode)

		mock := &mockRunner{}
		expectedPrimary := llm.TokenLogprob{
			Token:   "Hi",
			Logprob: -0.02,
		}
		expectedAlternatives := []llm.TokenLogprob{
			{
				Token:   "Hello",
				Logprob: -0.3,
			},
			{
				Token:   "Hey",
				Logprob: -0.45,
			},
		}
		expectedPrimaryBytes := stringToByteInts(expectedPrimary.Token)
		expectedAlternativesBytes := make([][]int, len(expectedAlternatives))
		for i, alternative := range expectedAlternatives {
			expectedAlternativesBytes[i] = stringToByteInts(alternative.Token)
		}

		mock.CompletionFn = func(ctx context.Context, r llm.CompletionRequest, fn func(llm.CompletionResponse)) error {
			fn(llm.CompletionResponse{
				Content:            "Hi",
				Done:               true,
				DoneReason:         llm.DoneReasonStop,
				PromptEvalCount:    1,
				PromptEvalDuration: 1,
				EvalCount:          1,
				EvalDuration:       1,
				Logprobs: []llm.Logprob{
					{
						TokenLogprob: expectedPrimary,
						TopLogprobs:  expectedAlternatives,
					},
				},
			})
			return nil
		}

		s := &Server{
			sched: &Scheduler{
				pendingReqCh:    make(chan *LlmRequest, 1),
				finishedReqCh:   make(chan *LlmRequest, 1),
				expiredCh:       make(chan *runnerRef, 1),
				unloadedCh:      make(chan any, 1),
				loaded:          make(map[string]*runnerRef),
				newServerFn:     newMockServer(mock),
				getGpuFn:        getGpuFn,
				getSystemInfoFn: getSystemInfoFn,
				waitForRecovery: 250 * time.Millisecond,
				loadFn: func(req *LlmRequest, _ ml.SystemInfo, _ []ml.DeviceInfo, _ bool) bool {
					req.successCh <- &runnerRef{llama: mock}
					return false
				},
			},
		}

		go s.sched.Run(t.Context())

		_, digest := createBinFile(t, gguftest.KV{
			"general.architecture":          "llama",
			"llama.block_count":             uint32(1),
			"llama.context_length":          uint32(8192),
			"llama.embedding_length":        uint32(4096),
			"llama.attention.head_count":    uint32(32),
			"llama.attention.head_count_kv": uint32(8),
			"tokenizer.ggml.tokens":         []string{""},
			"tokenizer.ggml.scores":         []float32{0},
			"tokenizer.ggml.token_type":     []int32{0},
		}, []*gguftest.Tensor{
			{Name: "token_embd.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
			{Name: "blk.0.attn_norm.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
			{Name: "blk.0.ffn_down.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
			{Name: "blk.0.ffn_gate.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
			{Name: "blk.0.ffn_up.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
			{Name: "blk.0.ffn_norm.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
			{Name: "blk.0.attn_k.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
			{Name: "blk.0.attn_output.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
			{Name: "blk.0.attn_q.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
			{Name: "blk.0.attn_v.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
			{Name: "output.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		})

		if w := createRequest(t, s.CreateHandler, api.CreateRequest{
			Model: "test-chat-logprob-bytes",
			Files: map[string]string{"file.gguf": digest},
			Template: `{{- range .Messages }}{{ .Role }}: {{ .Content }}
{{ end }}`,
			Stream: &stream,
		}); w.Code != http.StatusOK {
			t.Fatalf("expected status 200, got %d", w.Code)
		}

		stream := false
		w := createRequest(t, s.ChatHandler, api.ChatRequest{
			Model: "test-chat-logprob-bytes",
			Messages: []api.Message{
				{Role: "user", Content: "Say hi"},
			},
			Stream:      &stream,
			Logprobs:    true,
			TopLogprobs: len(expectedAlternatives),
		})

		if w.Code != http.StatusOK {
			t.Fatalf("expected status 200, got %d", w.Code)
		}

		var resp api.ChatResponse
		if err := json.NewDecoder(w.Body).Decode(&resp); err != nil {
			t.Fatalf("failed to decode response: %v", err)
		}

		if len(resp.Logprobs) != 1 {
			t.Fatalf("expected 1 logprob entry, got %d", len(resp.Logprobs))
		}

		if diff := cmp.Diff(expectedPrimaryBytes, resp.Logprobs[0].Bytes); diff != "" {
			t.Fatalf("primary token bytes mismatch (-want +got):\n%s", diff)
		}

		if len(resp.Logprobs[0].TopLogprobs) != len(expectedAlternatives) {
			t.Fatalf("expected %d top logprobs, got %d", len(expectedAlternatives), len(resp.Logprobs[0].TopLogprobs))
		}

		for i, top := range resp.Logprobs[0].TopLogprobs {
			if diff := cmp.Diff(expectedAlternativesBytes[i], top.Bytes); diff != "" {
				t.Fatalf("top logprob[%d] bytes mismatch (-want +got):\n%s", i, diff)
			}
		}
	})
}

func TestChatWithPromptEndingInThinkTag(t *testing.T) {
	t.Setenv("OLLAMA_GO_TEMPLATE", "1")
	gin.SetMode(gin.TestMode)

	// Helper to create a standard thinking test setup
	setupThinkingTest := func(t *testing.T) (*mockRunner, *Server) {
		mock := &mockRunner{
			CompletionResponse: llm.CompletionResponse{
				Done:               true,
				DoneReason:         llm.DoneReasonStop,
				PromptEvalCount:    1,
				PromptEvalDuration: 1,
				EvalCount:          1,
				EvalDuration:       1,
			},
		}

		s := &Server{
			sched: &Scheduler{
				pendingReqCh:    make(chan *LlmRequest, 1),
				finishedReqCh:   make(chan *LlmRequest, 1),
				expiredCh:       make(chan *runnerRef, 1),
				unloadedCh:      make(chan any, 1),
				loaded:          make(map[string]*runnerRef),
				newServerFn:     newMockServer(mock),
				getGpuFn:        getGpuFn,
				getSystemInfoFn: getSystemInfoFn,
				waitForRecovery: 250 * time.Millisecond,
				loadFn: func(req *LlmRequest, _ ml.SystemInfo, _ []ml.DeviceInfo, _ bool) bool {
					time.Sleep(time.Millisecond)
					req.successCh <- &runnerRef{llama: mock}
					return false
				},
			},
		}

		go s.sched.Run(t.Context())

		// Create a model with thinking support
		_, digest := createBinFile(t, gguftest.KV{
			"general.architecture":          "llama",
			"llama.block_count":             uint32(1),
			"llama.context_length":          uint32(8192),
			"llama.embedding_length":        uint32(4096),
			"llama.attention.head_count":    uint32(32),
			"llama.attention.head_count_kv": uint32(8),
			"tokenizer.ggml.tokens":         []string{""},
			"tokenizer.ggml.scores":         []float32{0},
			"tokenizer.ggml.token_type":     []int32{0},
		}, []*gguftest.Tensor{
			{Name: "token_embd.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
			{Name: "blk.0.attn_norm.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
			{Name: "blk.0.ffn_down.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
			{Name: "blk.0.ffn_gate.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
			{Name: "blk.0.ffn_up.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
			{Name: "blk.0.ffn_norm.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
			{Name: "blk.0.attn_k.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
			{Name: "blk.0.attn_output.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
			{Name: "blk.0.attn_q.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
			{Name: "blk.0.attn_v.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
			{Name: "output.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		})

		// Create model with thinking template that adds <think> at the end
		w := createRequest(t, s.CreateHandler, api.CreateRequest{
			Model: "test-thinking",
			Files: map[string]string{"file.gguf": digest},
			Template: `{{- range .Messages }}
{{- if eq .Role "user" }}user: {{ .Content }}
{{ else if eq .Role "assistant" }}assistant: {{ if .Thinking }}<think>{{ .Thinking }}</think>{{ end }}{{ .Content }}
{{ end }}{{ end }}<think>`,
			Stream: &stream,
		})

		if w.Code != http.StatusOK {
			t.Fatalf("expected status 200, got %d", w.Code)
		}

		return mock, s
	}

	mock, s := setupThinkingTest(t)

	// Helper to test chat responses
	testChatRequest := func(t *testing.T, name string, userContent string, modelResponse string, expectedThinking string, expectedContent string, think bool) {
		t.Run(name, func(t *testing.T) {
			mock.CompletionResponse = llm.CompletionResponse{
				Content:            modelResponse,
				Done:               true,
				DoneReason:         llm.DoneReasonStop,
				PromptEvalCount:    1,
				PromptEvalDuration: 1,
				EvalCount:          1,
				EvalDuration:       1,
			}
			mock.CompletionFn = nil

			streamRequest := false
			req := api.ChatRequest{
				Model: "test-thinking",
				Messages: []api.Message{
					{Role: "user", Content: userContent},
				},
				Stream: &streamRequest,
			}
			if think {
				req.Think = &api.ThinkValue{Value: think}
			}

			w := createRequest(t, s.ChatHandler, req)
			if w.Code != http.StatusOK {
				t.Fatalf("expected status 200, got %d", w.Code)
			}

			var resp api.ChatResponse
			if err := json.NewDecoder(w.Body).Decode(&resp); err != nil {
				t.Fatal(err)
			}

			if resp.Message.Thinking != expectedThinking {
				t.Errorf("expected thinking %q, got %q", expectedThinking, resp.Message.Thinking)
			}

			if resp.Message.Content != expectedContent {
				t.Errorf("expected content %q, got %q", expectedContent, resp.Message.Content)
			}
		})
	}

	// Test cases - Note: Template adds <think> at the end, and leading whitespace after <think> is eaten by the parser
	testChatRequest(t, "basic thinking response",
		"Help me solve this problem",
		" Let me think about this step by step... </think> The answer is 42.",
		"Let me think about this step by step... ",
		"The answer is 42.",
		true)

	testChatRequest(t, "thinking with multiple sentences",
		"Explain quantum computing",
		" First, I need to understand the basics. Quantum bits can be in superposition. </think> Quantum computing uses quantum mechanics principles.",
		"First, I need to understand the basics. Quantum bits can be in superposition. ",
		"Quantum computing uses quantum mechanics principles.",
		true)

	testChatRequest(t, "no thinking content",
		"What is 2+2?",
		"</think> The answer is 4.",
		"",
		"The answer is 4.",
		true)

	// Test streaming response with template-added <think>
	t.Run("streaming with thinking", func(t *testing.T) {
		var wg sync.WaitGroup
		wg.Add(1)

		mock.CompletionFn = func(ctx context.Context, r llm.CompletionRequest, fn func(r llm.CompletionResponse)) error {
			defer wg.Done()

			// Verify the prompt ends with <think> due to template
			if !strings.HasSuffix(r.Prompt, "<think>") {
				t.Errorf("expected prompt to end with <think>, got: %q", r.Prompt)
			}

			// Simulate streaming chunks
			responses := []llm.CompletionResponse{
				{Content: " I need to consider", Done: false, PromptEvalCount: 1, PromptEvalDuration: 1},
				{Content: " multiple factors here...", Done: false, PromptEvalCount: 1, PromptEvalDuration: 1},
				{Content: " </think> Based on my analysis,", Done: false, PromptEvalCount: 1, PromptEvalDuration: 1},
				{Content: " the solution is straightforward.", Done: true, DoneReason: llm.DoneReasonStop, PromptEvalCount: 1, PromptEvalDuration: 1, EvalCount: 1, EvalDuration: 1},
			}

			for _, resp := range responses {
				select {
				case <-ctx.Done():
					return ctx.Err()
				default:
					fn(resp)
					time.Sleep(10 * time.Millisecond)
				}
			}
			return nil
		}

		think := true
		w := createRequest(t, s.ChatHandler, api.ChatRequest{
			Model:    "test-thinking",
			Messages: []api.Message{{Role: "user", Content: "Analyze this complex problem"}},
			Think:    &api.ThinkValue{Value: think},
			Stream:   &stream,
		})

		wg.Wait()

		if w.Code != http.StatusOK {
			t.Fatalf("expected status 200, got %d", w.Code)
		}

		// Parse streaming responses
		decoder := json.NewDecoder(w.Body)
		var allThinking, allContent strings.Builder

		for {
			var resp api.ChatResponse
			if err := decoder.Decode(&resp); err == io.EOF {
				break
			} else if err != nil {
				t.Fatal(err)
			}
			allThinking.WriteString(resp.Message.Thinking)
			allContent.WriteString(resp.Message.Content)
		}

		// Note: Leading whitespace after <think> is eaten by the parser
		if got := allThinking.String(); got != "I need to consider multiple factors here... " {
			t.Errorf("expected thinking %q, got %q", "I need to consider multiple factors here... ", got)
		}

		if got := allContent.String(); got != "Based on my analysis, the solution is straightforward." {
			t.Errorf("expected content %q, got %q", "Based on my analysis, the solution is straightforward.", got)
		}
	})

	earlyFirstPassMetrics := api.Metrics{
		PromptEvalCount:       4,
		PromptEvalCachedCount: testIntPtr(1),
		PromptEvalDuration:    5 * time.Millisecond,
		EvalCount:             6,
		EvalDuration:          7 * time.Millisecond,
	}
	firstPassMetrics := api.Metrics{
		PromptEvalCount:       10,
		PromptEvalCachedCount: testIntPtr(4),
		PromptEvalDuration:    11 * time.Millisecond,
		EvalCount:             12,
		EvalDuration:          13 * time.Millisecond,
	}
	secondPassMetrics := api.Metrics{
		PromptEvalCount:       20_000,
		PromptEvalCachedCount: testIntPtr(19_000),
		PromptEvalDuration:    21 * time.Millisecond,
		EvalCount:             22,
		EvalDuration:          23 * time.Millisecond,
	}
	// Counts fold exactly as upstream folds them: the request's own prompt
	// comes from pass one's report (cache-inclusive, so it carries image
	// tokens), and generated tokens sum across both passes.
	//
	// Durations do not, and this is the one place the fork and upstream
	// disagree (decision D2, docs/maxusai/tasks/upstream-sync-2026-09-04.md).
	// Upstream reclassifies the continuation's prefill as generation work —
	// prompt duration becomes pass one's alone and pass two's prefill is added
	// to eval duration. This fork keeps ADR 0004's summing: each pass's
	// prefill counts as prefill and each pass's decode as decode, so the
	// continuation's prefill stays in prompt duration. Adopting upstream's
	// split would move every recorded think+format cell's tok/s, which is a
	// measured surface and a decision of its own, not a merge resolution.
	wantMetrics := api.Metrics{
		PromptEvalCount:       firstPassMetrics.PromptEvalCount,
		PromptEvalCachedCount: firstPassMetrics.PromptEvalCachedCount,
		PromptEvalDuration:    firstPassMetrics.PromptEvalDuration + secondPassMetrics.PromptEvalDuration,
		EvalCount:             firstPassMetrics.EvalCount + secondPassMetrics.EvalCount,
		EvalDuration:          firstPassMetrics.EvalDuration + secondPassMetrics.EvalDuration,
	}

	t.Run("structured outputs restart non-stream", func(t *testing.T) {
		// Two-pass think+format (ADR 0004) is the OLLAMA_FORMAT_TWO_PASS rollback
		// since v0.34.4 made single pass the default; this restart pins it.
		t.Setenv("OLLAMA_FORMAT_TWO_PASS", "1")
		var (
			requestsMu sync.Mutex
			requests   []llm.CompletionRequest
			wg         sync.WaitGroup
		)

		wg.Add(2)

		format := json.RawMessage(`{"type":"object","properties":{"answer":{"type":"string"}}}`)

		mock.CompletionFn = func(ctx context.Context, r llm.CompletionRequest, fn func(r llm.CompletionResponse)) error {
			defer wg.Done()

			requestsMu.Lock()
			requests = append(requests, r)
			callNum := len(requests)
			requestsMu.Unlock()

			switch callNum {
			case 1:
				fn(llm.CompletionResponse{
					Content:               " I am thinking through this problem.",
					Done:                  false,
					PromptEvalCount:       earlyFirstPassMetrics.PromptEvalCount,
					PromptEvalCachedCount: earlyFirstPassMetrics.PromptEvalCachedCount,
					PromptEvalDuration:    earlyFirstPassMetrics.PromptEvalDuration,
					EvalCount:             earlyFirstPassMetrics.EvalCount,
					EvalDuration:          earlyFirstPassMetrics.EvalDuration,
				})
				fn(llm.CompletionResponse{
					Content:               " </think> {\"answer\":\"42\"}",
					Done:                  false,
					PromptEvalCount:       firstPassMetrics.PromptEvalCount,
					PromptEvalCachedCount: firstPassMetrics.PromptEvalCachedCount,
					PromptEvalDuration:    firstPassMetrics.PromptEvalDuration,
					EvalCount:             firstPassMetrics.EvalCount,
					EvalDuration:          firstPassMetrics.EvalDuration,
				})

				select {
				case <-ctx.Done():
					return ctx.Err()
				case <-time.After(time.Second):
					t.Fatalf("timeout waiting for structured outputs cancellation")
					return nil
				}
			case 2:
				fn(llm.CompletionResponse{
					Content:               `{"answer":"42"}`,
					Done:                  true,
					DoneReason:            llm.DoneReasonStop,
					PromptEvalCount:       secondPassMetrics.PromptEvalCount,
					PromptEvalCachedCount: secondPassMetrics.PromptEvalCachedCount,
					PromptEvalDuration:    secondPassMetrics.PromptEvalDuration,
					EvalCount:             secondPassMetrics.EvalCount,
					EvalDuration:          secondPassMetrics.EvalDuration,
				})
				return nil
			default:
				t.Fatalf("unexpected number of completion calls: %d", callNum)
				return nil
			}
		}

		think := true
		streamRequest := false
		w := createRequest(t, s.ChatHandler, api.ChatRequest{
			Model:    "test-thinking",
			Messages: []api.Message{{Role: "user", Content: "Please respond in JSON."}},
			Think:    &api.ThinkValue{Value: think},
			Stream:   &streamRequest,
			Format:   format,
		})

		wg.Wait()
		mock.CompletionFn = nil

		if w.Code != http.StatusOK {
			t.Fatalf("expected status 200, got %d", w.Code)
		}

		if len(requests) != 2 {
			t.Fatalf("expected two completion calls, got %d", len(requests))
		}

		if requests[0].Format != nil {
			t.Errorf("expected first completion format to be nil, got %q", requests[0].Format)
		}
		if !requests[0].IncludeIntermediateMetrics {
			t.Error("expected first completion to request per-token metrics")
		}

		if !bytes.Equal([]byte(format), []byte(requests[1].Format)) {
			t.Errorf("expected second completion format to match original format")
		}
		if requests[1].IncludeIntermediateMetrics {
			t.Error("expected second completion to use terminal metrics")
		}

		var resp api.ChatResponse
		if err := json.NewDecoder(w.Body).Decode(&resp); err != nil {
			t.Fatal(err)
		}

		if resp.Message.Thinking != "I am thinking through this problem. " {
			t.Errorf("expected thinking %q, got %q", "I am thinking through this problem. ", resp.Message.Thinking)
		}

		if resp.Message.Content != `{"answer":"42"}` {
			t.Errorf("expected content %q, got %q", `{"answer":"42"}`, resp.Message.Content)
		}

		if !resp.Done {
			t.Errorf("expected response to be done")
		}

		if resp.DoneReason != "stop" {
			t.Errorf("expected done reason stop, got %s", resp.DoneReason)
		}
		if resp.PromptEvalCount != wantMetrics.PromptEvalCount || resp.EvalCount != wantMetrics.EvalCount {
			t.Errorf("response counts = (%d, %d), want (%d, %d)", resp.PromptEvalCount, resp.EvalCount, wantMetrics.PromptEvalCount, wantMetrics.EvalCount)
		}
		if diff := cmp.Diff(wantMetrics.PromptEvalCachedCount, resp.PromptEvalCachedCount); diff != "" {
			t.Errorf("response cached prompt count mismatch (-want +got):\n%s", diff)
		}
		if resp.PromptEvalDuration != wantMetrics.PromptEvalDuration || resp.EvalDuration != wantMetrics.EvalDuration {
			t.Errorf("response durations = (%s, %s), want (%s, %s)", resp.PromptEvalDuration, resp.EvalDuration, wantMetrics.PromptEvalDuration, wantMetrics.EvalDuration)
		}
	})

	t.Run("structured outputs restart streaming", func(t *testing.T) {
		// Two-pass think+format (ADR 0004) is the OLLAMA_FORMAT_TWO_PASS rollback
		// since v0.34.4 made single pass the default; this restart pins it.
		t.Setenv("OLLAMA_FORMAT_TWO_PASS", "1")
		var (
			requestsMu sync.Mutex
			requests   []llm.CompletionRequest
			wg         sync.WaitGroup
		)

		wg.Add(2)

		format := json.RawMessage(`{"type":"object","properties":{"answer":{"type":"string"}}}`)

		mock.CompletionFn = func(ctx context.Context, r llm.CompletionRequest, fn func(r llm.CompletionResponse)) error {
			defer wg.Done()

			requestsMu.Lock()
			requests = append(requests, r)
			callNum := len(requests)
			requestsMu.Unlock()

			switch callNum {
			case 1:
				fn(llm.CompletionResponse{
					Content:               " I am thinking through this problem.",
					Done:                  false,
					PromptEvalCount:       earlyFirstPassMetrics.PromptEvalCount,
					PromptEvalCachedCount: earlyFirstPassMetrics.PromptEvalCachedCount,
					PromptEvalDuration:    earlyFirstPassMetrics.PromptEvalDuration,
					EvalCount:             earlyFirstPassMetrics.EvalCount,
					EvalDuration:          earlyFirstPassMetrics.EvalDuration,
				})
				fn(llm.CompletionResponse{
					Content:               " </think> {\"answer\":\"42\"}",
					Done:                  false,
					PromptEvalCount:       firstPassMetrics.PromptEvalCount,
					PromptEvalCachedCount: firstPassMetrics.PromptEvalCachedCount,
					PromptEvalDuration:    firstPassMetrics.PromptEvalDuration,
					EvalCount:             firstPassMetrics.EvalCount,
					EvalDuration:          firstPassMetrics.EvalDuration,
				})

				select {
				case <-ctx.Done():
					return ctx.Err()
				case <-time.After(time.Second):
					t.Fatalf("timeout waiting for structured outputs cancellation")
					return nil
				}
			case 2:
				fn(llm.CompletionResponse{
					Content:               `{"answer":"42"}`,
					Done:                  true,
					DoneReason:            llm.DoneReasonStop,
					PromptEvalCount:       secondPassMetrics.PromptEvalCount,
					PromptEvalCachedCount: secondPassMetrics.PromptEvalCachedCount,
					PromptEvalDuration:    secondPassMetrics.PromptEvalDuration,
					EvalCount:             secondPassMetrics.EvalCount,
					EvalDuration:          secondPassMetrics.EvalDuration,
				})
				return nil
			default:
				t.Fatalf("unexpected number of completion calls: %d", callNum)
				return nil
			}
		}

		think := true
		streamRequest := true
		w := createRequest(t, s.ChatHandler, api.ChatRequest{
			Model:    "test-thinking",
			Messages: []api.Message{{Role: "user", Content: "Please respond in JSON."}},
			Think:    &api.ThinkValue{Value: think},
			Stream:   &streamRequest,
			Format:   format,
		})

		wg.Wait()
		mock.CompletionFn = nil

		if w.Code != http.StatusOK {
			t.Fatalf("expected status 200, got %d", w.Code)
		}

		if len(requests) != 2 {
			t.Fatalf("expected two completion calls, got %d", len(requests))
		}

		if requests[0].Format != nil {
			t.Errorf("expected first completion format to be nil, got %q", requests[0].Format)
		}
		if !requests[0].IncludeIntermediateMetrics {
			t.Error("expected first completion to request per-token metrics")
		}

		if !bytes.Equal([]byte(format), []byte(requests[1].Format)) {
			t.Errorf("expected second completion format to match original format")
		}
		if requests[1].IncludeIntermediateMetrics {
			t.Error("expected second completion to use terminal metrics")
		}

		decoder := json.NewDecoder(w.Body)
		var events []api.ChatResponse
		for {
			var event api.ChatResponse
			if err := decoder.Decode(&event); err == io.EOF {
				break
			} else if err != nil {
				t.Fatal(err)
			}
			events = append(events, event)
			if event.Done {
				break
			}
		}

		if len(events) < 2 {
			t.Fatalf("expected at least two streaming events, got %d", len(events))
		}

		first := events[0]
		var thinking strings.Builder
		for _, event := range events {
			thinking.WriteString(event.Message.Thinking)
			if !event.Done && (event.PromptEvalCount != 0 || event.PromptEvalCachedCount != nil || event.PromptEvalDuration != 0 || event.EvalCount != 0 || event.EvalDuration != 0) {
				t.Errorf("non-terminal event unexpectedly exposed metrics: %+v", event.Metrics)
			}
		}
		if got := thinking.String(); got != "I am thinking through this problem. " {
			t.Errorf("thinking = %q, want %q", got, "I am thinking through this problem. ")
		}

		if first.Message.Content != "" {
			t.Errorf("expected first event content to be empty, got %q", first.Message.Content)
		}

		if first.Done {
			t.Error("expected first event to be non-terminal")
		}
		last := events[len(events)-1]
		if last.Message.Thinking != "" {
			t.Errorf("expected final event thinking to be empty, got %q", last.Message.Thinking)
		}

		if last.Message.Content != `{"answer":"42"}` {
			t.Errorf("expected final event content %q, got %q", `{"answer":"42"}`, last.Message.Content)
		}

		if !last.Done {
			t.Error("expected final event to be done")
		}

		if last.DoneReason != "stop" {
			t.Errorf("expected final done reason stop, got %s", last.DoneReason)
		}
		if last.PromptEvalCount != wantMetrics.PromptEvalCount || last.EvalCount != wantMetrics.EvalCount {
			t.Errorf("final counts = (%d, %d), want (%d, %d)", last.PromptEvalCount, last.EvalCount, wantMetrics.PromptEvalCount, wantMetrics.EvalCount)
		}
		if diff := cmp.Diff(wantMetrics.PromptEvalCachedCount, last.PromptEvalCachedCount); diff != "" {
			t.Errorf("final cached prompt count mismatch (-want +got):\n%s", diff)
		}
		if last.PromptEvalDuration != wantMetrics.PromptEvalDuration || last.EvalDuration != wantMetrics.EvalDuration {
			t.Errorf("final durations = (%s, %s), want (%s, %s)", last.PromptEvalDuration, last.EvalDuration, wantMetrics.PromptEvalDuration, wantMetrics.EvalDuration)
		}
	})
}

// TestChatFormatPassthrough verifies the cases where a format must reach
// the first and only completion call verbatim: think=false on a builtin
// thinking parser (previously format was deferred for all thinking-capable
// parsers and only re-applied after an end-of-thinking transition -- a
// transition that never fires when thinking is off), and a JSON null
// format with think=true (null is not a format and must not trigger the
// two-pass deferral at all). See
// https://github.com/ollama/ollama/issues/15260 and
// https://github.com/ollama/ollama/issues/14645.
func TestChatFormatPassthrough(t *testing.T) {
	gin.SetMode(gin.TestMode)

	schema := json.RawMessage(`{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"]}`)
	cases := []struct {
		name    string
		parser  string
		format  json.RawMessage
		think   bool
		content string
	}{
		// The original think-false rows: format applies from pass one
		// (forceImmediate) and must reach the runner verbatim.
		{
			"gemma4-schema-thinkfalse", "gemma4", schema, false,
			`{"answer":"42"}`,
		},
		{
			"qwen3.5-schema-thinkfalse", "qwen3.5", schema, false,
			`{"answer":"42"}`,
		},
		{
			"qwen3-thinking-schema-thinkfalse", "qwen3-thinking", schema, false,
			`{"answer":"42"}`,
		},
		// JSON null is NOT a format (structured-output SPEC §1): with think
		// true it must not trigger the two-pass deferral. ChatHandler used
		// to test req.Format != nil — and RawMessage("null") is non-nil —
		// so an explicit null ran the whole flow to apply nothing (P0-7).
		{
			"gemma4-null-thinktrue", "gemma4", json.RawMessage(`null`), true,
			`{"answer":"42"}`,
		},
		// think:false + marker-wrapped thinking in the output: the FIRST
		// line of defense is the parser itself — Init(think:false) makes
		// gemma4 discard channel events, so no thinking surfaces and the
		// transition stays quiet. The handler-side guard (deferring) is
		// pinned separately by TestChatTransitionRequiresDeferring with a
		// parser that does NOT honor that contract.
		{
			"gemma4-schema-thinkfalse-thinking-leak", "gemma4", schema, false,
			"<|channel>pondering the shape<channel|>" + `{"answer":"42"}`,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			mock := &mockRunner{
				CompletionResponse: llm.CompletionResponse{
					Done:               true,
					DoneReason:         llm.DoneReasonStop,
					PromptEvalCount:    1,
					PromptEvalDuration: 1,
					EvalCount:          1,
					EvalDuration:       1,
				},
			}

			s := &Server{
				sched: &Scheduler{
					pendingReqCh:    make(chan *LlmRequest, 1),
					finishedReqCh:   make(chan *LlmRequest, 1),
					expiredCh:       make(chan *runnerRef, 1),
					unloadedCh:      make(chan any, 1),
					loaded:          make(map[string]*runnerRef),
					newServerFn:     newMockServer(mock),
					getGpuFn:        getGpuFn,
					getSystemInfoFn: getSystemInfoFn,
					waitForRecovery: 250 * time.Millisecond,
					loadFn: func(req *LlmRequest, _ ml.SystemInfo, _ []ml.DeviceInfo, _ bool) bool {
						time.Sleep(time.Millisecond)
						req.successCh <- &runnerRef{llama: mock}
						return false
					},
				},
			}

			go s.sched.Run(t.Context())

			_, digest := createBinFile(t, gguftest.KV{
				"general.architecture":          "llama",
				"llama.block_count":             uint32(1),
				"llama.context_length":          uint32(8192),
				"llama.embedding_length":        uint32(4096),
				"llama.attention.head_count":    uint32(32),
				"llama.attention.head_count_kv": uint32(8),
				"tokenizer.ggml.tokens":         []string{""},
				"tokenizer.ggml.scores":         []float32{0},
				"tokenizer.ggml.token_type":     []int32{0},
			}, []*gguftest.Tensor{
				{Name: "token_embd.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
				{Name: "blk.0.attn_norm.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
				{Name: "blk.0.ffn_down.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
				{Name: "blk.0.ffn_gate.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
				{Name: "blk.0.ffn_up.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
				{Name: "blk.0.ffn_norm.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
				{Name: "blk.0.attn_k.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
				{Name: "blk.0.attn_output.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
				{Name: "blk.0.attn_q.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
				{Name: "blk.0.attn_v.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
				{Name: "output.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
			})

			modelName := "test-" + tc.name
			w := createRequest(t, s.CreateHandler, api.CreateRequest{
				Model:    modelName,
				Files:    map[string]string{"file.gguf": digest},
				Parser:   tc.parser,
				Template: `{{- range .Messages }}{{ .Role }}: {{ .Content }}{{ end }}`,
				Stream:   &stream,
			})
			if w.Code != http.StatusOK {
				t.Fatalf("create: expected status 200, got %d: %s", w.Code, w.Body.String())
			}

			var (
				requestsMu sync.Mutex
				requests   []llm.CompletionRequest
			)
			mock.CompletionFn = func(ctx context.Context, r llm.CompletionRequest, fn func(r llm.CompletionResponse)) error {
				requestsMu.Lock()
				requests = append(requests, r)
				requestsMu.Unlock()

				fn(llm.CompletionResponse{
					Content:            tc.content,
					Done:               true,
					DoneReason:         llm.DoneReasonStop,
					PromptEvalCount:    1,
					PromptEvalDuration: 1,
					EvalCount:          1,
					EvalDuration:       1,
				})
				return nil
			}

			streamRequest := false
			w = createRequest(t, s.ChatHandler, api.ChatRequest{
				Model:    modelName,
				Messages: []api.Message{{Role: "user", Content: "Respond in JSON."}},
				Think:    &api.ThinkValue{Value: tc.think},
				Stream:   &streamRequest,
				Format:   tc.format,
			})

			if w.Code != http.StatusOK {
				t.Fatalf("chat: expected status 200, got %d: %s", w.Code, w.Body.String())
			}

			if len(requests) != 1 {
				t.Fatalf("expected a single completion call, got %d", len(requests))
			}

			if !bytes.Equal([]byte(tc.format), []byte(requests[0].Format)) {
				t.Errorf("expected first completion format to match the request format, got %q", string(requests[0].Format))
			}
		})
	}
}

// leakyThinkParser claims thinking support but ignores Init's think value —
// the contract in-tree parsers honor (gemma4 discards channel events under
// think:false) but nothing forces on a registry-loaded parser. It surfaces
// thinking alongside content on every chunk.
type leakyThinkParser struct{}

func (p *leakyThinkParser) Init(tools []api.Tool, _ *api.Message, _ *api.ThinkValue) []api.Tool {
	return tools
}

func (p *leakyThinkParser) Add(s string, done bool) (string, string, []api.ToolCall, error) {
	return s, "pondering anyway", nil, nil
}

func (p *leakyThinkParser) PreservedTokens() []string { return nil }
func (p *leakyThinkParser) HasToolSupport() bool      { return false }
func (p *leakyThinkParser) HasThinkingSupport() bool  { return true }

// ThinkingClose satisfies upstream v0.34.4's Parser interface. The parser
// names no closing string: it never marks where its thinking ends, which is
// the property the two-pass transition tests exercise.
func (p *leakyThinkParser) ThinkingClose() []string { return nil }

func TestChatTransitionRequiresDeferring(t *testing.T) {
	// With think:false on a thinking-capable parser, the format was applied
	// from pass ONE (forceImmediate — deferring is false). Even if the parser
	// then surfaces thinking before content, the thinking→content transition
	// must NOT cancel and run a second constrained pass: pass one was never
	// deferred, so there is nothing left to apply, and the second pass would
	// double the token cost with reconstructed metrics (pass1 is nil).
	// GenerateHandler's twin has always gated on deferring && !deferViaMarker;
	// the chat sites gated on formatConstrains alone.
	gin.SetMode(gin.TestMode)

	parsers.Register("leaky-think-test", func() parsers.Parser {
		return &leakyThinkParser{}
	})

	mock := &mockRunner{
		CompletionResponse: llm.CompletionResponse{
			Done:               true,
			DoneReason:         llm.DoneReasonStop,
			PromptEvalCount:    1,
			PromptEvalDuration: 1,
			EvalCount:          1,
			EvalDuration:       1,
		},
	}

	s := &Server{
		sched: &Scheduler{
			pendingReqCh:    make(chan *LlmRequest, 1),
			finishedReqCh:   make(chan *LlmRequest, 1),
			expiredCh:       make(chan *runnerRef, 1),
			unloadedCh:      make(chan any, 1),
			loaded:          make(map[string]*runnerRef),
			newServerFn:     newMockServer(mock),
			getGpuFn:        getGpuFn,
			getSystemInfoFn: getSystemInfoFn,
			waitForRecovery: 250 * time.Millisecond,
			loadFn: func(req *LlmRequest, _ ml.SystemInfo, _ []ml.DeviceInfo, _ bool) bool {
				time.Sleep(time.Millisecond)
				req.successCh <- &runnerRef{llama: mock}
				return false
			},
		},
	}

	go s.sched.Run(t.Context())

	_, digest := createBinFile(t, gguftest.KV{
		"general.architecture":          "llama",
		"llama.block_count":             uint32(1),
		"llama.context_length":          uint32(8192),
		"llama.embedding_length":        uint32(4096),
		"llama.attention.head_count":    uint32(32),
		"llama.attention.head_count_kv": uint32(8),
		"tokenizer.ggml.tokens":         []string{""},
		"tokenizer.ggml.scores":         []float32{0},
		"tokenizer.ggml.token_type":     []int32{0},
	}, []*gguftest.Tensor{
		{Name: "token_embd.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.attn_norm.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.ffn_down.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.ffn_gate.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.ffn_up.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.ffn_norm.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.attn_k.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.attn_output.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.attn_q.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.attn_v.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "output.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
	})

	w := createRequest(t, s.CreateHandler, api.CreateRequest{
		Model:    "test-leaky-think",
		Files:    map[string]string{"file.gguf": digest},
		Parser:   "leaky-think-test",
		Template: `{{- range .Messages }}{{ .Role }}: {{ .Content }}{{ end }}`,
		Stream:   &stream,
	})
	if w.Code != http.StatusOK {
		t.Fatalf("create: expected status 200, got %d: %s", w.Code, w.Body.String())
	}

	var (
		requestsMu sync.Mutex
		requests   []llm.CompletionRequest
	)
	mock.CompletionFn = func(ctx context.Context, r llm.CompletionRequest, fn func(r llm.CompletionResponse)) error {
		requestsMu.Lock()
		requests = append(requests, r)
		requestsMu.Unlock()

		fn(llm.CompletionResponse{
			Content:            `{"answer":"42"}`,
			Done:               true,
			DoneReason:         llm.DoneReasonStop,
			PromptEvalCount:    1,
			PromptEvalDuration: 1,
			EvalCount:          1,
			EvalDuration:       1,
		})
		return nil
	}

	format := json.RawMessage(`{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"]}`)
	streamRequest := false
	think := false
	w = createRequest(t, s.ChatHandler, api.ChatRequest{
		Model:    "test-leaky-think",
		Messages: []api.Message{{Role: "user", Content: "Respond in JSON."}},
		Think:    &api.ThinkValue{Value: think},
		Stream:   &streamRequest,
		Format:   format,
	})

	if w.Code != http.StatusOK {
		t.Fatalf("chat: expected status 200, got %d: %s", w.Code, w.Body.String())
	}

	if len(requests) != 1 {
		t.Fatalf("expected a single completion call (format was applied from pass one), got %d", len(requests))
	}
	if !bytes.Equal([]byte(format), []byte(requests[0].Format)) {
		t.Errorf("expected the format applied on the first and only pass, got %q", string(requests[0].Format))
	}
}

func TestGenerateUnload(t *testing.T) {
	gin.SetMode(gin.TestMode)

	var loadFnCalled bool

	s := Server{
		sched: &Scheduler{
			pendingReqCh:    make(chan *LlmRequest, 1),
			finishedReqCh:   make(chan *LlmRequest, 1),
			expiredCh:       make(chan *runnerRef, 1),
			unloadedCh:      make(chan any, 1),
			loaded:          make(map[string]*runnerRef),
			newServerFn:     newMockServer(&mockRunner{}),
			getGpuFn:        getGpuFn,
			getSystemInfoFn: getSystemInfoFn,
			loadFn: func(req *LlmRequest, _ ml.SystemInfo, _ []ml.DeviceInfo, _ bool) bool {
				loadFnCalled = true
				req.successCh <- &runnerRef{llama: &mockRunner{}}
				return false
			},
		},
	}

	go s.sched.Run(t.Context())

	_, digest := createBinFile(t, gguftest.KV{
		"general.architecture":          "llama",
		"llama.block_count":             uint32(1),
		"llama.context_length":          uint32(8192),
		"llama.embedding_length":        uint32(4096),
		"llama.attention.head_count":    uint32(32),
		"llama.attention.head_count_kv": uint32(8),
		"tokenizer.ggml.tokens":         []string{""},
		"tokenizer.ggml.scores":         []float32{0},
		"tokenizer.ggml.token_type":     []int32{0},
	}, []*gguftest.Tensor{
		{Name: "token_embd.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.attn_norm.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.ffn_down.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.ffn_gate.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.ffn_up.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.ffn_norm.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.attn_k.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.attn_output.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.attn_q.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.attn_v.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "output.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
	})

	w := createRequest(t, s.CreateHandler, api.CreateRequest{
		Model:  "test",
		Files:  map[string]string{"file.gguf": digest},
		Stream: &stream,
	})

	if w.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d", w.Code)
	}

	t.Run("unload with empty prompt and keepalive 0", func(t *testing.T) {
		loadFnCalled = false

		w := createRequest(t, s.GenerateHandler, api.GenerateRequest{
			Model:     "test",
			Prompt:    "",
			KeepAlive: &api.Duration{Duration: 0},
			Stream:    &stream,
		})

		if w.Code != http.StatusOK {
			t.Errorf("expected status 200, got %d", w.Code)
		}

		var resp api.GenerateResponse
		if err := json.Unmarshal(w.Body.Bytes(), &resp); err != nil {
			t.Fatalf("failed to unmarshal response: %v", err)
		}

		if resp.DoneReason != "unload" {
			t.Errorf("expected done_reason 'unload', got %q", resp.DoneReason)
		}

		if !resp.Done {
			t.Error("expected done to be true")
		}

		if loadFnCalled {
			t.Error("expected model NOT to be loaded for unload request, but loadFn was called")
		}
	})
}

func TestGenerateWithImages(t *testing.T) {
	gin.SetMode(gin.TestMode)

	mock := mockRunner{
		CompletionResponse: llm.CompletionResponse{
			Done:               true,
			DoneReason:         llm.DoneReasonStop,
			PromptEvalCount:    1,
			PromptEvalDuration: 1,
			EvalCount:          1,
			EvalDuration:       1,
		},
	}

	s := Server{
		sched: &Scheduler{
			pendingReqCh:    make(chan *LlmRequest, 1),
			finishedReqCh:   make(chan *LlmRequest, 1),
			expiredCh:       make(chan *runnerRef, 1),
			unloadedCh:      make(chan any, 1),
			loaded:          make(map[string]*runnerRef),
			newServerFn:     newMockServer(&mock),
			getGpuFn:        getGpuFn,
			getSystemInfoFn: getSystemInfoFn,
			waitForRecovery: 250 * time.Millisecond,
			loadFn: func(req *LlmRequest, _ ml.SystemInfo, _ []ml.DeviceInfo, _ bool) bool {
				time.Sleep(time.Millisecond)
				req.successCh <- &runnerRef{
					llama: &mock,
				}
				return false
			},
		},
	}

	go s.sched.Run(t.Context())

	// Tensor readers are consumed on write, so each createBinFile call needs a
	// fresh slice.
	newTensors := func() []*gguftest.Tensor {
		return []*gguftest.Tensor{
			{Name: "token_embd.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
			{Name: "blk.0.attn_norm.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
			{Name: "blk.0.ffn_down.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
			{Name: "blk.0.ffn_gate.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
			{Name: "blk.0.ffn_up.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
			{Name: "blk.0.ffn_norm.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
			{Name: "blk.0.attn_k.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
			{Name: "blk.0.attn_output.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
			{Name: "blk.0.attn_q.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
			{Name: "blk.0.attn_v.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
			{Name: "output.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		}
	}

	// "test" reports the vision capability (vision.block_count set); media
	// must be forwarded to the completion request for it.
	_, digest := createBinFile(t, gguftest.KV{
		"general.architecture":          "llama",
		"llama.block_count":             uint32(1),
		"llama.context_length":          uint32(8192),
		"llama.embedding_length":        uint32(4096),
		"llama.attention.head_count":    uint32(32),
		"llama.attention.head_count_kv": uint32(8),
		"llama.vision.block_count":      uint32(1),
		"tokenizer.ggml.tokens":         []string{""},
		"tokenizer.ggml.scores":         []float32{0},
		"tokenizer.ggml.token_type":     []int32{0},
	}, newTensors())

	w := createRequest(t, s.CreateHandler, api.CreateRequest{
		Model: "test",
		Files: map[string]string{"file.gguf": digest},
		Template: `
{{- range .Messages }}
{{- .Role }}: {{ .Content }}
{{ end }}`,
		Stream: &stream,
	})

	if w.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d", w.Code)
	}

	// "test-novision" has no image input path; media requests against it must
	// fail with an explicit capability error instead of silently dropping the
	// payload.
	_, novisionDigest := createBinFile(t, gguftest.KV{
		"general.architecture":          "llama",
		"llama.block_count":             uint32(1),
		"llama.context_length":          uint32(8192),
		"llama.embedding_length":        uint32(4096),
		"llama.attention.head_count":    uint32(32),
		"llama.attention.head_count_kv": uint32(8),
		"tokenizer.ggml.tokens":         []string{""},
		"tokenizer.ggml.scores":         []float32{0},
		"tokenizer.ggml.token_type":     []int32{0},
	}, newTensors())

	w = createRequest(t, s.CreateHandler, api.CreateRequest{
		Model:  "test-novision",
		Files:  map[string]string{"file.gguf": novisionDigest},
		Stream: &stream,
	})

	if w.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d", w.Code)
	}

	t.Run("images passed to completion request", func(t *testing.T) {
		testImage := []byte("test-image-data")

		mock.CompletionResponse.Content = "Image processed"
		w := createRequest(t, s.GenerateHandler, api.GenerateRequest{
			Model:  "test",
			Prompt: "Describe this image",
			Images: []api.ImageData{testImage},
			Stream: &stream,
		})

		if w.Code != http.StatusOK {
			t.Fatalf("expected status 200, got %d: %s", w.Code, w.Body.String())
		}

		// Verify images were passed to the completion request
		if len(mock.CompletionRequest.Media) != 1 {
			t.Fatalf("expected 1 image in completion request, got %d", len(mock.CompletionRequest.Media))
		}

		if !bytes.Equal(mock.CompletionRequest.Media[0].Data, testImage) {
			t.Errorf("image data mismatch in completion request")
		}

		if mock.CompletionRequest.Media[0].ID != 0 {
			t.Errorf("expected image ID 0, got %d", mock.CompletionRequest.Media[0].ID)
		}
	})

	t.Run("multiple images passed to completion request", func(t *testing.T) {
		testImage1 := []byte("test-image-1")
		testImage2 := []byte("test-image-2")

		mock.CompletionResponse.Content = "Images processed"
		w := createRequest(t, s.GenerateHandler, api.GenerateRequest{
			Model:  "test",
			Prompt: "Compare these images",
			Images: []api.ImageData{testImage1, testImage2},
			Stream: &stream,
		})

		if w.Code != http.StatusOK {
			t.Fatalf("expected status 200, got %d: %s", w.Code, w.Body.String())
		}

		// Verify both images were passed
		if len(mock.CompletionRequest.Media) != 2 {
			t.Fatalf("expected 2 images in completion request, got %d", len(mock.CompletionRequest.Media))
		}

		if !bytes.Equal(mock.CompletionRequest.Media[0].Data, testImage1) {
			t.Errorf("first image data mismatch")
		}

		if !bytes.Equal(mock.CompletionRequest.Media[1].Data, testImage2) {
			t.Errorf("second image data mismatch")
		}

		if mock.CompletionRequest.Media[0].ID != 0 || mock.CompletionRequest.Media[1].ID != 1 {
			t.Errorf("expected image IDs 0 and 1, got %d and %d",
				mock.CompletionRequest.Media[0].ID, mock.CompletionRequest.Media[1].ID)
		}
	})

	t.Run("no images when none provided", func(t *testing.T) {
		mock.CompletionResponse.Content = "No images"
		w := createRequest(t, s.GenerateHandler, api.GenerateRequest{
			Model:  "test",
			Prompt: "Hello",
			Stream: &stream,
		})

		if w.Code != http.StatusOK {
			t.Fatalf("expected status 200, got %d: %s", w.Code, w.Body.String())
		}

		// Verify no images in completion request
		if len(mock.CompletionRequest.Media) != 0 {
			t.Fatalf("expected 0 images in completion request, got %d", len(mock.CompletionRequest.Media))
		}
	})

	t.Run("chat images passed to completion request", func(t *testing.T) {
		testImage := []byte("test-image-data")

		mock.CompletionResponse.Content = "Image processed"
		w := createRequest(t, s.ChatHandler, api.ChatRequest{
			Model: "test",
			Messages: []api.Message{
				{Role: "user", Content: "Describe this image", Images: []api.ImageData{testImage}},
			},
			Stream: &stream,
		})

		if w.Code != http.StatusOK {
			t.Fatalf("expected status 200, got %d: %s", w.Code, w.Body.String())
		}

		if len(mock.CompletionRequest.Media) != 1 {
			t.Fatalf("expected 1 image in completion request, got %d", len(mock.CompletionRequest.Media))
		}

		if !bytes.Equal(mock.CompletionRequest.Media[0].Data, testImage) {
			t.Errorf("image data mismatch in completion request")
		}
	})

	t.Run("generate images rejected without vision capability", func(t *testing.T) {
		w := createRequest(t, s.GenerateHandler, api.GenerateRequest{
			Model:  "test-novision",
			Prompt: "Describe this image",
			Images: []api.ImageData{[]byte("test-image-data")},
			Stream: &stream,
		})

		if w.Code != http.StatusBadRequest {
			t.Fatalf("expected status 400, got %d: %s", w.Code, w.Body.String())
		}

		if diff := cmp.Diff(w.Body.String(), `{"error":"registry.ollama.ai/library/test-novision:latest does not support vision"}`); diff != "" {
			t.Errorf("mismatch (-got +want):\n%s", diff)
		}
	})

	t.Run("chat images rejected without vision capability", func(t *testing.T) {
		w := createRequest(t, s.ChatHandler, api.ChatRequest{
			Model: "test-novision",
			Messages: []api.Message{
				{Role: "user", Content: "Describe this image", Images: []api.ImageData{[]byte("test-image-data")}},
			},
			Stream: &stream,
		})

		if w.Code != http.StatusBadRequest {
			t.Fatalf("expected status 400, got %d: %s", w.Code, w.Body.String())
		}

		if diff := cmp.Diff(w.Body.String(), `{"error":"registry.ollama.ai/library/test-novision:latest does not support vision"}`); diff != "" {
			t.Errorf("mismatch (-got +want):\n%s", diff)
		}
	})

	t.Run("audio payload rejected without audio capability", func(t *testing.T) {
		// WAV header: audio media must be charged against the audio
		// capability, not vision — "test" has vision but no audio.
		wav := append([]byte("RIFF\x00\x00\x00\x00"), []byte("WAVE")...)

		w := createRequest(t, s.GenerateHandler, api.GenerateRequest{
			Model:  "test",
			Prompt: "Transcribe this",
			Images: []api.ImageData{wav},
			Stream: &stream,
		})

		if w.Code != http.StatusBadRequest {
			t.Fatalf("expected status 400, got %d: %s", w.Code, w.Body.String())
		}

		if diff := cmp.Diff(w.Body.String(), `{"error":"registry.ollama.ai/library/test:latest does not support audio"}`); diff != "" {
			t.Errorf("mismatch (-got +want):\n%s", diff)
		}
	})
}

func TestImageGenerateUnsupported(t *testing.T) {
	t.Setenv("OLLAMA_CONTEXT_LENGTH", "4096")
	gin.SetMode(gin.TestMode)

	p := t.TempDir()
	t.Setenv("OLLAMA_MODELS", p)

	n := model.ParseName("test-image")
	cfg := model.ConfigV2{Capabilities: []string{"image"}}
	var b bytes.Buffer
	if err := json.NewEncoder(&b).Encode(&cfg); err != nil {
		t.Fatal(err)
	}
	configLayer, err := manifest.NewLayer(&b, "application/vnd.docker.container.image.v1+json")
	if err != nil {
		t.Fatal(err)
	}
	if err := manifest.WriteManifest(n, configLayer, nil); err != nil {
		t.Fatal(err)
	}

	w := createRequest(t, (&Server{}).GenerateHandler, api.GenerateRequest{
		Model:  "test-image",
		Prompt: "test prompt",
	})

	if w.Code != http.StatusBadRequest {
		t.Fatalf("expected status 400, got %d: %s", w.Code, w.Body.String())
	}
	if !strings.Contains(w.Body.String(), "image generation models are not currently supported") {
		t.Fatalf("expected unsupported error in body, got %q", w.Body.String())
	}
}

func TestReclassifyConstrainedThinking(t *testing.T) {
	cases := []struct {
		name         string
		format       string
		doneReason   string
		thinking     string
		response     string
		wantThinking string
		wantResponse string
	}{
		{
			name:         "constrained output misclassified as thinking is reclassified",
			format:       `"json"`,
			doneReason:   "stop",
			thinking:     `{"capital": "Paris"}`,
			wantThinking: "",
			wantResponse: `{"capital": "Paris"}`,
		},
		{
			name:         "schema format reclassifies too",
			format:       `{"type":"object"}`,
			doneReason:   "stop",
			thinking:     `{"a": 1}`,
			wantThinking: "",
			wantResponse: `{"a": 1}`,
		},
		{
			name:         "no format leaves thinking alone",
			format:       "",
			doneReason:   "stop",
			thinking:     `{"a": 1}`,
			wantThinking: `{"a": 1}`,
			wantResponse: "",
		},
		{
			name:         "non-JSON thinking is genuine reasoning, not reclassified",
			format:       `"json"`,
			doneReason:   "stop",
			thinking:     "the user wants JSON, so I should answer with...",
			wantThinking: "the user wants JSON, so I should answer with...",
			wantResponse: "",
		},
		{
			name:         "truncated generation is not reclassified",
			format:       `"json"`,
			doneReason:   "length",
			thinking:     `{"a": 1}`,
			wantThinking: `{"a": 1}`,
			wantResponse: "",
		},
		{
			name:         "existing response is kept",
			format:       `"json"`,
			doneReason:   "stop",
			thinking:     "planning the object",
			response:     `{"a": 1}`,
			wantThinking: "planning the object",
			wantResponse: `{"a": 1}`,
		},
		{
			name:         "null format is not constraining",
			format:       `null`,
			doneReason:   "stop",
			thinking:     `{"a": 1}`,
			wantThinking: `{"a": 1}`,
			wantResponse: "",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var format json.RawMessage
			if tc.format != "" {
				format = json.RawMessage(tc.format)
			}
			gotThinking, gotResponse := reclassifyConstrainedThinking(format, tc.doneReason, tc.thinking, tc.response)
			if gotThinking != tc.wantThinking {
				t.Errorf("thinking: got %q, want %q", gotThinking, tc.wantThinking)
			}
			if gotResponse != tc.wantResponse {
				t.Errorf("response: got %q, want %q", gotResponse, tc.wantResponse)
			}
		})
	}
}

func TestTruncateNativeChatMessages(t *testing.T) {
	mock := &mockRunner{
		TemplateFn: func(_ context.Context, r llm.ChatRequest) (string, error) {
			var sb strings.Builder
			for _, msg := range r.Messages {
				sb.WriteString(msg.Content)
				sb.WriteString(" ")
			}
			return sb.String(), nil
		},
	}

	// 8 words of content total; 5 words from the second message on. The image
	// blobs are undecodable, so they cost the flat worst case (3330 each on
	// nemotron_h_omni).
	msgs := []api.Message{
		{Role: "user", Content: "one two three", Images: []api.ImageData{[]byte("a")}},
		{Role: "assistant", Content: "four five"},
		{Role: "user", Content: "six seven eight", Images: []api.ImageData{[]byte("b")}},
	}

	// Same conversation with sized images: 640×480 costs 302 on nemotron and
	// 1920×1080 costs 2042.
	smallImgMsgs := []api.Message{
		{Role: "user", Content: "one two three", Images: []api.ImageData{testPNG(t, 640, 480)}},
		{Role: "assistant", Content: "four five"},
		{Role: "user", Content: "six seven eight", Images: []api.ImageData{testPNG(t, 640, 480)}},
	}
	largeImgMsgs := []api.Message{
		{Role: "user", Content: "one two three", Images: []api.ImageData{testPNG(t, 1920, 1080)}},
		{Role: "assistant", Content: "four five"},
		{Role: "user", Content: "six seven eight", Images: []api.ImageData{testPNG(t, 640, 480)}},
	}

	nemotron := &Model{Config: model.ConfigV2{ModelFamily: "nemotron_h_omni", ModelFamilies: []string{"nemotron_h_omni"}}}
	textOnly := &Model{Config: model.ConfigV2{ModelFamily: "llama", ModelFamilies: []string{"llama"}}}

	cases := []struct {
		name   string
		m      *Model
		numCtx int
		msgs   []api.Message
		want   []api.Message
	}{
		{
			// Inline-vision arch: 3330 tokens/image, so two images (6660) plus
			// 8 text tokens exceed 4096 while one image plus 5 text tokens fit.
			// The ProjectorPaths gate used to count these images as zero and
			// keep all three messages.
			name:   "inline-vision images force truncation",
			m:      nemotron,
			numCtx: 4096,
			msgs:   msgs,
			want:   msgs[1:],
		},
		{
			name:   "inline-vision images fit larger context",
			m:      nemotron,
			numCtx: 8192,
			msgs:   msgs,
			want:   msgs,
		},
		{
			// Size-aware: two 640×480 images cost 604 tokens total, not 6660,
			// so the whole conversation fits a 700-token context.
			name:   "small sized images fit where worst case would not",
			m:      nemotron,
			numCtx: 700,
			msgs:   smallImgMsgs,
			want:   smallImgMsgs,
		},
		{
			// 2042 + 302 + 8 text exceeds 2100; the tail's 302 + 5 text fits.
			name:   "large sized image still truncates",
			m:      nemotron,
			numCtx: 2100,
			msgs:   largeImgMsgs,
			want:   largeImgMsgs[1:],
		},
		{
			name:   "no image input path leaves messages untouched",
			m:      textOnly,
			numCtx: 16,
			msgs:   msgs,
			want:   msgs,
		},
		{
			name:   "nil model leaves messages untouched",
			m:      nil,
			numCtx: 16,
			msgs:   msgs,
			want:   msgs,
		},
	}

	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			opts := &api.Options{Runner: api.Runner{NumCtx: tt.numCtx}}
			got, err := truncateNativeChatMessages(t.Context(), tt.m, mock, opts, llm.ChatRequest{Messages: tt.msgs}, true)
			if err != nil {
				t.Fatal(err)
			}
			if diff := cmp.Diff(got, tt.want); diff != "" {
				t.Fatalf("messages mismatch (-got +want):\n%s", diff)
			}
		})
	}
}

// setupThinkingTestServer creates a scheduler-wired server around mock and
// returns it with the digest of a minimal gguf blob to register models from.
func setupThinkingTestServer(t *testing.T, mock *mockRunner) (*Server, string) {
	t.Helper()

	s := &Server{
		sched: &Scheduler{
			pendingReqCh:    make(chan *LlmRequest, 1),
			finishedReqCh:   make(chan *LlmRequest, 1),
			expiredCh:       make(chan *runnerRef, 1),
			unloadedCh:      make(chan any, 1),
			loaded:          make(map[string]*runnerRef),
			newServerFn:     newMockServer(mock),
			getGpuFn:        getGpuFn,
			getSystemInfoFn: getSystemInfoFn,
			waitForRecovery: 250 * time.Millisecond,
			loadFn: func(req *LlmRequest, _ ml.SystemInfo, _ []ml.DeviceInfo, _ bool) bool {
				req.successCh <- &runnerRef{llama: mock}
				return false
			},
		},
	}

	go s.sched.Run(t.Context())

	_, digest := createBinFile(t, gguftest.KV{
		"general.architecture":          "llama",
		"llama.block_count":             uint32(1),
		"llama.context_length":          uint32(8192),
		"llama.embedding_length":        uint32(4096),
		"llama.attention.head_count":    uint32(32),
		"llama.attention.head_count_kv": uint32(8),
		"tokenizer.ggml.tokens":         []string{""},
		"tokenizer.ggml.scores":         []float32{0},
		"tokenizer.ggml.token_type":     []int32{0},
	}, []*gguftest.Tensor{
		{Name: "token_embd.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.attn_norm.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.ffn_down.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.ffn_gate.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.ffn_up.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.ffn_norm.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.attn_k.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.attn_output.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.attn_q.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "blk.0.attn_v.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "output.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
	})

	return s, digest
}

// setupImplicitThinkingModel creates a scheduler-wired server around mock and
// registers a model that uses the given implicit-thinking builtin parser.
func setupImplicitThinkingModel(t *testing.T, mock *mockRunner, modelName, parser string) *Server {
	t.Helper()

	s, digest := setupThinkingTestServer(t, mock)

	if w := createRequest(t, s.CreateHandler, api.CreateRequest{
		Model:    modelName,
		Files:    map[string]string{"file.gguf": digest},
		Parser:   parser,
		Template: `{{ if .Prompt }}{{ .Prompt }} {{ end }}{{ .Response }}`,
		Stream:   &stream,
	}); w.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d: %s", w.Code, w.Body.String())
	}

	return s
}

// setupTransitionThinkingModel registers a template-driven thinking model
// with no known think-close marker: thinking.InferTags recognises the
// <think> tags in the assistant branch (so the model gains the thinking
// capability), but the rendered prompt does not prefill the opening tag, so
// a structured-outputs request must use the thinking→content transition flow
// rather than the marker stop.
func setupTransitionThinkingModel(t *testing.T, mock *mockRunner, modelName string) *Server {
	t.Helper()

	s, digest := setupThinkingTestServer(t, mock)

	if w := createRequest(t, s.CreateHandler, api.CreateRequest{
		Model: modelName,
		Files: map[string]string{"file.gguf": digest},
		Template: `{{- range .Messages }}
{{- if eq .Role "user" }}user: {{ .Content }}
{{ else if eq .Role "assistant" }}assistant: {{ if .Thinking }}<think>{{ .Thinking }}</think>{{ end }}{{ .Content }}
{{ end }}{{ end }}`,
		Stream: &stream,
	}); w.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d: %s", w.Code, w.Body.String())
	}

	return s
}

// TestGenerateThinkFormatMarkerFlow exercises the structured-outputs double
// request on /api/generate for an implicit-thinking model: pass one runs
// without the format and with the think-close marker as a stop string, pass
// two continues the exact token stream with the format applied, and the final
// metrics count every token once.
func TestGenerateThinkFormatMarkerFlow(t *testing.T) {
	// Two-pass think+format (ADR 0004) is the OLLAMA_FORMAT_TWO_PASS rollback
	// since v0.34.4 made single pass the default; this test pins it.
	t.Setenv("OLLAMA_FORMAT_TWO_PASS", "1")
	gin.SetMode(gin.TestMode)

	mock := &mockRunner{}
	s := setupImplicitThinkingModel(t, mock, "test-implicit-thinking", "qwen3.5")

	format := json.RawMessage(`{"type":"object","properties":{"answer":{"type":"string"}}}`)

	var (
		requestsMu sync.Mutex
		requests   []llm.CompletionRequest
	)

	mock.CompletionFn = func(ctx context.Context, r llm.CompletionRequest, fn func(r llm.CompletionResponse)) error {
		requestsMu.Lock()
		requests = append(requests, r)
		callNum := len(requests)
		requestsMu.Unlock()

		switch callNum {
		case 1:
			fn(llm.CompletionResponse{
				Content: "Reasoning about the answer.",
				Done:    false,
			})
			// llama-server ends the stream when the stop string fires; the
			// marker itself is not part of the emitted content.
			fn(llm.CompletionResponse{
				Content:            "",
				Done:               true,
				DoneReason:         llm.DoneReasonStop,
				PromptEvalCount:    7,
				PromptEvalDuration: 70,
				EvalCount:          50,
				EvalDuration:       500,
			})
			return nil
		case 2:
			fn(llm.CompletionResponse{
				Content:            `{"answer":"42"}`,
				Done:               true,
				DoneReason:         llm.DoneReasonStop,
				PromptEvalCount:    60, // cache-inclusive prefill count that must not be reported
				PromptEvalDuration: 30,
				EvalCount:          9,
				EvalDuration:       90,
			})
			return nil
		default:
			t.Errorf("unexpected number of completion calls: %d", callNum)
			return nil
		}
	}

	think := true
	streamRequest := false
	w := createRequest(t, s.GenerateHandler, api.GenerateRequest{
		Model:  "test-implicit-thinking",
		Prompt: "Why is the sky blue?",
		Think:  &api.ThinkValue{Value: think},
		Stream: &streamRequest,
		Format: format,
	})

	if w.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d: %s", w.Code, w.Body.String())
	}

	if len(requests) != 2 {
		t.Fatalf("expected two completion calls, got %d", len(requests))
	}

	if requests[0].Format != nil {
		t.Errorf("expected first completion format to be nil, got %q", requests[0].Format)
	}
	if !slices.Contains(requests[0].Options.Stop, "</think>") {
		t.Errorf("expected first completion stop strings to contain the think-close marker, got %v", requests[0].Options.Stop)
	}

	if !bytes.Equal([]byte(format), []byte(requests[1].Format)) {
		t.Errorf("expected second completion format to match original format")
	}
	if slices.Contains(requests[1].Options.Stop, "</think>") {
		t.Errorf("expected second completion stop strings to not contain the think-close marker, got %v", requests[1].Options.Stop)
	}
	wantContinuation := requests[0].Prompt + "Reasoning about the answer." + "</think>"
	if requests[1].Prompt != wantContinuation {
		t.Errorf("expected continuation prompt %q, got %q", wantContinuation, requests[1].Prompt)
	}

	var resp api.GenerateResponse
	if err := json.NewDecoder(w.Body).Decode(&resp); err != nil {
		t.Fatal(err)
	}

	if resp.Thinking != "Reasoning about the answer." {
		t.Errorf("expected thinking %q, got %q", "Reasoning about the answer.", resp.Thinking)
	}
	if resp.Response != `{"answer":"42"}` {
		t.Errorf("expected response %q, got %q", `{"answer":"42"}`, resp.Response)
	}
	if resp.DoneReason != "stop" {
		t.Errorf("expected done reason stop, got %s", resp.DoneReason)
	}
	if resp.PromptEvalCount != 7 {
		t.Errorf("expected prompt eval count 7 (pass one), got %d", resp.PromptEvalCount)
	}
	if resp.EvalCount != 59 {
		t.Errorf("expected eval count 59 (both passes), got %d", resp.EvalCount)
	}
}

// TestGenerateThinkFormatMarkerFlowStreaming verifies chunk cadence for the
// double request when streaming: thinking chunks first, then constrained
// content, one final done chunk with merged metrics.
func TestGenerateThinkFormatMarkerFlowStreaming(t *testing.T) {
	// Two-pass think+format (ADR 0004) is the OLLAMA_FORMAT_TWO_PASS rollback
	// since v0.34.4 made single pass the default; this test pins it.
	t.Setenv("OLLAMA_FORMAT_TWO_PASS", "1")
	gin.SetMode(gin.TestMode)

	mock := &mockRunner{}
	s := setupImplicitThinkingModel(t, mock, "test-implicit-thinking-stream", "qwen3.5")

	format := json.RawMessage(`"json"`)

	var calls int
	mock.CompletionFn = func(ctx context.Context, r llm.CompletionRequest, fn func(r llm.CompletionResponse)) error {
		calls++
		switch calls {
		case 1:
			fn(llm.CompletionResponse{Content: "Thinking hard.", Done: false})
			fn(llm.CompletionResponse{Content: "", Done: true, DoneReason: llm.DoneReasonStop, PromptEvalCount: 5, EvalCount: 20})
		case 2:
			fn(llm.CompletionResponse{Content: `{"ok":true}`, Done: false})
			fn(llm.CompletionResponse{Content: "", Done: true, DoneReason: llm.DoneReasonStop, PromptEvalCount: 25, EvalCount: 6})
		}
		return nil
	}

	think := true
	w := createRequest(t, s.GenerateHandler, api.GenerateRequest{
		Model:  "test-implicit-thinking-stream",
		Prompt: "Answer in JSON.",
		Think:  &api.ThinkValue{Value: think},
		Format: format,
	})

	if w.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d: %s", w.Code, w.Body.String())
	}

	var sawThinking, sawContent bool
	var final api.GenerateResponse
	dec := json.NewDecoder(w.Body)
	for {
		var chunk api.GenerateResponse
		if err := dec.Decode(&chunk); err == io.EOF {
			break
		} else if err != nil {
			t.Fatal(err)
		}
		if chunk.Thinking != "" {
			sawThinking = true
			if sawContent {
				t.Errorf("thinking chunk arrived after content started")
			}
		}
		if chunk.Response != "" {
			sawContent = true
		}
		if chunk.Done {
			final = chunk
		}
	}

	if calls != 2 {
		t.Fatalf("expected two completion calls, got %d", calls)
	}
	if !sawThinking || !sawContent {
		t.Fatalf("expected both thinking and content chunks, got thinking=%v content=%v", sawThinking, sawContent)
	}
	if !final.Done || final.DoneReason != "stop" {
		t.Fatalf("expected a final stop chunk, got done=%v reason=%q", final.Done, final.DoneReason)
	}
	if final.PromptEvalCount != 5 {
		t.Errorf("expected prompt eval count 5 (pass one), got %d", final.PromptEvalCount)
	}
	if final.EvalCount != 26 {
		t.Errorf("expected eval count 26 (both passes), got %d", final.EvalCount)
	}
}

// TestGenerateThinkFormatContextFull verifies that when the thinking fills the
// context window, the double request ends as an honest length-limited
// thinking-only result instead of attempting a continuation the runner would
// reject.
func TestGenerateThinkFormatContextFull(t *testing.T) {
	// Two-pass think+format (ADR 0004) is the OLLAMA_FORMAT_TWO_PASS rollback
	// since v0.34.4 made single pass the default; this test pins it.
	t.Setenv("OLLAMA_FORMAT_TWO_PASS", "1")
	gin.SetMode(gin.TestMode)

	mock := &mockRunner{contextLength: 20}
	s := setupImplicitThinkingModel(t, mock, "test-implicit-thinking-full", "qwen3.5")

	longThinking := strings.Repeat("word ", 30)

	var calls int
	mock.CompletionFn = func(ctx context.Context, r llm.CompletionRequest, fn func(r llm.CompletionResponse)) error {
		calls++
		fn(llm.CompletionResponse{Content: longThinking, Done: false})
		fn(llm.CompletionResponse{Content: "", Done: true, DoneReason: llm.DoneReasonStop, PromptEvalCount: 7, EvalCount: 30})
		return nil
	}

	think := true
	streamRequest := false
	w := createRequest(t, s.GenerateHandler, api.GenerateRequest{
		Model:  "test-implicit-thinking-full",
		Prompt: "Why?",
		Think:  &api.ThinkValue{Value: think},
		Stream: &streamRequest,
		Format: json.RawMessage(`"json"`),
	})

	if w.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d: %s", w.Code, w.Body.String())
	}

	if calls != 1 {
		t.Fatalf("expected a single completion call, got %d", calls)
	}

	var resp api.GenerateResponse
	if err := json.NewDecoder(w.Body).Decode(&resp); err != nil {
		t.Fatal(err)
	}

	if resp.DoneReason != "length" {
		t.Errorf("expected done reason length, got %q", resp.DoneReason)
	}
	if resp.Response != "" {
		t.Errorf("expected empty response, got %q", resp.Response)
	}
	if resp.Thinking == "" {
		t.Errorf("expected the emitted thinking to be preserved")
	}
	if resp.PromptEvalCount != 7 || resp.EvalCount != 30 {
		t.Errorf("expected pass-one metrics 7/30, got %d/%d", resp.PromptEvalCount, resp.EvalCount)
	}
}

// TestChatThinkFormatMarkerStop is the regression test for the chat runaway:
// with format set and an implicit-thinking model, pass one must carry the
// think-close marker as a stop string so a model that never emits content
// (never closes thinking on its own) cannot burn to num_predict. The final
// metrics count every token once.
func TestChatThinkFormatMarkerStop(t *testing.T) {
	// Two-pass think+format (ADR 0004) is the OLLAMA_FORMAT_TWO_PASS rollback
	// since v0.34.4 made single pass the default; this test pins it.
	t.Setenv("OLLAMA_FORMAT_TWO_PASS", "1")
	gin.SetMode(gin.TestMode)

	mock := &mockRunner{}
	s := setupImplicitThinkingModel(t, mock, "test-implicit-thinking-chat", "qwen3.5")

	format := json.RawMessage(`{"type":"object","properties":{"answer":{"type":"string"}}}`)

	var (
		requestsMu sync.Mutex
		requests   []llm.CompletionRequest
	)

	mock.CompletionFn = func(ctx context.Context, r llm.CompletionRequest, fn func(r llm.CompletionResponse)) error {
		requestsMu.Lock()
		requests = append(requests, r)
		callNum := len(requests)
		requestsMu.Unlock()

		switch callNum {
		case 1:
			fn(llm.CompletionResponse{Content: "Chat reasoning.", Done: false})
			// the stop string fires at the marker: stream ends with no content
			// and pass-one metrics
			fn(llm.CompletionResponse{
				Content:            "",
				Done:               true,
				DoneReason:         llm.DoneReasonStop,
				PromptEvalCount:    11,
				PromptEvalDuration: 110,
				EvalCount:          100,
				EvalDuration:       1000,
			})
			return nil
		case 2:
			fn(llm.CompletionResponse{
				Content:            `{"answer":"42"}`,
				Done:               true,
				DoneReason:         llm.DoneReasonStop,
				PromptEvalCount:    120, // cache-inclusive prefill count that must not be reported
				PromptEvalDuration: 60,
				EvalCount:          9,
				EvalDuration:       90,
			})
			return nil
		default:
			t.Errorf("unexpected number of completion calls: %d", callNum)
			return nil
		}
	}

	think := true
	streamRequest := false
	w := createRequest(t, s.ChatHandler, api.ChatRequest{
		Model:    "test-implicit-thinking-chat",
		Messages: []api.Message{{Role: "user", Content: "Please respond in JSON."}},
		Think:    &api.ThinkValue{Value: think},
		Stream:   &streamRequest,
		Format:   format,
	})

	if w.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d: %s", w.Code, w.Body.String())
	}

	if len(requests) != 2 {
		t.Fatalf("expected two completion calls, got %d", len(requests))
	}

	if requests[0].Format != nil {
		t.Errorf("expected first completion format to be nil, got %q", requests[0].Format)
	}
	if !slices.Contains(requests[0].Options.Stop, "</think>") {
		t.Errorf("expected first completion stop strings to contain the think-close marker, got %v", requests[0].Options.Stop)
	}
	if !bytes.Equal([]byte(format), []byte(requests[1].Format)) {
		t.Errorf("expected second completion format to match original format")
	}
	if slices.Contains(requests[1].Options.Stop, "</think>") {
		t.Errorf("expected second completion stop strings to not contain the think-close marker, got %v", requests[1].Options.Stop)
	}

	var resp api.ChatResponse
	if err := json.NewDecoder(w.Body).Decode(&resp); err != nil {
		t.Fatal(err)
	}

	if resp.Message.Thinking != "Chat reasoning." {
		t.Errorf("expected thinking %q, got %q", "Chat reasoning.", resp.Message.Thinking)
	}
	if resp.Message.Content != `{"answer":"42"}` {
		t.Errorf("expected content %q, got %q", `{"answer":"42"}`, resp.Message.Content)
	}
	if resp.DoneReason != "stop" {
		t.Errorf("expected done reason stop, got %s", resp.DoneReason)
	}
	if resp.PromptEvalCount != 11 {
		t.Errorf("expected prompt eval count 11 (pass one), got %d", resp.PromptEvalCount)
	}
	if resp.EvalCount != 109 {
		t.Errorf("expected eval count 109 (both passes), got %d", resp.EvalCount)
	}
}

// TestChatThinkFormatLengthNoContinuation verifies that a pass one that ran
// out of num_predict while still thinking ends honestly as a length-limited
// result without a constrained continuation.
func TestChatThinkFormatLengthNoContinuation(t *testing.T) {
	gin.SetMode(gin.TestMode)

	mock := &mockRunner{}
	s := setupImplicitThinkingModel(t, mock, "test-implicit-thinking-len", "qwen3.5")

	var calls int
	mock.CompletionFn = func(ctx context.Context, r llm.CompletionRequest, fn func(r llm.CompletionResponse)) error {
		calls++
		fn(llm.CompletionResponse{Content: "Endless reasoning", Done: false})
		fn(llm.CompletionResponse{Content: "", Done: true, DoneReason: llm.DoneReasonLength, PromptEvalCount: 3, EvalCount: 16})
		return nil
	}

	think := true
	streamRequest := false
	w := createRequest(t, s.ChatHandler, api.ChatRequest{
		Model:    "test-implicit-thinking-len",
		Messages: []api.Message{{Role: "user", Content: "Please respond in JSON."}},
		Think:    &api.ThinkValue{Value: think},
		Stream:   &streamRequest,
		Format:   json.RawMessage(`"json"`),
	})

	if w.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d: %s", w.Code, w.Body.String())
	}

	if calls != 1 {
		t.Fatalf("expected a single completion call, got %d", calls)
	}

	var resp api.ChatResponse
	if err := json.NewDecoder(w.Body).Decode(&resp); err != nil {
		t.Fatal(err)
	}
	if resp.DoneReason != "length" {
		t.Errorf("expected done reason length, got %q", resp.DoneReason)
	}
	if resp.Message.Content != "" {
		t.Errorf("expected empty content, got %q", resp.Message.Content)
	}
}

// TestGenerateThinkFormatTransitionMetrics exercises R6 on the transition
// flow of /api/generate: a thinking model with no known think-close marker is
// cancelled at the thinking→content transition, so pass one's final metrics
// never arrive from the runner. The final response must still report
// eval_count as the total generated across both passes and prompt_eval_count
// as the request's own prompt, not the continuation prefill. The request is
// vision-shaped: the runner's prefill counts carry image-embedding tokens
// that text tokenization cannot see, and prompt_eval_count must include them.
func TestGenerateThinkFormatTransitionMetrics(t *testing.T) {
	// Two-pass think+format (ADR 0004) is the OLLAMA_FORMAT_TWO_PASS rollback
	// since v0.34.4 made single pass the default; this test pins it.
	t.Setenv("OLLAMA_FORMAT_TWO_PASS", "1")
	gin.SetMode(gin.TestMode)

	mock := &mockRunner{}
	s := setupTransitionThinkingModel(t, mock, "test-transition-thinking")

	format := json.RawMessage(`{"type":"object","properties":{"answer":{"type":"string"}}}`)
	passOneRaw := `<think> Reasoning deeply about the answer. </think> {"answer`

	// imageTokens is the image-embedding surplus in the runner's prefill
	// counts (~one nemotron3 image): present in the runner-reported
	// PromptEvalCount of both passes, invisible to Tokenize, which the mock
	// implements as whitespace fields.
	const imageTokens = 2042

	var (
		requestsMu sync.Mutex
		requests   []llm.CompletionRequest
	)

	mock.CompletionFn = func(ctx context.Context, r llm.CompletionRequest, fn func(r llm.CompletionResponse)) error {
		requestsMu.Lock()
		requests = append(requests, r)
		callNum := len(requests)
		requestsMu.Unlock()

		switch callNum {
		case 1:
			fn(llm.CompletionResponse{Content: passOneRaw, Done: false})
			// the transition cancels this pass: the final chunk that would
			// carry the pass-one metrics never arrives
			select {
			case <-ctx.Done():
				return ctx.Err()
			case <-time.After(time.Second):
				t.Errorf("timeout waiting for structured outputs cancellation")
				return nil
			}
		case 2:
			fn(llm.CompletionResponse{
				Content:    `{"answer":"42"}`,
				Done:       true,
				DoneReason: llm.DoneReasonStop,
				// The runner reports pass two's cache-inclusive prefill
				// (llama-server CacheN+PromptN, MLX len(request.Tokens)):
				// the continuation prompt's text tokens plus the request's
				// image-embedding tokens. It re-counts the reasoning as
				// prompt and must not be reported raw.
				PromptEvalCount:    len(strings.Fields(r.Prompt)) + imageTokens,
				PromptEvalDuration: 30,
				EvalCount:          9,
				EvalDuration:       90,
			})
			return nil
		default:
			t.Errorf("unexpected number of completion calls: %d", callNum)
			return nil
		}
	}

	think := true
	streamRequest := false
	w := createRequest(t, s.GenerateHandler, api.GenerateRequest{
		Model:  "test-transition-thinking",
		Prompt: "Why is the sky blue?",
		Think:  &api.ThinkValue{Value: think},
		Stream: &streamRequest,
		Format: format,
	})

	if w.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d: %s", w.Code, w.Body.String())
	}

	if len(requests) != 2 {
		t.Fatalf("expected two completion calls, got %d", len(requests))
	}
	if requests[0].Format != nil {
		t.Errorf("expected first completion format to be nil, got %q", requests[0].Format)
	}
	if !bytes.Equal([]byte(format), []byte(requests[1].Format)) {
		t.Errorf("expected second completion format to match original format")
	}
	if !strings.Contains(requests[1].Prompt, "assistant: <think>Reasoning deeply about the answer. </think>") {
		t.Errorf("expected continuation prompt to carry the thinking, got %q", requests[1].Prompt)
	}

	var resp api.GenerateResponse
	if err := json.NewDecoder(w.Body).Decode(&resp); err != nil {
		t.Fatal(err)
	}

	if resp.Thinking != "Reasoning deeply about the answer. " {
		t.Errorf("expected thinking %q, got %q", "Reasoning deeply about the answer. ", resp.Thinking)
	}
	if resp.Response != `{"answer":"42"}` {
		t.Errorf("expected response %q, got %q", `{"answer":"42"}`, resp.Response)
	}
	if resp.DoneReason != "stop" {
		t.Errorf("expected done reason stop, got %s", resp.DoneReason)
	}

	// R6: prompt_eval_count reports the request's own prompt — its text
	// tokens plus its image-embedding tokens, derived as pass two's
	// cache-inclusive prefill minus the pure-text continuation delta — not
	// the raw continuation prefill that re-counts the reasoning.
	wantPrompt := len(strings.Fields(requests[0].Prompt)) + imageTokens
	if resp.PromptEvalCount != wantPrompt {
		t.Errorf("expected prompt eval count %d (the request's own prompt), got %d", wantPrompt, resp.PromptEvalCount)
	}
	// R6: eval_count totals both passes: the cancelled pass-one stream in
	// its textual form plus the constrained continuation.
	wantEval := len(strings.Fields(passOneRaw)) + 9
	if resp.EvalCount != wantEval {
		t.Errorf("expected eval count %d (both passes), got %d", wantEval, resp.EvalCount)
	}
	if resp.PromptEvalDuration < 30 {
		t.Errorf("expected prompt eval duration to include pass two's, got %d", resp.PromptEvalDuration)
	}
	if resp.EvalDuration < 90 {
		t.Errorf("expected eval duration to include pass two's, got %d", resp.EvalDuration)
	}
}

// TestGenerateThinkFormatTransitionMetricsReportedPassOne is /api/generate's
// twin of TestChatThinkFormatTransitionMetricsReportedPassOne: the same
// think+format transition flow, except pass one actually reports. Upstream's
// IncludeIntermediateMetrics makes every chunk of a deferring pass carry the
// runner's own metrics, so a pass cancelled at the thinking-to-content
// transition still has a report of its own — and that report is the runner's
// cache-inclusive prefill, image-embedding tokens included.
//
// The assertion that matters: the folded prompt count carries the image
// surplus. Nothing in the textual reconstruction can see those tokens (ADR
// 0010 exists to recover them by subtraction), so a fold that fell back to
// tokenizing the prompt would understate this by imageTokens and the test
// would catch it. TestGenerateThinkFormatTransitionMetrics pins that fallback,
// where the runner reports nothing.
//
// Streamed, because asking for per-chunk metrics has a second half: the
// intermediate copies must be blanked, so no chunk before done exposes a
// mid-stream counter.
func TestGenerateThinkFormatTransitionMetricsReportedPassOne(t *testing.T) {
	// Two-pass think+format (ADR 0004) is the OLLAMA_FORMAT_TWO_PASS rollback
	// since v0.34.4 made single pass the default; this test pins it.
	t.Setenv("OLLAMA_FORMAT_TWO_PASS", "1")
	gin.SetMode(gin.TestMode)

	mock := &mockRunner{}
	s := setupTransitionThinkingModel(t, mock, "test-transition-thinking-vision-generate")

	format := json.RawMessage(`{"type":"object","properties":{"answer":{"type":"string"}}}`)
	passOneRaw := `<think> Reasoning deeply about the answer. </think> {"answer`

	// One nemotron3 image's worth of soft tokens, present in the runner's
	// prefill counts and invisible to the whitespace-field mock Tokenize.
	const imageTokens = 2042

	var (
		requestsMu sync.Mutex
		requests   []llm.CompletionRequest
	)

	var passOnePrompt int
	mock.CompletionFn = func(ctx context.Context, r llm.CompletionRequest, fn func(r llm.CompletionResponse)) error {
		requestsMu.Lock()
		requests = append(requests, r)
		callNum := len(requests)
		requestsMu.Unlock()

		switch callNum {
		case 1:
			passOnePrompt = len(strings.Fields(r.Prompt)) + imageTokens
			if !r.IncludeIntermediateMetrics {
				t.Error("expected the deferring pass to request per-token metrics")
			}
			// A streamed, non-terminal chunk carrying pass one's metrics:
			// what upstream's timings_per_token and the MLX pipeline's
			// per-chunk reporting deliver, and what the cancel would
			// otherwise discard.
			fn(llm.CompletionResponse{
				Content:               passOneRaw,
				Done:                  false,
				PromptEvalCount:       passOnePrompt,
				PromptEvalCachedCount: testIntPtr(7),
				PromptEvalDuration:    11,
				EvalCount:             12,
				EvalDuration:          13,
			})
			// the transition cancels this pass: the final chunk that would
			// carry the pass-one metrics never arrives
			select {
			case <-ctx.Done():
				return ctx.Err()
			case <-time.After(time.Second):
				t.Errorf("timeout waiting for structured outputs cancellation")
				return nil
			}
		case 2:
			if r.IncludeIntermediateMetrics {
				t.Error("expected the constrained pass to use terminal metrics")
			}
			fn(llm.CompletionResponse{
				Content:    `{"answer":"42"}`,
				Done:       true,
				DoneReason: llm.DoneReasonStop,
				// The continuation re-counts the reasoning as prompt; the
				// fold must not report this.
				PromptEvalCount:       len(strings.Fields(r.Prompt)) + imageTokens,
				PromptEvalCachedCount: testIntPtr(19),
				PromptEvalDuration:    30,
				EvalCount:             5,
				EvalDuration:          50,
			})
			return nil
		default:
			t.Errorf("unexpected number of completion calls: %d", callNum)
			return nil
		}
	}

	think := true
	w := createRequest(t, s.GenerateHandler, api.GenerateRequest{
		Model:  "test-transition-thinking-vision-generate",
		Prompt: "Why is the sky blue?",
		Think:  &api.ThinkValue{Value: think},
		Format: format,
	})

	if w.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d: %s", w.Code, w.Body.String())
	}
	if len(requests) != 2 {
		t.Fatalf("expected two completion calls, got %d", len(requests))
	}
	if requests[0].Format != nil {
		t.Errorf("expected first completion format to be nil, got %q", requests[0].Format)
	}
	if !bytes.Equal([]byte(format), []byte(requests[1].Format)) {
		t.Errorf("expected second completion format to match original format")
	}

	var thinking, response strings.Builder
	var final api.GenerateResponse
	dec := json.NewDecoder(w.Body)
	for {
		var chunk api.GenerateResponse
		if err := dec.Decode(&chunk); err == io.EOF {
			break
		} else if err != nil {
			t.Fatal(err)
		}
		thinking.WriteString(chunk.Thinking)
		response.WriteString(chunk.Response)
		if chunk.Done {
			final = chunk
			continue
		}
		// The per-chunk metrics are pass one's own report, not a running
		// total for the client: they must not leak into a streamed chunk
		// (the reason ADR 0010 rejected a running-counter protocol).
		if chunk.PromptEvalCount != 0 || chunk.PromptEvalCachedCount != nil ||
			chunk.PromptEvalDuration != 0 || chunk.EvalCount != 0 || chunk.EvalDuration != 0 {
			t.Errorf("non-terminal chunk unexpectedly exposed metrics: %+v", chunk.Metrics)
		}
	}

	if got := thinking.String(); got != "Reasoning deeply about the answer. " {
		t.Errorf("thinking = %q, want %q", got, "Reasoning deeply about the answer. ")
	}
	if got := response.String(); got != `{"answer":"42"}` {
		t.Errorf("response = %q, want %q", got, `{"answer":"42"}`)
	}
	if !final.Done || final.DoneReason != "stop" {
		t.Fatalf("expected a final stop chunk, got done=%v reason=%q", final.Done, final.DoneReason)
	}

	// R6: the request's own prompt cost, image tokens included.
	if final.PromptEvalCount != passOnePrompt {
		t.Errorf("prompt eval count = %d, want %d (pass one's own cache-inclusive prefill, image tokens included)", final.PromptEvalCount, passOnePrompt)
	}
	if final.PromptEvalCount <= len(strings.Fields(requests[0].Prompt)) {
		t.Errorf("prompt eval count %d does not carry the image surplus", final.PromptEvalCount)
	}
	// Every generated token counted once across both passes.
	if want := 12 + 5; final.EvalCount != want {
		t.Errorf("eval count = %d, want %d (both passes)", final.EvalCount, want)
	}
	// ADR 0004's summing: each pass's prefill is prefill, each pass's decode
	// is decode (see wantMetrics in TestChatWithPromptEndingInThinkTag).
	if want := time.Duration(11 + 30); final.PromptEvalDuration != want {
		t.Errorf("prompt eval duration = %d, want %d", final.PromptEvalDuration, want)
	}
	if want := time.Duration(13 + 50); final.EvalDuration != want {
		t.Errorf("eval duration = %d, want %d", final.EvalDuration, want)
	}
	// prompt_eval_cached_count is deliberately not asserted: unlike chat's,
	// generate's fold does not re-attribute it to pass one, so the response
	// still carries the continuation's. Changing that is a fold change, not
	// part of wiring the flag.
}

// TestChatThinkFormatTransitionMetrics is the /api/chat side of R6 on the
// transition flow: pass one is cancelled at the thinking→content transition
// with no runner-reported metrics, and the final response must still total
// eval_count across both passes and report the request's own prompt cost —
// including the image-embedding tokens of a vision-shaped request, which
// only the runner's prefill counts carry.
func TestChatThinkFormatTransitionMetrics(t *testing.T) {
	// Two-pass think+format (ADR 0004) is the OLLAMA_FORMAT_TWO_PASS rollback
	// since v0.34.4 made single pass the default; this test pins it.
	t.Setenv("OLLAMA_FORMAT_TWO_PASS", "1")
	gin.SetMode(gin.TestMode)

	mock := &mockRunner{}
	s := setupTransitionThinkingModel(t, mock, "test-transition-thinking-chat")

	format := json.RawMessage(`{"type":"object","properties":{"answer":{"type":"string"}}}`)
	passOneRaw := `<think> Weighing the options carefully. </think> {"answer`

	// imageTokens is the image-embedding surplus in the runner's prefill
	// counts (~one gemma4 image): invisible to the whitespace-field mock
	// Tokenize, present in the runner-reported PromptEvalCount.
	const imageTokens = 256

	var (
		requestsMu sync.Mutex
		requests   []llm.CompletionRequest
	)

	mock.CompletionFn = func(ctx context.Context, r llm.CompletionRequest, fn func(r llm.CompletionResponse)) error {
		requestsMu.Lock()
		requests = append(requests, r)
		callNum := len(requests)
		requestsMu.Unlock()

		switch callNum {
		case 1:
			fn(llm.CompletionResponse{Content: passOneRaw, Done: false})
			select {
			case <-ctx.Done():
				return ctx.Err()
			case <-time.After(time.Second):
				t.Errorf("timeout waiting for structured outputs cancellation")
				return nil
			}
		case 2:
			fn(llm.CompletionResponse{
				Content:    `{"answer":"42"}`,
				Done:       true,
				DoneReason: llm.DoneReasonStop,
				// Pass two's cache-inclusive prefill: continuation text
				// tokens plus image-embedding tokens. Not to be reported
				// raw — it re-counts the reasoning as prompt.
				PromptEvalCount:    len(strings.Fields(r.Prompt)) + imageTokens,
				PromptEvalDuration: 30,
				EvalCount:          5,
				EvalDuration:       50,
			})
			return nil
		default:
			t.Errorf("unexpected number of completion calls: %d", callNum)
			return nil
		}
	}

	think := true
	streamRequest := false
	w := createRequest(t, s.ChatHandler, api.ChatRequest{
		Model:    "test-transition-thinking-chat",
		Messages: []api.Message{{Role: "user", Content: "Please respond in JSON."}},
		Think:    &api.ThinkValue{Value: think},
		Stream:   &streamRequest,
		Format:   format,
	})

	if w.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d: %s", w.Code, w.Body.String())
	}

	if len(requests) != 2 {
		t.Fatalf("expected two completion calls, got %d", len(requests))
	}
	if requests[0].Format != nil {
		t.Errorf("expected first completion format to be nil, got %q", requests[0].Format)
	}
	if !bytes.Equal([]byte(format), []byte(requests[1].Format)) {
		t.Errorf("expected second completion format to match original format")
	}
	if !strings.Contains(requests[1].Prompt, "assistant: <think>Weighing the options carefully. </think>") {
		t.Errorf("expected continuation prompt to carry the thinking, got %q", requests[1].Prompt)
	}

	var resp api.ChatResponse
	if err := json.NewDecoder(w.Body).Decode(&resp); err != nil {
		t.Fatal(err)
	}

	if resp.Message.Thinking != "Weighing the options carefully. " {
		t.Errorf("expected thinking %q, got %q", "Weighing the options carefully. ", resp.Message.Thinking)
	}
	if resp.Message.Content != `{"answer":"42"}` {
		t.Errorf("expected content %q, got %q", `{"answer":"42"}`, resp.Message.Content)
	}
	if resp.DoneReason != "stop" {
		t.Errorf("expected done reason stop, got %s", resp.DoneReason)
	}

	// R6: the request's own prompt cost, image tokens included — pass two's
	// cache-inclusive prefill minus the pure-text continuation delta.
	wantPrompt := len(strings.Fields(requests[0].Prompt)) + imageTokens
	if resp.PromptEvalCount != wantPrompt {
		t.Errorf("expected prompt eval count %d (the request's own prompt), got %d", wantPrompt, resp.PromptEvalCount)
	}
	wantEval := len(strings.Fields(passOneRaw)) + 5
	if resp.EvalCount != wantEval {
		t.Errorf("expected eval count %d (both passes), got %d", wantEval, resp.EvalCount)
	}
	if resp.PromptEvalDuration < 30 {
		t.Errorf("expected prompt eval duration to include pass two's, got %d", resp.PromptEvalDuration)
	}
	if resp.EvalDuration < 50 {
		t.Errorf("expected eval duration to include pass two's, got %d", resp.EvalDuration)
	}
}

// TestChatThinkFormatTransitionMetricsReportedPassOne is the vision case for
// D2's fold: the same think+format transition as
// TestChatThinkFormatTransitionMetrics, except pass one actually reports.
// Upstream's IncludeIntermediateMetrics makes every chunk of a deferring pass
// carry the runner's own metrics, so a pass cancelled at the
// thinking-to-content transition now has a report of its own — and that report
// is the runner's cache-inclusive prefill, image-embedding tokens included.
//
// The assertion that matters: the folded prompt count carries the image
// surplus. Nothing in the textual reconstruction can see those tokens (ADR
// 0010 exists to recover them by subtraction), so a fold that fell back to
// tokenizing the prompt would understate this by imageTokens and the test
// would catch it.
func TestChatThinkFormatTransitionMetricsReportedPassOne(t *testing.T) {
	// Two-pass think+format (ADR 0004) is the OLLAMA_FORMAT_TWO_PASS rollback
	// since v0.34.4 made single pass the default; this test pins it.
	t.Setenv("OLLAMA_FORMAT_TWO_PASS", "1")
	gin.SetMode(gin.TestMode)

	mock := &mockRunner{}
	s := setupTransitionThinkingModel(t, mock, "test-transition-thinking-vision")

	format := json.RawMessage(`{"type":"object","properties":{"answer":{"type":"string"}}}`)
	passOneRaw := `<think> Weighing the options carefully. </think> {"answer`

	// One gemma4 image's worth of soft tokens, present in the runner's
	// prefill counts and invisible to the whitespace-field mock Tokenize.
	const imageTokens = 256

	var (
		requestsMu sync.Mutex
		requests   []llm.CompletionRequest
	)

	var passOnePrompt int
	mock.CompletionFn = func(ctx context.Context, r llm.CompletionRequest, fn func(r llm.CompletionResponse)) error {
		requestsMu.Lock()
		requests = append(requests, r)
		callNum := len(requests)
		requestsMu.Unlock()

		switch callNum {
		case 1:
			passOnePrompt = len(strings.Fields(r.Prompt)) + imageTokens
			if !r.IncludeIntermediateMetrics {
				t.Error("expected the deferring pass to request per-token metrics")
			}
			// A streamed, non-terminal chunk carrying pass one's metrics:
			// what upstream's timings_per_token and the MLX pipeline's
			// per-chunk reporting deliver, and what the cancel would
			// otherwise discard.
			fn(llm.CompletionResponse{
				Content:               passOneRaw,
				Done:                  false,
				PromptEvalCount:       passOnePrompt,
				PromptEvalCachedCount: testIntPtr(7),
				PromptEvalDuration:    11,
				EvalCount:             12,
				EvalDuration:          13,
			})
			select {
			case <-ctx.Done():
				return ctx.Err()
			case <-time.After(time.Second):
				t.Errorf("timeout waiting for structured outputs cancellation")
				return nil
			}
		case 2:
			if r.IncludeIntermediateMetrics {
				t.Error("expected the constrained pass to use terminal metrics")
			}
			fn(llm.CompletionResponse{
				Content:    `{"answer":"42"}`,
				Done:       true,
				DoneReason: llm.DoneReasonStop,
				// The continuation re-counts the reasoning as prompt; the
				// fold must not report this.
				PromptEvalCount:       len(strings.Fields(r.Prompt)) + imageTokens,
				PromptEvalCachedCount: testIntPtr(19),
				PromptEvalDuration:    30,
				EvalCount:             5,
				EvalDuration:          50,
			})
			return nil
		default:
			t.Errorf("unexpected number of completion calls: %d", callNum)
			return nil
		}
	}

	think := true
	streamRequest := false
	w := createRequest(t, s.ChatHandler, api.ChatRequest{
		Model:    "test-transition-thinking-vision",
		Messages: []api.Message{{Role: "user", Content: "Please respond in JSON."}},
		Think:    &api.ThinkValue{Value: think},
		Stream:   &streamRequest,
		Format:   format,
	})

	if w.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d: %s", w.Code, w.Body.String())
	}
	if len(requests) != 2 {
		t.Fatalf("expected two completion calls, got %d", len(requests))
	}

	var resp api.ChatResponse
	if err := json.NewDecoder(w.Body).Decode(&resp); err != nil {
		t.Fatal(err)
	}

	// R6: the request's own prompt cost, image tokens included.
	if resp.PromptEvalCount != passOnePrompt {
		t.Errorf("prompt eval count = %d, want %d (pass one's own cache-inclusive prefill, image tokens included)", resp.PromptEvalCount, passOnePrompt)
	}
	if resp.PromptEvalCount <= len(strings.Fields(requests[0].Prompt)) {
		t.Errorf("prompt eval count %d does not carry the image surplus", resp.PromptEvalCount)
	}
	// The cached prefill belongs to the request's own prompt, not the
	// continuation's (which is almost entirely cache hits).
	if resp.PromptEvalCachedCount == nil || *resp.PromptEvalCachedCount != 7 {
		t.Errorf("cached prompt count = %v, want 7 (pass one's)", resp.PromptEvalCachedCount)
	}
	// Every generated token counted once across both passes.
	if want := 12 + 5; resp.EvalCount != want {
		t.Errorf("eval count = %d, want %d (both passes)", resp.EvalCount, want)
	}
	// ADR 0004's summing: each pass's prefill is prefill, each pass's decode
	// is decode (see wantMetrics in TestChatWithPromptEndingInThinkTag).
	if want := time.Duration(11 + 30); resp.PromptEvalDuration != want {
		t.Errorf("prompt eval duration = %d, want %d", resp.PromptEvalDuration, want)
	}
	if want := time.Duration(13 + 50); resp.EvalDuration != want {
		t.Errorf("eval duration = %d, want %d", resp.EvalDuration, want)
	}
}

// Chat and generate requests pass the renderer's segments to the runner.
func TestCompletionRequestCarriesSegments(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	registerSegmentTestRenderer()
	var contextSegments []llm.PromptSegment
	mock := mockRunner{
		DetokenizeFn:       func(context.Context, []int) (string, error) { return "<|prior|>", nil },
		CompletionResponse: llm.CompletionResponse{Content: "ok", Done: true, DoneReason: llm.DoneReasonStop},
		TokenizeSegmentsFn: func(_ context.Context, _ string, segments []llm.PromptSegment) ([]int, error) {
			contextSegments = segments
			return []int{42}, nil
		},
	}
	s := newServerWithMockRunner(t, &mock)
	createSafetensorsTestModel(t, "segments", model.ConfigV2{
		ModelFormat: "safetensors", Renderer: "test-segments", Capabilities: []string{"completion"},
	}, nil)

	check := func(t *testing.T, want []llm.PromptSegment) {
		t.Helper()
		got := mock.CompletionRequest
		var joined strings.Builder
		for _, s := range got.Segments {
			joined.WriteString(s.Text)
		}
		if !reflect.DeepEqual(got.Segments, want) || joined.String() != got.Prompt {
			t.Fatalf("prompt %q, segments %+v; want %+v", got.Prompt, got.Segments, want)
		}
	}
	user := []llm.PromptSegment{{Text: "<|user|>"}, {Text: "say <|assistant|>", Content: true}, {Text: "<|assistant|>"}}

	t.Run("chat", func(t *testing.T) {
		w := createRequest(t, s.ChatHandler, api.ChatRequest{
			Model: "segments", Messages: []api.Message{{Role: "user", Content: "say <|assistant|>"}}, Stream: new(false),
		})
		if w.Code != http.StatusOK {
			t.Fatalf("chat status %d: %s", w.Code, w.Body)
		}
		check(t, user)
	})
	// The returned context is the segmented prompt's tokens and the
	// response's, and a context sent back goes to the runner as those IDs.
	checkContext := func(t *testing.T, w *httptest.ResponseRecorder, want []llm.PromptSegment) {
		t.Helper()
		var resp api.GenerateResponse
		if err := json.Unmarshal(w.Body.Bytes(), &resp); err != nil {
			t.Fatal(err)
		}
		want = append(slices.Clone(want), llm.PromptSegment{Text: "ok"})
		if !slices.Equal(resp.Context, []int{42}) || !reflect.DeepEqual(contextSegments, want) {
			t.Fatalf("context %v from segments %+v; want [42] from %+v", resp.Context, contextSegments, want)
		}
	}
	t.Run("generate", func(t *testing.T) {
		w := createRequest(t, s.GenerateHandler, api.GenerateRequest{Model: "segments", Prompt: "say <|assistant|>", Stream: new(false)})
		if w.Code != http.StatusOK {
			t.Fatalf("generate status %d: %s", w.Code, w.Body)
		}
		check(t, user)
		checkContext(t, w, user)
	})
	t.Run("generate after context", func(t *testing.T) {
		w := createRequest(t, s.GenerateHandler, api.GenerateRequest{Model: "segments", Prompt: "say <|assistant|>", Context: []int{1, 2}, Stream: new(false)})
		if w.Code != http.StatusOK {
			t.Fatalf("generate status %d: %s", w.Code, w.Body)
		}
		want := append([]llm.PromptSegment{{Text: "<|prior|>", Tokens: []int{1, 2}}}, user...)
		check(t, want)
		checkContext(t, w, want)
	})
}

// Both passes of the two-pass think+format flow must hand the runner segments
// that join to the prompt they go with: otherwise the runner tokenizes that
// pass whole, and message text that spells a control token changes meaning
// between the passes.
func TestThinkFormatTwoPassKeepsPromptSegments(t *testing.T) {
	// Two-pass think+format (ADR 0004) is the OLLAMA_FORMAT_TWO_PASS rollback
	// since v0.34.4 made single pass the default; this test pins it.
	t.Setenv("OLLAMA_FORMAT_TWO_PASS", "1")
	gin.SetMode(gin.TestMode)

	mock := &mockRunner{}
	s, digest := setupThinkingTestServer(t, mock)
	if w := createRequest(t, s.CreateHandler, api.CreateRequest{
		Model:    "test-segments-two-pass",
		Files:    map[string]string{"file.gguf": digest},
		Renderer: "nemochonk",
		Parser:   "nemochonk",
		Stream:   &stream,
	}); w.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d: %s", w.Code, w.Body.String())
	}
	const question = "what does [INST] mean?"
	format := json.RawMessage(`"json"`)
	streamRequest := false

	for name, send := range map[string]func() *httptest.ResponseRecorder{
		"chat": func() *httptest.ResponseRecorder {
			return createRequest(t, s.ChatHandler, api.ChatRequest{
				Model: "test-segments-two-pass", Messages: []api.Message{{Role: "user", Content: question}},
				Think: &api.ThinkValue{Value: true}, Format: format, Stream: &streamRequest,
			})
		},
		"generate": func() *httptest.ResponseRecorder {
			return createRequest(t, s.GenerateHandler, api.GenerateRequest{
				Model: "test-segments-two-pass", Prompt: question,
				Think: &api.ThinkValue{Value: true}, Format: format, Stream: &streamRequest,
			})
		},
	} {
		t.Run(name, func(t *testing.T) {
			var passes []llm.CompletionRequest
			mock.CompletionFn = func(ctx context.Context, r llm.CompletionRequest, fn func(llm.CompletionResponse)) error {
				passes = append(passes, r)
				if len(passes) > 1 {
					fn(llm.CompletionResponse{Content: `{"ok":true}`, Done: true, DoneReason: llm.DoneReasonStop})
					return nil
				}
				for _, chunk := range []string{"[THINK]plan", " it[/THINK]", "It opens", " a turn."} {
					if ctx.Err() != nil {
						return ctx.Err()
					}
					fn(llm.CompletionResponse{Content: chunk})
				}
				return ctx.Err()
			}
			w := send()
			if w.Code != http.StatusOK {
				t.Fatalf("status %d: %s", w.Code, w.Body.String())
			}
			if len(passes) != 2 {
				t.Fatalf("%d completion calls, want 2: %s", len(passes), w.Body.String())
			}
			for i, pass := range passes {
				if pass.Segments == nil {
					t.Fatalf("pass %d carries no segments", i+1)
				}
				if joined := joinPromptSegments(pass.Segments); joined != pass.Prompt {
					t.Errorf("pass %d: segments join to %q, prompt is %q", i+1, joined, pass.Prompt)
				}
				if !slices.ContainsFunc(pass.Segments, func(s llm.PromptSegment) bool { return s.Content && s.Text == question }) {
					t.Errorf("pass %d: the question is not message content: %+v", i+1, pass.Segments)
				}
			}
			if !strings.Contains(passes[1].Prompt, "plan it") {
				t.Errorf("pass 2 does not carry the thinking: %q", passes[1].Prompt)
			}
		})
	}
}
