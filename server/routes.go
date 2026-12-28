package server

import (
	"bytes"
	"cmp"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"io"
	"io/fs"
	"log/slog"
	"math"
	"math/rand"
	"net"
	"net/http"
	"net/netip"
	"net/url"
	"os"
	"os/signal"
	"slices"
	"strings"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/gin-contrib/cors"
	"github.com/gin-gonic/gin"
	"golang.org/x/image/webp"
	"golang.org/x/sync/errgroup"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/auth"
	"github.com/ollama/ollama/decision"
	"github.com/ollama/ollama/discover"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/fs/gguf"
	internalcloud "github.com/ollama/ollama/internal/cloud"
	"github.com/ollama/ollama/internal/proxy"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/logutil"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/middleware"
	"github.com/ollama/ollama/mlxrunner"
	"github.com/ollama/ollama/model/parsers"
	"github.com/ollama/ollama/model/renderers"
	"github.com/ollama/ollama/template"
	thinkingparser "github.com/ollama/ollama/thinking"
	"github.com/ollama/ollama/tools"
	"github.com/ollama/ollama/types/errtypes"
	"github.com/ollama/ollama/types/model"
	"github.com/ollama/ollama/version"
)

const signinURLStr = "https://ollama.com/connect?name=%s&key=%s"

const (
	cloudErrRemoteInferenceUnavailable    = "remote model is unavailable"
	cloudErrRemoteModelDetailsUnavailable = "remote model details are unavailable"
	cloudErrWebSearchUnavailable          = "web search is unavailable"
	cloudErrWebFetchUnavailable           = "web fetch is unavailable"
	cloudErrBalanceUnavailable            = "balance is unavailable"
	cloudErrUsageUnavailable              = "usage is unavailable"
	copilotChatUserAgentPrefix            = "GitHubCopilotChat/"
)

func writeModelRefParseError(c *gin.Context, err error, fallbackStatus int, fallbackMessage string) {
	switch {
	case errors.Is(err, errConflictingModelSource):
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
	case errors.Is(err, model.ErrUnqualifiedName):
		c.JSON(http.StatusBadRequest, gin.H{"error": errtypes.InvalidModelNameErrMsg})
	default:
		c.JSON(fallbackStatus, gin.H{"error": fallbackMessage})
	}
}

func shouldUseHarmony(model *Model) bool {
	if slices.Contains([]string{"gptoss", "gpt-oss"}, model.Config.ModelFamily) {
		// heuristic to check whether the template expects to be parsed via harmony:
		// search for harmony tags that are nearly always used
		if model.Template.Contains("<|start|>") && model.Template.Contains("<|end|>") {
			return true
		}
	}

	return false
}

func parserNameForModel(m *Model) string {
	if m.Config.Parser != "" {
		return m.Config.Parser
	}
	if shouldUseHarmony(m) {
		return "harmony"
	}
	return ""
}

func experimentEnabled(name string) bool {
	return slices.Contains(strings.Split(os.Getenv("OLLAMA_EXPERIMENT"), ","), name)
}

var useClient2 = experimentEnabled("client2")

var mode string = gin.DebugMode

type Server struct {
	addr          net.Addr
	sched         *Scheduler
	defaultNumCtx int
	requestLogger *inferenceRequestLogger
	modelCaches   *modelCaches
}

func init() {
	switch mode {
	case gin.DebugMode:
	case gin.ReleaseMode:
	case gin.TestMode:
	default:
		mode = gin.DebugMode
	}

	gin.SetMode(mode)

	// Tell renderers to use [img] tags
	renderers.RenderImgTags = true
}

var errRequired = errors.New("is required")

func (s *Server) modelOptions(model *Model, requestOpts map[string]any) (api.Options, error) {
	return s.modelOptionsWithEmbeddingBatchDefault(model, requestOpts, shouldApplyEmbeddingBatchDefault(model, requestOpts))
}

func (s *Server) modelOptionsWithEmbeddingBatchDefault(model *Model, requestOpts map[string]any, applyEmbeddingBatchDefault bool) (api.Options, error) {
	opts := api.DefaultOptions()
	if opts.NumCtx == 0 {
		opts.NumCtx = s.defaultNumCtx
	}

	// api.Options stores defaulted values, so lower layers cannot distinguish
	// an unset draft_num_predict from the default. Track that while we still
	// have the raw model/request option maps.
	draftNumPredictSet := hasOption(requestOpts, "draft_num_predict")
	// The same holds for the image-token budget: DefaultOptions carries
	// gemma4's 70/1120 ladder, so an unset budget and an explicit 70 or 1120
	// would reach the runners as the same values. A key sent as JSON null is
	// unset too: FromMap skips it, so it leaves 70/1120 in place.
	imageMinSet := hasNonNilOption(requestOpts, "image_min_tokens")
	imageMaxSet := hasNonNilOption(requestOpts, "image_max_tokens")
	if model != nil {
		draftNumPredictSet = draftNumPredictSet || hasOption(model.Options, "draft_num_predict")
		imageMinSet = imageMinSet || hasNonNilOption(model.Options, "image_min_tokens")
		imageMaxSet = imageMaxSet || hasNonNilOption(model.Options, "image_max_tokens")
		if err := opts.FromMap(model.GenerationDefaults); err != nil {
			return api.Options{}, err
		}
		if err := opts.FromMap(model.Options); err != nil {
			return api.Options{}, err
		}
	}

	warnDeprecatedOptions(requestOpts)
	if err := opts.FromMap(requestOpts); err != nil {
		return api.Options{}, err
	}

	if applyEmbeddingBatchDefault {
		opts.NumBatch = llm.DefaultEmbeddingNumBatch
	}

	if model != nil && model.DraftPath == "" && !draftNumPredictSet {
		opts.DraftNumPredict = 0
		// An MLX drafter ships inside the model and the runner picks its depth
		// adaptively, so unset must stay distinguishable from a request's 0,
		// which turns drafting off: -1 reaches the runner as "no limit"
		// (mlxrunner.requestDraftLimit). The MLX scheduler reloads only on
		// num_ctx, so no value here reloads the model.
		if model.IsMLX() {
			opts.DraftNumPredict = -1
		}
	}

	// An unset budget reaches the runner as 0, "the model's own": every
	// resolver reads <= 0 that way (gemma4's own bounds are 70/1120, so
	// nothing changes for it). An explicit value -- 70 and 1120 included --
	// is then honoured on the models whose own bounds differ (nemotron_h on
	// both paths; muse-glimmer and qwen3.5 on MLX), which before could not
	// be asked for exactly gemma4's values.
	if model != nil {
		if !imageMinSet {
			opts.ImageMinTokens = 0
		}
		if !imageMaxSet {
			opts.ImageMaxTokens = 0
		}
	}

	return opts, nil
}

func shouldApplyEmbeddingBatchDefault(m *Model, requestOpts map[string]any) bool {
	if m == nil || hasOption(m.Options, "num_batch") || hasOption(requestOpts, "num_batch") {
		return false
	}
	if slices.Contains(m.Config.Capabilities, string(model.CapabilityEmbedding)) {
		return true
	}
	return m.ModelPath != "" && m.CheckCapabilities(model.CapabilityEmbedding) == nil
}

func hasOption(opts map[string]any, name string) bool {
	_, ok := opts[name]
	return ok
}

// hasNonNilOption reports whether opts sets name to a value FromMap applies.
// FromMap skips a nil value, so a key sent as JSON null leaves the default in
// place and must not count as an explicit request.
func hasNonNilOption(opts map[string]any, name string) bool {
	return opts[name] != nil
}

// deprecatedOptions may still be set per request, and reach the runner, but
// cannot be saved as model parameters.
var deprecatedOptions = []string{"typical_p"}

func warnDeprecatedOptions(opts map[string]any) {
	for _, name := range deprecatedOptions {
		if opts[name] != nil {
			slog.Warn("deprecated option provided", "option", name)
		}
	}
}

func usesAutomaticNumCtx(model *Model, requestOpts map[string]any) bool {
	if _, ok := requestOpts["num_ctx"]; ok {
		return false
	}
	if model != nil {
		if _, ok := model.Options["num_ctx"]; ok {
			return false
		}
	}
	return envconfig.ContextLength() == 0
}

func usesAutomaticNumBatch(model *Model, requestOpts map[string]any) bool {
	if _, ok := requestOpts["num_batch"]; ok {
		return false
	}
	if model != nil {
		if _, ok := model.Options["num_batch"]; ok {
			return false
		}
	}
	return true
}

func normalizeRunner(runner string) (string, error) {
	switch strings.ToLower(strings.TrimSpace(runner)) {
	case "":
		return "", nil
	case manifest.RunnerMLX, "mlxrunner":
		return manifest.RunnerMLX, nil
	case manifest.RunnerGGML:
		return manifest.RunnerGGML, nil
	case manifest.RunnerLlamaCPP, "llama.cpp", "llama-cpp", "llama_cpp":
		return manifest.RunnerLlamaCPP, nil
	default:
		return "", fmt.Errorf("unknown runner %q", runner)
	}
}

// scheduleRunner schedules a runner after validating inputs such as capabilities and model options.
// It returns the allocated runner, model instance, and consolidated options if successful and error otherwise.
func (s *Server) scheduleRunner(ctx context.Context, name, selectedRunner string, caps []model.Capability, requestOpts map[string]any, keepAlive *api.Duration, shift *bool) (llm.LlamaServer, *Model, *api.Options, error) {
	if name == "" {
		return nil, nil, nil, fmt.Errorf("model %w", errRequired)
	}

	model, err := s.getExistingModelForRunner(name, selectedRunner)
	if err != nil {
		return nil, nil, nil, err
	}
	return s.scheduleRunnerForModel(ctx, model, caps, requestOpts, keepAlive, shift)
}

// scheduleRunnerForModel retains the request's resolved model, including its selected
// manifest-list child, without repeating model lookup and metadata loading.
func (s *Server) scheduleRunnerForModel(ctx context.Context, m *Model, caps []model.Capability, requestOpts map[string]any, keepAlive *api.Duration, shift *bool) (llm.LlamaServer, *Model, *api.Options, error) {
	// TODO: enable compatibility migration
	// selectedName := model.ParseName(m.Name)
	// if !manifest.IsDigestReferenceName(selectedName) {
	// 	runner := m.Runner
	// 	if runner == "" && m.isGGUF() {
	// 		runner = manifest.RunnerGGML
	// 	}
	// 	if runner == manifest.RunnerGGML {
	// 		compatmigrate.StartLocalCompatibilityMigration(selectedName)
	// 	}
	// }

	if slices.Contains(m.Config.ModelFamilies, "mllama") && len(m.ProjectorPaths) > 0 {
		return nil, nil, nil, fmt.Errorf("'llama3.2-vision' is no longer compatible with your version of Ollama and has been replaced by a newer version. To re-download, run 'ollama pull llama3.2-vision'")
	}

	if err := m.CheckCapabilities(caps...); err != nil {
		return nil, nil, nil, fmt.Errorf("%s %w", m.Name, err)
	}

	numCtxAuto := usesAutomaticNumCtx(m, requestOpts)
	embeddingBatchDefault := shouldApplyEmbeddingBatchDefault(m, requestOpts)
	numBatchAuto := usesAutomaticNumBatch(m, requestOpts) && !embeddingBatchDefault
	opts, err := s.modelOptionsWithEmbeddingBatchDefault(m, requestOpts, embeddingBatchDefault)
	if err != nil {
		return nil, nil, nil, err
	}

	runnerCh, errCh := s.sched.getRunner(ctx, m, opts, keepAlive, numCtxAuto, numBatchAuto, shift)
	var runner *runnerRef
	select {
	case runner = <-runnerCh:
	case err = <-errCh:
		return nil, nil, nil, err
	}

	return runner.llama, m, &opts, nil
}

func signinURL() (string, error) {
	pubKey, err := auth.GetPublicKey()
	if err != nil {
		return "", err
	}

	encKey := base64.RawURLEncoding.EncodeToString([]byte(pubKey))
	h, _ := os.Hostname()
	return fmt.Sprintf(signinURLStr, url.PathEscape(h), encKey), nil
}

func (s *Server) GenerateHandler(c *gin.Context) {
	checkpointStart := time.Now()
	var req api.GenerateRequest
	body := struct {
		*api.GenerateRequest
		Think json.RawMessage `json:"think"`
	}{GenerateRequest: &req}
	if err := c.ShouldBindJSON(&body); errors.Is(err, io.EOF) {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "missing request body"})
		return
	} else if err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	if len(body.Think) > 0 {
		if err := json.Unmarshal(body.Think, &req.Think); err != nil {
			err = s.thinkingInputError(c.Request.Context(), req.Model, err)
			c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
			return
		}
	}

	if req.TopLogprobs < 0 || req.TopLogprobs > 20 {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "top_logprobs must be between 0 and 20"})
		return
	}

	modelRef, err := parseAndValidateModelRef(req.Model)
	if err != nil {
		writeModelRefParseError(c, err, http.StatusNotFound, fmt.Sprintf("model '%s' not found", req.Model))
		return
	}

	if modelRef.Source == modelSourceCloud {
		// TODO(drifkin): evaluate an `/api/*` passthrough for cloud where the
		// original body (modulo model name normalization) is sent to cloud.
		req.Model = modelRef.Base
		req.Runner = ""
		proxyCloudJSONRequest(c, req, cloudErrRemoteInferenceUnavailable)
		return
	}

	if runner, err := normalizeRunner(req.Runner); err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	} else {
		req.Runner = runner
	}

	m, err := s.getExistingModelForRunner(modelRef.Name.String(), req.Runner)
	if err != nil {
		switch {
		case errors.Is(err, fs.ErrNotExist):
			c.JSON(http.StatusNotFound, gin.H{"error": fmt.Sprintf("model '%s' not found", req.Model)})
		case errors.Is(err, manifest.ErrNoCompatibleManifest):
			c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		case err.Error() == errtypes.InvalidModelNameErrMsg:
			c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		default:
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		}
		return
	}

	if req.TopLogprobs < 0 || req.TopLogprobs > 20 {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "top_logprobs must be between 0 and 20"})
		return
	}

	if modelRef.Source == modelSourceLocal && m.Config.RemoteHost != "" && m.Config.RemoteModel != "" {
		c.JSON(http.StatusNotFound, gin.H{"error": fmt.Sprintf("model '%s' not found", req.Model)})
		return
	}

	if m.Config.RemoteHost != "" && m.Config.RemoteModel != "" {
		if disabled, _ := internalcloud.Status(); disabled {
			c.JSON(http.StatusForbidden, gin.H{"error": internalcloud.DisabledError(cloudErrRemoteInferenceUnavailable)})
			return
		}

		origModel := req.Model

		remoteURL, err := url.Parse(m.Config.RemoteHost)
		if err != nil {
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
			return
		}

		if !slices.Contains(envconfig.Remotes(), remoteURL.Hostname()) {
			slog.Info("remote model", "remotes", envconfig.Remotes(), "remoteURL", m.Config.RemoteHost, "hostname", remoteURL.Hostname())
			c.JSON(http.StatusBadRequest, gin.H{"error": "this server cannot run this remote model"})
			return
		}

		req.Model = m.Config.RemoteModel
		req.Runner = ""

		if req.Template == "" && m.Template.String() != "" {
			req.Template = m.Template.String()
		}

		if req.Options == nil {
			req.Options = map[string]any{}
		}

		for k, v := range m.Options {
			if _, ok := req.Options[k]; !ok {
				req.Options[k] = v
			}
		}

		// update the system prompt from the model if one isn't already specified
		if req.System == "" && m.System != "" {
			req.System = m.System
		}

		if len(m.Messages) > 0 {
			slog.Warn("embedded messages in the model not supported with '/api/generate'; try '/api/chat' instead")
		}

		contentType := "application/x-ndjson"
		if req.Stream != nil && !*req.Stream {
			contentType = "application/json; charset=utf-8"
		}
		c.Header("Content-Type", contentType)

		fn := func(resp api.GenerateResponse) error {
			resp.Model = origModel
			resp.RemoteModel = m.Config.RemoteModel
			resp.RemoteHost = m.Config.RemoteHost

			data, err := json.Marshal(resp)
			if err != nil {
				return err
			}

			if _, err = c.Writer.Write(append(data, '\n')); err != nil {
				return err
			}
			c.Writer.Flush()
			return nil
		}

		client := api.NewClient(remoteURL, http.DefaultClient)
		err = client.Generate(c.Request.Context(), &req, fn)
		if err != nil {
			var authError api.AuthorizationError
			if errors.As(err, &authError) {
				sURL, sErr := signinURL()
				if sErr != nil {
					slog.Error(sErr.Error())
					c.JSON(http.StatusInternalServerError, gin.H{"error": "error getting authorization details"})
					return
				}

				c.JSON(authError.StatusCode, gin.H{"error": "unauthorized", "signin_url": sURL})
				return
			}
			var apiError api.StatusError
			if errors.As(err, &apiError) {
				c.JSON(apiError.StatusCode, apiError)
				return
			}
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
			return
		}

		return
	}

	// expire the runner if unload is requested (empty prompt, keep alive is 0)
	if req.Prompt == "" && req.KeepAlive != nil && req.KeepAlive.Duration == 0 {
		s.sched.expireRunner(m)

		c.JSON(http.StatusOK, api.GenerateResponse{
			Model:      req.Model,
			CreatedAt:  time.Now().UTC(),
			Response:   "",
			Done:       true,
			DoneReason: "unload",
		})
		return
	}

	if slices.Contains(m.Capabilities(), model.CapabilityImage) {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "image generation models are not currently supported"})
		return
	}

	if req.Raw && (req.Template != "" || req.System != "" || len(req.Context) > 0) {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "raw mode does not support template, system, or context"})
		return
	}

	thinking := m.genericThinking()
	if shouldUseHarmony(m) && req.Think != nil && req.Think.Value == false {
		thinking = m.Thinking()
	}
	if thinking == nil {
		if err := api.ValidateLegacyThinking(req.Think); err != nil {
			c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
			return
		}
	}

	parserName := parserNameForModel(m)
	var builtinParser parsers.Parser
	if shouldUseHarmony(m) {
		// harmony's Reasoning field only understands low/medium/high; map "max" to "high"
		if req.Think != nil {
			if s, ok := req.Think.Value.(string); ok && s == "max" {
				req.Think.Value = "high"
			}
		}
	}

	if thinking == nil && !req.Raw && parserName != "" {
		builtinParser = parsers.ParserForName(parserName)
		if builtinParser != nil {
			// no tools or last message for generate endpoint
			builtinParser.Init(nil, nil, req.Think)
		}
	}

	caps := []model.Capability{model.CapabilityCompletion}
	if req.Suffix != "" {
		caps = append(caps, model.CapabilityInsert)
	}
	caps = mediaCapabilities(caps, req.Images...)

	requestedThink := req.Think
	think := renderers.ResolveThinking(requestedThink, thinking)
	req.Think = think
	modelCaps := m.Capabilities()
	if slices.Contains(modelCaps, model.CapabilityThinking) {
		caps = append(caps, model.CapabilityThinking)
		if req.Think == nil && thinking == nil {
			req.Think = &api.ThinkValue{Value: true}
		}
	} else {
		if req.Think != nil && req.Think.Bool() {
			c.JSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("%q does not support thinking", req.Model)})
			return
		}
	}

	if thinking != nil && !req.Raw && parserName != "" {
		builtinParser = parsers.ParserForName(parserName)
		if builtinParser != nil {
			builtinParser.Init(nil, nil, think)
		}
	}

	r, m, opts, err := s.scheduleRunnerForModel(c.Request.Context(), m, caps, req.Options, req.KeepAlive, req.Shift)
	if errors.Is(err, errCapabilityCompletion) {
		c.JSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("%q does not support generate", req.Model)})
		return
	} else if err != nil {
		handleScheduleError(c, req.Model, err)
		return
	}

	checkpointLoaded := time.Now()

	// load the model
	if req.Prompt == "" {
		c.JSON(http.StatusOK, api.GenerateResponse{
			Model:      req.Model,
			CreatedAt:  time.Now().UTC(),
			Done:       true,
			DoneReason: "load",
		})
		return
	}

	if slices.Contains(m.Config.ModelFamilies, "mllama") && len(req.Images) > 1 {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "this model only supports one image while more than one image requested"})
		return
	}

	media := make([]llm.MediaData, len(req.Images))
	for i := range req.Images {
		media[i] = llm.NewMediaData(i, req.Images[i])
	}

	prompt := req.Prompt
	var segments []llm.PromptSegment
	var leadingBOS string
	// generateMsgs is set when the chat-like rendered flow built the prompt;
	// it enables re-rendering the prompt with the emitted thinking appended for
	// the structured-outputs double request (transition flow).
	var generateMsgs []api.Message
	// genPassOneIdx is the truncation window the chat-like generate prompt
	// settled on, so the ADR 0004 second pass can pin itself to it.
	genPassOneIdx := noTruncateBound
	if !req.Raw {
		tmpl := m.Template
		if req.Template != "" {
			tmpl, err = template.Parse(req.Template)
			if err != nil {
				c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
				return
			}
		}

		var values template.Values
		if req.Suffix != "" {
			values.Prompt = prompt
			values.Suffix = req.Suffix
		} else {
			var msgs []api.Message
			if req.System != "" {
				msgs = append(msgs, api.Message{Role: "system", Content: req.System})
			} else if m.System != "" {
				msgs = append(msgs, api.Message{Role: "system", Content: m.System})
			}

			if req.Context == nil {
				msgs = append(msgs, m.Messages...)
			}

			userMsg := api.Message{Role: "user", Content: req.Prompt}
			for _, m := range media {
				userMsg.Images = append(userMsg.Images, m.Data)
			}
			values.Messages = append(msgs, userMsg)
		}

		values.Think = req.Think != nil && req.Think.Bool()
		values.ThinkLevel = ""
		if req.Think != nil {
			values.ThinkLevel = req.Think.String()
		}
		values.IsThinkSet = req.Think != nil

		var b bytes.Buffer
		if req.Context != nil {
			slog.Warn("the context field is deprecated and will be removed in a future version of Ollama")
			s, err := r.Detokenize(c.Request.Context(), req.Context)
			if err != nil {
				c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
				return
			}
			b.WriteString(s)
		}

		// check that we're in the `api/chat`-like flow, and if so, generate the
		// prompt the same way
		// TEMP(drifkin): we should really just detect the chat-like flow and call
		// the real chat handler, but doing this as a stopgap to get renderer
		// support for generate
		if values.Messages != nil && values.Suffix == "" && req.Template == "" {
			genTruncate := promptTruncation(req.Truncate, m, r)
			if m.HasChatTemplate && chatModeForModel(m) == chatExecutionModeNative {
				nativeReq, err := prepareNativeChatRequest(c.Request.Context(), m, r, opts, llm.ChatRequest{
					Messages:    values.Messages,
					Format:      req.Format,
					Options:     opts,
					Think:       req.Think,
					Shift:       req.Shift == nil || *req.Shift,
					Logprobs:    req.Logprobs,
					TopLogprobs: req.TopLogprobs,
				}, genTruncate)
				if err != nil {
					slog.Error("chat template prompt error", "error", err)
					var serr api.StatusError
					if errors.As(err, &serr) {
						c.JSON(serr.StatusCode, gin.H{"error": serr.ErrorMessage})
					} else {
						c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
					}
					return
				}
				nativeReq.Messages, media, err = imageTaggedMessages(m, nativeReq.Messages, 0, true)
				if err != nil {
					c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
					return
				}
				prompt, err = r.ApplyChatTemplate(c.Request.Context(), nativeReq)
				if err != nil {
					var serr api.StatusError
					if errors.As(err, &serr) {
						c.JSON(serr.StatusCode, gin.H{"error": serr.ErrorMessage})
					} else {
						c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
					}
					return
				}
				// TEMP(drifkin): req.Context will be removed very soon, but we're temporarily supporting it in this flow here
				if req.Context != nil {
					b.WriteString(prompt)
					prompt = b.String()
				}
			} else {
				prompt, media, segments, genPassOneIdx, err = chatPromptFrom(c.Request.Context(), m, promptTokenizer(r), optionsForPrompt(opts, r), values.Messages, []api.Tool{}, req.Think, genTruncate, noTruncateBound)
				if err != nil {
					c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
					return
				}
				generateMsgs = values.Messages
				// TEMP(drifkin): req.Context will be removed very soon, but we're temporarily supporting it in this flow here
				if req.Context != nil {
					for i := range media {
						for j := range media[i].TagOffsets {
							media[i].TagOffsets[j] += b.Len()
						}
					}
					if segments != nil {
						segments = append([]llm.PromptSegment{{Text: b.String(), Tokens: req.Context}}, segments...)
					}
					b.WriteString(prompt)
					prompt = b.String()
				}
				leadingBOS = leadingBOSForModel(m)
			}
		} else {
			// Direct template execution flow.
			if err := tmpl.Execute(&b, values); err != nil {
				c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
				return
			}

			prompt = b.String()
		}
	}

	// If debug mode is enabled, return the rendered template instead of calling the model
	if req.DebugRenderOnly {
		c.JSON(http.StatusOK, api.GenerateResponse{
			Model:     req.Model,
			CreatedAt: time.Now().UTC(),
			DebugInfo: &api.DebugInfo{
				RenderedTemplate: prompt,
				ImageCount:       len(media),
			},
		})
		return
	}

	// thinkCloseTag marks generation that starts inside thinking: the model's
	// first tokens are reasoning and this marker ends it. With format set,
	// constraining must wait for the marker — a grammar applied from the first
	// token makes the marker unreachable and the entire constrained output is
	// classified as thinking.
	var thinkCloseTag string
	if itp, ok := builtinParser.(parsers.ImplicitThinkingParser); ok {
		thinkCloseTag = itp.ThinkingCloseMarker()
	}

	var thinkTagParser *thinkingparser.Parser
	if builtinParser == nil {
		openingTag, closingTag := thinkingparser.InferTags(m.Template.Template)
		if req.Think != nil && req.Think.Bool() && openingTag != "" && closingTag != "" {
			thinkTagParser = &thinkingparser.Parser{
				OpeningTag: openingTag,
				ClosingTag: closingTag,
			}
			if strings.HasSuffix(strings.TrimSpace(prompt), openingTag) {
				thinkTagParser.AddContent(openingTag)
				thinkCloseTag = closingTag
			}
		}
	}

	type structuredOutputsState int
	const (
		structuredOutputsState_None structuredOutputsState = iota
		structuredOutputsState_ReadyToApply
		structuredOutputsState_Applying
	)

	// Structured outputs for thinking models run as a double request, mirroring
	// /api/chat (#12460): pass one generates the reasoning unconstrained, pass
	// two continues with the format applied. Models with a known think-close
	// marker stop pass one exactly at the marker (a stop string) and continue
	// the token stream textually — no template round-trip, prompt-cache
	// friendly, and a model that never closes its thinking cannot burn to
	// num_predict emitting content that would be thrown away. Models without a
	// marker fall back to cancelling at the thinking→content transition and
	// re-rendering the prompt with the thinking as an assistant message.
	constrains := formatConstrains(req.Format)
	forceImmediate := builtinParser != nil && builtinParser.HasThinkingSupport() && req.Think != nil && !req.Think.Bool()
	// Single pass is the default (upstream v0.34.4): one request names the
	// strings that end the response's thinking, and the runner leaves the
	// thinking free and constrains only what follows. A raw prompt names none,
	// since nothing says where its response starts. OLLAMA_FORMAT_TWO_PASS keeps
	// the two-pass flow above as the rollback; with it set, no closing strings
	// are sent, because pass two's prompt already ends past the marker.
	// With thinking off there is no pass one to defer, so two-pass sends the
	// single pass's one call, closings included: a model whose response opens
	// a header before its content (glimmer) needs the format to wait for it
	// whichever mode runs (thinkingCloseForRequest).
	twoPass := envconfig.FormatTwoPass()
	var thinkingClose []string
	if !req.Raw {
		thinkingClose = thinkingCloseForRequest(twoPass, forceImmediate, builtinParser, thinkTagParser)
	}
	deferViaMarker := twoPass && constrains && !forceImmediate && thinkCloseTag != ""
	deferViaTransition := twoPass && constrains && !forceImmediate && !deferViaMarker &&
		generateMsgs != nil && (builtinParser != nil || thinkTagParser != nil) &&
		slices.Contains(m.Capabilities(), model.CapabilityThinking)

	truncate := promptTruncation(req.Truncate, m, r)
	promptOpts := optionsForPrompt(opts, r)

	ch := make(chan any)
	go func() {
		// TODO (jmorganca): avoid building the response twice both here and below
		var sb strings.Builder
		defer close(ch)

		state := structuredOutputsState_None
		var pass1 *llm.CompletionResponse // pass-one final metrics in the marker flow
		// transitionPromptDelta, when ≥ 0, refines a reconstructed pass one's
		// prompt count at done time: it is the pure-text token delta between
		// the continuation prompt and the request's own prompt, and pass
		// two's cache-inclusive prefill minus it recovers the prompt cost
		// including image-embedding tokens no text tokenization can count.
		transitionPromptDelta := -1
		var continueViaMarker bool
		var contentStarted bool
		// firstPassMetrics is the runner's own report for pass one, kept from
		// the last chunk that carried metrics (upstream's
		// IncludeIntermediateMetrics makes every chunk carry them).
		var firstPassMetrics api.Metrics
		// contextPrompt is what the final Context field is tokenized against;
		// it stays the original prompt for the textual continuation and is
		// retargeted to the re-rendered prompt in the transition flow.
		contextPrompt, contextSegments := prompt, segments
		// parserErr records a builtin-parser rejection so the callback can stop
		// generation by cancelling instead of writing to ch. Writing the error
		// from inside the callback wedges the request: the callback cannot halt
		// generation, so the next chunk re-enters, hits the same error, and
		// blocks forever on a channel the consumer stopped reading after its
		// 500 -- leaking the goroutine and never releasing the runner
		// (upstream #17883). Declared outside the loop because it is reported
		// once, after the loop exits.
		var parserErr error

		for {
			var tb strings.Builder

			currentFormat := req.Format
			passOpts := opts
			deferring := state == structuredOutputsState_None && (deferViaMarker || deferViaTransition)
			if deferring {
				currentFormat = nil
				if deferViaMarker {
					o := *opts
					o.Stop = append(slices.Clone(opts.Stop), thinkCloseTag)
					passOpts = &o
				}
			}
			includeIntermediateMetrics := req.Format != nil && currentFormat == nil
			// Framed structured output (upstream cecac8bf1): only a parser that
			// declares its frames supplies them, and only for a constrained pass.
			var formatFrames *model.StructuredOutputFrames
			if !req.Raw {
				_, formatFrames = prepareStructuredOutput(builtinParser, thinkTagParser, currentFormat, prompt)
			}

			ctx, cancel := context.WithCancel(c.Request.Context())

			// passStart and firstChunkAt reconstruct pass-one durations if the
			// transition flow cancels the pass before its final metrics arrive:
			// prefill runs before the first streamed chunk, decode after.
			passStart := time.Now()
			var firstChunkAt time.Time

			err := r.Completion(ctx, llm.CompletionRequest{
				Prompt:                     prompt,
				Segments:                   segments,
				Media:                      media,
				Format:                     currentFormat,
				Options:                    passOpts,
				Shift:                      req.Shift == nil || *req.Shift,
				Truncate:                   truncate,
				Logprobs:                   req.Logprobs,
				TopLogprobs:                req.TopLogprobs,
				PreservedTokens:            preservedTokensForCompletion(builtinParser),
				LeadingBOS:                 leadingBOS,
				IncludeIntermediateMetrics: includeIntermediateMetrics,
				ThinkingClose:              thinkingClose,
				FormatFrames:               formatFrames,
			}, func(cr llm.CompletionResponse) {
				// Upstream 0af46ed42: a chunk that arrives after a parser error has
				// cancelled the pass is dropped, not parsed again.
				if parserErr != nil {
					return
				}
				if firstChunkAt.IsZero() {
					firstChunkAt = time.Now()
				}
				metrics := api.Metrics{
					PromptEvalCount:       cr.PromptEvalCount,
					PromptEvalCachedCount: cr.PromptEvalCachedCount,
					PromptEvalDuration:    cr.PromptEvalDuration,
					EvalCount:             cr.EvalCount,
					EvalDuration:          cr.EvalDuration,
				}
				if includeIntermediateMetrics {
					// A deferring pass asks the runner for per-chunk timings,
					// so keep the latest as pass one's own report and blank the
					// intermediate copies: a mid-stream counter must not leak
					// into every streamed API chunk (ADR 0010's reason for
					// rejecting a running-counter protocol in the first place).
					firstPassMetrics = metrics
					if !cr.Done {
						metrics = api.Metrics{}
					}
				}
				res := api.GenerateResponse{
					Model:     req.Model,
					CreatedAt: time.Now().UTC(),
					Response:  cr.Content,
					Done:      cr.Done,
					Metrics:   metrics,
					Logprobs:  toAPILogprobs(cr.Logprobs),
				}

				if _, err := sb.WriteString(cr.Content); err != nil {
					ch <- gin.H{"error": err.Error()}
					return
				}

				// Pass one of the marker flow ended at the injected stop string
				// (or on an EOS still inside thinking): close the thinking for
				// the parser, keep the metrics, and continue constrained
				// instead of finishing.
				if deferring && deferViaMarker && cr.Done && cr.DoneReason == llm.DoneReasonStop && !contentStarted {
					final := cr
					pass1 = &final
					state = structuredOutputsState_ReadyToApply
					continueViaMarker = true

					sb.WriteString(thinkCloseTag)
					res.Done = false
					res.Metrics = api.Metrics{}
					if builtinParser != nil {
						content, thinkingText, _, err := builtinParser.Add(cr.Content+thinkCloseTag, false)
						if err != nil {
							parserErr = err
							cancel()
							return
						}
						res.Response = content
						res.Thinking = thinkingText
					} else if thinkTagParser != nil {
						thinkingText, content := thinkTagParser.AddContent(cr.Content + thinkCloseTag)
						res.Thinking = thinkingText
						res.Response = content
					}
					if res.Response != "" || res.Thinking != "" || len(res.Logprobs) > 0 {
						ch <- res
					}
					return
				}

				if builtinParser != nil {
					content, thinkingText, toolCalls, err := builtinParser.Add(cr.Content, cr.Done)
					if err != nil {
						parserErr = err
						cancel()
						return
					}
					res.Response = content
					res.Thinking = thinkingText
					if cr.Done && len(toolCalls) > 0 {
						res.ToolCalls = toolCalls
					}
					if content != "" {
						contentStarted = true
					}
					tb.WriteString(thinkingText)
					// the model is producing content: emit the thinking, then
					// restart with the format applied
					if deferring && !deferViaMarker && state == structuredOutputsState_None && tb.String() != "" && content != "" {
						state = structuredOutputsState_ReadyToApply
						cancel()
						return
					}
				} else if thinkTagParser != nil {
					thinkingText, content := thinkTagParser.AddContent(cr.Content)
					res.Thinking = thinkingText
					tb.WriteString(thinkingText)
					if content != "" {
						contentStarted = true
					}
					if deferring && !deferViaMarker && state == structuredOutputsState_None && tb.String() != "" && content != "" {
						state = structuredOutputsState_ReadyToApply
						res.Response = ""
						ch <- res
						cancel()
						return
					}
					res.Response = content
				}

				if cr.Done {
					res.DoneReason = cr.DoneReason.String()
					if pass1 != nil {
						// Each token counted once across the two passes: the
						// true prompt cost from pass one (the continuation
						// prefill re-reads pass one's output from cache),
						// generated tokens and durations summed.
						res.Metrics.PromptEvalCount = pass1.PromptEvalCount
						if transitionPromptDelta >= 0 {
							// Reconstructed pass one: prefer deriving the
							// prompt cost from pass two's cache-inclusive
							// prefill minus the pure-text continuation delta —
							// unlike pass1's textual count it carries the
							// request's image-embedding tokens.
							if derived := cr.PromptEvalCount - transitionPromptDelta; derived > 0 {
								res.Metrics.PromptEvalCount = derived
							}
						}
						res.Metrics.PromptEvalDuration += pass1.PromptEvalDuration
						res.Metrics.EvalCount += pass1.EvalCount
						res.Metrics.EvalDuration += pass1.EvalDuration
					}
					res.TotalDuration = time.Since(checkpointStart)
					res.LoadDuration = checkpointLoaded.Sub(checkpointStart)

					if !req.Raw {
						tokens, err := promptTokenizer(r)(c.Request.Context(), contextPrompt+sb.String(), extendPromptSegments(contextSegments, sb.String()))
						if err != nil {
							ch <- gin.H{"error": err.Error()}
							return
						}
						res.Context = tokens
					}
				}

				if builtinParser != nil {
					// Emit chunks that carry logprobs even if the parser is still buffering
					// visible content, otherwise generate logprobs disappear for models with
					// builtin thinking/tool parsers.
					if res.Response != "" || res.Thinking != "" || res.Done || len(res.ToolCalls) > 0 || len(res.Logprobs) > 0 {
						ch <- res
					}

					return
				}

				ch <- res
			})
			if err != nil {
				if parserErr != nil {
					// The cancel a rejected parse issued is what surfaced here.
					// Not a runner fault, and reported once below.
				} else if state == structuredOutputsState_ReadyToApply && strings.Contains(err.Error(), "context canceled") && c.Request.Context().Err() == nil {
					// cancellation we induced to switch on structured outputs
				} else {
					s.sched.expireRunnersForRuntimeOOM(m, err)
					var serr api.StatusError
					if errors.As(err, &serr) {
						ch <- gin.H{"error": serr.ErrorMessage, "status": serr.StatusCode}
					} else {
						ch <- gin.H{"error": err.Error()}
					}
					return
				}
			}

			if parserErr == nil && state == structuredOutputsState_ReadyToApply {
				state = structuredOutputsState_Applying

				// reconstructed marks pass-one metrics synthesized by this
				// restart; their prompt count is refined once pass two
				// reports its prefill.
				reconstructed := false

				if continueViaMarker {
					// Continue the exact token stream: the prompt plus
					// everything generated plus the marker (already in sb).
					prompt = contextPrompt + sb.String()
					segments = extendPromptSegments(contextSegments, sb.String())
				} else {
					// The transition cancelled pass one mid-stream before its
					// final metrics arrived; reconstruct them so the final
					// response still counts every pass-one token (R6). The
					// prompt count is refined once pass two reports its prefill.
					if pass1 == nil {
						// Upstream's per-chunk metrics carry pass one's own
						// report even though the cancel discarded its final
						// chunk, and that report is the runner's cache-inclusive
						// prefill — image-embedding tokens included — which is
						// exactly what ADR 0010's subtraction exists to recover.
						// Prefer it, and keep the textual reconstruction for the
						// runners and paths that report nothing (ADR 0010 is
						// best-effort).
						if pass1 = reportedPassMetrics(firstPassMetrics); pass1 == nil {
							pass1 = transitionPassMetrics(c.Request.Context(), r, contextPrompt, contextSegments, sb.String(), passStart, firstChunkAt)
							reconstructed = pass1 != nil
						}
					}

					msg := api.Message{
						Role:     "assistant",
						Thinking: tb.String(),
					}

					generateMsgs = append(generateMsgs, msg)
					prompt, _, segments, _, err = chatPromptFrom(c.Request.Context(), m, promptTokenizer(r), promptOpts, generateMsgs, []api.Tool{}, req.Think, truncate, genPassOneIdx)
					if err != nil {
						slog.Error("generate prompt error applying structured outputs", "error", err)
						ch <- gin.H{"error": err.Error()}
						return
					}
					// force constraining by opening the answer's header; see
					// formatContinuationHeader.
					header := formatContinuationHeader(m, builtinParser)
					prompt += header
					segments = extendPromptSegments(segments, header)
					if p, ok := builtinParser.(*parsers.GlimmerParser); ok {
						p.StartAnswer() // drop what it holds of pass one's answer
					}
					contextPrompt, contextSegments = prompt, segments
					sb.Reset()
				}

				// The continuation re-submits the thinking as prompt. If that
				// no longer fits the context window, there is no room to
				// generate the constrained answer: end honestly as a
				// length-limited thinking-only result instead of letting the
				// runner reject the request after thinking already streamed.
				// The loaded runner's context length is authoritative; request
				// options may still hold 0 (auto).
				numCtx := promptOpts.NumCtx
				if ctxLen := r.ContextLength(); ctxLen > 0 {
					numCtx = ctxLen
				}
				continuationTokens, terr := promptTokenizer(r)(c.Request.Context(), prompt, segments)
				if reconstructed && terr == nil {
					// Both prompts tokenize as pure text here, so the delta is
					// exactly the appended thinking (any image placeholders
					// cancel); pass two's prefill count then supplies the
					// image tokens the textual counts lack.
					if d := len(continuationTokens) - pass1.PromptEvalCount; d >= 0 {
						transitionPromptDelta = d
					}
				}
				if terr == nil && numCtx > 0 && len(continuationTokens) >= numCtx-thinkingContinuationHeadroom {
					slog.Warn("thinking filled the context window, skipping format-constrained continuation", "tokens", len(continuationTokens), "num_ctx", numCtx)
					res := api.GenerateResponse{
						Model:      req.Model,
						CreatedAt:  time.Now().UTC(),
						Done:       true,
						DoneReason: llm.DoneReasonLength.String(),
					}
					if pass1 != nil {
						res.Metrics = api.Metrics{
							PromptEvalCount:    pass1.PromptEvalCount,
							PromptEvalDuration: pass1.PromptEvalDuration,
							EvalCount:          pass1.EvalCount,
							EvalDuration:       pass1.EvalDuration,
						}
					}
					res.TotalDuration = time.Since(checkpointStart)
					res.LoadDuration = checkpointLoaded.Sub(checkpointStart)
					if !req.Raw {
						if ctxTokens, err := r.Tokenize(c.Request.Context(), contextPrompt+sb.String()); err == nil {
							res.Context = ctxTokens
						}
					}
					ch <- res
					return
				}

				continue
			}

			break
		}
		if parserErr != nil {
			ch <- gin.H{"error": parserErr.Error()}
		}
	}()

	if req.Stream != nil && !*req.Stream {
		var r api.GenerateResponse
		var allLogprobs []api.Logprob
		var sbThinking strings.Builder
		var sbContent strings.Builder
		for rr := range ch {
			switch t := rr.(type) {
			case api.GenerateResponse:
				sbThinking.WriteString(t.Thinking)
				sbContent.WriteString(t.Response)
				r = t
				// Accumulate logprobs from all chunks for non-streaming response
				if len(t.Logprobs) > 0 {
					allLogprobs = append(allLogprobs, t.Logprobs...)
				}
			case gin.H:
				msg, ok := t["error"].(string)
				if !ok {
					msg = "unexpected error format in response"
				}

				status, ok := t["status"].(int)
				if !ok {
					status = http.StatusInternalServerError
				}

				c.JSON(status, gin.H{"error": msg})
				return
			default:
				c.JSON(http.StatusInternalServerError, gin.H{"error": "unexpected response"})
				return
			}
		}

		r.Thinking = sbThinking.String()
		r.Response = sbContent.String()
		r.Logprobs = allLogprobs
		r.Thinking, r.Response = reclassifyConstrainedThinking(req.Format, r.DoneReason, r.Thinking, r.Response)

		c.JSON(http.StatusOK, r)
		return
	}

	streamResponse(c, ch)
}

// formatConstrains reports whether a format value actually constrains
// generation: non-empty and neither JSON null nor the empty string.
func formatConstrains(format json.RawMessage) bool {
	return len(format) > 0 && string(format) != `null` && string(format) != `""`
}

// thinkingContinuationHeadroom is the minimum number of context slots that
// must remain after the continuation prompt of a structured-outputs double
// request for constrained generation to be worth attempting.
const thinkingContinuationHeadroom = 8

// transitionPassMetrics reconstructs the metrics of a structured-outputs pass
// one that was cancelled at the thinking→content transition, where the
// runner's final chunk — the only carrier of pass metrics — never arrives
// (the marker flow instead keeps them from its stop-terminated done chunk).
// The counts are recovered in the textual form (R6): the pass's own prompt
// and its raw output, tokenized. Wall-clock durations split at the first
// streamed chunk: prefill before it, decode after. Returns nil on a tokenize
// error, leaving the caller to fall back to pass-two metrics only.
//
// The textual PromptEvalCount cannot see image-embedding tokens, so it is a
// stand-in: once pass two reports its cache-inclusive prefill, the done-time
// summing re-derives the prompt cost as that prefill minus the pure-text
// continuation delta (transitionPromptDelta), which restores the image
// tokens. The textual count still serves the no-pass-two exits (context
// full) and as the fallback for degenerate reports.
// reportedPassMetrics converts a runner-reported pass-one metric set into the
// pass1 carrier, or returns nil when the runner reported nothing. Upstream's
// IncludeIntermediateMetrics makes every chunk of a deferring pass carry
// metrics, so a pass cancelled at the thinking-to-content transition still has
// its own report; a runner that ignores the flag leaves the zero value, and
// ADR 0010's textual reconstruction takes over.
func reportedPassMetrics(m api.Metrics) *llm.CompletionResponse {
	if m.PromptEvalCount == 0 && m.EvalCount == 0 && m.PromptEvalDuration == 0 && m.EvalDuration == 0 {
		return nil
	}
	return &llm.CompletionResponse{
		PromptEvalCount:       m.PromptEvalCount,
		PromptEvalCachedCount: m.PromptEvalCachedCount,
		PromptEvalDuration:    m.PromptEvalDuration,
		EvalCount:             m.EvalCount,
		EvalDuration:          m.EvalDuration,
	}
}

func transitionPassMetrics(ctx context.Context, r llm.LlamaServer, prompt string, segments []llm.PromptSegment, output string, passStart, firstChunkAt time.Time) *llm.CompletionResponse {
	promptTokens, perr := promptTokenizer(r)(ctx, prompt, segments)
	evalTokens, eerr := r.Tokenize(ctx, output)
	if perr != nil || eerr != nil {
		return nil
	}
	pass1 := llm.CompletionResponse{
		PromptEvalCount: len(promptTokens),
		EvalCount:       len(evalTokens),
	}
	if !firstChunkAt.IsZero() {
		pass1.PromptEvalDuration = firstChunkAt.Sub(passStart)
		pass1.EvalDuration = time.Since(firstChunkAt)
	}
	return &pass1
}

// reclassifyConstrainedThinking is a safety net for format-constrained
// generation that ran with an eager grammar anyway (e.g. flows the double
// request does not cover): the grammar makes the think-close marker
// unreachable, so the parser classifies the entire grammar-shaped output as
// thinking. When constraining was requested and the full completion came back
// as thinking that is itself valid JSON, it is the response.
func reclassifyConstrainedThinking(format json.RawMessage, doneReason, thinking, response string) (string, string) {
	if formatConstrains(format) &&
		response == "" && thinking != "" && doneReason == llm.DoneReasonStop.String() &&
		json.Valid([]byte(thinking)) {
		return "", thinking
	}
	return thinking, response
}

func (s *Server) systemOneLlamaServer(c *gin.Context, m *Model, req decision.Request, body []byte) {
	decisionType := m.metadata.String("decision.type")
	// Old Clef GGUFs have a decision type but use qwen35; llama.cpp now
	// requires the clef architecture and its converted decision head.
	oldClef := decisionType == "clef" && m.metadata.String("general.architecture") == "qwen35"
	if decisionType == "" || oldClef {
		if oldClef || slices.Contains(m.Config.Capabilities, string(model.CapabilityDecision)) {
			c.JSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("'%s' was downloaded in a format that is no longer supported. To re-download, run 'ollama pull %s'", m.ShortName, m.ShortName)})
			return
		}
		c.JSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("model %q is not a llama.cpp decision model", req.Model)})
		return
	}
	if err := decision.ValidateLimits(req, decisionType); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	var raw struct {
		State     json.RawMessage `json:"state"`
		Questions json.RawMessage `json:"questions"`
	}
	if err := json.Unmarshal(body, &raw); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	caps := []model.Capability{model.CapabilityDecision}
	if len(req.Images) > 0 {
		caps = append(caps, model.CapabilityVision)
	}
	r, _, _, err := s.scheduleRunnerForModel(c.Request.Context(), m, caps, nil, req.KeepAlive, nil)
	if err != nil {
		handleScheduleError(c, req.Model, err)
		return
	}
	runner, ok := r.(interface {
		SystemOne(ctx context.Context, state, questions json.RawMessage, images []api.ImageData) (answers, usage json.RawMessage, err error)
	})
	if !ok {
		c.JSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("model %q does not support System One scoring", req.Model)})
		return
	}
	answers, usage, err := runner.SystemOne(c.Request.Context(), raw.State, raw.Questions, req.Images)
	if err != nil {
		s.sched.expireRunnersForRuntimeOOM(m, err)
		status := http.StatusInternalServerError
		var statusErr api.StatusError
		if errors.As(err, &statusErr) {
			status = statusErr.StatusCode
		}
		c.JSON(status, gin.H{"error": err.Error()})
		return
	}
	c.JSON(http.StatusOK, struct {
		Model   string          `json:"model"`
		Answers json.RawMessage `json:"answers"`
		Usage   json.RawMessage `json:"usage"`
	}{req.Model, answers, usage})
}

// SystemOneHandler answers typed questions with probabilities.
func (s *Server) SystemOneHandler(c *gin.Context) {
	// TODO(parthsareen): Check token limits before copying state and schema into
	// each question's prompt. Non-Kev models retain the 64 KiB byte cap until then.
	c.Request.Body = http.MaxBytesReader(c.Writer, c.Request.Body, 32<<20)
	body, err := io.ReadAll(c.Request.Body)
	var req decision.Request
	if err == nil {
		err = json.Unmarshal(body, &req)
	}
	if err != nil {
		var sizeErr *http.MaxBytesError
		if errors.As(err, &sizeErr) {
			c.JSON(http.StatusRequestEntityTooLarge, gin.H{"error": "request body must not exceed 32 MiB"})
			return
		}
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	textOnly := req
	textOnly.Images = nil
	var text bytes.Buffer
	enc := json.NewEncoder(&text)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(textOnly); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	textSize := len(bytes.TrimSpace(text.Bytes()))
	rejectText := func(limit int) {
		c.JSON(http.StatusRequestEntityTooLarge, gin.H{"error": fmt.Sprintf("text and schema must not exceed %d KiB", limit>>10)})
	}
	ref, err := parseAndValidateModelRef(req.Model)
	if err != nil {
		if errors.Is(err, errModelRequired) {
			c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
			return
		}
		writeModelRefParseError(c, err, http.StatusNotFound, fmt.Sprintf("model '%s' not found", req.Model))
		return
	}
	if ref.Source == modelSourceCloud {
		c.JSON(http.StatusBadRequest, gin.H{"error": "System One requires a local decision model"})
		return
	}
	if runner, err := normalizeRunner(req.Runner); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	} else {
		req.Runner = runner
	}
	m, err := s.getExistingModelForRunner(ref.Name.String(), req.Runner)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			c.JSON(http.StatusNotFound, gin.H{"error": fmt.Sprintf("model '%s' not found", req.Model)})
			return
		}
		handleScheduleError(c, req.Model, err)
		return
	}
	textLimit := 64 << 10
	if m.Config.Renderer == "kev" || m.Config.Renderer == "d1" {
		// Kev and d1 share the state across question rows and admit long
		// states, which can exceed the generic decision prompt cap.
		textLimit = 1 << 20
	}
	if textSize > textLimit {
		rejectText(textLimit)
		return
	}
	if m.isGGUF() {
		s.systemOneLlamaServer(c, m, req, body)
		return
	}
	var encoding string
	switch m.Config.Renderer {
	case "tev1", "clef", "strands", "kev", "pplx", "d3", "autotrust-decision", "d1", "nemotron-decision":
		encoding = m.Config.Renderer
	}
	compiled, err := decision.Compile(req, encoding)
	if err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	if encoding == "pplx" {
		if m.System == "" {
			c.JSON(http.StatusBadRequest, gin.H{"error": "Perplexity decision models require their publisher system prompt in the Modelfile"})
			return
		}
		compiled.Request.System = m.System
	}
	caps := []model.Capability{model.CapabilityDecision}
	for _, data := range req.Images {
		media := model.CapabilityVision
		if llm.DetectMediaKind(data) == llm.MediaKindAudio {
			media = model.CapabilityAudio
		}
		if !slices.Contains(caps, media) {
			caps = append(caps, media)
		}
	}
	r, _, _, err := s.scheduleRunnerForModel(c.Request.Context(), m, caps, nil, req.KeepAlive, nil)
	if err != nil {
		handleScheduleError(c, req.Model, err)
		return
	}
	scorer, ok := r.(llm.Scorer)
	if !ok {
		c.JSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("model %q does not support System One scoring; use a local decision model with a scoring-capable runner", req.Model)})
		return
	}
	if err := compiled.Render(func(messages []api.Message) (string, error) {
		if m.System != "" {
			messages = append([]api.Message{{Role: "system", Content: m.System}}, messages...)
		}
		return renderPrompt(m, messages, nil, &api.ThinkValue{Value: false})
	}); err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	}
	compiled.Request.MaxTokens = r.ContextLength()
	result, err := scorer.Score(c.Request.Context(), compiled.Request)
	if err != nil {
		s.sched.expireRunnersForRuntimeOOM(m, err)
		status := http.StatusInternalServerError
		var statusErr api.StatusError
		if errors.As(err, &statusErr) {
			status = statusErr.StatusCode
		}
		c.JSON(status, gin.H{"error": err.Error()})
		return
	}
	response, err := compiled.Answer(req.Model, result)
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	}
	c.JSON(http.StatusOK, response)
}

func (s *Server) EmbedHandler(c *gin.Context) {
	checkpointStart := time.Now()
	var req api.EmbedRequest
	err := c.ShouldBindJSON(&req)
	switch {
	case errors.Is(err, io.EOF):
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "missing request body"})
		return
	case err != nil:
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	modelRef, err := parseAndValidateModelRef(req.Model)
	if err != nil {
		writeModelRefParseError(c, err, http.StatusNotFound, fmt.Sprintf("model '%s' not found", req.Model))
		return
	}

	if modelRef.Source == modelSourceCloud {
		req.Model = modelRef.Base
		req.Runner = ""
		proxyCloudJSONRequest(c, req, cloudErrRemoteInferenceUnavailable)
		return
	}

	if runner, err := normalizeRunner(req.Runner); err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	} else {
		req.Runner = runner
	}

	// embedInput is one item from the input list: its text plus whatever
	// media blobs it carries. Items without media go through the plain
	// text embed path; items with media go through the runner's media-aware
	// embed.
	type embedInput struct {
		text  string
		media [][]byte
	}

	var input []embedInput

	// parseMultimodalItem reads one map-shaped input item. Any of "text",
	// "image", "audio" are accepted (short names, base64-encoded blobs for
	// media); "video" exists in the config but the runner has no video tower
	// yet, so it's a hard error rather than silently ignored.
	parseMultimodalItem := func(m map[string]any) (embedInput, error) {
		var item embedInput
		for key, v := range m {
			str, ok := v.(string)
			if !ok {
				return item, fmt.Errorf("input.%s must be a string", key)
			}
			switch key {
			case "text":
				item.text = str
			case "image", "audio":
				raw, err := base64.StdEncoding.DecodeString(str)
				if err != nil {
					return item, fmt.Errorf("input.%s: %v", key, err)
				}
				item.media = append(item.media, raw)
			case "video":
				return item, fmt.Errorf("input.video not supported")
			default:
				return item, fmt.Errorf("unknown input field %q", key)
			}
		}
		if item.text == "" && len(item.media) == 0 {
			return item, errors.New("input item has no text, image, or audio")
		}
		return item, nil
	}

	switch i := req.Input.(type) {
	case string:
		if i != "" {
			input = append(input, embedInput{text: i})
		}
	case map[string]any:
		item, err := parseMultimodalItem(i)
		if err != nil {
			c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
			return
		}
		input = append(input, item)
	case []any:
		for _, v := range i {
			switch v := v.(type) {
			case string:
				input = append(input, embedInput{text: v})
			case map[string]any:
				item, err := parseMultimodalItem(v)
				if err != nil {
					c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
					return
				}
				input = append(input, item)
			default:
				c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "invalid input type"})
				return
			}
		}
	default:
		if req.Input != nil {
			c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "invalid input type"})
			return
		}
	}

	m, err := s.getExistingModelForRunner(modelRef.Name.String(), req.Runner)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			c.JSON(http.StatusNotFound, gin.H{"error": fmt.Sprintf("model '%s' not found", req.Model)})
			return
		}
		handleScheduleError(c, req.Model, err)
		return
	}

	r, m, opts, err := s.scheduleRunnerForModel(c.Request.Context(), m, []model.Capability{}, req.Options, req.KeepAlive, nil)
	if err != nil {
		handleScheduleError(c, req.Model, err)
		return
	}

	checkpointLoaded := time.Now()

	if len(input) == 0 {
		c.JSON(http.StatusOK, api.EmbedResponse{Model: req.Model, Embeddings: [][]float32{}})
		return
	}

	ctx := c.Request.Context()

	adjustTokenLimit := func(tokens []int, limit int) int {
		if bos := m.metadata.Int("tokenizer.ggml.bos_token_id"); len(tokens) > 0 && tokens[0] != int(bos) && m.metadata.Bool("add_bos_token", true) {
			limit--
		}
		if eos := m.metadata.Int("tokenizer.ggml.eos_token_id"); len(tokens) > 0 && tokens[len(tokens)-1] != int(eos) && m.metadata.Bool("add_eos_token", true) {
			limit--
		}
		return limit
	}

	inputTokensAndContext := func(text string) ([]int, int, error) {
		tokens, err := r.Tokenize(ctx, text)
		if err != nil {
			return nil, 0, err
		}

		// GGUF metadata carries the GGUF context length; safetensors (MLX)
		// models never populate ggufMetadata, so fall back to the manifest
		// config's context_length written by create/ from the HF config.
		ctxLen := int(m.metadata.Int("context_length"))
		if ctxLen == 0 && m.Config.ModelFormat == "safetensors" {
			ctxLen = m.Config.ContextLen
		}
		if opts.NumCtx > 0 {
			ctxLen = min(opts.NumCtx, ctxLen)
		}

		return tokens, adjustTokenLimit(tokens, ctxLen), nil
	}

	truncateInputToLimit := func(text string, limit int) (string, bool, error) {
		tokens, ctxLen, err := inputTokensAndContext(text)
		if err != nil {
			return "", false, err
		}
		if limit > 0 {
			ctxLen = min(ctxLen, adjustTokenLimit(tokens, limit))
		}

		if ctxLen <= 0 {
			return "", false, fmt.Errorf("input after truncation exceeds maximum context length")
		}
		if len(tokens) <= ctxLen {
			return text, false, nil
		}

		truncated, err := r.Detokenize(ctx, tokens[:ctxLen])
		if err != nil {
			return "", false, err
		}
		return truncated, true, nil
	}

	truncateInput := func(text string) (string, bool, error) {
		return truncateInputToLimit(text, 0)
	}

	embedWithRetry := func(item embedInput) ([]float32, int, error) {
		text := item.text
		if req.Truncate != nil && !*req.Truncate {
			tokens, ctxLen, err := inputTokensAndContext(text)
			if err != nil {
				return nil, 0, err
			}
			if ctxLen <= 0 {
				return nil, 0, fmt.Errorf("input after truncation exceeds maximum context length")
			}
			if len(tokens) > ctxLen {
				return nil, 0, api.StatusError{
					StatusCode:   http.StatusBadRequest,
					ErrorMessage: "the input length exceeds the context length",
				}
			}
		} else {
			var err error
			text, _, err = truncateInput(text)
			if err != nil {
				return nil, 0, err
			}
		}

		emb, tokCount, err := r.Embedding(ctx, text, item.media)
		if err == nil {
			return emb, tokCount, nil
		}

		// Only a runner 413 (input over context length) justifies a truncation
		// retry. Everything else — 400 media validation, marker mismatches,
		// malformed payloads — belongs to the caller unchanged.
		var serr api.StatusError
		if !errors.As(err, &serr) || serr.StatusCode != http.StatusRequestEntityTooLarge {
			return nil, 0, err
		}
		if req.Truncate != nil && !*req.Truncate {
			return nil, 0, err
		}

		truncated, ok, terr := truncateInputToLimit(text, opts.NumBatch)
		if terr != nil {
			return nil, 0, terr
		}
		if !ok {
			// Nothing to truncate. For plain text that means the runner
			// rejected input the server-side limit accepted (e.g. a
			// physical-batch clamp), so keep the truncation-family error the
			// API contract encodes. For media items the overflow came from
			// media expansion past the text the truncator sees, so the
			// runner's 413 is the honest error.
			if len(item.media) == 0 {
				return nil, 0, fmt.Errorf("input exceeds maximum context length and cannot be truncated further")
			}
			return nil, 0, err
		}

		return r.Embedding(ctx, truncated, item.media)
	}

	var g errgroup.Group
	embeddings := make([][]float32, len(input))
	var totalTokens uint64
	for i, item := range input {
		g.Go(func() error {
			embedding, tokenCount, err := embedWithRetry(item)
			if err != nil {
				return err
			}
			// TODO: this first normalization should be done by the model
			embedding, err = normalize(embedding)
			if err != nil {
				return err
			}
			if req.Dimensions > 0 {
				if req.Dimensions > len(embedding) {
					return fmt.Errorf("dimensions %d exceeds embedding length %d", req.Dimensions, len(embedding))
				}
				// If the runner declares a trained matryoshka set, restrict to it.
				if ed, ok := r.(interface{ EmbeddingDimensions() []int }); ok {
					if valid := ed.EmbeddingDimensions(); len(valid) > 0 && !slices.Contains(valid, req.Dimensions) {
						return api.StatusError{
							StatusCode:   http.StatusBadRequest,
							ErrorMessage: fmt.Sprintf("dimensions %d not supported by this model; valid values are %v", req.Dimensions, valid),
						}
					}
				}
				if req.Dimensions < len(embedding) {
					embedding, err = normalize(embedding[:req.Dimensions])
					if err != nil {
						return err
					}
				}
			}
			embeddings[i] = embedding
			atomic.AddUint64(&totalTokens, uint64(tokenCount))
			return nil
		})
	}

	if err := g.Wait(); err != nil {
		s.sched.expireRunnersForRuntimeOOM(m, err)
		var serr api.StatusError
		if errors.As(err, &serr) {
			c.AbortWithStatusJSON(serr.StatusCode, gin.H{
				"error": strings.TrimSpace(serr.ErrorMessage),
			})
			return
		}

		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{
			"error": strings.TrimSpace(err.Error()),
		})
		return
	}

	resp := api.EmbedResponse{
		Model:           req.Model,
		Embeddings:      embeddings,
		TotalDuration:   time.Since(checkpointStart),
		LoadDuration:    checkpointLoaded.Sub(checkpointStart),
		PromptEvalCount: int(totalTokens),
	}
	c.JSON(http.StatusOK, resp)
}

func normalize(vec []float32) ([]float32, error) {
	var sum float32
	for _, v := range vec {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return nil, errors.New("embedding contains NaN or Inf values")
		}
		sum += v * v
	}

	norm := float32(1.0 / max(math.Sqrt(float64(sum)), 1e-12))
	for i := range vec {
		vec[i] *= norm
	}
	return vec, nil
}

func (s *Server) EmbeddingsHandler(c *gin.Context) {
	var req api.EmbeddingRequest
	if err := c.ShouldBindJSON(&req); errors.Is(err, io.EOF) {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "missing request body"})
		return
	} else if err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	modelRef, err := parseAndValidateModelRef(req.Model)
	if err != nil {
		writeModelRefParseError(c, err, http.StatusBadRequest, "model is required")
		return
	}

	if modelRef.Source == modelSourceCloud {
		req.Model = modelRef.Base
		req.Runner = ""
		proxyCloudJSONRequest(c, req, cloudErrRemoteInferenceUnavailable)
		return
	}

	if runner, err := normalizeRunner(req.Runner); err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	} else {
		req.Runner = runner
	}

	name := modelRef.Name

	r, m, _, err := s.scheduleRunner(c.Request.Context(), name.String(), req.Runner, []model.Capability{}, req.Options, req.KeepAlive, nil)
	if err != nil {
		handleScheduleError(c, req.Model, err)
		return
	}

	// an empty request loads the model
	if req.Prompt == "" {
		c.JSON(http.StatusOK, api.EmbeddingResponse{Embedding: []float64{}})
		return
	}

	embedding, _, err := r.Embedding(c.Request.Context(), req.Prompt, nil)
	if err != nil {
		s.sched.expireRunnersForRuntimeOOM(m, err)
		c.AbortWithStatusJSON(http.StatusInternalServerError, gin.H{"error": strings.TrimSpace(err.Error())})
		return
	}

	var e []float64
	for _, v := range embedding {
		e = append(e, float64(v))
	}

	resp := api.EmbeddingResponse{
		Embedding: e,
	}
	c.JSON(http.StatusOK, resp)
}

func (s *Server) PullHandler(c *gin.Context) {
	var req api.PullRequest
	err := c.ShouldBindJSON(&req)
	switch {
	case errors.Is(err, io.EOF):
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "missing request body"})
		return
	case err != nil:
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	// TEMP(drifkin): we're temporarily allowing to continue pulling cloud model
	// stub-files until we integrate cloud models into `/api/tags` (in which case
	// this roundabout way of "adding" cloud models won't be needed anymore). So
	// right here normalize any `:cloud` models into the legacy-style suffixes
	// `:<tag>-cloud` and `:cloud`
	modelRef, err := parseNormalizePullModelRef(cmp.Or(req.Model, req.Name))
	if err != nil {
		writeModelRefParseError(c, err, http.StatusBadRequest, errtypes.InvalidModelNameErrMsg)
		return
	}

	name := modelRef.Name

	name, err = getExistingName(name)
	if err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	runner, err := normalizeRunner(req.Runner)
	if err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	ch := make(chan any)
	go func() {
		defer close(ch)
		defer recoverStreamPanic(c.Request.Context(), ch)
		fn := func(r api.ProgressResponse) {
			ch <- r
		}

		regOpts := &registryOptions{
			Insecure: req.Insecure,
		}

		ctx, cancel := context.WithCancel(c.Request.Context())
		defer cancel()

		if err := PullModel(ctx, name.DisplayShortest(), runner, regOpts, fn); err != nil {
			ch <- gin.H{"error": err.Error()}
			return
		}

		if s.modelCaches != nil && s.modelCaches.show != nil {
			s.modelCaches.show.invalidateLocal(name)
		}
	}()

	if req.Stream != nil && !*req.Stream {
		waitForStream(c, ch)
		return
	}

	streamResponse(c, ch)
}

func (s *Server) PushHandler(c *gin.Context) {
	var req api.PushRequest
	err := c.ShouldBindJSON(&req)
	switch {
	case errors.Is(err, io.EOF):
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "missing request body"})
		return
	case err != nil:
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	var mname string
	if req.Model != "" {
		mname = req.Model
	} else if req.Name != "" {
		mname = req.Name
	} else {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "model is required"})
		return
	}

	ch := make(chan any)
	go func() {
		defer close(ch)
		defer recoverStreamPanic(c.Request.Context(), ch)
		fn := func(r api.ProgressResponse) {
			ch <- r
		}

		regOpts := &registryOptions{
			Insecure: req.Insecure,
		}

		ctx, cancel := context.WithCancel(c.Request.Context())
		defer cancel()

		name, err := getExistingName(model.ParseName(mname))
		if err != nil {
			ch <- gin.H{"error": err.Error()}
			return
		}

		if err := PushModel(ctx, name.DisplayShortest(), regOpts, fn); err != nil {
			ch <- gin.H{"error": err.Error()}
		}
	}()

	if req.Stream != nil && !*req.Stream {
		waitForStream(c, ch)
		return
	}

	streamResponse(c, ch)
}

// getExistingModelForRunner first tries the model retained by a loaded runner.
// That model was built from checked manifest bytes; the link check only confirms
// the name still selects its parent digest. Legacy manifests and cache misses
// use a full manifest read and selection below.
func (s *Server) getExistingModelForRunner(name, runner string) (*Model, error) {
	n := model.ParseName(name)
	if s.sched != nil && n.IsValid() && !manifest.IsDigestReferenceName(n) {
		for _, loaded := range s.sched.loadedModelsForName(n, runner) {
			if manifest.NamedManifestPointsToDigest(model.ParseName(loaded.Name), loaded.Digest) {
				return loaded, nil
			}
		}
	}

	m, err := loadExistingModelForRunner(name, runner)
	if err == nil {
		m.runnerSelection = runner
	}
	return m, err
}

// loadExistingModelForRunner uses the manifest parsed while resolving the
// stored spelling of a model.
func loadExistingModelForRunner(name, runner string) (*Model, error) {
	n := model.ParseName(name)
	if !n.IsValid() || manifest.IsDigestReferenceName(n) {
		return GetModelForRunner(name, runner)
	}

	selected, err := manifest.FindNamedManifestForRunner(n, runner)
	if err != nil {
		return nil, err
	}
	return modelFromManifest(selected.Name(), selected)
}

// getExistingName searches the models directory for the longest prefix match of
// the input name and returns the input name with all existing parts replaced
// with each part found. If no parts are found, the input name is returned as
// is.
func getExistingName(n model.Name) (model.Name, error) {
	var zero model.Name
	if manifest.IsDigestReferenceName(n) {
		return n, nil
	}

	// The usual request names an existing model. Avoid decoding every installed
	// manifest just to resolve its spelling; partial matches below are for new names.
	if name, err := manifest.FindName(n); err == nil {
		return name, nil
	} else if !errors.Is(err, os.ErrNotExist) {
		return zero, err
	}

	existing, err := manifest.Manifests(true)
	if err != nil {
		return zero, err
	}
	// Find the single manifest with the longest consecutive
	// case-insensitive prefix match (host -> namespace -> model) and copy
	// only the matching prefix parts from that manifest. The tag is left
	// as-is so that an unrelated manifest with a matching tag cannot
	// influence the casing of a different model's tag (e.g. pulling
	// "myorg/mymodel:q8" when "MyOrg/MyModel:q4" and
	// "OtherOrg/OtherModel:Q8" exist must not produce "MyOrg/MyModel:Q8").
	var best model.Name
	bestLen := 0
	for e := range existing {
		length := 0
		if strings.EqualFold(e.Host, n.Host) {
			length = 1
			if strings.EqualFold(e.Namespace, n.Namespace) {
				length = 2
				if strings.EqualFold(e.Model, n.Model) {
					length = 3
				}
			}
		}
		if length > bestLen {
			bestLen = length
			best = e
		}
	}

	switch bestLen {
	case 3:
		n.Host = best.Host
		n.Namespace = best.Namespace
		n.Model = best.Model
	case 2:
		n.Host = best.Host
		n.Namespace = best.Namespace
	case 1:
		n.Host = best.Host
	}

	return n, nil
}

func (s *Server) DeleteHandler(c *gin.Context) {
	var r api.DeleteRequest
	if err := c.ShouldBindJSON(&r); errors.Is(err, io.EOF) {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "missing request body"})
		return
	} else if err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	modelRef, err := parseDeleteModelRef(cmp.Or(r.Model, r.Name))
	if err != nil {
		switch {
		case errors.Is(err, errConflictingModelSource):
			c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		case errors.Is(err, model.ErrUnqualifiedName):
			c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("name %q is invalid", cmp.Or(r.Model, r.Name))})
		default:
			c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		}
		return
	}

	n, err := getExistingName(modelRef.Name)
	if err != nil {
		c.JSON(http.StatusNotFound, gin.H{"error": fmt.Sprintf("model '%s' not found", cmp.Or(r.Model, r.Name))})
		return
	}

	removed, err := manifest.RemoveNamed(n)
	if err != nil {
		switch {
		case os.IsNotExist(err):
			c.JSON(http.StatusNotFound, gin.H{"error": fmt.Sprintf("model '%s' not found", cmp.Or(r.Model, r.Name))})
		default:
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		}
		return
	}
	removeGGUFMetadata(removed...)
}

func (s *Server) ShowHandler(c *gin.Context) {
	var req api.ShowRequest
	err := c.ShouldBindJSON(&req)
	switch {
	case errors.Is(err, io.EOF):
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "missing request body"})
		return
	case err != nil:
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	if req.Model != "" {
		// noop
	} else if req.Name != "" {
		req.Model = req.Name
	} else {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "model is required"})
		return
	}
	requestedModel := req.Model

	modelRef, err := parseAndValidateModelRef(req.Model)
	if err != nil {
		writeModelRefParseError(c, err, http.StatusBadRequest, err.Error())
		return
	}

	if modelRef.Source == modelSourceCloud {
		req.Model = modelRef.Base
		req.Runner = ""
		req.AllManifests = false
		if modelShowCacheable(req) && s.modelCaches != nil && s.modelCaches.show != nil {
			if disabled, _ := internalcloud.Status(); disabled {
				c.JSON(http.StatusForbidden, gin.H{"error": internalcloud.DisabledError(cloudErrRemoteModelDetailsUnavailable)})
				return
			}

			ctx := context.Background()
			if c.Request != nil {
				ctx = c.Request.Context()
			}
			if resp, ok := s.modelCaches.show.GetCloudSWR(ctx, req); ok {
				c.JSON(http.StatusOK, resp)
				return
			}
		}
		proxyCloudJSONRequest(c, req, cloudErrRemoteModelDetailsUnavailable)
		return
	}

	if req.Runner, err = normalizeRunner(req.Runner); err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	if req.AllManifests && req.Runner != "" {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "runner cannot be used with all_manifests"})
		return
	}

	name := modelRef.Name
	name, err = getExistingName(name)
	if err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	req.Model = name.DisplayShortest()

	var resp *api.ShowResponse
	if req.AllManifests {
		resp, err := GetAllManifestsInfo(req)
		if err != nil {
			writeShowError(c, req.Model, err)
			return
		}

		c.JSON(http.StatusOK, resp)
		return
	}

	if modelShowCacheable(req) && s.modelCaches != nil && s.modelCaches.show != nil {
		resp, err = s.modelCaches.show.GetLocal(req)
	} else {
		resp, err = s.getLocalShowModelInfo(req)
	}
	if err != nil {
		writeShowError(c, req.Model, err)
		return
	}

	if modelRef.Source == modelSourceLocal && resp.RemoteHost != "" {
		c.JSON(http.StatusNotFound, gin.H{"error": fmt.Sprintf("model '%s' not found", modelRef.Original)})
		return
	}

	userAgent := c.Request.UserAgent()
	if strings.HasPrefix(userAgent, copilotChatUserAgentPrefix) {
		if resp.ModelInfo == nil {
			resp.ModelInfo = map[string]any{}
		}
		// Copilot Chat prefers `general.basename`, but this is usually not what
		// users are familiar with, so echo back the requested model name.
		resp.ModelInfo["general.basename"] = requestedModel
	}

	c.JSON(http.StatusOK, resp)
}

// An automatic context may be reduced when the model is loaded. Its target,
// or an allocation made for a different request, is not a usable fixed limit.
func (s *Server) localServingContextLength(m *Model, requestOpts map[string]any) int {
	if m == nil || m.Config.RemoteHost != "" || m.Config.ModelFormat != "gguf" || usesAutomaticNumCtx(m, requestOpts) {
		return 0
	}
	opts, err := s.modelOptions(m, requestOpts)
	maximum := m.metadata.Int("context_length")
	if err != nil || opts.NumCtx < 4 || maximum <= 0 {
		return 0
	}
	numCtx := max(opts.NumCtx, minimumRunnerContextLength(m))
	return int(min(int64(numCtx), maximum))
}

func (s *Server) getLocalShowModelInfo(req api.ShowRequest) (*api.ShowResponse, error) {
	return getModelInfo(req, s.localServingContextLength)
}

func GetModelInfo(req api.ShowRequest) (*api.ShowResponse, error) {
	return getModelInfo(req, nil)
}

func getModelInfo(req api.ShowRequest, servingContextLength func(*Model, map[string]any) int) (*api.ShowResponse, error) {
	runner, err := normalizeRunner(req.Runner)
	if err != nil {
		return nil, api.StatusError{
			StatusCode:   http.StatusBadRequest,
			ErrorMessage: err.Error(),
		}
	}
	req.Runner = runner

	name := model.ParseName(req.Model)
	if !name.IsValid() {
		return nil, model.Unqualified(name)
	}
	name, err = getExistingName(name)
	if err != nil {
		return nil, err
	}

	m, err := GetModelForRunner(name.String(), req.Runner)
	if err != nil {
		return nil, err
	}

	if m.Config.RemoteHost != "" {
		if disabled, _ := internalcloud.Status(); disabled {
			return nil, api.StatusError{
				StatusCode:   http.StatusForbidden,
				ErrorMessage: internalcloud.DisabledError(cloudErrRemoteModelDetailsUnavailable),
			}
		}
	}

	modelDetails := api.ModelDetails{
		ParentModel:       m.ParentModel,
		Format:            m.Config.ModelFormat,
		Family:            m.Config.ModelFamily,
		Families:          m.Config.ModelFamilies,
		ParameterSize:     m.Config.ModelType,
		QuantizationLevel: m.Config.FileType,
		Runner:            m.Runner,
	}

	// For safetensors completion, decision and speech models, populate details from config.json.
	isSafetensorsLLM := m.IsMLX() && (slices.Contains(m.Config.Capabilities, "completion") || slices.Contains(m.Config.Capabilities, "decision") || slices.Contains(m.Config.Capabilities, "speech"))
	if isSafetensorsLLM {
		if info, err := getSafetensorsLLMInfoForRunner(name, req.Runner); err == nil {
			if arch, ok := info["general.architecture"].(string); ok && arch != "" {
				modelDetails.Family = arch
			}
			if paramCount, ok := info["general.parameter_count"].(int64); ok && paramCount > 0 {
				modelDetails.ParameterSize = format.HumanNumber(uint64(paramCount))
			}
		}
		// Older manifests may not have file_type populated for safetensors models.
		if modelDetails.QuantizationLevel == "" {
			if dtype, err := getSafetensorsDtypeForRunner(name, req.Runner); err == nil && dtype != "" {
				modelDetails.QuantizationLevel = dtype
			}
		}
	}

	if req.System != "" {
		m.System = req.System
	}

	msgs := make([]api.Message, len(m.Messages))
	for i, msg := range m.Messages {
		msgs[i] = api.Message{Role: msg.Role, Content: msg.Content}
	}

	mf, err := manifest.ParseNamedManifestForRunner(name, req.Runner)
	if err != nil {
		return nil, err
	}

	resp := &api.ShowResponse{
		License:      strings.Join(m.License, "\n"),
		Licenses:     m.License,
		System:       m.System,
		Template:     m.Template.String(),
		Details:      modelDetails,
		Messages:     msgs,
		Capabilities: m.publicCapabilities(),
		ModifiedAt:   mf.FileInfo().ModTime(),
		Requires:     m.Config.Requires,
		// Several integrations crash on a nil/omitempty+empty ModelInfo, so by
		// default we return an empty map.
		ModelInfo: make(map[string]any),
	}
	if servingContextLength != nil {
		resp.ServingContextLength = servingContextLength(m, req.Options)
	}
	resp.Renderer = resolveRendererName(m)
	resp.Parser = m.Config.Parser
	resp.TemplateSource = m.templateSource()
	if !slices.Contains(resp.Capabilities, model.CapabilityDecision) {
		resp.Thinking = m.Thinking()
	}
	if slices.Contains(resp.Capabilities, model.CapabilitySpeech) {
		resp.Voices = append(speechVoices(mf), m.Config.Voices...)
		if len(resp.Voices) == 0 {
			resp.Voices = ggufSpeechVoices(m)
		}
	}

	if summaries, err := manifestSummariesForShow(name, mf.SelectedDigest()); err != nil {
		return nil, err
	} else {
		resp.Manifests = summaries
	}

	if m.Config.RemoteHost != "" {
		resp.RemoteHost = m.Config.RemoteHost
		resp.RemoteModel = m.Config.RemoteModel

		if m.Config.ModelFamily != "" {
			resp.ModelInfo = make(map[string]any)
			resp.ModelInfo["general.architecture"] = m.Config.ModelFamily

			if m.Config.BaseName != "" {
				resp.ModelInfo["general.basename"] = m.Config.BaseName
			}

			if m.Config.ContextLen > 0 {
				resp.ModelInfo[fmt.Sprintf("%s.context_length", m.Config.ModelFamily)] = m.Config.ContextLen
			}

			if m.Config.EmbedLen > 0 {
				resp.ModelInfo[fmt.Sprintf("%s.embedding_length", m.Config.ModelFamily)] = m.Config.EmbedLen
			}
		}
	}

	var params []string
	cs := 30
	for k, v := range m.Options {
		switch val := v.(type) {
		case []any:
			for _, nv := range val {
				params = append(params, fmt.Sprintf("%-*s %#v", cs, k, nv))
			}
		default:
			params = append(params, fmt.Sprintf("%-*s %#v", cs, k, v))
		}
	}
	resp.Parameters = strings.Join(params, "\n")

	if len(req.Options) > 0 {
		if m.Options == nil {
			m.Options = make(map[string]any)
		}
		for k, v := range req.Options {
			m.Options[k] = v
		}
	}

	var sb strings.Builder
	fmt.Fprintln(&sb, "# Modelfile generated by \"ollama show\"")
	modelfile := m.String()
	if m.IsMLX() {
		fmt.Fprintf(&sb, "FROM %s\n", m.ShortName)
		if _, rest, ok := strings.Cut(modelfile, "\n"); ok {
			fmt.Fprint(&sb, rest)
		}
	} else {
		fmt.Fprintln(&sb, "# To build a new Modelfile based on this, replace FROM with:")
		fmt.Fprintf(&sb, "# FROM %s\n\n", m.ShortName)
		fmt.Fprint(&sb, modelfile)
	}
	resp.Modelfile = sb.String()

	// skip loading tensor information if this is a remote model
	if m.Config.RemoteHost != "" && m.Config.RemoteModel != "" {
		return resp, nil
	}

	// For safetensors completion and decision models, populate ModelInfo from config.json.
	if isSafetensorsLLM {
		if info, err := getSafetensorsLLMInfoForRunner(name, req.Runner); err == nil {
			// Lengths create recorded in the manifest take precedence over what
			// the shared config.json reading finds.
			if arch, ok := info["general.architecture"].(string); ok && arch != "" {
				if m.Config.ContextLen > 0 {
					info[arch+".context_length"] = m.Config.ContextLen
				}
				if m.Config.EmbedLen > 0 {
					info[arch+".embedding_length"] = m.Config.EmbedLen
				}
			}
			resp.ModelInfo = info
		}
		// Populate tensor info if verbose
		if req.Verbose {
			if tensors, err := getTensorInfoFromManifest(mf, modelDetails.Family); err == nil {
				resp.Tensors = tensors
			}
		}
		return resp, nil
	}

	// Image generation models are stored as safetensors tensor layers with no
	// GGUF model layer to introspect; return what we have (incl. the "image"
	// capability) rather than failing to load a non-existent model file.
	if slices.Contains(m.Capabilities(), model.CapabilityImage) {
		// Populate tensor info if verbose
		if req.Verbose {
			if tensors, err := getSafetensorsTensorInfoForRunner(name, req.Runner); err == nil {
				resp.Tensors = tensors
			}
		}
		return resp, nil
	}

	// Safetensors embedding models (e.g. Gemma4Embedding) likewise have no
	// GGUF model layer to introspect; withoutCompletion=false and the image
	// fallback above don't cover them, so mirror that branch rather than
	// falling through to a GGUF read that returns os.ErrNotExist on an empty
	// path list.
	if m.Config.ModelFormat == "safetensors" && slices.Contains(m.Capabilities(), model.CapabilityEmbedding) {
		if info, err := getSafetensorsLLMInfoForRunner(name, req.Runner); err == nil {
			resp.ModelInfo = info
		}
		if req.Verbose {
			if tensors, err := getSafetensorsTensorInfoForRunner(name, req.Runner); err == nil {
				resp.Tensors = tensors
			}
		}
		return resp, nil
	}

	kvData, tensors, err := getModelData(m.modelPaths(), req.Verbose)
	if err != nil {
		return nil, err
	}

	resp.Template = selectedModelTemplate(m, kvData)
	if isUnknownQuantization(resp.Details.QuantizationLevel) {
		if value := kvData.FileType().String(); !isUnknownQuantization(value) {
			resp.Details.QuantizationLevel = value
		}
	}

	modelInfo := jsonSafeValues(kvData)
	delete(modelInfo, "general.name")
	delete(modelInfo, "tokenizer.chat_template")
	resp.ModelInfo = modelInfo

	if req.Verbose {
		tensorItems := tensors.Items()
		resp.Tensors = make([]api.Tensor, 0, len(tensorItems))
		for _, tensor := range tensorItems {
			tensorType := tensor.Type.String()
			if tensorType != "unknown" {
				tensorType = strings.ToUpper(tensorType)
			}
			resp.Tensors = append(resp.Tensors, api.Tensor{Name: tensor.Name, Type: tensorType, Shape: tensor.Shape})
		}
	}

	if len(m.ProjectorPaths) > 0 {
		projectorData, _, err := getModelData(m.ProjectorPaths[:1], req.Verbose)
		if err != nil {
			return nil, err
		}
		projectorInfo := jsonSafeValues(projectorData)
		resp.ProjectorInfo = projectorInfo
	}

	return resp, nil
}

func getModelData(paths []string, verbose bool) (*gguf.Metadata, gguf.Tensors, error) {
	if len(paths) == 0 {
		return nil, gguf.Tensors{}, os.ErrNotExist
	}

	maxArraySize := 0
	if verbose {
		maxArraySize = -1
	}
	data, err := llm.LoadModel(paths[0], maxArraySize, paths[1:]...)
	if err != nil {
		return nil, gguf.Tensors{}, err
	}

	return data.KV(), data.Tensors(), nil
}

func selectedModelTemplate(m *Model, kv *gguf.Metadata) string {
	if m.HasChatTemplate && chatModeForModel(m) == chatExecutionModeNative {
		if chatTemplate := kv.ChatTemplate(); chatTemplate != "" {
			return chatTemplate
		}
	}
	return m.Template.String()
}

func (s *Server) ListHandler(c *gin.Context) {
	models, err := listModels(c.Request.Context())
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	}

	c.JSON(http.StatusOK, api.ListResponse{Models: models})
}

func (s *Server) CopyHandler(c *gin.Context) {
	var r api.CopyRequest
	if err := c.ShouldBindJSON(&r); errors.Is(err, io.EOF) {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "missing request body"})
		return
	} else if err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	srcRef, err := parseAndValidateModelRef(r.Source)
	if err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("source %q is invalid", r.Source)})
		return
	}
	if srcRef.Source == modelSourceCloud {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("source %q is invalid", r.Source)})
		return
	}
	src := srcRef.Name
	src, err = getExistingName(src)
	if err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	dst := model.ParseName(r.Destination)
	if !dst.IsValid() {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("destination %q is invalid", r.Destination)})
		return
	}
	dst, err = getExistingName(dst)
	if err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	warning, err := CopyModel(src, dst)
	switch {
	case errors.Is(err, os.ErrNotExist):
		c.JSON(http.StatusNotFound, gin.H{"error": fmt.Sprintf("model %q not found", r.Source)})
	case errors.Is(err, manifest.ErrNoCompatibleManifest):
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
	case err != nil:
		c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
	default:
		c.JSON(http.StatusOK, api.ProgressResponse{Status: cmp.Or(warning, "success")})
	}
}

func (s *Server) HeadBlobHandler(c *gin.Context) {
	path, err := manifest.BlobsPath(c.Param("digest"))
	if err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	if _, err := os.Stat(path); errors.Is(err, os.ErrNotExist) {
		c.AbortWithStatusJSON(http.StatusNotFound, gin.H{"error": fmt.Sprintf("blob %q not found", c.Param("digest"))})
		return
	} else if err != nil {
		c.AbortWithStatusJSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	}

	c.Status(http.StatusOK)
}

func (s *Server) CreateBlobHandler(c *gin.Context) {
	path, err := manifest.BlobsPath(c.Param("digest"))
	if err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	_, err = os.Stat(path)
	switch {
	case errors.Is(err, os.ErrNotExist):
		// noop
	case err != nil:
		c.AbortWithStatusJSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	default:
		c.Status(http.StatusOK)
		return
	}

	layer, err := manifest.NewLayer(c.Request.Body, "")
	if err != nil {
		c.AbortWithStatusJSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	}

	if layer.Digest != c.Param("digest") {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("digest mismatch, expected %q, got %q", c.Param("digest"), layer.Digest)})
		return
	}

	c.Status(http.StatusCreated)
}

func isLocalIP(ip netip.Addr) bool {
	if interfaces, err := net.Interfaces(); err == nil {
		for _, iface := range interfaces {
			addrs, err := iface.Addrs()
			if err != nil {
				continue
			}

			for _, a := range addrs {
				if parsed, _, err := net.ParseCIDR(a.String()); err == nil {
					if parsed.String() == ip.String() {
						return true
					}
				}
			}
		}
	}

	return false
}

func allowedHost(host string) bool {
	host = strings.ToLower(host)

	if host == "" || host == "localhost" {
		return true
	}

	if hostname, err := os.Hostname(); err == nil && host == strings.ToLower(hostname) {
		return true
	}

	tlds := []string{
		"localhost",
		"local",
		"internal",
	}

	// check if the host is a local TLD
	for _, tld := range tlds {
		if strings.HasSuffix(host, "."+tld) {
			return true
		}
	}

	return false
}

func allowedHostsMiddleware(addr net.Addr) gin.HandlerFunc {
	return func(c *gin.Context) {
		if addr == nil {
			c.Next()
			return
		}

		if addr, err := netip.ParseAddrPort(addr.String()); err == nil && !addr.Addr().IsLoopback() {
			c.Next()
			return
		}

		host, _, err := net.SplitHostPort(c.Request.Host)
		if err != nil {
			host = c.Request.Host
		}

		if addr, err := netip.ParseAddr(host); err == nil {
			if addr.IsLoopback() || addr.IsPrivate() || addr.IsUnspecified() || isLocalIP(addr) {
				c.Next()
				return
			}
		}

		if allowedHost(host) {
			if c.Request.Method == http.MethodOptions {
				c.AbortWithStatus(http.StatusNoContent)
				return
			}

			c.Next()
			return
		}

		c.AbortWithStatus(http.StatusForbidden)
	}
}

func (s *Server) GenerateRoutes() (http.Handler, error) {
	codexDesktopProxy, err := newCodexDesktopProxy()
	if err != nil {
		return nil, err
	}

	corsConfig := cors.DefaultConfig()
	corsConfig.AllowWildcard = true
	corsConfig.AllowBrowserExtensions = true
	corsConfig.AllowHeaders = []string{
		"Authorization",
		"Content-Type",
		"User-Agent",
		"Accept",
		"X-Requested-With",

		// OpenAI compatibility headers
		"OpenAI-Beta",
		"x-stainless-arch",
		"x-stainless-async",
		"x-stainless-custom-poll-interval",
		"x-stainless-helper-method",
		"x-stainless-lang",
		"x-stainless-os",
		"x-stainless-package-version",
		"x-stainless-poll-helper",
		"x-stainless-retry-count",
		"x-stainless-runtime",
		"x-stainless-runtime-version",
		"x-stainless-timeout",
	}
	corsConfig.AllowOrigins = envconfig.AllowedOrigins()

	r := gin.New()
	r.HandleMethodNotAllowed = true
	r.Use(
		// Abort after Logger finishes and outside Recovery so net/http sees ErrAbortHandler.
		abortInterruptedCloudResponse,
		gin.Logger(),
		gin.Recovery(),
		cors.New(corsConfig),
		allowedHostsMiddleware(s.addr),
	)

	// General
	r.HEAD("/", func(c *gin.Context) { c.String(http.StatusOK, "Ollama is running") })
	r.GET("/", func(c *gin.Context) { c.String(http.StatusOK, "Ollama is running") })
	r.HEAD("/api/version", func(c *gin.Context) { c.JSON(http.StatusOK, gin.H{"version": version.Version}) })
	r.GET("/api/version", func(c *gin.Context) { c.JSON(http.StatusOK, gin.H{"version": version.Version}) })
	r.GET("/api/status", s.StatusHandler)
	// Codex uses this existing Ollama listener for both native and Ollama
	// models. The proxy selects the upstream per request.
	r.Any(proxy.CodexDesktopPathPrefix+"/*path", gin.WrapH(codexDesktopProxy))

	// Local model cache management (new implementation is at end of function)
	r.POST("/api/pull", s.PullHandler)
	r.POST("/api/push", s.PushHandler)
	r.HEAD("/api/tags", s.ListHandler)
	r.GET("/api/tags", s.ListHandler)
	r.POST("/api/show", s.ShowHandler)
	r.DELETE("/api/delete", s.DeleteHandler)

	r.POST("/api/me", s.WhoamiHandler)
	r.GET("/api/balance", s.BalanceHandler)
	r.GET("/api/usage", s.UsageHandler)

	r.POST("/api/signout", s.SignoutHandler)
	// deprecated
	r.DELETE("/api/user/keys/:encodedKey", s.SignoutHandler)

	// Create
	r.POST("/api/create", s.CreateHandler)
	r.POST("/api/blobs/:digest", s.CreateBlobHandler)
	r.HEAD("/api/blobs/:digest", s.HeadBlobHandler)
	r.POST("/api/copy", s.CopyHandler)
	r.POST("/api/experimental/web_search", s.WebSearchExperimentalHandler)
	r.POST("/api/experimental/web_fetch", s.WebFetchExperimentalHandler)
	r.GET("/api/experimental/model-recommendations", s.ModelRecommendationsExperimentalHandler)

	// Inference
	r.GET("/api/ps", s.PsHandler)
	r.POST("/api/generate", s.withInferenceRequestLogging("/api/generate", s.GenerateHandler)...)
	r.POST("/api/chat", s.withInferenceRequestLogging("/api/chat", s.ChatHandler)...)
	r.POST("/api/embed", s.EmbedHandler)
	r.POST("/api/embeddings", s.EmbeddingsHandler)
	r.POST("/v1/systemone", cloudPassthroughMiddleware(cloudErrRemoteInferenceUnavailable), s.SystemOneHandler)

	// Inference (OpenAI compatibility)
	// TODO(cloud-stage-a): apply Modelfile overlay deltas for local models with cloud
	// parents on v1 request families while preserving this explicit :cloud passthrough.
	r.POST("/v1/chat/completions", s.withInferenceRequestLogging("/v1/chat/completions", cloudPassthroughMiddleware(cloudErrRemoteInferenceUnavailable), middleware.ChatMiddleware(lookupThinking), s.ChatHandler)...)
	r.POST("/v1/completions", s.withInferenceRequestLogging("/v1/completions", cloudPassthroughMiddleware(cloudErrRemoteInferenceUnavailable), middleware.CompletionsMiddleware(), s.GenerateHandler)...)
	r.POST("/v1/embeddings", cloudPassthroughMiddleware(cloudErrRemoteInferenceUnavailable), middleware.EmbeddingsMiddleware(), s.EmbedHandler)
	r.GET("/v1/models", middleware.ListMiddleware(), s.ListHandler)
	r.GET("/v1/models/:model", cloudModelPathPassthroughMiddleware(cloudErrRemoteModelDetailsUnavailable), middleware.RetrieveMiddleware(), s.ShowHandler)
	r.POST("/v1/responses", s.withInferenceRequestLogging("/v1/responses", s.responsesCompactionMiddleware(), cloudPassthroughMiddleware(cloudErrRemoteInferenceUnavailable), middleware.ResponsesMiddleware(lookupThinking), s.ChatHandler)...)
	r.POST("/v1/responses/compact", s.ResponsesCompactHandler)
	// OpenAI-compatible audio endpoints
	r.POST("/v1/audio/transcriptions", s.TranscriptionHandler)
	r.POST("/v1/audio/translations", s.TranslationHandler)
	r.POST("/v1/audio/speech", s.SpeechHandler)

	// Inference (Anthropic compatibility)
	r.POST("/v1/messages", s.withInferenceRequestLogging("/v1/messages", cloudPassthroughMiddleware(cloudErrRemoteInferenceUnavailable), middleware.AnthropicMessagesMiddleware(lookupThinking), s.ChatHandler)...)

	return r, nil
}

func (s *Server) ModelRecommendationsExperimentalHandler(c *gin.Context) {
	recs := defaultModelRecommendations
	source := "default"
	if s.modelCaches != nil && s.modelCaches.recommendations != nil {
		ctx := context.Background()
		if c.Request != nil {
			ctx = c.Request.Context()
		}
		recs = s.modelCaches.recommendations.GetSWR(ctx)
		source = "cache"
	}

	slog.Debug("serving model recommendations", "recommendation_source", source, "count", len(recs))
	c.JSON(http.StatusOK, api.ModelRecommendationsResponse{
		Recommendations: recs,
	})
}

func Serve(ln net.Listener) error {
	slog.SetDefault(logutil.NewLogger(os.Stderr, envconfig.LogLevel()))
	slog.Info("server config", "env", envconfig.Values())
	cloudDisabled, _ := internalcloud.Status()
	slog.Info(fmt.Sprintf("Ollama cloud disabled: %t", cloudDisabled))

	blobsDir, err := manifest.BlobsPath("")
	if err != nil {
		return err
	}
	if err := llm.PruneSplitModelDirs(blobsDir, time.Now().Add(-layerPruneGracePeriod)); err != nil {
		return err
	}
	if err := fixBlobs(blobsDir); err != nil {
		return err
	}

	if !envconfig.NoPrune() {
		if _, err := manifest.Manifests(false); err != nil {
			slog.Warn("corrupt manifests detected, skipping prune operation.  Re-pull or delete to clear", "error", err)
		} else {
			// clean up unused layers and manifests
			if err := PruneLayers(); err != nil {
				return err
			}

			for _, rootFn := range []func() (string, error){manifest.Path, manifest.V2Path} {
				manifestsPath, err := rootFn()
				if err != nil {
					return err
				}

				if err := manifest.PruneDirectory(manifestsPath); err != nil && !os.IsNotExist(err) {
					return err
				}
			}
		}
	}

	s := &Server{addr: ln.Addr()}
	s.modelCaches = newModelCaches(s.getLocalShowModelInfo)
	if err := s.initRequestLogging(); err != nil {
		return err
	}

	if useClient2 {
		slog.Warn("OLLAMA_EXPERIMENT=client2 is no longer available. Please remove this environment.")
	}

	h, err := s.GenerateRoutes()
	if err != nil {
		return err
	}

	http.Handle("/", h)

	ctx, done := context.WithCancel(context.Background())
	schedCtx, schedDone := context.WithCancel(ctx)
	sched := InitScheduler(schedCtx)
	s.sched = sched
	s.modelCaches.Start(ctx)

	slog.Info(fmt.Sprintf("Listening on %s (version %s)", ln.Addr(), version.Version))
	srvr := &http.Server{
		// Use http.DefaultServeMux so we get net/http/pprof for
		// free.
		//
		// TODO(bmizerany): Decide if we want to make this
		// configurable so it is not exposed by default, or allow
		// users to bind it to a different port. This was a quick
		// and easy way to get pprof, but it may not be the best
		// way.
		Handler: nil,
	}

	// listen for a ctrl+c and stop any loaded llm
	signals := make(chan os.Signal, 1)
	signal.Notify(signals, syscall.SIGINT, syscall.SIGTERM)
	go func() {
		<-signals
		srvr.Close()
		schedDone()
		sched.unloadAllRunners()
		done()
	}()

	if !envconfig.NoPrune() {
		if err := mlxrunner.PruneCache(schedCtx); err != nil {
			slog.Warn("KV cache cleanup deferred", "error", err)
		}
	}

	s.sched.Run(schedCtx)

	// register the experimental webp decoder
	// so webp images can be used in multimodal inputs
	image.RegisterFormat("webp", "RIFF????WEBP", webp.Decode, webp.DecodeConfig)

	// At startup we retrieve GPU information so we can get log messages before loading a model
	// This will log warnings to the log in case we have problems with detected GPUs
	gpus := discover.GPUDevices(ctx, nil)
	discover.LogDetails(gpus)

	var totalVRAM uint64
	for _, gpu := range gpus {
		totalVRAM += gpu.TotalMemory - envconfig.GpuOverhead()
	}

	// Set default context based on VRAM tier
	// Use slightly lower thresholds (47/23 GiB vs. 48/24 GiB) to account for small differences in the exact value
	switch {
	case totalVRAM >= 47*format.GibiByte:
		s.defaultNumCtx = 262144
	case totalVRAM >= 23*format.GibiByte:
		s.defaultNumCtx = 32768
	default:
		s.defaultNumCtx = 4096
	}
	slog.Info("vram-based default context", "total_vram", format.HumanBytes2(totalVRAM), "default_num_ctx", s.defaultNumCtx)

	err = srvr.Serve(ln)
	// If server is closed from the signal handler, wait for the ctx to be done
	// otherwise error out quickly
	if !errors.Is(err, http.ErrServerClosed) {
		return err
	}
	<-ctx.Done()
	return nil
}

func waitForStream(c *gin.Context, ch chan any) {
	c.Header("Content-Type", "application/json")
	var latest api.ProgressResponse
	for resp := range ch {
		switch r := resp.(type) {
		case api.ProgressResponse:
			latest = r
		case gin.H:
			status, ok := r["status"].(int)
			if !ok {
				status = http.StatusInternalServerError
			}
			errorMsg, ok := r["error"].(string)
			if !ok {
				errorMsg = "unknown error"
			}
			c.JSON(status, gin.H{"error": errorMsg})
			return
		default:
			c.JSON(http.StatusInternalServerError, gin.H{"error": "unknown message type"})
			return
		}
	}

	c.JSON(http.StatusOK, latest)
}

func streamResponse(c *gin.Context, ch chan any) {
	c.Header("Content-Type", "application/x-ndjson")
	c.Stream(func(w io.Writer) bool {
		val, ok := <-ch
		if !ok {
			return false
		}

		// errors are provided as a gin.H with an "error" field and
		// an optional "status" field.  For errors that are streamed
		// before any content, we need to set the status code and
		// content type for the error.
		if h, ok := val.(gin.H); ok {
			if e, ok := h["error"].(string); ok {
				status, ok := h["status"].(int)
				if !ok {
					status = http.StatusInternalServerError
				}

				if !c.Writer.Written() {
					c.Header("Content-Type", "application/json")
					c.JSON(status, gin.H{"error": e})
				} else {
					if err := json.NewEncoder(c.Writer).Encode(gin.H{"error": e}); err != nil {
						slog.Error("streamResponse failed to encode json error", "error", err)
					}
				}

				return false
			}
		}

		bts, err := json.Marshal(val)
		if err != nil {
			slog.Info("streamResponse: json.Marshal failed", "error", err)
			return false
		}

		// Delineate chunks with new-line delimiter
		bts = append(bts, '\n')
		if _, err := w.Write(bts); err != nil {
			slog.Info("streamResponse: w.Write failed", "error", err)
			return false
		}

		return true
	})
}

func (s *Server) StatusHandler(c *gin.Context) {
	disabled, source := internalcloud.Status()
	c.JSON(http.StatusOK, api.StatusResponse{
		Cloud: api.CloudStatus{
			Disabled: disabled,
			Source:   source,
		},
	})
}

func (s *Server) BalanceHandler(c *gin.Context) {
	c.Header("Cache-Control", "private, no-store")
	// Use the account signed into this server, regardless of caller credentials.
	c.Request.Header.Del("Authorization")
	proxyCloudRequest(c, nil, cloudErrBalanceUnavailable)
}

func (s *Server) UsageHandler(c *gin.Context) {
	c.Header("Cache-Control", "private, no-store")
	// Use the account signed into this server, regardless of caller credentials.
	c.Request.Header.Del("Authorization")
	proxyCloudRequest(c, nil, cloudErrUsageUnavailable)
}

func (s *Server) WebSearchExperimentalHandler(c *gin.Context) {
	s.webExperimentalProxyHandler(c, "/api/web_search", cloudErrWebSearchUnavailable)
}

func (s *Server) WebFetchExperimentalHandler(c *gin.Context) {
	s.webExperimentalProxyHandler(c, "/api/web_fetch", cloudErrWebFetchUnavailable)
}

func (s *Server) webExperimentalProxyHandler(c *gin.Context, proxyPath, disabledOperation string) {
	// This endpoint is authenticated by the server's cloud signature. A client
	// may have supplied an unrelated provider credential (for example, Codex's
	// Responses API key); it must not be sent to the web-search service.
	c.Request.Header.Del("Authorization")

	body, err := readRequestBody(c.Request)
	if err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	if len(bytes.TrimSpace(body)) == 0 {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "missing request body"})
		return
	}

	proxyCloudRequestWithPath(c, body, proxyPath, disabledOperation)
}

func (s *Server) WhoamiHandler(c *gin.Context) {
	// todo allow other hosts
	u, err := url.Parse("https://ollama.com")
	if err != nil {
		slog.Error(err.Error())
		c.JSON(http.StatusInternalServerError, gin.H{"error": "URL parse error"})
		return
	}

	client := api.NewClient(u, http.DefaultClient)
	user, err := client.Whoami(c)
	if err != nil {
		var authErr api.AuthorizationError
		if errors.As(err, &authErr) && authErr.StatusCode == http.StatusUnauthorized {
			// Preserve an actionable sign-in response for launch; other failures
			// below mean account or plan verification is temporarily unavailable.
			sURL := authErr.SigninURL
			if sURL == "" {
				var sErr error
				sURL, sErr = signinURL()
				if sErr != nil {
					slog.Error(sErr.Error())
					c.JSON(http.StatusInternalServerError, gin.H{"error": "error getting authorization details"})
					return
				}
			}
			c.JSON(http.StatusUnauthorized, gin.H{"error": "unauthorized", "signin_url": sURL})
			return
		}

		slog.Error(err.Error())
		c.JSON(http.StatusServiceUnavailable, gin.H{"error": "account unavailable"})
		return
	}

	if user == nil || user.Name == "" {
		sURL, sErr := signinURL()
		if sErr != nil {
			slog.Error(sErr.Error())
			c.JSON(http.StatusInternalServerError, gin.H{"error": "error getting authorization details"})
			return
		}

		c.JSON(http.StatusUnauthorized, gin.H{"error": "unauthorized", "signin_url": sURL})
		return
	}

	if strings.TrimSpace(user.Plan) == "" {
		slog.Warn("account plan was not set; defaulting to free")
		user.Plan = "free"
	}
	c.JSON(http.StatusOK, user)
}

func (s *Server) SignoutHandler(c *gin.Context) {
	pubKey, err := auth.GetPublicKey()
	if err != nil {
		slog.Error("couldn't get public key", "error", err)
		c.JSON(http.StatusInternalServerError, gin.H{"error": "there was an error signing out"})
		return
	}

	encKey := base64.RawURLEncoding.EncodeToString([]byte(pubKey))

	// todo allow other hosts
	u, err := url.Parse("https://ollama.com")
	if err != nil {
		slog.Error(err.Error())
		c.JSON(http.StatusInternalServerError, gin.H{"error": "URL parse error"})
		return
	}

	client := api.NewClient(u, http.DefaultClient)
	err = client.Disconnect(c, encKey)
	if err != nil {
		var authError api.AuthorizationError
		if errors.As(err, &authError) {
			c.JSON(http.StatusUnauthorized, gin.H{"error": "you are not currently signed in"})
			return
		}
		c.JSON(http.StatusInternalServerError, gin.H{"error": "there was an error signing out"})
		return
	}

	c.JSON(http.StatusOK, nil)
}

func (s *Server) PsHandler(c *gin.Context) {
	models := []api.ProcessModelResponse{}

	for _, v := range s.sched.loadedModels() {
		m := v.model
		displayName := model.ParseName(m.ShortName).DisplayShortest()
		digest := m.ManifestDigest
		if digest == "" {
			digest = m.Digest
		}
		runner := v.runner
		if runner == "" {
			runner = m.Runner
		}
		if runner == "" {
			// Legacy manifests predate runner metadata; report the default
			// the scheduler applies for the config's weight format.
			runner, _ = manifest.MetadataForConfig(m.Config)
		}
		if normalized, err := normalizeRunner(runner); err == nil && normalized != "" {
			runner = normalized
		}
		modelDetails := api.ModelDetails{
			Format:            m.Config.ModelFormat,
			Family:            m.Config.ModelFamily,
			Families:          m.Config.ModelFamilies,
			ParameterSize:     m.Config.ModelType,
			QuantizationLevel: m.Config.FileType,
		}

		contextLength := v.contextLength
		if slices.Contains(m.Config.Capabilities, "speech") && !slices.Contains(m.Config.Capabilities, "completion") {
			// Speech-only models have no text context.
			contextLength = 0
		}

		mr := api.ProcessModelResponse{
			Model:         displayName,
			Name:          displayName,
			Size:          v.size,
			SizeVRAM:      v.sizeVRAM,
			Digest:        digest,
			Details:       modelDetails,
			ExpiresAt:     v.expiresAt,
			ContextLength: contextLength,
			Runner:        runner,
		}

		models = append(models, mr)
	}

	slices.SortStableFunc(models, func(i, j api.ProcessModelResponse) int {
		// longest duration remaining listed first
		return cmp.Compare(j.ExpiresAt.Unix(), i.ExpiresAt.Unix())
	})

	c.JSON(http.StatusOK, api.ProcessResponse{Models: models})
}

func toolCallId() string {
	const letterBytes = "abcdefghijklmnopqrstuvwxyz0123456789"
	b := make([]byte, 8)
	for i := range b {
		b[i] = letterBytes[rand.Intn(len(letterBytes))]
	}
	return "call_" + strings.ToLower(string(b))
}

func preservedTokensForCompletion(builtinParser parsers.Parser) []string {
	if builtinParser != nil {
		return builtinParser.PreservedTokens()
	}
	return nil
}

func toolCallTagForCompletion(toolParser *tools.Parser) string {
	if toolParser == nil {
		return ""
	}
	return toolParser.Tag()
}

// thinkingCloseForRequest is the closings one completion call carries. Single
// pass always sends the parser's. Two-pass sends none while it defers the
// format past the thinking itself, but with thinking off (forceImmediate) it
// has nothing to defer and runs the single pass's call, so it sends them too.
// That is what keeps a format off a header the response writes before its
// content in both modes: with thinking off a glimmer response still opens
// " to=user<|message|>" (often after a to=self message), and a format bound
// from the first token returned `{...}<|eot|>` under OLLAMA_FORMAT_TWO_PASS=1.
// Every other parser returns no closings with thinking off, so for them this
// changes nothing.
func thinkingCloseForRequest(twoPass, forceImmediate bool, builtinParser parsers.Parser, thinkTagParser *thinkingparser.Parser) []string {
	if twoPass && !forceImmediate {
		return nil
	}
	return thinkingCloseForCompletion(builtinParser, thinkTagParser)
}

// formatContinuationHeader is what two-pass appends to pass two's prompt
// before it binds the format from the first token. A model whose answer opens
// with a header the format cannot express needs that header in the prompt:
//   - harmony: the re-rendered thinking cannot say whether the model continues
//     thinking or answers, so the prompt closes it and opens the final channel.
//   - glimmer: the prompt ends at "<|start|>assistant" (as every glimmer prompt
//     does) and the answer opens with " to=user<|message|>". Without it pass two
//     wrote JSON where the recipient goes: muse-glimmer:30b-mxfp8 echoed the
//     prompt as {"user": "You are a ..."} in 6 of 14 vision-suite cases.
//
// Every other model's re-rendered prompt already ends where the answer starts.
func formatContinuationHeader(m *Model, builtinParser parsers.Parser) string {
	if shouldUseHarmony(m) || (builtinParser != nil && m.Config.Parser == "harmony") {
		return "<|end|><|start|>assistant<|channel|>final<|message|>"
	}
	if _, ok := builtinParser.(*parsers.GlimmerParser); ok {
		return " to=user<|message|>"
	}
	return ""
}

func thinkingCloseForCompletion(builtinParser parsers.Parser, thinkTagParser *thinkingparser.Parser) []string {
	if builtinParser != nil {
		return builtinParser.ThinkingClose()
	}
	if thinkTagParser != nil {
		return []string{thinkTagParser.ClosingTag}
	}
	return nil
}

// The sampler needs the response framing before it generates tokens. Let the
// parser recognize any opener already in the prompt before asking where thinking ends.
func prepareStructuredOutput(parser parsers.Parser, tagParser *thinkingparser.Parser, format json.RawMessage, prompt string) ([]string, *model.StructuredOutputFrames) {
	var frames *model.StructuredOutputFrames
	switch string(format) {
	case "", `null`, `""`:
	default:
		if p, ok := parser.(interface {
			StructuredOutputFrames(string) *model.StructuredOutputFrames
		}); ok {
			frames = p.StructuredOutputFrames(prompt)
		}
	}
	return thinkingCloseForCompletion(parser, tagParser), frames
}

func leadingBOSForModel(m *Model) string {
	if m == nil || m.Config.Renderer == "" {
		return ""
	}

	return renderers.LeadingBOSForRenderer(resolveRendererName(m))
}

func optionsForPrompt(opts *api.Options, runner llm.LlamaServer) *api.Options {
	if opts == nil || runner == nil {
		return opts
	}

	if ctxLen := runner.ContextLength(); ctxLen > 0 && opts.NumCtx > ctxLen {
		copied := *opts
		copied.NumCtx = ctxLen
		return &copied
	}

	return opts
}

// promptTruncation reports whether a prompt that does not fit the runner's
// context may be cut to fit: oldest messages first, then by the runner.
//
// llama-server always may, unless the request turns truncate off. An MLX
// runner may only when it enforces an explicit num_ctx, and then exactly as
// llama-server does. On the automatic rung it serves up to the model's
// maximum and refuses beyond it, as upstream does, so nothing is cut against
// a rung that is only advisory (ADR 0050).
func promptTruncation(truncate *bool, m *Model, r llm.LlamaServer) bool {
	if truncate != nil && !*truncate {
		return false
	}
	if m.IsMLX() {
		enforcer, ok := r.(interface{ EnforcesContextLength() bool })
		return ok && enforcer.EnforcesContextLength()
	}
	return true
}

type chatExecutionMode int

const (
	chatExecutionModeNative chatExecutionMode = iota
	chatExecutionModeRendered
)

func chatModeForModel(m *Model) chatExecutionMode {
	if m.IsMLX() || usesOllamaRenderedChat(m) {
		return chatExecutionModeRendered
	}

	return chatExecutionModeNative
}

func llamaServerConfigForModel(m *Model) llm.LlamaServerConfig {
	return llm.LlamaServerConfig{
		DisableJinja:         usesOllamaRenderedChat(m),
		ManifestDigest:       m.Digest,
		DraftModelPath:       m.DraftPath,
		DraftModelShardPaths: slices.Clone(m.DraftShardPaths),
	}
}

func usesOllamaRenderedChat(m *Model) bool {
	return m != nil && (m.Config.Renderer != "" || m.Config.Parser != "" || shouldUseHarmony(m) || shouldUseGoTemplate(m))
}

func shouldUseGoTemplate(m *Model) bool {
	if !m.HasGoTemplate {
		return false
	}
	if goTemplateEnvSet() {
		return envconfig.GoTemplate(true)
	}

	return !m.PreferChatTemplate && envconfig.GoTemplate(true)
}

func writeChatResponse(c *gin.Context, req api.ChatRequest, ch chan any) {
	if req.Stream != nil && !*req.Stream {
		var resp api.ChatResponse
		var toolCalls []api.ToolCall
		var allLogprobs []api.Logprob
		var sbThinking strings.Builder
		var sbContent strings.Builder
		for rr := range ch {
			switch t := rr.(type) {
			case api.ChatResponse:
				sbThinking.WriteString(t.Message.Thinking)
				sbContent.WriteString(t.Message.Content)
				resp = t
				if len(req.Tools) > 0 {
					toolCalls = append(toolCalls, t.Message.ToolCalls...)
				}
				if len(t.Logprobs) > 0 {
					allLogprobs = append(allLogprobs, t.Logprobs...)
				}
			case gin.H:
				msg, ok := t["error"].(string)
				if !ok {
					msg = "unexpected error format in response"
				}

				status, ok := t["status"].(int)
				if !ok {
					status = http.StatusInternalServerError
				}

				c.JSON(status, gin.H{"error": msg})
				return
			default:
				c.JSON(http.StatusInternalServerError, gin.H{"error": "unexpected response"})
				return
			}
		}

		resp.Message.Content = sbContent.String()
		resp.Message.Thinking = sbThinking.String()
		resp.Logprobs = allLogprobs

		if len(toolCalls) > 0 {
			resp.Message.ToolCalls = toolCalls
		}

		c.JSON(http.StatusOK, resp)
		return
	}

	streamResponse(c, ch)
}

func (s *Server) ChatHandler(c *gin.Context) {
	checkpointStart := time.Now()

	var req api.ChatRequest
	body := struct {
		*api.ChatRequest
		Think json.RawMessage `json:"think"`
	}{ChatRequest: &req}
	if err := c.ShouldBindJSON(&body); errors.Is(err, io.EOF) {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "missing request body"})
		return
	} else if err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	if len(body.Think) > 0 {
		if err := json.Unmarshal(body.Think, &req.Think); err != nil {
			err = s.thinkingInputError(c.Request.Context(), req.Model, err)
			c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
			return
		}
	}

	if req.TopLogprobs < 0 || req.TopLogprobs > 20 {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "top_logprobs must be between 0 and 20"})
		return
	}

	modelRef, err := parseAndValidateModelRef(req.Model)
	if err != nil {
		writeModelRefParseError(c, err, http.StatusBadRequest, "model is required")
		return
	}

	if modelRef.Source == modelSourceCloud {
		req.Model = modelRef.Base
		req.Runner = ""
		middleware.KeepArgumentNumbers(req.Messages...)
		if c.GetBool(cloudWebSearchOrchestrationKey) {
			proxyCloudJSONRequestWithPath(c, req, "/api/chat", cloudErrRemoteInferenceUnavailable)
			return
		}
		proxyCloudJSONRequest(c, req, cloudErrRemoteInferenceUnavailable)
		return
	}

	if runner, err := normalizeRunner(req.Runner); err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	} else {
		req.Runner = runner
	}

	m, err := s.getExistingModelForRunner(modelRef.Name.String(), req.Runner)
	if err != nil {
		switch {
		case errors.Is(err, os.ErrNotExist):
			c.JSON(http.StatusNotFound, gin.H{"error": fmt.Sprintf("model '%s' not found", req.Model)})
		case errors.Is(err, manifest.ErrNoCompatibleManifest):
			c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		case err.Error() == errtypes.InvalidModelNameErrMsg:
			c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		default:
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		}
		return
	}

	if req.TopLogprobs < 0 || req.TopLogprobs > 20 {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "top_logprobs must be between 0 and 20"})
		return
	}

	if modelRef.Source == modelSourceLocal && m.Config.RemoteHost != "" && m.Config.RemoteModel != "" {
		c.JSON(http.StatusNotFound, gin.H{"error": fmt.Sprintf("model '%s' not found", req.Model)})
		return
	}

	// expire the runner
	if len(req.Messages) == 0 && req.KeepAlive != nil && req.KeepAlive.Duration == 0 {
		s.sched.expireRunner(m)

		c.JSON(http.StatusOK, api.ChatResponse{
			Model:      req.Model,
			CreatedAt:  time.Now().UTC(),
			Message:    api.Message{Role: "assistant"},
			Done:       true,
			DoneReason: "unload",
		})
		return
	}

	if m.Config.RemoteHost != "" && m.Config.RemoteModel != "" {
		if disabled, _ := internalcloud.Status(); disabled {
			c.JSON(http.StatusForbidden, gin.H{"error": internalcloud.DisabledError(cloudErrRemoteInferenceUnavailable)})
			return
		}

		origModel := req.Model

		remoteURL, err := url.Parse(m.Config.RemoteHost)
		if err != nil {
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
			return
		}

		if !slices.Contains(envconfig.Remotes(), remoteURL.Hostname()) {
			slog.Info("remote model", "remotes", envconfig.Remotes(), "remoteURL", m.Config.RemoteHost, "hostname", remoteURL.Hostname())
			c.JSON(http.StatusBadRequest, gin.H{"error": "this server cannot run this remote model"})
			return
		}

		req.Model = m.Config.RemoteModel
		req.Runner = ""
		if req.Options == nil {
			req.Options = map[string]any{}
		}

		req.Messages = chatMessagesForRequest(m, req.Messages)
		middleware.KeepArgumentNumbers(req.Messages...)

		for k, v := range m.Options {
			if _, ok := req.Options[k]; !ok {
				req.Options[k] = v
			}
		}

		contentType := "application/x-ndjson"
		if req.Stream != nil && !*req.Stream {
			contentType = "application/json; charset=utf-8"
		}
		c.Header("Content-Type", contentType)

		fn := func(resp api.ChatResponse) error {
			middleware.KeepArgumentNumbers(resp.Message)
			resp.Model = origModel
			resp.RemoteModel = m.Config.RemoteModel
			resp.RemoteHost = m.Config.RemoteHost

			data, err := json.Marshal(resp)
			if err != nil {
				return err
			}

			if _, err = c.Writer.Write(append(data, '\n')); err != nil {
				return err
			}
			c.Writer.Flush()
			return nil
		}

		client := api.NewClient(remoteURL, http.DefaultClient)
		err = client.Chat(c.Request.Context(), &req, fn)
		if err != nil {
			var authError api.AuthorizationError
			if errors.As(err, &authError) {
				sURL, sErr := signinURL()
				if sErr != nil {
					slog.Error(sErr.Error())
					c.JSON(http.StatusInternalServerError, gin.H{"error": "error getting authorization details"})
					return
				}

				c.JSON(authError.StatusCode, gin.H{"error": "unauthorized", "signin_url": sURL})
				return
			}
			var apiError api.StatusError
			if errors.As(err, &apiError) {
				c.JSON(apiError.StatusCode, apiError)
				return
			}
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
			return
		}

		return
	}

	thinking := m.genericThinking()
	if shouldUseHarmony(m) && req.Think != nil && req.Think.Value == false {
		thinking = m.Thinking()
	}
	if thinking == nil {
		if err := api.ValidateLegacyThinking(req.Think); err != nil {
			c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
			return
		}
	}

	jsonDocument := m.IsMLX() && m.Config.Renderer == "molmo3" && string(req.Format) == `"json"`
	if jsonDocument && req.Logprobs {
		c.JSON(http.StatusBadRequest, gin.H{"error": "logprobs are not supported with grounding JSON output"})
		return
	}

	caps := []model.Capability{model.CapabilityCompletion}
	if len(req.Tools) > 0 {
		caps = append(caps, model.CapabilityTools)
	}
	// Baked-in model messages ride the same prompt as request messages, so
	// their media counts too.
	for _, msgs := range [][]api.Message{m.Messages, req.Messages} {
		for _, msg := range msgs {
			caps = mediaCapabilities(caps, msg.Images...)
		}
	}

	requestedThink := req.Think
	think := renderers.ResolveThinking(requestedThink, thinking)
	req.Think = think
	modelCaps := m.Capabilities()
	if slices.Contains(modelCaps, model.CapabilityThinking) {
		caps = append(caps, model.CapabilityThinking)
		if req.Think == nil && thinking == nil {
			req.Think = &api.ThinkValue{Value: true}
		}
	} else {
		if req.Think != nil && req.Think.Bool() {
			// Clients may retain thinking settings when switching models.
			if _, ok := c.Get("relax_thinking"); ok {
				slog.Debug("model does not support thinking, relaxing thinking to nil", "model", req.Model)
				req.Think = nil
			} else {
				c.JSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("%q does not support thinking", req.Model)})
				return
			}
		}
	}

	r, m, opts, err := s.scheduleRunnerForModel(c.Request.Context(), m, caps, req.Options, req.KeepAlive, req.Shift)
	if errors.Is(err, errCapabilityCompletion) {
		c.JSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("%q does not support chat", req.Model)})
		return
	} else if err != nil {
		handleScheduleError(c, req.Model, err)
		return
	}

	checkpointLoaded := time.Now()

	if len(req.Messages) == 0 {
		c.JSON(http.StatusOK, api.ChatResponse{
			Model:      req.Model,
			CreatedAt:  time.Now().UTC(),
			Message:    api.Message{Role: "assistant"},
			Done:       true,
			DoneReason: "load",
		})
		return
	}

	msgs := chatMessagesForRequest(m, req.Messages)

	parserName := parserNameForModel(m)
	if shouldUseHarmony(m) {
		// harmony's Reasoning field only understands low/medium/high; map "max" to "high"
		if req.Think != nil {
			if s, ok := req.Think.Value.(string); ok && s == "max" {
				req.Think.Value = "high"
			}
		}
	}

	// Reuse resolved thinking for server-side tool follow-ups.
	if w, ok := c.Writer.(interface{ SetThinking(*api.ThinkValue) }); ok {
		w.SetThinking(req.Think)
	}

	if chatModeForModel(m) == chatExecutionModeNative {
		s.handleNativeChat(c, req, m, r, opts, msgs, checkpointStart, checkpointLoaded)
		return
	}

	var builtinParser parsers.Parser
	processedTools := req.Tools

	if parserName != "" {
		builtinParser = parsers.ParserForName(parserName)
		if builtinParser != nil {
			// Determine last message for chat prefill
			var lastMessage *api.Message
			if len(msgs) > 0 {
				lastMessage = &msgs[len(msgs)-1]
			}
			// Initialize parser and get processed tools
			processedTools = builtinParser.Init(req.Tools, lastMessage, req.Think)
		}
	}

	truncate := promptTruncation(req.Truncate, m, r)
	promptOpts := optionsForPrompt(opts, r)
	// passOneIdx is the window this prompt settled on. The ADR 0004 second
	// pass pins itself to it so the continuation cannot silently see less
	// history than the thinking was produced with.
	prompt, media, segments, passOneIdx, err := chatPromptFrom(c.Request.Context(), m, promptTokenizer(r), promptOpts, msgs, processedTools, req.Think, truncate, noTruncateBound)
	if err != nil {
		slog.Error("chat prompt error", "error", err)
		c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	}

	// If debug mode is enabled, return the rendered template instead of calling the model
	if req.DebugRenderOnly {
		c.JSON(http.StatusOK, api.ChatResponse{
			Model:     req.Model,
			CreatedAt: time.Now().UTC(),
			DebugInfo: &api.DebugInfo{
				RenderedTemplate: prompt,
				ImageCount:       len(media),
			},
		})
		return
	}

	var thinkTagParser *thinkingparser.Parser
	openingTag, closingTag := thinkingparser.InferTags(m.Template.Template)
	if req.Think != nil && req.Think.Bool() && openingTag != "" && closingTag != "" {
		thinkTagParser = &thinkingparser.Parser{
			OpeningTag: openingTag,
			ClosingTag: closingTag,
		}

		if strings.HasSuffix(strings.TrimSpace(prompt), openingTag) {
			thinkTagParser.AddContent(openingTag)
		}
	}

	// thinkCloseTag marks generation that starts inside thinking: the model's
	// first tokens are reasoning and this marker ends it. Pass one of the
	// structured-outputs double request stops exactly at the marker instead of
	// waiting for the model to produce unconstrained content — a model that
	// never closes its thinking would otherwise burn to num_predict. Not used
	// with tools: the stop would preempt a tool call that follows the marker.
	var thinkCloseTag string
	if len(req.Tools) == 0 {
		if itp, ok := builtinParser.(parsers.ImplicitThinkingParser); ok {
			thinkCloseTag = itp.ThinkingCloseMarker()
		} else if thinkTagParser != nil && strings.HasSuffix(strings.TrimSpace(prompt), openingTag) {
			thinkCloseTag = closingTag
		}
	}

	var toolParser *tools.Parser
	if len(req.Tools) > 0 && (builtinParser == nil || !builtinParser.HasToolSupport()) {
		toolParser = tools.NewParser(m.Template.Template, req.Tools)
	}

	type structuredOutputsState int
	const (
		structuredOutputsState_None structuredOutputsState = iota
		structuredOutputsState_ReadyToApply
		structuredOutputsState_Applying
	)

	ch := make(chan any)
	go func() {
		defer close(ch)

		structuredOutputsState := structuredOutputsState_None
		var pass1 *llm.CompletionResponse // pass-one final metrics in the marker flow
		// transitionPromptDelta, when ≥ 0, refines a reconstructed pass one's
		// prompt count at done time: it is the pure-text token delta between
		// the continuation prompt and the request's own prompt, and pass
		// two's cache-inclusive prefill minus it recovers the prompt cost
		// including image-embedding tokens no text tokenization can count.
		transitionPromptDelta := -1
		var contentStarted bool
		// firstPassMetrics is the runner's own report for pass one, kept from
		// the last chunk that carried metrics (upstream's
		// IncludeIntermediateMetrics makes every chunk carry them).
		var firstPassMetrics api.Metrics

		for {
			var tb strings.Builder
			// raw accumulates the unparsed pass output; with passStart and
			// firstChunkAt it reconstructs pass-one metrics if the transition
			// flow cancels the pass before its final metrics arrive.
			var raw strings.Builder
			passStart := time.Now()
			var firstChunkAt time.Time

			currentFormat := req.Format
			passOpts := opts
			// structured outputs via double request is enabled when:
			// 1. the model supports the thinking capability and
			// 2. it uses a built-in parser or our generic thinking parser

			// Models with a known think-close marker stop pass one exactly at
			// the marker (a stop string). Models without one use the
			// transition from parsed thinking content to parsed non-thinking
			// content as the signal to turn constraining on; that transition
			// never comes for a model that never closes its thinking, which
			// burns to num_predict.

			forceImmediate := builtinParser != nil && builtinParser.HasThinkingSupport() && req.Think != nil && !req.Think.Bool()
			// Single pass by default (upstream v0.34.4): name the strings that
			// end the response's thinking and let the runner constrain only
			// what follows, in one generation. OLLAMA_FORMAT_TWO_PASS keeps the
			// two-pass flow below as the rollback, and sends no closing strings.
			twoPass := envconfig.FormatTwoPass()
			thinkingClose := thinkingCloseForRequest(twoPass, forceImmediate, builtinParser, thinkTagParser)
			deferring := false
			if twoPass && formatConstrains(req.Format) && structuredOutputsState == structuredOutputsState_None && !forceImmediate && ((builtinParser != nil || thinkTagParser != nil) && slices.Contains(m.Capabilities(), model.CapabilityThinking)) {
				currentFormat = nil
				deferring = true
				if thinkCloseTag != "" {
					o := *opts
					o.Stop = append(slices.Clone(opts.Stop), thinkCloseTag)
					passOpts = &o
				}
			}
			includeIntermediateMetrics := req.Format != nil && currentFormat == nil
			// Framed structured output (upstream cecac8bf1): only a parser that
			// declares its frames supplies them, and only for a constrained pass.
			_, formatFrames := prepareStructuredOutput(builtinParser, thinkTagParser, currentFormat, prompt)

			// sets up new context given parent context per request
			ctx, cancel := context.WithCancel(c.Request.Context())

			var parserErr error

			// Upstream's grounding document mode, only on a constrained pass: a
			// deferred first pass streams its thinking as usual.
			documentPass := jsonDocument && currentFormat != nil

			err := r.Completion(ctx, llm.CompletionRequest{
				Prompt:                     prompt,
				Segments:                   segments,
				Media:                      media,
				Format:                     currentFormat,
				JSONDocument:               documentPass,
				Options:                    passOpts,
				Shift:                      req.Shift == nil || *req.Shift,
				Truncate:                   truncate,
				Logprobs:                   req.Logprobs,
				TopLogprobs:                req.TopLogprobs,
				PreservedTokens:            preservedTokensForCompletion(builtinParser),
				ToolCallTag:                toolCallTagForCompletion(toolParser),
				LeadingBOS:                 leadingBOSForModel(m),
				IncludeIntermediateMetrics: includeIntermediateMetrics,
				ThinkingClose:              thinkingClose,
				FormatFrames:               formatFrames,
			}, func(r llm.CompletionResponse) {
				// Upstream 0af46ed42: a chunk that arrives after a parser error has
				// cancelled the pass is dropped, not parsed again.
				if parserErr != nil {
					return
				}
				if firstChunkAt.IsZero() {
					firstChunkAt = time.Now()
				}
				raw.WriteString(r.Content)
				metrics := api.Metrics{
					PromptEvalCount:       r.PromptEvalCount,
					PromptEvalCachedCount: r.PromptEvalCachedCount,
					PromptEvalDuration:    r.PromptEvalDuration,
					EvalCount:             r.EvalCount,
					EvalDuration:          r.EvalDuration,
				}
				if includeIntermediateMetrics {
					// A deferring pass asks the runner for per-chunk timings,
					// so keep the latest as pass one's own report and blank the
					// intermediate copies: a mid-stream counter must not leak
					// into every streamed API chunk (ADR 0010's reason for
					// rejecting a running-counter protocol in the first place).
					firstPassMetrics = metrics
					if !r.Done {
						metrics = api.Metrics{}
					}
				}
				// Upstream folds the restart here (retain pass one's prompt
				// metrics, add the second prefill to decode). This fork folds
				// it below instead, off pass1 / transitionPromptDelta, because
				// ADR 0010's derivation is the only one that recovers the
				// image-embedding tokens a textual count cannot see. Folding in
				// both places would count pass one twice.
				res := api.ChatResponse{
					Model:     req.Model,
					CreatedAt: time.Now().UTC(),
					Message:   api.Message{Role: "assistant", Content: r.Content},
					Done:      r.Done,
					Metrics:   metrics,
					Logprobs:  toAPILogprobs(r.Logprobs),
				}

				if r.Done {
					res.DoneReason = r.DoneReason.String()
					if pass1 != nil {
						// Each token counted once across the two passes: the
						// true prompt cost from pass one (the continuation
						// re-submits pass one's output as prompt), generated
						// tokens and durations summed.
						res.Metrics.PromptEvalCount = pass1.PromptEvalCount
						if transitionPromptDelta >= 0 {
							// Reconstructed pass one: prefer deriving the
							// prompt cost from pass two's cache-inclusive
							// prefill minus the pure-text continuation delta —
							// unlike pass1's textual count it carries the
							// request's image-embedding tokens.
							if derived := r.PromptEvalCount - transitionPromptDelta; derived > 0 {
								res.Metrics.PromptEvalCount = derived
							}
						}
						// The folded response reports the request's own
						// prompt, so its cached prefill is pass one's, not the
						// continuation's (which is almost entirely cache hits).
						res.Metrics.PromptEvalCachedCount = pass1.PromptEvalCachedCount
						res.Metrics.PromptEvalDuration += pass1.PromptEvalDuration
						res.Metrics.EvalCount += pass1.EvalCount
						res.Metrics.EvalDuration += pass1.EvalDuration
					}
					res.TotalDuration = time.Since(checkpointStart)
					res.LoadDuration = checkpointLoaded.Sub(checkpointStart)
				}

				// Pass one of the marker flow ended at the injected stop string
				// (or on an EOS still inside thinking): close the thinking for
				// the parser, keep the metrics, and continue constrained
				// instead of finishing.
				if deferring && thinkCloseTag != "" && r.Done && r.DoneReason == llm.DoneReasonStop &&
					structuredOutputsState == structuredOutputsState_None && !contentStarted {
					final := r
					pass1 = &final
					structuredOutputsState = structuredOutputsState_ReadyToApply

					closed := r.Content + thinkCloseTag
					var content, thinkingText string
					if builtinParser != nil {
						var perr error
						content, thinkingText, _, perr = builtinParser.Add(closed, false)
						if perr != nil {
							ch <- gin.H{"error": perr.Error()}
							return
						}
					} else if thinkTagParser != nil {
						thinkingText, content = thinkTagParser.AddContent(closed)
					}
					res.Message.Content = content
					res.Message.Thinking = thinkingText
					res.Message.ToolCalls = nil
					res.Done = false
					res.DoneReason = ""
					res.Metrics = api.Metrics{}
					res.TotalDuration = 0
					res.LoadDuration = 0
					tb.WriteString(thinkingText)
					if res.Message.Content != "" || res.Message.Thinking != "" || len(res.Logprobs) > 0 {
						ch <- res
					}
					return
				}

				if builtinParser != nil {
					slog.Log(context.TODO(), logutil.LevelTrace, "builtin parser input", "parser", parserName, "content", r.Content)

					if p, ok := builtinParser.(parsers.CutOffParser); ok && r.Done && r.DoneReason == llm.DoneReasonLength {
						p.CutOff()
					}
					content, thinking, toolCalls, err := builtinParser.Add(r.Content, r.Done)
					if err != nil {
						parserErr = err
						cancel()
						return
					}

					res.Message.Content = content
					res.Message.Thinking = thinking
					for i := range toolCalls {
						toolCalls[i].ID = toolCallId()
					}
					res.Message.ToolCalls = toolCalls
					if content != "" || len(toolCalls) > 0 {
						contentStarted = true
					}

					tb.WriteString(thinking)
					// we are now receiving content from the model - we should start applying structured outputs.
					// Only when pass one was actually DEFERRED: under forceImmediate the
					// format was applied from the first token, and a second pass would
					// re-bill the request to apply nothing (GenerateHandler has always
					// gated its twin on deferring). Unlike Generate's !deferViaMarker,
					// marker models are NOT excluded here: the injected-stop resume above
					// is their primary path, but this transition is the pinned fallback
					// when the close marker streams through without tripping the stop
					// (TestChatWithPromptEndingInThinkTag) — both consume state None, so
					// whichever fires first owns pass two.
					if structuredOutputsState == structuredOutputsState_None && deferring && tb.String() != "" && res.Message.Content != "" {
						structuredOutputsState = structuredOutputsState_ReadyToApply
						cancel()
						return
					}

					if res.Message.Content != "" || res.Message.Thinking != "" || len(res.Message.ToolCalls) > 0 || r.Done || len(res.Logprobs) > 0 {
						slog.Log(context.TODO(), logutil.LevelTrace, "builtin parser output", "parser", parserName, "content", content, "thinking", thinking, "toolCalls", toolCalls, "done", r.Done)
						ch <- res
					} else {
						slog.Log(context.TODO(), logutil.LevelTrace, "builtin parser empty output", "parser", parserName)
					}
					return
				}

				if thinkTagParser != nil {
					thinkingContent, remainingContent := thinkTagParser.AddContent(res.Message.Content)
					if thinkingContent == "" && remainingContent == "" && !r.Done {
						// need to accumulate more to decide what to send
						return
					}
					res.Message.Thinking = thinkingContent
					tb.WriteString(thinkingContent)
					if remainingContent != "" {
						contentStarted = true
					}
					// emit the collected thinking text before restarting with structured outputs and clear unstructured content
					// to avoid leaking mixed tokens like "</think>Hello"
					// Same deferred-pass guard as the parser path above.
					if structuredOutputsState == structuredOutputsState_None && deferring && tb.String() != "" && remainingContent != "" {
						structuredOutputsState = structuredOutputsState_ReadyToApply
						res.Message.Content = ""
						ch <- res
						cancel()
						return
					}
					res.Message.Content = remainingContent
				}

				if len(req.Tools) > 0 {
					toolCalls, content := toolParser.Add(res.Message.Content)
					if len(content) > 0 || len(toolCalls) > 0 {
						res.Message.Content = content
						for i := range toolCalls {
							toolCalls[i].ID = toolCallId()
						}
						res.Message.ToolCalls = toolCalls
					} else if res.Message.Thinking != "" {
						// don't return, fall through to send
					} else {
						//  Send logprobs while content is being buffered by the parser for tool calls
						if len(res.Logprobs) > 0 && !r.Done {
							logprobRes := res
							logprobRes.Message.Content = ""
							logprobRes.Message.ToolCalls = nil
							ch <- logprobRes
						}

						if r.Done {
							res.Message.Content = toolParser.Content()
							ch <- res
						}
						return
					}
				}

				ch <- res
			})
			if parserErr != nil {
				ch <- gin.H{"error": parserErr.Error()}
				return
			}
			if err != nil {
				if structuredOutputsState == structuredOutputsState_ReadyToApply && strings.Contains(err.Error(), "context canceled") && c.Request.Context().Err() == nil {
					// only ignores error if it's a context cancellation due to setting structured outputs
				} else {
					s.sched.expireRunnersForRuntimeOOM(m, err)
					var serr api.StatusError
					if errors.As(err, &serr) {
						ch <- gin.H{"error": serr.ErrorMessage, "status": serr.StatusCode}
					} else {
						ch <- gin.H{"error": err.Error()}
					}
					return
				}
			}

			// ignored structured outputs cancellation falls through to here, start a new request with the structured outputs and updated prompt. use the
			if structuredOutputsState == structuredOutputsState_ReadyToApply {
				structuredOutputsState = structuredOutputsState_Applying

				// The transition cancelled pass one mid-stream before its
				// final metrics arrived; reconstruct them so the final
				// response still counts every pass-one token (R6). The
				// prompt count is refined once pass two reports its prefill.
				reconstructed := false
				if pass1 == nil {
					// Upstream's per-chunk metrics carry pass one's own report
					// even though the cancel discarded its final chunk, and
					// that report is the runner's cache-inclusive prefill —
					// image-embedding tokens included — which is exactly what
					// ADR 0010's subtraction exists to recover. Prefer it, and
					// keep the textual reconstruction for the runners and
					// paths that report nothing (ADR 0010 is best-effort).
					if pass1 = reportedPassMetrics(firstPassMetrics); pass1 == nil {
						pass1 = transitionPassMetrics(c.Request.Context(), r, prompt, segments, raw.String(), passStart, firstChunkAt)
						reconstructed = pass1 != nil
					}
				}

				msg := api.Message{
					Role:     "assistant",
					Thinking: tb.String(),
				}

				msgs = append(msgs, msg)
				prompt, _, segments, _, err = chatPromptFrom(c.Request.Context(), m, promptTokenizer(r), promptOpts, msgs, processedTools, req.Think, truncate, passOneIdx)
				if err != nil {
					slog.Error("chat prompt error applying structured outputs", "error", err)
					ch <- gin.H{"error": err.Error()}
					return
				}
				// force constraining by opening the answer's header; see formatContinuationHeader. The parser is
				// already at this state, except glimmer's, which also separates messages.
				// TODO(parthsareen): consider adding prefill disambiguation logic to the renderer for structured outputs.
				header := formatContinuationHeader(m, builtinParser)
				prompt += header
				segments = extendPromptSegments(segments, header)
				if p, ok := builtinParser.(*parsers.GlimmerParser); ok {
					p.StartAnswer() // drop what it holds of pass one's answer
				}

				// The continuation re-submits the thinking as prompt. If that
				// no longer fits the context window, there is no room to
				// generate the constrained answer: end honestly as a
				// length-limited thinking-only result instead of letting the
				// runner reject the request after thinking already streamed.
				// The loaded runner's context length is authoritative; request
				// options may still hold 0 (auto).
				numCtx := promptOpts.NumCtx
				if ctxLen := r.ContextLength(); ctxLen > 0 {
					numCtx = ctxLen
				}
				continuationTokens, terr := promptTokenizer(r)(c.Request.Context(), prompt, segments)
				if reconstructed && terr == nil {
					// Both prompts tokenize as pure text here, so the delta is
					// exactly the appended thinking (any image placeholders
					// cancel); pass two's prefill count then supplies the
					// image tokens the textual counts lack.
					if d := len(continuationTokens) - pass1.PromptEvalCount; d >= 0 {
						transitionPromptDelta = d
					}
				}
				if terr == nil && numCtx > 0 && len(continuationTokens) >= numCtx-thinkingContinuationHeadroom {
					slog.Warn("thinking filled the context window, skipping format-constrained continuation", "tokens", len(continuationTokens), "num_ctx", numCtx)
					res := api.ChatResponse{
						Model:      req.Model,
						CreatedAt:  time.Now().UTC(),
						Message:    api.Message{Role: "assistant"},
						Done:       true,
						DoneReason: llm.DoneReasonLength.String(),
					}
					if pass1 != nil {
						res.Metrics = api.Metrics{
							PromptEvalCount:    pass1.PromptEvalCount,
							PromptEvalDuration: pass1.PromptEvalDuration,
							EvalCount:          pass1.EvalCount,
							EvalDuration:       pass1.EvalDuration,
						}
					}
					res.TotalDuration = time.Since(checkpointStart)
					res.LoadDuration = checkpointLoaded.Sub(checkpointStart)
					ch <- res
					return
				}
				continue
			}

			break
		}
	}()

	writeChatResponse(c, req, ch)
}

func prepareNativeChatRequest(ctx context.Context, m *Model, r llm.LlamaServer, opts *api.Options, nativeReq llm.ChatRequest, truncate bool) (llm.ChatRequest, error) {
	var err error
	nativeReq.Messages, err = truncateNativeChatMessages(ctx, m, r, optionsForPrompt(opts, r), nativeReq, truncate)
	return nativeReq, err
}

func (s *Server) handleNativeChat(c *gin.Context, req api.ChatRequest, m *Model, r llm.LlamaServer, opts *api.Options, msgs []api.Message, checkpointStart, checkpointLoaded time.Time) {
	truncate := req.Truncate == nil || *req.Truncate
	nativeReq, err := prepareNativeChatRequest(c.Request.Context(), m, r, opts, llm.ChatRequest{
		Messages:    msgs,
		Tools:       req.Tools,
		Format:      req.Format,
		Options:     opts,
		Think:       req.Think,
		Shift:       req.Shift == nil || *req.Shift,
		Logprobs:    req.Logprobs,
		TopLogprobs: req.TopLogprobs,
	}, truncate)
	if err != nil {
		slog.Error("chat template prompt error", "error", err)
		var serr api.StatusError
		if errors.As(err, &serr) {
			c.JSON(serr.StatusCode, gin.H{"error": serr.ErrorMessage})
		} else {
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		}
		return
	}

	if req.DebugRenderOnly {
		prompt, err := r.ApplyChatTemplate(c.Request.Context(), nativeReq)
		if err != nil {
			var serr api.StatusError
			if errors.As(err, &serr) {
				c.JSON(serr.StatusCode, gin.H{"error": serr.ErrorMessage})
			} else {
				c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
			}
			return
		}

		c.JSON(http.StatusOK, api.ChatResponse{
			Model:     req.Model,
			CreatedAt: time.Now().UTC(),
			DebugInfo: &api.DebugInfo{
				RenderedTemplate: prompt,
				ImageCount:       countChatImages(msgs),
			},
		})
		return
	}

	ch := make(chan any)
	go func() {
		defer close(ch)

		err := r.Chat(c.Request.Context(), nativeReq, func(r llm.ChatResponse) {
			res := api.ChatResponse{
				Model:     req.Model,
				CreatedAt: time.Now().UTC(),
				Message:   r.Message,
				Done:      r.Done,
				Metrics: api.Metrics{
					PromptEvalCount:       r.PromptEvalCount,
					PromptEvalCachedCount: r.PromptEvalCachedCount,
					PromptEvalDuration:    r.PromptEvalDuration,
					EvalCount:             r.EvalCount,
					EvalDuration:          r.EvalDuration,
				},
				Logprobs: toAPILogprobs(r.Logprobs),
			}

			if res.Message.Role == "" {
				res.Message.Role = "assistant"
			}

			if r.Done {
				res.DoneReason = r.DoneReason.String()
				res.TotalDuration = time.Since(checkpointStart)
				res.LoadDuration = checkpointLoaded.Sub(checkpointStart)
			}

			ch <- res
		})
		if err != nil {
			s.sched.expireRunnersForRuntimeOOM(m, err)
			var serr api.StatusError
			if errors.As(err, &serr) {
				ch <- gin.H{"error": serr.ErrorMessage, "status": serr.StatusCode}
			} else {
				ch <- gin.H{"error": err.Error()}
			}
		}
	}()

	writeChatResponse(c, req, ch)
}

func truncateNativeChatMessages(ctx context.Context, m *Model, r llm.LlamaServer, opts *api.Options, req llm.ChatRequest, truncate bool) ([]api.Message, error) {
	if !truncate || opts == nil || opts.NumCtx <= 0 || len(req.Messages) <= 1 {
		return req.Messages, nil
	}

	lastMsgIdx := len(req.Messages) - 1
	currMsgIdx := 0
	var system []api.Message

	imageNumTokens := imageTokenCosts(m, opts, req.Messages)

	for i := 0; i <= lastMsgIdx; i++ {
		system = system[:0]
		for j := range i {
			if req.Messages[j].Role == "system" {
				system = append(system, req.Messages[j])
			}
		}

		renderReq := req
		renderReq.Messages = append(slices.Clone(system), req.Messages[i:]...)
		prompt, err := r.ApplyChatTemplate(ctx, renderReq)
		if err != nil {
			return nil, err
		}

		tokens, err := r.Tokenize(ctx, prompt)
		if err != nil {
			return nil, err
		}

		// renderReq.Messages is the collected system prefix plus the tail, so
		// charge image costs for exactly those messages.
		ctxLen := len(tokens)
		for j := range i {
			if req.Messages[j].Role == "system" {
				ctxLen += imageNumTokens[j]
			}
		}
		for _, t := range imageNumTokens[i:] {
			ctxLen += t
		}

		if ctxLen <= opts.NumCtx {
			currMsgIdx = i
			break
		}
		if i == lastMsgIdx {
			currMsgIdx = lastMsgIdx
			break
		}
	}

	if currMsgIdx > 0 {
		slog.Debug("truncating native chat messages which exceed context length", "truncated", currMsgIdx)
	}

	system = system[:0]
	for j := range currMsgIdx {
		if req.Messages[j].Role == "system" {
			system = append(system, req.Messages[j])
		}
	}
	return append(slices.Clone(system), req.Messages[currMsgIdx:]...), nil
}

func countChatImages(msgs []api.Message) int {
	var count int
	for _, msg := range msgs {
		count += len(msg.Images)
	}
	return count
}

// mediaCapabilities appends the capabilities the attached media payloads
// require: audio payloads need CapabilityAudio; anything else — images, plus
// formats Go cannot identify but a runner may still decode — needs
// CapabilityVision. Requiring these up front turns a request whose media the
// model cannot process into an explicit capability error instead of a silent
// drop (the MLX runner has no media path at all, and llama-server ignores
// media without a projector).
func mediaCapabilities(caps []model.Capability, images ...api.ImageData) []model.Capability {
	for _, img := range images {
		if llm.DetectMediaKind(img) == llm.MediaKindAudio {
			caps = appendCapability(caps, model.CapabilityAudio)
		} else {
			caps = appendCapability(caps, model.CapabilityVision)
		}
	}
	return caps
}

func handleScheduleError(c *gin.Context, name string, err error) {
	status, message := scheduleError(name, err)
	c.JSON(status, gin.H{"error": message})
}

// scheduleError keeps native and OpenAI-compatible endpoints consistent while
// allowing each to use its own error response format.
func scheduleError(name string, err error) (int, string) {
	switch {
	case errors.Is(err, errCapabilities), errors.Is(err, errRequired), errors.Is(err, manifest.ErrNoCompatibleManifest):
		return http.StatusBadRequest, err.Error()
	case errors.Is(err, context.Canceled):
		return 499, "request canceled"
	case errors.Is(err, ErrMaxQueue):
		return http.StatusServiceUnavailable, err.Error()
	case errors.Is(err, os.ErrNotExist):
		return http.StatusNotFound, fmt.Sprintf("model %q not found, try pulling it first", name)
	default:
		return http.StatusInternalServerError, err.Error()
	}
}

func chatMessagesForRequest(m *Model, requestMessages []api.Message) []api.Message {
	if len(requestMessages) == 0 {
		return nil
	}

	// Loaded runners retain m, so request messages must not share its backing slice.
	msgs := append(slices.Clone(m.Messages), requestMessages...)
	if m.Config.Renderer == "inkling2" || m.Config.Renderer == "nemochonk" {
		// Inkling2's serving protocol and Mistral's v15 format map developer
		// instructions to system messages.
		for i := range msgs {
			if msgs[i].Role == "developer" {
				msgs[i].Role = "system"
			}
		}
	}
	if msgs[len(m.Messages)].Role != "system" && m.System != "" {
		msgs = append([]api.Message{{Role: "system", Content: m.System}}, msgs...)
	}
	return filterThinkTags(msgs, m)
}

func filterThinkTags(msgs []api.Message, m *Model) []api.Message {
	if m.Config.ModelFamily == "qwen3" || model.ParseName(m.Name).Model == "deepseek-r1" {
		finalUserIndex := -1
		for i, msg := range msgs {
			if msg.Role == "user" {
				finalUserIndex = i
			}
		}

		for i, msg := range msgs {
			if msg.Role == "assistant" && i < finalUserIndex {
				// TODO(drifkin): this is from before we added proper thinking support.
				// However, even if thinking is not enabled (and therefore we shouldn't
				// change the user output), we should probably perform this filtering
				// for all thinking models (not just qwen3 & deepseek-r1) since it tends
				// to save tokens and improve quality.
				thinkTagParser := &thinkingparser.Parser{
					OpeningTag: "<think>",
					ClosingTag: "</think>",
				}
				_, content := thinkTagParser.AddContent(msg.Content)
				msgs[i].Content = content
			}
		}
	}
	return msgs
}
