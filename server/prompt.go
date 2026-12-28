package server

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"image"
	"log/slog"
	"slices"
	"strings"

	// Image formats imageTokenCost can size from the header, along with webp,
	// which routes.go imports. Anything else llama.cpp's stb decoder accepts
	// (e.g. tga, and the BMP kinds x/image/bmp refuses, such as 16-bit and
	// OS/2 files) falls back to the worst-case estimate: 16386 tokens for
	// qwen3vl, which drops all history from a context smaller than that.
	_ "image/gif"
	_ "image/jpeg"
	_ "image/png"

	_ "golang.org/x/image/bmp"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/model/renderers"
	"github.com/ollama/ollama/template"
)

// tokenizeFunc tokenizes a prompt and its segments, if any.
type tokenizeFunc func(ctx context.Context, prompt string, segments []llm.PromptSegment) ([]int, error)

// promptTokenizer counts a prompt's tokens as r will tokenize it.
func promptTokenizer(r llm.LlamaServer) tokenizeFunc {
	return func(ctx context.Context, prompt string, segments []llm.PromptSegment) ([]int, error) {
		if st, ok := r.(llm.SegmentTokenizer); ok && segments != nil {
			return st.TokenizeSegments(ctx, prompt, segments)
		}
		return r.Tokenize(ctx, prompt)
	}
}

// chatPrompt accepts a list of messages and returns the prompt and media that should be used for the next chat turn.
// chatPrompt truncates any messages that exceed the context window of the model, making sure to always include 1) the
// latest message and 2) system messages
// It also returns segments if the model's renderer provides them.
func chatPrompt(ctx context.Context, m *Model, tokenize tokenizeFunc, opts *api.Options, msgs []api.Message, tools []api.Tool, think *api.ThinkValue, truncate bool) (prompt string, media []llm.MediaData, segments []llm.PromptSegment, _ error) {
	p, media, segments, _, err := chatPromptFrom(ctx, m, tokenize, opts, msgs, tools, think, truncate, noTruncateBound)
	return p, media, segments, err
}

// noTruncateBound lets chatPromptFrom truncate as far as it needs to.
const noTruncateBound = -1

// chatPromptFrom is chatPrompt with a ceiling on how far truncation may
// advance, and it reports the window it settled on.
//
// The ADR 0004 double request needs both. Pass two re-renders the same
// conversation with the thinking appended as an assistant turn, so its prompt
// is strictly longer than pass one's and can truncate further — silently
// continuing against less context than the thinking was produced with. Passing
// pass one's window as maxIdx pins pass two to at least that much history; if
// the result no longer fits, the caller's continuation-headroom check turns it
// into a clean length exit instead of a quiet context loss.
//
// maxIdx of noTruncateBound means unbounded.
func chatPromptFrom(ctx context.Context, m *Model, tokenize tokenizeFunc, opts *api.Options, msgs []api.Message, tools []api.Tool, think *api.ThinkValue, truncate bool, maxIdx int) (prompt string, media []llm.MediaData, segments []llm.PromptSegment, usedIdx int, _ error) {
	var system []api.Message

	// This is only a truncation heuristic; llama-server handles the actual
	// image/media inputs. Costs are per-arch and, where the arch's resize
	// math is replicated in llm.ImageTokensForSize, per-image-size.
	imageNumTokens := imageTokenCosts(m, opts, msgs)

	lastMsgIdx := len(msgs) - 1
	currMsgIdx := 0

	if truncate {
		// Start with all messages and remove from the front until it fits in context
		for i := 0; i <= lastMsgIdx; i++ {
			// Collect system messages from the portion we're about to skip
			system = make([]api.Message, 0)
			for j := range i {
				if msgs[j].Role == "system" {
					system = append(system, msgs[j])
				}
			}

			candidate := append(system, msgs[i:]...)
			p, segs, err := renderPromptWithSegments(m, candidate, tools, think)
			if err != nil {
				// A renderer that validates its input can reject a candidate
				// this loop has cut too far: qwen3.8 requires a user turn that
				// is not purely a tool response, and truncation drops messages
				// from the front. Windows only shrink as i grows, so no later
				// candidate can recover — the previous one is the smallest
				// renderable window. Keep it instead of failing the request.
				// The fit check here is a heuristic and llama-server performs
				// the real truncation, so an over-long window degrades far
				// better than a hard error: without this the request dies, and
				// under the ADR 0004 double request it dies mid-stream after
				// pass one's content has already reached the client.
				if i == 0 {
					return "", nil, nil, 0, err
				}
				currMsgIdx = i - 1
				system = system[:0]
				for j := range currMsgIdx {
					if msgs[j].Role == "system" {
						system = append(system, msgs[j])
					}
				}
				break
			}

			s, err := tokenize(ctx, p, segs)
			if err != nil {
				return "", nil, nil, 0, err
			}

			ctxLen := len(s)
			for _, t := range imageNumTokens[i:] {
				ctxLen += t
			}

			if ctxLen <= opts.NumCtx {
				currMsgIdx = i
				break
			}

			// Do not cut past the caller's ceiling. Pass two of the ADR 0004
			// double request pins itself to pass one's window: dropping more
			// history here would continue against context the thinking was
			// never produced with, and the caller would have no way to tell.
			// Stopping leaves an over-long prompt, which the caller's
			// continuation-headroom check reports as a clean length exit.
			if maxIdx != noTruncateBound && i >= maxIdx {
				currMsgIdx = i
				break
			}

			// Must always include at least the last message
			if i == lastMsgIdx {
				currMsgIdx = lastMsgIdx
				break
			}
		}
	}

	if currMsgIdx > 0 {
		slog.Debug("truncating input messages which exceed context length", "truncated", len(msgs[currMsgIdx:]))
	}

	renderMsgs, media, err := imageTaggedMessages(m, msgs, currMsgIdx, false)
	if err != nil {
		return "", nil, nil, 0, err
	}

	renderMsgs = append(system, renderMsgs[currMsgIdx:]...)
	if len(media) > 0 && m.IsMLX() && (m.Config.Renderer == "inkling2" || m.Config.Renderer == "glimmer-1.5") {
		render := renderers.RenderInkling2WithImages
		if m.Config.Renderer == "glimmer-1.5" {
			render = renderers.RenderGlimmer15WithImages
		}
		prompt, offsets, err := render(renderMsgs, tools, think)
		if err != nil {
			return "", nil, nil, 0, err
		}
		for i := range media {
			media[i].TagOffsets = offsets[media[i].ID]
		}
		return prompt, media, nil, currMsgIdx, nil
	}

	segments, err = renderPromptSegments(m, renderMsgs, tools, think)
	if err != nil {
		return "", nil, nil, 0, err
	}
	if segments != nil {
		return joinPromptSegments(segments), media, segments, currMsgIdx, nil
	}

	p, err := renderPrompt(m, renderMsgs, tools, think)
	if err != nil {
		return "", nil, nil, 0, err
	}

	return p, media, nil, currMsgIdx, nil
}

// visionTokenArch returns the architecture used for image-token accounting
// and whether the model has an image input path at all.
//
// Vision models come in two layouts: a separate projector layer
// (ProjectorPaths), or — for the llm.InlineVisionArch architectures — vision
// tensors inline in the main GGUF with no projector layer at all, which the
// runner self-references as --mmproj. The latter used to be invisible to the
// ProjectorPaths check here, so their images were counted as zero tokens and
// multi-image chats could pass the context-fit check yet overflow
// llama-server's context.
//
// The arch gate can over-charge a text-only variant of an inline-vision arch
// (e.g. a gemma3 GGUF without vision tensors): the charge only applies to
// requests that actually attach images, which such a model cannot process
// anyway, and checking real vision capability here would mean reopening the
// GGUF on every request.
func visionTokenArch(m *Model) (string, bool) {
	if m == nil {
		return "", false
	}

	arch := m.Config.ModelFamily
	if !llm.InlineVisionArch(arch) {
		for _, family := range m.Config.ModelFamilies {
			if llm.InlineVisionArch(family) {
				arch = family
				break
			}
		}
	}

	if len(m.ProjectorPaths) == 0 && !llm.InlineVisionArch(arch) {
		return "", false
	}

	return llm.VisionBudgetArch(arch, m.projectorType()), true
}

// maxImageTokens returns the worst-case per-image token cost the chat
// truncation heuristics charge against the context window, or 0 for a model
// with no image input path.
func maxImageTokens(m *Model, opts *api.Options) int {
	if opts == nil {
		return 0
	}

	arch, ok := visionTokenArch(m)
	if !ok {
		return 0
	}

	return llm.MaxImageTokens(arch, *opts)
}

// imageTokenCosts returns, per message, the token cost the truncation
// heuristics charge for that message's images: the size-aware per-arch cost
// when the image header decodes and the arch's preprocessing is replicated in
// llm.ImageTokensForSize, and the flat per-arch worst case otherwise. The
// slice is all zeros when the model has no image input path.
func imageTokenCosts(m *Model, opts *api.Options, msgs []api.Message) []int {
	costs := make([]int, len(msgs))

	worstCase := maxImageTokens(m, opts)
	if worstCase == 0 {
		return costs
	}
	arch, _ := visionTokenArch(m)

	for i, msg := range msgs {
		for _, img := range msg.Images {
			costs[i] += imageTokenCost(arch, *opts, img, worstCase)
		}
	}

	return costs
}

// imageTokenCost returns the token cost of one image. Dimensions come from
// the image header alone (image.DecodeConfig); formats Go cannot identify
// fall back to worstCase, which over-trims rather than overflows.
func imageTokenCost(arch string, opts api.Options, img api.ImageData, worstCase int) int {
	cfg, _, err := image.DecodeConfig(bytes.NewReader(img))
	if err != nil {
		return worstCase
	}

	if n, ok := llm.ImageTokensForSize(arch, opts, cfg.Width, cfg.Height); ok {
		return n
	}
	return worstCase
}

// renderPromptWithSegments renders a prompt and, if the model's renderer
// provides them, the segments that join to it.
func renderPromptWithSegments(m *Model, msgs []api.Message, tools []api.Tool, think *api.ThinkValue) (string, []llm.PromptSegment, error) {
	segments, err := renderPromptSegments(m, msgs, tools, think)
	if err != nil {
		return "", nil, err
	}
	if segments != nil {
		return joinPromptSegments(segments), segments, nil
	}
	prompt, err := renderPrompt(m, msgs, tools, think)
	return prompt, nil, err
}

// extendPromptSegments keeps a segmented prompt's segments joined to it when
// text is appended: generated text and control headers, which tokenize as
// markup. A prompt without segments stays without them.
func extendPromptSegments(segments []llm.PromptSegment, text string) []llm.PromptSegment {
	if segments == nil || text == "" {
		return segments
	}
	return append(slices.Clip(segments), llm.PromptSegment{Text: text})
}

// renderPromptSegments returns nil unless the model's renderer provides
// segments.
func renderPromptSegments(m *Model, msgs []api.Message, tools []api.Tool, think *api.ThinkValue) ([]llm.PromptSegment, error) {
	if m.Config.Renderer == "" {
		return nil, nil
	}
	rendered, err := renderers.RenderSegmentsWithRenderer(resolveRendererName(m), msgs, tools, think)
	if err != nil || rendered == nil {
		return nil, err
	}
	segments := make([]llm.PromptSegment, len(rendered))
	for i, s := range rendered {
		segments[i] = llm.PromptSegment{Text: s.Text, Content: s.Content}
	}
	return segments, nil
}

func imageTaggedMessages(m *Model, msgs []api.Message, start int, clearImages bool) ([]api.Message, []llm.MediaData, error) {
	renderMsgs := slices.Clone(msgs)
	var media []llm.MediaData

	for cnt, msg := range renderMsgs[start:] {
		if m.Config.Renderer == "molmo3" && msg.Role == "system" {
			continue
		}
		if slices.Contains(m.Config.ModelFamilies, "mllama") && len(msg.Images) > 1 {
			return nil, nil, errors.New("this model only supports one image while more than one image requested")
		}

		var prefix string
		prompt := msg.Content

		for _, i := range msg.Images {
			mediaData := llm.NewMediaData(len(media), i)
			media = append(media, mediaData)

			if m.Config.Renderer != "" {
				continue
			}

			// The prompt marker is still image-named for compatibility with
			// existing templates and llama-server media marker replacement.
			imgTag := fmt.Sprintf("[img-%d]", mediaData.ID)
			if !strings.Contains(prompt, "[img]") {
				prefix += imgTag
			} else {
				prompt = strings.Replace(prompt, "[img]", imgTag, 1)
			}
		}

		if m.Config.Renderer == "" {
			renderMsgs[start+cnt].Content = prefix + prompt
		}
		if clearImages {
			renderMsgs[start+cnt].Images = nil
		}
	}

	return renderMsgs, media, nil
}

func renderPrompt(m *Model, msgs []api.Message, tools []api.Tool, think *api.ThinkValue) (string, error) {
	if m.Config.Renderer != "" {
		rendererName := resolveRendererName(m)
		rendered, err := renderers.RenderWithRenderer(rendererName, msgs, tools, think)
		if err != nil {
			return "", err
		}
		return rendered, nil
	}

	var b bytes.Buffer
	thinkVal := false
	thinkLevel := ""
	if think != nil {
		thinkVal = think.Bool()
		thinkLevel = think.String()
	}
	if err := m.Template.Execute(&b, template.Values{Messages: msgs, Tools: tools, Think: thinkVal, ThinkLevel: thinkLevel, IsThinkSet: think != nil}); err != nil {
		return "", err
	}
	return b.String(), nil
}

func joinPromptSegments(segments []llm.PromptSegment) string {
	var sb strings.Builder
	for _, s := range segments {
		sb.WriteString(s.Text)
	}
	return sb.String()
}
