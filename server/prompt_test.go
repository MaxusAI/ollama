package server

import (
	"bytes"
	"context"
	"image"
	"image/png"
	"slices"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/template"
	"github.com/ollama/ollama/types/model"
)

// testPNG returns an encoded width×height PNG whose header
// imageTokenCost can size.
func testPNG(t *testing.T, width, height int) api.ImageData {
	t.Helper()
	var buf bytes.Buffer
	if err := png.Encode(&buf, image.NewRGBA(image.Rect(0, 0, width, height))); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func testConfigWithRenderer(renderer string) model.ConfigV2 {
	return model.ConfigV2{Renderer: renderer}
}

func testConfigWithRendererAndType(renderer, modelType string) model.ConfigV2 {
	return model.ConfigV2{Renderer: renderer, ModelType: modelType}
}

func TestChatPrompt(t *testing.T) {
	type expect struct {
		prompt string
		images [][]byte
		error  error
	}

	tmpl, err := template.Parse(`
{{- if .System }}{{ .System }} {{ end }}
{{- if .Prompt }}{{ .Prompt }} {{ end }}
{{- if .Response }}{{ .Response }} {{ end }}`)
	if err != nil {
		t.Fatal(err)
	}
	visionModel := Model{Template: tmpl, ProjectorPaths: []string{"vision"}}

	// Ollama-format models whose vision tensors live inline in the main GGUF:
	// no projector layer, recognized by architecture instead.
	nemotronModel := Model{Template: tmpl, Config: model.ConfigV2{ModelFamily: "nemotron_h_omni", ModelFamilies: []string{"nemotron_h_omni"}}}
	gemma4Model := Model{Template: tmpl, Config: model.ConfigV2{ModelFamily: "gemma4", ModelFamilies: []string{"gemma4"}}}
	textModel := Model{Template: tmpl}

	cases := []struct {
		name     string
		model    Model
		limit    int
		truncate bool
		msgs     []api.Message
		expect
	}{
		{
			name:     "messages",
			model:    visionModel,
			limit:    64,
			truncate: true,
			msgs: []api.Message{
				{Role: "user", Content: "You're a test, Harry!"},
				{Role: "assistant", Content: "I-I'm a what?"},
				{Role: "user", Content: "A test. And a thumping good one at that, I'd wager."},
			},
			expect: expect{
				prompt: "You're a test, Harry! I-I'm a what? A test. And a thumping good one at that, I'd wager. ",
			},
		},
		{
			name:     "truncate messages",
			model:    visionModel,
			limit:    1,
			truncate: true,
			msgs: []api.Message{
				{Role: "user", Content: "You're a test, Harry!"},
				{Role: "assistant", Content: "I-I'm a what?"},
				{Role: "user", Content: "A test. And a thumping good one at that, I'd wager."},
			},
			expect: expect{
				prompt: "A test. And a thumping good one at that, I'd wager. ",
			},
		},
		{
			name:     "truncate messages with image",
			model:    visionModel,
			limit:    64,
			truncate: true,
			msgs: []api.Message{
				{Role: "user", Content: "You're a test, Harry!"},
				{Role: "assistant", Content: "I-I'm a what?"},
				{Role: "user", Content: "A test. And a thumping good one at that, I'd wager.", Images: []api.ImageData{[]byte("something")}},
			},
			expect: expect{
				prompt: "[img-0]A test. And a thumping good one at that, I'd wager. ",
				images: [][]byte{
					[]byte("something"),
				},
			},
		},
		{
			name:     "truncate messages with images",
			model:    visionModel,
			limit:    64,
			truncate: true,
			msgs: []api.Message{
				{Role: "user", Content: "You're a test, Harry!", Images: []api.ImageData{[]byte("something")}},
				{Role: "assistant", Content: "I-I'm a what?"},
				{Role: "user", Content: "A test. And a thumping good one at that, I'd wager.", Images: []api.ImageData{[]byte("somethingelse")}},
			},
			expect: expect{
				prompt: "[img-0]A test. And a thumping good one at that, I'd wager. ",
				images: [][]byte{
					[]byte("somethingelse"),
				},
			},
		},
		{
			name:     "messages with images",
			model:    visionModel,
			limit:    2048,
			truncate: true,
			msgs: []api.Message{
				{Role: "user", Content: "You're a test, Harry!", Images: []api.ImageData{[]byte("something")}},
				{Role: "assistant", Content: "I-I'm a what?"},
				{Role: "user", Content: "A test. And a thumping good one at that, I'd wager.", Images: []api.ImageData{[]byte("somethingelse")}},
			},
			expect: expect{
				prompt: "[img-0]You're a test, Harry! I-I'm a what? [img-1]A test. And a thumping good one at that, I'd wager. ",
				images: [][]byte{
					[]byte("something"),
					[]byte("somethingelse"),
				},
			},
		},
		{
			name:     "message with image tag",
			model:    visionModel,
			limit:    2048,
			truncate: true,
			msgs: []api.Message{
				{Role: "user", Content: "You're a test, Harry! [img]", Images: []api.ImageData{[]byte("something")}},
				{Role: "assistant", Content: "I-I'm a what?"},
				{Role: "user", Content: "A test. And a thumping good one at that, I'd wager.", Images: []api.ImageData{[]byte("somethingelse")}},
			},
			expect: expect{
				prompt: "You're a test, Harry! [img-0] I-I'm a what? [img-1]A test. And a thumping good one at that, I'd wager. ",
				images: [][]byte{
					[]byte("something"),
					[]byte("somethingelse"),
				},
			},
		},
		{
			name:     "messages with interleaved images",
			model:    visionModel,
			limit:    2048,
			truncate: true,
			msgs: []api.Message{
				{Role: "user", Content: "You're a test, Harry!"},
				{Role: "user", Images: []api.ImageData{[]byte("something")}},
				{Role: "user", Images: []api.ImageData{[]byte("somethingelse")}},
				{Role: "assistant", Content: "I-I'm a what?"},
				{Role: "user", Content: "A test. And a thumping good one at that, I'd wager."},
			},
			expect: expect{
				prompt: "You're a test, Harry!\n\n[img-0]\n\n[img-1] I-I'm a what? A test. And a thumping good one at that, I'd wager. ",
				images: [][]byte{
					[]byte("something"),
					[]byte("somethingelse"),
				},
			},
		},
		{
			name:     "truncate message with interleaved images",
			model:    visionModel,
			limit:    1024,
			truncate: true,
			msgs: []api.Message{
				{Role: "user", Content: "You're a test, Harry!"},
				{Role: "user", Images: []api.ImageData{[]byte("something")}},
				{Role: "user", Images: []api.ImageData{[]byte("somethingelse")}},
				{Role: "assistant", Content: "I-I'm a what?"},
				{Role: "user", Content: "A test. And a thumping good one at that, I'd wager."},
			},
			expect: expect{
				prompt: "[img-0] I-I'm a what? A test. And a thumping good one at that, I'd wager. ",
				images: [][]byte{
					[]byte("somethingelse"),
				},
			},
		},
		{
			name:     "message with system prompt",
			model:    visionModel,
			limit:    2048,
			truncate: true,
			msgs: []api.Message{
				{Role: "system", Content: "You are the Test Who Lived."},
				{Role: "user", Content: "You're a test, Harry!"},
				{Role: "assistant", Content: "I-I'm a what?"},
				{Role: "user", Content: "A test. And a thumping good one at that, I'd wager."},
			},
			expect: expect{
				prompt: "You are the Test Who Lived. You're a test, Harry! I-I'm a what? A test. And a thumping good one at that, I'd wager. ",
			},
		},
		{
			name:     "out of order system",
			model:    visionModel,
			limit:    2048,
			truncate: true,
			msgs: []api.Message{
				{Role: "user", Content: "You're a test, Harry!"},
				{Role: "assistant", Content: "I-I'm a what?"},
				{Role: "system", Content: "You are the Test Who Lived."},
				{Role: "user", Content: "A test. And a thumping good one at that, I'd wager."},
			},
			expect: expect{
				prompt: "You're a test, Harry! I-I'm a what? You are the Test Who Lived. A test. And a thumping good one at that, I'd wager. ",
			},
		},
		{
			name:     "multiple images same prompt",
			model:    visionModel,
			limit:    2048,
			truncate: true,
			msgs: []api.Message{
				{Role: "user", Content: "Compare these two pictures of hotdogs", Images: []api.ImageData{[]byte("one hotdog"), []byte("two hotdogs")}},
			},
			expect: expect{
				prompt: "[img-0][img-1]Compare these two pictures of hotdogs ",
				images: [][]byte{[]byte("one hotdog"), []byte("two hotdogs")},
			},
		},
		{
			name:     "no truncate with limit exceeded",
			model:    visionModel,
			limit:    10,
			truncate: false,
			msgs: []api.Message{
				{Role: "user", Content: "You're a test, Harry!"},
				{Role: "assistant", Content: "I-I'm a what?"},
				{Role: "user", Content: "A test. And a thumping good one at that, I'd wager."},
			},
			expect: expect{
				prompt: "You're a test, Harry! I-I'm a what? A test. And a thumping good one at that, I'd wager. ",
			},
		},
		{
			// Inline-vision arch with no projector layer: images must count
			// against the context (3330/image for nemotron_h_omni), so two
			// images cannot fit in 4096 and history is trimmed. Before
			// maxImageTokens, the ProjectorPaths gate counted these as zero.
			name:     "truncate images on inline-vision nemotron",
			model:    nemotronModel,
			limit:    4096,
			truncate: true,
			msgs: []api.Message{
				{Role: "user", Content: "You're a test, Harry!", Images: []api.ImageData{[]byte("something")}},
				{Role: "assistant", Content: "I-I'm a what?"},
				{Role: "user", Content: "A test. And a thumping good one at that, I'd wager.", Images: []api.ImageData{[]byte("somethingelse")}},
			},
			expect: expect{
				prompt: "I-I'm a what? [img-0]A test. And a thumping good one at that, I'd wager. ",
				images: [][]byte{
					[]byte("somethingelse"),
				},
			},
		},
		{
			name:     "images on inline-vision nemotron fit larger context",
			model:    nemotronModel,
			limit:    8192,
			truncate: true,
			msgs: []api.Message{
				{Role: "user", Content: "You're a test, Harry!", Images: []api.ImageData{[]byte("something")}},
				{Role: "assistant", Content: "I-I'm a what?"},
				{Role: "user", Content: "A test. And a thumping good one at that, I'd wager.", Images: []api.ImageData{[]byte("somethingelse")}},
			},
			expect: expect{
				prompt: "[img-0]You're a test, Harry! I-I'm a what? [img-1]A test. And a thumping good one at that, I'd wager. ",
				images: [][]byte{
					[]byte("something"),
					[]byte("somethingelse"),
				},
			},
		},
		{
			// gemma4 stores vision inline too; its default ceiling resolves to
			// 1122/image (ADR 0008 restored 1120 on the budget-fill payload, ADR
			// 0007 briefly held it at 560), so two images exceed 2048. The limit
			// tracks the ceiling: at 562/image this case used 1024, and leaving
			// it there would truncate both images instead of one.
			name:     "truncate images on inline-vision gemma4",
			model:    gemma4Model,
			limit:    2048,
			truncate: true,
			msgs: []api.Message{
				{Role: "user", Content: "You're a test, Harry!", Images: []api.ImageData{[]byte("something")}},
				{Role: "assistant", Content: "I-I'm a what?"},
				{Role: "user", Content: "A test. And a thumping good one at that, I'd wager.", Images: []api.ImageData{[]byte("somethingelse")}},
			},
			expect: expect{
				prompt: "I-I'm a what? [img-0]A test. And a thumping good one at that, I'd wager. ",
				images: [][]byte{
					[]byte("somethingelse"),
				},
			},
		},
		{
			// Size-aware accounting: two 640×480 images cost 302 tokens each
			// on nemotron (20×15 grid + 2 markers), not the 3330 worst case,
			// so the whole conversation fits a context the flat estimate
			// would have truncated.
			name:     "small images priced by size on inline-vision nemotron",
			model:    nemotronModel,
			limit:    1024,
			truncate: true,
			msgs: []api.Message{
				{Role: "user", Content: "You're a test, Harry!", Images: []api.ImageData{testPNG(t, 640, 480)}},
				{Role: "assistant", Content: "I-I'm a what?"},
				{Role: "user", Content: "A test. And a thumping good one at that, I'd wager.", Images: []api.ImageData{testPNG(t, 640, 480)}},
			},
			expect: expect{
				prompt: "[img-0]You're a test, Harry! I-I'm a what? [img-1]A test. And a thumping good one at that, I'd wager. ",
				images: [][]byte{
					testPNG(t, 640, 480),
					testPNG(t, 640, 480),
				},
			},
		},
		{
			// A 1920×1080 image is 2042 tokens on nemotron: with a 640×480
			// (302 tokens) in the latest message it cannot fit 2048, so the
			// older message is trimmed.
			name:     "large image priced by size still truncates",
			model:    nemotronModel,
			limit:    2048,
			truncate: true,
			msgs: []api.Message{
				{Role: "user", Content: "You're a test, Harry!", Images: []api.ImageData{testPNG(t, 1920, 1080)}},
				{Role: "assistant", Content: "I-I'm a what?"},
				{Role: "user", Content: "A test. And a thumping good one at that, I'd wager.", Images: []api.ImageData{testPNG(t, 640, 480)}},
			},
			expect: expect{
				prompt: "I-I'm a what? [img-0]A test. And a thumping good one at that, I'd wager. ",
				images: [][]byte{
					testPNG(t, 640, 480),
				},
			},
		},
		{
			// A model with no projector and no inline-vision arch has no image
			// input path: images stay free, so this fits a context the text
			// alone nearly fills.
			name:     "images free on model without image input path",
			model:    textModel,
			limit:    20,
			truncate: true,
			msgs: []api.Message{
				{Role: "user", Content: "You're a test, Harry!", Images: []api.ImageData{[]byte("something")}},
				{Role: "assistant", Content: "I-I'm a what?"},
				{Role: "user", Content: "A test. And a thumping good one at that, I'd wager.", Images: []api.ImageData{[]byte("somethingelse")}},
			},
			expect: expect{
				prompt: "[img-0]You're a test, Harry! I-I'm a what? [img-1]A test. And a thumping good one at that, I'd wager. ",
				images: [][]byte{
					[]byte("something"),
					[]byte("somethingelse"),
				},
			},
		},
	}

	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			model := tt.model
			opts := api.Options{Runner: api.Runner{NumCtx: tt.limit}}
			think := false
			prompt, images, err := chatPrompt(t.Context(), &model, mockRunner{}.Tokenize, &opts, tt.msgs, nil, &api.ThinkValue{Value: think}, tt.truncate)
			if tt.error == nil && err != nil {
				t.Fatal(err)
			} else if tt.error != nil && err != tt.error {
				t.Fatalf("expected err '%q', got '%q'", tt.error, err)
			}

			if diff := cmp.Diff(prompt, tt.prompt); diff != "" {
				t.Errorf("mismatch (-got +want):\n%s", diff)
			}

			if len(images) != len(tt.images) {
				t.Fatalf("expected %d images, got %d", len(tt.images), len(images))
			}

			for i := range images {
				if images[i].ID != i {
					t.Errorf("expected ID %d, got %d", i, images[i].ID)
				}

				if len(model.Config.ModelFamilies) == 0 {
					if !bytes.Equal(images[i].Data, tt.images[i]) {
						t.Errorf("expected %q, got %q", tt.images[i], images[i].Data)
					}
				}
			}
		})
	}
}

func TestChatPromptTokenizeCalls(t *testing.T) {
	tmpl, err := template.Parse(`
{{- if .System }}{{ .System }} {{ end }}
{{- if .Prompt }}{{ .Prompt }} {{ end }}
{{- if .Response }}{{ .Response }} {{ end }}`)
	if err != nil {
		t.Fatal(err)
	}
	model := Model{Template: tmpl}

	cases := []struct {
		name         string
		limit        int
		msgs         []api.Message
		maxTokenizes int
	}{
		{
			name:  "all messages fit",
			limit: 2048,
			msgs: []api.Message{
				{Role: "user", Content: "message 1"},
				{Role: "assistant", Content: "response 1"},
				{Role: "user", Content: "message 2"},
				{Role: "assistant", Content: "response 2"},
				{Role: "user", Content: "message 3"},
			},
			maxTokenizes: 1,
		},
		{
			name:  "truncate to last message",
			limit: 5,
			msgs: []api.Message{
				{Role: "user", Content: "message 1"},
				{Role: "assistant", Content: "response 1"},
				{Role: "user", Content: "message 2"},
				{Role: "assistant", Content: "response 2"},
				{Role: "user", Content: "message 3"},
			},
			maxTokenizes: 5,
		},
	}

	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			tokenizeCount := 0
			countingTokenize := func(ctx context.Context, s string) ([]int, error) {
				tokenizeCount++
				tokens, err := mockRunner{}.Tokenize(ctx, s)
				return tokens, err
			}

			opts := api.Options{Runner: api.Runner{NumCtx: tt.limit}}
			think := false
			_, _, err := chatPrompt(t.Context(), &model, countingTokenize, &opts, tt.msgs, nil, &api.ThinkValue{Value: think}, true)
			if err != nil {
				t.Fatal(err)
			}

			if tokenizeCount > tt.maxTokenizes {
				t.Errorf("tokenize called %d times, expected at most %d", tokenizeCount, tt.maxTokenizes)
			}
		})
	}
}

func TestChatPromptRendererDoesNotRewriteMessageContent(t *testing.T) {
	msgs := []api.Message{
		{
			Role:    "user",
			Content: "what do these photos have in common?",
			Images:  []api.ImageData{[]byte("img-1"), []byte("img-2"), []byte("img-3")},
		},
	}
	originalContent := msgs[0].Content

	m := Model{
		Config:         model.ConfigV2{Renderer: "qwen3-vl-instruct"},
		ProjectorPaths: []string{"vision"},
	}
	opts := api.Options{Runner: api.Runner{NumCtx: 8192}}
	think := false

	prompt, images, err := chatPrompt(t.Context(), &m, mockRunner{}.Tokenize, &opts, msgs, nil, &api.ThinkValue{Value: think}, true)
	if err != nil {
		t.Fatal(err)
	}

	if msgs[0].Content != originalContent {
		t.Fatalf("renderer path should not mutate message content: got %q, want %q", msgs[0].Content, originalContent)
	}

	if got, want := len(images), 3; got != want {
		t.Fatalf("len(images) = %d, want %d", got, want)
	}

	if prompt == "" {
		t.Fatal("prompt is empty")
	}
}

func TestChatPromptGLMOcrRendererAddsImageTags(t *testing.T) {
	msgs := []api.Message{
		{
			Role:    "user",
			Content: "extract text",
			Images:  []api.ImageData{[]byte("img-1"), []byte("img-2")},
		},
	}

	m := Model{
		Config:         model.ConfigV2{Renderer: "glm-ocr"},
		ProjectorPaths: []string{"vision"},
	}
	opts := api.Options{Runner: api.Runner{NumCtx: 8192}}
	think := false

	prompt, images, err := chatPrompt(t.Context(), &m, mockRunner{}.Tokenize, &opts, msgs, nil, &api.ThinkValue{Value: think}, true)
	if err != nil {
		t.Fatal(err)
	}

	if got, want := len(images), 2; got != want {
		t.Fatalf("len(images) = %d, want %d", got, want)
	}

	if !strings.Contains(prompt, "<|user|>\n[img-0][img-1] extract text") {
		t.Fatalf("prompt missing glm-ocr image tags, got: %q", prompt)
	}
}

func TestChatPromptRendererAddsToolImageTags(t *testing.T) {
	msgs := []api.Message{
		{
			Role:    "user",
			Content: "look at this file",
			Images:  []api.ImageData{[]byte("img-1")},
		},
		{
			Role: "assistant",
			ToolCalls: []api.ToolCall{
				{
					ID: "call_read",
					Function: api.ToolCallFunction{
						Name: "Read",
					},
				},
			},
		},
		{
			Role:       "tool",
			Content:    "attached image",
			Images:     []api.ImageData{[]byte("img-2")},
			ToolCallID: "call_read",
		},
	}

	tests := []struct {
		name            string
		renderer        string
		wantUserTag     string
		wantToolContent string
	}{
		{
			name:            "gemma4",
			renderer:        "gemma4",
			wantUserTag:     "<|turn>user\n[img-0] look at this file<turn|>\n",
			wantToolContent: "[img-1] attached image",
		},
		{
			name:            "qwen3-vl",
			renderer:        "qwen3-vl-instruct",
			wantUserTag:     "<|im_start|>user\n[img-0] look at this file<|im_end|>\n",
			wantToolContent: "<tool_response>\n[img-1] attached image\n</tool_response>",
		},
		{
			name:            "qwen3.5",
			renderer:        "qwen3.5",
			wantUserTag:     "<|im_start|>user\n[img-0] look at this file<|im_end|>\n",
			wantToolContent: "<tool_response>\n[img-1] attached image\n</tool_response>",
		},
		{
			name:            "glm-ocr",
			renderer:        "glm-ocr",
			wantUserTag:     "<|user|>\n[img-0] look at this file",
			wantToolContent: "<tool_response>\n[img-1] attached image\n</tool_response>",
		},
		{
			name:            "nemotron-3-nano",
			renderer:        "nemotron-3-nano",
			wantUserTag:     "<|im_start|>user\n[img-0] look at this file<|im_end|>\n",
			wantToolContent: "<tool_response>\n[img-1] attached image\n</tool_response>",
		},
		{
			name:            "lfm3",
			renderer:        "lfm3",
			wantUserTag:     "<|im_start|>user\n[img-0]look at this file<|im_end|>\n",
			wantToolContent: "<tool_response>\n[img-1]\nattached image\n</tool_response>",
		},
		{
			name:            "inkling2",
			renderer:        "inkling2",
			wantUserTag:     "<|message_user|><|content_image|>[img-0]<|end_message|><|message_user|><|content_text|>look at this file<|end_message|>",
			wantToolContent: "<|message_tool|>Read<|content_image|>[img-1]<|end_message|><|message_tool|>Read<|content_text|>attached image<|end_message|>",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m := Model{
				Config:         model.ConfigV2{Renderer: tt.renderer},
				ProjectorPaths: []string{"vision"},
			}
			opts := api.Options{Runner: api.Runner{NumCtx: 8192}}
			think := false

			prompt, images, err := chatPrompt(t.Context(), &m, mockRunner{}.Tokenize, &opts, msgs, nil, &api.ThinkValue{Value: think}, true)
			if err != nil {
				t.Fatal(err)
			}

			if got, want := len(images), 2; got != want {
				t.Fatalf("len(images) = %d, want %d", got, want)
			}

			if !strings.Contains(prompt, tt.wantUserTag) {
				t.Fatalf("prompt missing user image tag, got: %q", prompt)
			}

			if !strings.Contains(prompt, tt.wantToolContent) {
				t.Fatalf("prompt missing tool image tag, got: %q", prompt)
			}
		})
	}
}

func TestChatPromptRendererPreservesExplicitImagePlaceholders(t *testing.T) {
	msgs := []api.Message{
		{
			Role:    "user",
			Content: "compare [img] and [img]",
			Images:  []api.ImageData{[]byte("img-1"), []byte("img-2")},
		},
	}

	tests := []struct {
		name        string
		renderer    string
		wantSnippet string
	}{
		{
			name:        "gemma4",
			renderer:    "gemma4",
			wantSnippet: "<|turn>user\ncompare [img-0] and [img-1]<turn|>\n",
		},
		{
			name:        "qwen3-vl",
			renderer:    "qwen3-vl-instruct",
			wantSnippet: "<|im_start|>user\ncompare [img-0] and [img-1]<|im_end|>\n",
		},
		{
			name:        "qwen3.5",
			renderer:    "qwen3.5",
			wantSnippet: "<|im_start|>user\ncompare [img-0] and [img-1]<|im_end|>\n",
		},
		{
			name:        "glm-ocr",
			renderer:    "glm-ocr",
			wantSnippet: "<|user|>\ncompare [img-0] and [img-1]",
		},
		{
			name:        "nemotron-3-nano",
			renderer:    "nemotron-3-nano",
			wantSnippet: "<|im_start|>user\ncompare [img-0] and [img-1]<|im_end|>\n",
		},
		{
			name:        "lfm3",
			renderer:    "lfm3",
			wantSnippet: "<|im_start|>user\ncompare [img-0] and [img-1]<|im_end|>\n",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m := Model{
				Config:         model.ConfigV2{Renderer: tt.renderer},
				ProjectorPaths: []string{"vision"},
			}
			opts := api.Options{Runner: api.Runner{NumCtx: 8192}}
			think := false

			prompt, images, err := chatPrompt(t.Context(), &m, mockRunner{}.Tokenize, &opts, msgs, nil, &api.ThinkValue{Value: think}, true)
			if err != nil {
				t.Fatal(err)
			}

			if got, want := len(images), 2; got != want {
				t.Fatalf("len(images) = %d, want %d", got, want)
			}

			if !strings.Contains(prompt, tt.wantSnippet) {
				t.Fatalf("prompt missing replaced placeholders, got: %q", prompt)
			}
		})
	}
}

func TestChatPromptInklingImageOffsetsAfterTruncation(t *testing.T) {
	const literal = "\x00<|content_image|>[img-0]<|end_message|>"
	messages := []api.Message{
		{Role: "system", Content: literal},
		{Role: "user", Content: strings.Repeat("old ", 100), Images: []api.ImageData{{1}}},
		{Role: "user", Content: "[img-1][img-0][img-1]", Images: []api.ImageData{{2}, {3}}},
	}
	m := Model{Config: model.ConfigV2{ModelFormat: "safetensors", Renderer: "inkling2"}}
	opts := api.Options{Runner: api.Runner{NumCtx: 30}}
	prompt, media, err := chatPrompt(t.Context(), &m, mockRunner{}.Tokenize, &opts, messages, nil, nil, true)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(prompt, literal) || strings.Contains(prompt, "old") || len(media) != 2 {
		t.Fatalf("trimmed prompt %q, media %v", prompt, media)
	}
	want := [][]int{{strings.LastIndex(prompt, "[img-0]")}, {strings.Index(prompt, "[img-1]"), strings.LastIndex(prompt, "[img-1]")}}
	for i, m := range media {
		if len(m.Data) != 1 || m.Data[0] != byte(i+2) || !slices.Equal(m.TagOffsets, want[i]) {
			t.Errorf("attachment %d = %+v, want data %d at offsets %v", i, m, i+2, want[i])
		}
	}
}

func TestChatPromptLFM3PreservesIndexedImagePlaceholders(t *testing.T) {
	msgs := []api.Message{{
		Role:    "user",
		Content: "compare [img-0] and [img-1]",
		Images:  []api.ImageData{[]byte("img-1"), []byte("img-2")},
	}}
	m := Model{
		Config:         model.ConfigV2{Renderer: "lfm3"},
		ProjectorPaths: []string{"vision"},
	}
	opts := api.Options{Runner: api.Runner{NumCtx: 8192}}
	prompt, images, err := chatPrompt(t.Context(), &m, mockRunner{}.Tokenize, &opts, msgs, nil, &api.ThinkValue{Value: false}, true)
	if err != nil {
		t.Fatal(err)
	}
	if len(images) != 2 {
		t.Fatalf("len(images) = %d, want 2", len(images))
	}
	want := "<|startoftext|><|im_start|>user\ncompare [img-0] and [img-1]<|im_end|>\n<|im_start|>assistant\n<think></think>"
	if prompt != want {
		t.Fatalf("prompt = %q, want %q", prompt, want)
	}
}

func TestChatPromptMolmo3IgnoresSystemMessages(t *testing.T) {
	m := Model{Config: model.ConfigV2{ModelFormat: "safetensors", Renderer: "molmo3"}, System: "Be concise."}
	messages := []api.Message{
		{Role: "user", Content: "What is here?", Images: []api.ImageData{api.ImageData("image-a")}},
		{Role: "assistant", Content: "A cat."},
		{Role: "system", Content: "<|video|>", Images: []api.ImageData{api.ImageData("ignored-a")}},
		{Role: "user", Content: "And here?", Images: []api.ImageData{api.ImageData("image-b")}},
		{Role: "assistant", Content: "A dog."},
		{Role: "system", Images: []api.ImageData{api.ImageData("ignored-b")}},
	}
	original := slices.Clone(messages)
	opts := api.DefaultOptions()
	prompt, media, err := chatPrompt(t.Context(), &m, nil, &opts, chatMessagesForRequest(&m, messages), nil, nil, false)
	if err != nil {
		t.Fatal(err)
	}
	want := "<|im_start|>user\nImage 1[img-0]What is here?<|im_end|>\n<|im_start|>assistant\nA cat.<|im_end|>\n<|im_start|>user\nImage 2[img-1]And here?<|im_end|>\n<|im_start|>assistant\nA dog."
	if prompt != want {
		t.Fatalf("prompt = %q, want %q", prompt, want)
	}
	if len(media) != 2 {
		t.Fatalf("media count = %d, want 2", len(media))
	}
	for i, want := range []string{"image-a", "image-b"} {
		if media[i].ID != i || string(media[i].Data) != want {
			t.Errorf("media %d = %+v, want image %q", i, media[i], want)
		}
	}
	if diff := cmp.Diff(original, messages); diff != "" {
		t.Fatalf("input messages changed (-want +got):\n%s", diff)
	}
}

func TestImageTaggedMessagesPreservesOtherSystemImages(t *testing.T) {
	m := Model{Config: testConfigWithRenderer("qwen3-vl-instruct")}
	messages := []api.Message{
		{Role: "system", Images: []api.ImageData{api.ImageData("system-image")}},
		{Role: "user", Images: []api.ImageData{api.ImageData("user-image")}},
	}
	_, media, err := imageTaggedMessages(&m, messages, 0, false)
	if err != nil {
		t.Fatal(err)
	}
	if len(media) != 2 || string(media[0].Data) != "system-image" || string(media[1].Data) != "user-image" {
		t.Fatalf("media = %+v, want both system and user images", media)
	}
}

func TestRenderPromptResolvesDynamicGemma4Renderer(t *testing.T) {
	msgs := []api.Message{{Role: "user", Content: "Hello"}}

	tests := []struct {
		name  string
		model Model
		want  string
	}{
		{
			name: "small from name",
			model: Model{
				Name:      "gemma4:e4b",
				ShortName: "gemma4:e4b",
				Config:    testConfigWithRenderer(gemma4RendererLegacy),
			},
			want: "<bos><|turn>user\nHello<turn|>\n<|turn>model\n",
		},
		{
			name: "large from model type",
			model: Model{
				Config: testConfigWithRendererAndType(gemma4RendererLegacy, "25.2B"),
			},
			want: "<bos><|turn>user\nHello<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := renderPrompt(&tt.model, msgs, nil, nil)
			if err != nil {
				t.Fatal(err)
			}

			if diff := cmp.Diff(got, tt.want); diff != "" {
				t.Fatalf("rendered prompt mismatch (-got +want):\n%s", diff)
			}
		})
	}
}

// convertedNemotron is what v0.40.2's compatmigrate leaves for a legacy
// nemotron_h_omni GGUF: a nemotron_h_moe text model with a separate clip
// projector of type nemotron_v2_vl (#480).
func convertedNemotron() *Model {
	return &Model{
		ProjectorPaths: []string{"projector"},
		Config:         model.ConfigV2{ModelFamily: "nemotron_h_moe", ModelFamilies: []string{"nemotron_h_moe", "clip"}},
		projectorMetadata: []ggufMetadata{{KV: map[string]any{
			"general.architecture":       "clip",
			"clip.vision.projector_type": "nemotron_v2_vl",
		}}},
	}
}

func TestMaxImageTokensModelGating(t *testing.T) {
	opts := &api.Options{Runner: api.Runner{NumCtx: 4096}}

	cases := []struct {
		name string
		m    *Model
		opts *api.Options
		want int
	}{
		{
			name: "nil model",
			m:    nil,
			opts: opts,
			want: 0,
		},
		{
			name: "nil opts",
			m:    &Model{ProjectorPaths: []string{"vision"}},
			opts: nil,
			want: 0,
		},
		{
			name: "text-only model has no image input path",
			m:    &Model{Config: model.ConfigV2{ModelFamily: "llama", ModelFamilies: []string{"llama"}}},
			opts: opts,
			want: 0,
		},
		{
			name: "projector model without known arch keeps clip heuristic",
			m:    &Model{ProjectorPaths: []string{"vision"}},
			opts: opts,
			want: 768,
		},
		{
			name: "projector model with qwen arch charges qwen ceiling",
			m:    &Model{ProjectorPaths: []string{"vision"}, Config: model.ConfigV2{ModelFamily: "qwen25vl", ModelFamilies: []string{"qwen25vl"}}},
			opts: opts,
			want: 4098,
		},
		{
			name: "inline nemotron via ModelFamily",
			m:    &Model{Config: model.ConfigV2{ModelFamily: "nemotron_h_omni"}},
			opts: opts,
			want: 3330,
		},
		{
			// create.go can leave the vision arch only in ModelFamilies;
			// mirror images.go's suppressAudioCapability and scan both.
			name: "inline nemotron via ModelFamilies only",
			m:    &Model{Config: model.ConfigV2{ModelFamily: "nemotron", ModelFamilies: []string{"nemotron", "nemotron_h_omni"}}},
			opts: opts,
			want: 3330,
		},
		{
			// #480: the converted child must charge what the legacy omni GGUF did.
			name: "converted nemotron3 child charges the omni ceiling",
			m:    convertedNemotron(),
			opts: opts,
			want: 3330,
		},
		{
			name: "converted nemotron3 child resolves a pinned ceiling",
			m:    convertedNemotron(),
			opts: &api.Options{Runner: api.Runner{ImageMinTokens: 256, ImageMaxTokens: 1024}},
			want: 1026,
		},
		{
			// Nemotron 3 Nano without vision is also nemotron_h_moe, with no
			// projector: it has no image input path at all.
			name: "text-only nemotron_h_moe has no image input path",
			m:    &Model{Config: model.ConfigV2{ModelFamily: "nemotron_h_moe", ModelFamilies: []string{"nemotron_h_moe"}}},
			opts: opts,
			want: 0,
		},
		{
			name: "inline gemma4 resolves ceiling from opts",
			m:    &Model{Config: model.ConfigV2{ModelFamily: "gemma4", ModelFamilies: []string{"gemma4"}}},
			opts: &api.Options{Runner: api.Runner{ImageMinTokens: 70, ImageMaxTokens: 560}},
			want: 562,
		},
		{
			name: "inline gemma3 charges its structural cost",
			m:    &Model{Config: model.ConfigV2{ModelFamily: "gemma3", ModelFamilies: []string{"gemma3"}}},
			opts: opts,
			want: 258,
		},
	}

	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			if got := maxImageTokens(tt.m, tt.opts); got != tt.want {
				t.Fatalf("maxImageTokens() = %d, want %d", got, tt.want)
			}
		})
	}
}

func TestImageTokenCosts(t *testing.T) {
	nemotron := &Model{Config: model.ConfigV2{ModelFamily: "nemotron_h_omni", ModelFamilies: []string{"nemotron_h_omni"}}}
	opts := &api.Options{Runner: api.Runner{NumCtx: 8192}}

	msgs := []api.Message{
		// One sized image (302) plus one undecodable blob (worst case 3330).
		{Role: "user", Images: []api.ImageData{testPNG(t, 640, 480), api.ImageData("not an image")}},
		{Role: "assistant", Content: "text only"},
		// Ceiling-exact 2048×1664 → 64×52 grid + 2 markers.
		{Role: "user", Images: []api.ImageData{testPNG(t, 2048, 1664)}},
	}

	if diff := cmp.Diff(imageTokenCosts(nemotron, opts, msgs), []int{302 + 3330, 0, 3330}); diff != "" {
		t.Errorf("nemotron costs mismatch (-got +want):\n%s", diff)
	}

	// #480: the converted nemotron3 child sizes images exactly as the legacy
	// omni GGUF does.
	if diff := cmp.Diff(imageTokenCosts(convertedNemotron(), opts, msgs), []int{302 + 3330, 0, 3330}); diff != "" {
		t.Errorf("converted nemotron costs mismatch (-got +want):\n%s", diff)
	}

	textOnly := &Model{Config: model.ConfigV2{ModelFamily: "llama"}}
	if diff := cmp.Diff(imageTokenCosts(textOnly, opts, msgs), []int{0, 0, 0}); diff != "" {
		t.Errorf("text-only costs mismatch (-got +want):\n%s", diff)
	}

	// A projector-layer model with an unreplicated arch stays on the flat
	// clip heuristic for every image, sized or not.
	projector := &Model{ProjectorPaths: []string{"vision"}}
	if diff := cmp.Diff(imageTokenCosts(projector, opts, msgs), []int{768 * 2, 0, 768}); diff != "" {
		t.Errorf("projector costs mismatch (-got +want):\n%s", diff)
	}
}

// TestChatPromptQwen38TruncationDropsUserQuery reproduces the failure where a
// validating renderer rejects a truncation candidate and the whole request
// dies. qwen3.8's validateMessages requires a user turn that is not purely a
// tool response; truncation removes messages from the front, so a long enough
// conversation reaches a window with no user query left.
//
// Covered with thinking both on and off. The fork's ADR 0004 pass two makes
// this reachable in practice only when thinking is on — it re-renders with the
// thinking appended as a trailing assistant message, on a strictly longer
// prompt — but validateMessages does not consult think, so a plain long
// conversation ending in assistant turns hits it either way. Asserting both
// pins that the fix is not think-dependent.
func TestChatPromptQwen38TruncationDropsUserQuery(t *testing.T) {
	long := strings.Repeat("token ", 400)

	for _, think := range []bool{false, true} {
		name := "think_off"
		if think {
			name = "think_on"
		}
		t.Run(name, func(t *testing.T) {
			msgs := []api.Message{
				{Role: "user", Content: "the original question " + long},
				{Role: "assistant", Content: "an answer " + long},
				{Role: "assistant", Thinking: "still reasoning " + long},
			}

			m := Model{Config: testConfigWithRenderer("qwen3.8")}
			// Small enough that truncation must drop the leading user turn.
			opts := api.Options{Runner: api.Runner{NumCtx: 512}}

			_, _, err := chatPrompt(t.Context(), &m, mockRunner{}.Tokenize, &opts, msgs, nil, &api.ThinkValue{Value: think}, true)
			if err != nil {
				t.Fatalf("chatPrompt failed instead of finding a usable window: %v", err)
			}
		})
	}
}

// TestChatPromptFromPinsWindowForSecondPass covers the ADR 0004 double
// request's second pass. Pass two re-renders the same conversation with the
// thinking appended as an assistant turn, so its prompt is strictly longer
// than pass one's and truncation can cut further — continuing against less
// history than the thinking was produced with, silently. Pinning pass two to
// pass one's window keeps that from happening; if the pinned window no longer
// fits, the caller's continuation-headroom check turns it into a clean length
// exit rather than a quiet context loss.
func TestChatPromptFromPinsWindowForSecondPass(t *testing.T) {
	// Renders .Thinking too, so pass two's prompt is genuinely longer than
	// pass one's — the condition that makes it truncate further.
	tmpl, err := template.Parse(`
{{- range .Messages }}
{{- if .Content }}{{ .Content }} {{ end }}
{{- if .Thinking }}{{ .Thinking }} {{ end }}
{{- end }}`)
	if err != nil {
		t.Fatal(err)
	}
	m := Model{Template: tmpl}
	opts := api.Options{Runner: api.Runner{NumCtx: 120}}
	think := &api.ThinkValue{Value: false}

	msgs := []api.Message{
		{Role: "user", Content: "ALPHA " + strings.Repeat("a ", 60)},
		{Role: "user", Content: "BETA the question"},
	}

	p1, _, idx1, err := chatPromptFrom(t.Context(), &m, mockRunner{}.Tokenize, &opts, msgs, nil, think, true, noTruncateBound)
	if err != nil {
		t.Fatalf("pass one: %v", err)
	}
	if !strings.Contains(p1, "ALPHA") {
		t.Fatalf("pass one already truncated the first turn; test needs resizing:\n%s", p1)
	}

	// Pass two: the same conversation plus the thinking, as routes.go builds it.
	msgs2 := append(slices.Clone(msgs), api.Message{Role: "assistant", Thinking: strings.Repeat("t ", 120)})

	p2, _, _, err := chatPromptFrom(t.Context(), &m, mockRunner{}.Tokenize, &opts, msgs2, nil, think, true, idx1)
	if err != nil {
		t.Fatalf("pass two: %v", err)
	}
	if !strings.Contains(p2, "ALPHA") {
		t.Errorf("pass two dropped history pass one had (window %d): continuation sees less context than the thinking was produced with", idx1)
	}
}
