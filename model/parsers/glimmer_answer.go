package parsers

// StartAnswer puts the parser at the start of an answer whose header,
// " to=user<|message|>", is already in the prompt. Fork-only: the two-pass
// think+format flow (OLLAMA_FORMAT_TWO_PASS, ADR 0004) cuts pass one at its
// first content, drops that content and generates the answer again. What the
// parser still holds of the dropped text would otherwise end up in the answer:
// a tag it had read half of, or the blank line that separates two messages.
func (p *GlimmerParser) StartAnswer() {
	*p = GlimmerParser{
		tools:        p.tools,
		emitThinking: p.emitThinking,
		callIndex:    p.callIndex,
		started:      true,
		to:           "user",
	}
}
