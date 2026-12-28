package parsers

import "testing"

// Pass one is cut at its first content, which is dropped. None of it may show
// in the answer of pass two, however pass one ended.
func TestGlimmerStartAnswerDropsPassOne(t *testing.T) {
	const answer = `{"answer":"42"}`
	for _, tt := range []struct {
		name, content string
		done          bool
	}{
		{name: "cut mid-answer", content: `{"ans`},
		{name: "the final chunk still arrives", content: `{"ans`, done: true},
		{name: "cut inside a tag", content: `{"ans<|e`},
		{name: "cut after a space", content: "{\n"},
		{name: "cut inside a code block", content: "```json\n{"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			p := &GlimmerParser{}
			p.Init(nil, nil, nil)
			_, thinking, _, err := p.Add(" to=self<|message|>Check the facts.<|eom|><|start|>assistant to=user<|message|>"+tt.content, tt.done)
			if err != nil || thinking != "Check the facts." {
				t.Fatalf("pass one: thinking %q, err %v", thinking, err)
			}
			p.StartAnswer()
			var got string
			for i, r := range answer + "<|eot|>" {
				content, thinking, calls, err := p.Add(string(r), i == len(answer+"<|eot|>")-1)
				if err != nil || thinking != "" || len(calls) != 0 {
					t.Fatalf("pass two: thinking %q, calls %v, err %v", thinking, calls, err)
				}
				got += content
			}
			if got != answer {
				t.Errorf("content = %q, want %q", got, answer)
			}
		})
	}
}
