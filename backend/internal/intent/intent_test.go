package intent

import "testing"

func TestClassify(t *testing.T) {
	cases := []struct {
		input string
		want  Intent
	}{
		// Greetings
		{"hi", Greeting},
		{"Hello!", Greeting},
		{"hey there", Greeting},
		{"yo bot", Greeting},
		{"Good morning, Pinchain!", Greeting},
		{"hello ask query", Greeting},
		{"Good morning, Ask Query!", Greeting},
		{"good afternoon", Greeting},
		{"good evening", Greeting},

		// Capabilities
		{"what can you do?", Capabilities},
		{"what do you do", Capabilities},
		{"what u do", Capabilities},
		{"who are you?", Capabilities},
		{"help", Capabilities},
		{"help me", Capabilities},
		{"please help", Capabilities},
		{"how does this work?", Capabilities},
		{"what can i ask", Capabilities},

		// ListDocuments
		{"what files", ListDocuments},
		{"what files do you have?", ListDocuments},
		{"which documents", ListDocuments},
		{"what docs?", ListDocuments},
		{"what file u hv", ListDocuments},
		{"list documents please", ListDocuments},
		{"what do you know?", ListDocuments},

		// Thanks & Goodbye
		{"thanks!", Thanks},
		{"thank you pls", Thanks},
		{"thx", Thanks},
		{"bye", Goodbye},
		{"goodbye bot", Goodbye},
		{"see you", Goodbye},

		// Negative cases -> must remain Normal
		{"what are the default BM25 parameters?", Normal},
		{"hello world program in rust", Normal},
		{"help me understand BM25 scoring", Normal},
		{"what do you know about chunking overlap", Normal},
		{"please", Normal},
		{"", Normal},
		{"hi there can you explain how BM25 calculates inverse document frequency across chunks", Normal},
	}

	for _, tc := range cases {
		t.Run(tc.input, func(t *testing.T) {
			got := Classify(tc.input)
			if got != tc.want {
				t.Fatalf("Classify(%q) = %v, want %v", tc.input, got, tc.want)
			}
		})
	}
}
