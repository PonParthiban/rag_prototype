package intent

import (
	"errors"
	"strings"
	"testing"

	"pinchain/backend/internal/retrieval"
)

func TestBuildReply(t *testing.T) {
	docs := []retrieval.DocumentSummary{
		{Name: "notes.txt", Chunks: 1},
		{Name: "pipeline.md", Chunks: 4},
	}

	greet := BuildReply(Greeting, docs, nil)
	for _, want := range []string{"Ask Query", "notes.txt", "pipeline.md", "Try asking:"} {
		if !strings.Contains(greet, want) {
			t.Fatalf("greeting missing %q:\n%s", want, greet)
		}
	}

	caps := BuildReply(Capabilities, docs, nil)
	if !strings.Contains(caps, "Ask Query") || !strings.Contains(caps, "citations") || !strings.Contains(caps, "notes.txt") {
		t.Fatalf("unexpected capabilities reply:\n%s", caps)
	}

	listDocs := BuildReply(ListDocuments, docs, nil)
	if !strings.Contains(listDocs, "Ask Query") || !strings.Contains(listDocs, "pipeline.md") {
		t.Fatalf("unexpected list documents reply:\n%s", listDocs)
	}

	unavailable := BuildReply(Greeting, nil, errors.New("connection refused"))
	if !strings.Contains(unavailable, "document list is unavailable right now") {
		t.Fatalf("expected graceful fallback when Rust is unreachable:\n%s", unavailable)
	}

	if got := BuildReply(Thanks, nil, nil); got == "" {
		t.Fatal("expected non-empty thanks reply")
	}
	if got := BuildReply(Goodbye, nil, nil); got == "" {
		t.Fatal("expected non-empty goodbye reply")
	}
}
