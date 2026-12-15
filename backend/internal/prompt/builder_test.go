package prompt

import (
	"strings"
	"testing"

	"pinchain/backend/internal/retrieval"
)

func TestBuildIncludesLabelsAndLocation(t *testing.T) {
	heading := "Go Backend Coordinator"
	results := []retrieval.SearchResult{
		{
			Score: 1.1,
			Chunk: retrieval.Chunk{
				ID:      "notes.txt:0",
				DocName: "notes.txt",
				Heading: nil,
				Content: "BM25 defaults: k1=1.2, b=0.75.",
			},
		},
		{
			Score: 0.9,
			Chunk: retrieval.Chunk{
				ID:      "pipeline.md:0",
				DocName: "pipeline.md",
				Heading: &heading,
				Content: "Go validates requests.",
			},
		},
	}

	sys, usr := Build("What are the BM25 defaults?", results)
	if !strings.Contains(sys, "bracketed numbers") {
		t.Fatalf("expected citation instruction in system prompt, got %q", sys)
	}
	if !strings.Contains(usr, "[1] (notes.txt)\nBM25 defaults: k1=1.2, b=0.75.") {
		t.Fatalf("missing formatted [1] block in user prompt:\n%s", usr)
	}
	if !strings.Contains(usr, "[2] (pipeline.md > Go Backend Coordinator)\nGo validates requests.") {
		t.Fatalf("missing formatted [2] block in user prompt:\n%s", usr)
	}
	if !strings.HasSuffix(usr, "Question: What are the BM25 defaults?") {
		t.Fatalf("expected trailing question in user prompt:\n%s", usr)
	}
}
