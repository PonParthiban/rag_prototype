package prompt

import (
	"strings"
	"testing"

	"pinchain/backend/internal/llm"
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
	if !strings.Contains(sys, "bracketed numbers") || !strings.Contains(sys, "earlier conversation") {
		t.Fatalf("expected citation & history rules in system prompt, got %q", sys)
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

func TestBuildWithHistoryDropsOldestFirst(t *testing.T) {
	results := []retrieval.SearchResult{
		{
			Score: 2.0,
			Chunk: retrieval.Chunk{ID: "notes.txt:0", DocName: "notes.txt", Content: "b is 0.75."},
		},
	}
	oldest := strings.Repeat("x", 450)
	recent := strings.Repeat("y", 450)
	history := []llm.Message{
		{Role: "user", Content: "OLDEST_" + oldest},
		{Role: "assistant", Content: "RECENT_" + recent},
		{Role: "user", Content: "LATEST_Q"},
	}

	_, usr := BuildWithHistory("what about b?", results, history)
	if strings.Contains(usr, "OLDEST_") {
		t.Fatalf("expected oldest history message to be dropped when exceeding 800 chars:\n%s", usr)
	}
	if !strings.Contains(usr, "RECENT_") || !strings.Contains(usr, "LATEST_Q") {
		t.Fatalf("expected newer history messages to be retained:\n%s", usr)
	}

	ctxIdx := strings.Index(usr, "Context:")
	histIdx := strings.Index(usr, "Earlier conversation")
	qIdx := strings.Index(usr, "Question: what about b?")
	if !(ctxIdx < histIdx && histIdx < qIdx) {
		t.Fatalf("expected order Context < Earlier conversation < Question:\n%s", usr)
	}
}
