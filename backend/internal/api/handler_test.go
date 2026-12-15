package api

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"pinchain/backend/internal/retrieval"
)

type stubSearcher struct {
	results []retrieval.SearchResult
	err     error
}

func (s *stubSearcher) Search(_ context.Context, _ string, _ int) ([]retrieval.SearchResult, error) {
	return s.results, s.err
}

type stubGenerator struct {
	answer       string
	streamTokens []string
	err          error
	called       bool
}

func (g *stubGenerator) Generate(_ context.Context, _, _ string) (string, error) {
	g.called = true
	return g.answer, g.err
}

func (g *stubGenerator) StreamChat(_ context.Context, _, _ string, onToken func(string) error) error {
	g.called = true
	for _, tok := range g.streamTokens {
		if err := onToken(tok); err != nil {
			return err
		}
	}
	return g.err
}

func TestAskValidation(t *testing.T) {
	h := NewHandler(&stubSearcher{}, &stubGenerator{}).Routes()

	cases := []struct {
		name       string
		body       string
		wantStatus int
	}{
		{"empty question", `{"question":"   "}`, http.StatusBadRequest},
		{"too long", `{"question":"` + strings.Repeat("a", MaxQuestionChars+1) + `"}`, http.StatusBadRequest},
		{"top_k too large", `{"question":"bm25","top_k":99}`, http.StatusBadRequest},
		{"invalid json", `{"question":`, http.StatusBadRequest},
		{"unknown field", `{"question":"bm25","extra":1}`, http.StatusBadRequest},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req := httptest.NewRequest(http.MethodPost, "/api/ask", bytes.NewBufferString(tc.body))
			rec := httptest.NewRecorder()
			h.ServeHTTP(rec, req)
			if rec.Code != tc.wantStatus {
				t.Fatalf("got status %d, want %d (%s)", rec.Code, tc.wantStatus, rec.Body.String())
			}
		})
	}
}

func TestAskSuccessGeneratesGroundedAnswer(t *testing.T) {
	heading := "Architecture"
	llmStub := &stubGenerator{answer: "Go coordinates retrieval and LLM calls [1]."}
	h := NewHandler(&stubSearcher{
		results: []retrieval.SearchResult{
			{
				Score: 1.42,
				Chunk: retrieval.Chunk{
					ID:       "overview.md:1",
					DocName:  "overview.md",
					DocPath:  "../docs/overview.md",
					Position: 1,
					Heading:  &heading,
					Content:  "Go backend calls Rust.",
				},
			},
		},
	}, llmStub).Routes()

	req := httptest.NewRequest(http.MethodPost, "/api/ask", bytes.NewBufferString(`{"question":"What does Go do?"}`))
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d: %s", rec.Code, rec.Body.String())
	}

	var resp AskResponse
	if err := json.NewDecoder(rec.Body).Decode(&resp); err != nil {
		t.Fatalf("decode response: %v", err)
	}
	if !llmStub.called {
		t.Fatal("expected LLM generator to be called")
	}
	if resp.Answer != "Go coordinates retrieval and LLM calls [1]." {
		t.Fatalf("unexpected answer: %q", resp.Answer)
	}
	if len(resp.Sources) != 1 || resp.Sources[0].Label != 1 || resp.Sources[0].ChunkID != "overview.md:1" {
		t.Fatalf("unexpected sources: %+v", resp.Sources)
	}
}

func TestAskZeroResultsSkipsLLM(t *testing.T) {
	llmStub := &stubGenerator{answer: "should not run"}
	h := NewHandler(&stubSearcher{results: nil}, llmStub).Routes()

	req := httptest.NewRequest(http.MethodPost, "/api/ask", bytes.NewBufferString(`{"question":"Kubernetes?"}`))
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d", rec.Code)
	}
	if llmStub.called {
		t.Fatal("expected LLM not to be called when retrieval returns zero chunks")
	}

	var resp AskResponse
	if err := json.NewDecoder(rec.Body).Decode(&resp); err != nil {
		t.Fatalf("decode response: %v", err)
	}
	if resp.Answer != NoContextAnswer {
		t.Fatalf("got %q, want %q", resp.Answer, NoContextAnswer)
	}
}

func TestAskMapsUpstreamErrors(t *testing.T) {
	hTimeout := NewHandler(&stubSearcher{err: context.DeadlineExceeded}, &stubGenerator{}).Routes()
	req1 := httptest.NewRequest(http.MethodPost, "/api/ask", bytes.NewBufferString(`{"question":"bm25"}`))
	rec1 := httptest.NewRecorder()
	hTimeout.ServeHTTP(rec1, req1)
	if rec1.Code != http.StatusGatewayTimeout {
		t.Fatalf("expected 504 on retrieval timeout, got %d", rec1.Code)
	}

	hLLMDown := NewHandler(&stubSearcher{
		results: []retrieval.SearchResult{{Score: 1.0, Chunk: retrieval.Chunk{ID: "a:0", DocName: "a", Content: "x"}}},
	}, &stubGenerator{err: errors.New("connection refused")}).Routes()
	req2 := httptest.NewRequest(http.MethodPost, "/api/ask", bytes.NewBufferString(`{"question":"bm25"}`))
	rec2 := httptest.NewRecorder()
	hLLMDown.ServeHTTP(rec2, req2)
	if rec2.Code != http.StatusBadGateway {
		t.Fatalf("expected 502 on LLM failure, got %d", rec2.Code)
	}
}

func TestAskStreamEmitsSourcesTokensAndDone(t *testing.T) {
	llmStub := &stubGenerator{streamTokens: []string{"BM25 ", "uses k1 [1]."}}
	h := NewHandler(&stubSearcher{
		results: []retrieval.SearchResult{
			{
				Score: 1.2,
				Chunk: retrieval.Chunk{
					ID:      "notes.txt:0",
					DocName: "notes.txt",
					Content: "BM25 defaults k1=1.2.",
				},
			},
		},
	}, llmStub).Routes()

	req := httptest.NewRequest(http.MethodPost, "/api/ask/stream", bytes.NewBufferString(`{"question":"bm25?"}`))
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d", rec.Code)
	}
	if ct := rec.Header().Get("Content-Type"); !strings.HasPrefix(ct, "text/event-stream") {
		t.Fatalf("unexpected Content-Type: %q", ct)
	}

	body := rec.Body.String()
	for _, want := range []string{
		"event: sources\n",
		`"chunk_id":"notes.txt:0"`,
		"event: token\n",
		`"token":"BM25 "`,
		`"token":"uses k1 [1]."`,
		"event: done\n",
	} {
		if !strings.Contains(body, want) {
			t.Fatalf("missing %q in SSE output:\n%s", want, body)
		}
	}
}

func TestAskStreamEmitsErrorEventOnMidStreamFailure(t *testing.T) {
	llmStub := &stubGenerator{
		streamTokens: []string{"partial "},
		err:          errors.New("upstream reset"),
	}
	h := NewHandler(&stubSearcher{
		results: []retrieval.SearchResult{{Score: 1.0, Chunk: retrieval.Chunk{ID: "a:0", DocName: "a", Content: "x"}}},
	}, llmStub).Routes()

	req := httptest.NewRequest(http.MethodPost, "/api/ask/stream", bytes.NewBufferString(`{"question":"test"}`))
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)

	body := rec.Body.String()
	if !strings.Contains(body, "event: error\n") || !strings.Contains(body, `"error":"llm streaming failed"`) {
		t.Fatalf("expected SSE error event, got:\n%s", body)
	}
	if strings.Contains(body, "event: done\n") {
		t.Fatalf("did not expect done event after stream error:\n%s", body)
	}
}
