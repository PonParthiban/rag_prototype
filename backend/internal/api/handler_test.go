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
	results      []retrieval.SearchResult
	docs         []retrieval.DocumentSummary
	err          error
	docsErr      error
	searchCalled bool
}

func (s *stubSearcher) Search(_ context.Context, _ string, _ int) ([]retrieval.SearchResult, error) {
	s.searchCalled = true
	return s.results, s.err
}

func (s *stubSearcher) Documents(_ context.Context) ([]retrieval.DocumentSummary, error) {
	if s.docsErr != nil {
		return nil, s.docsErr
	}
	return s.docs, s.err
}

type stubGenerator struct {
	answer       string
	streamTokens []string
	err          error
	called       bool
	lastUserPrompt string
}

func (g *stubGenerator) Generate(_ context.Context, _, userPrompt string) (string, error) {
	g.called = true
	g.lastUserPrompt = userPrompt
	return g.answer, g.err
}

func (g *stubGenerator) StreamChat(_ context.Context, _, userPrompt string, onToken func(string) error) error {
	g.called = true
	g.lastUserPrompt = userPrompt
	for _, tok := range g.streamTokens {
		if err := onToken(tok); err != nil {
			return err
		}
	}
	return g.err
}

func TestAskValidation(t *testing.T) {
	h := NewHandler(&stubSearcher{}, &stubGenerator{}, DefaultMinScore).Routes()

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

func TestAskSuccessGeneratesGroundedAnswerAndCapsAtThree(t *testing.T) {
	heading := "Architecture"
	llmStub := &stubGenerator{answer: "Go coordinates retrieval and LLM calls [1]."}
	h := NewHandler(&stubSearcher{
		results: []retrieval.SearchResult{
			{Score: 2.1, Chunk: retrieval.Chunk{ID: "c1", DocName: "a.md", Position: 0, Heading: &heading, Content: "Chunk 1"}},
			{Score: 1.9, Chunk: retrieval.Chunk{ID: "c2", DocName: "a.md", Position: 1, Content: "Chunk 2"}},
			{Score: 1.7, Chunk: retrieval.Chunk{ID: "c3", DocName: "a.md", Position: 2, Content: "Chunk 3"}},
			{Score: 1.6, Chunk: retrieval.Chunk{ID: "c4", DocName: "a.md", Position: 3, Content: "Chunk 4"}},
			{Score: 0.9, Chunk: retrieval.Chunk{ID: "c5", DocName: "a.md", Position: 4, Content: "Low score"}},
		},
	}, llmStub, DefaultMinScore).Routes()

	req := httptest.NewRequest(http.MethodPost, "/api/ask", bytes.NewBufferString(`{"question":"What does Go do?","top_k":5}`))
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
	if len(resp.Sources) != 3 {
		t.Fatalf("expected 3 capped sources, got %d", len(resp.Sources))
	}
	if strings.Contains(llmStub.lastUserPrompt, "Chunk 4") || strings.Contains(llmStub.lastUserPrompt, "Low score") {
		t.Fatalf("prompt should cap at 3 chunks above threshold, got:\n%s", llmStub.lastUserPrompt)
	}
}

func TestAskBelowMinScoreSkipsLLMAndReturnsEmptySources(t *testing.T) {
	llmStub := &stubGenerator{answer: "should not run"}
	h := NewHandler(&stubSearcher{
		results: []retrieval.SearchResult{
			{Score: 1.2, Chunk: retrieval.Chunk{ID: "a:0", DocName: "a.txt", Content: "weak match"}},
		},
	}, llmStub, 1.5).Routes()

	req := httptest.NewRequest(http.MethodPost, "/api/ask", bytes.NewBufferString(`{"question":"Kubernetes?"}`))
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d", rec.Code)
	}
	if llmStub.called {
		t.Fatal("expected LLM not to be called when all chunks score below minScore")
	}

	var resp AskResponse
	if err := json.NewDecoder(rec.Body).Decode(&resp); err != nil {
		t.Fatalf("decode response: %v", err)
	}
	if resp.Answer != NoContextAnswer {
		t.Fatalf("got %q, want %q", resp.Answer, NoContextAnswer)
	}
	if len(resp.Sources) != 0 {
		t.Fatalf("expected empty sources on refusal, got %+v", resp.Sources)
	}
}

func TestAskModelRefusalClearsSources(t *testing.T) {
	llmStub := &stubGenerator{answer: "The provided documents do not contain the answer."}
	h := NewHandler(&stubSearcher{
		results: []retrieval.SearchResult{
			{Score: 2.0, Chunk: retrieval.Chunk{ID: "a:0", DocName: "a.txt", Content: "unrelated"}},
		},
	}, llmStub, 1.5).Routes()

	req := httptest.NewRequest(http.MethodPost, "/api/ask", bytes.NewBufferString(`{"question":"Capital of France?"}`))
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)

	var resp AskResponse
	if err := json.NewDecoder(rec.Body).Decode(&resp); err != nil {
		t.Fatalf("decode response: %v", err)
	}
	if len(resp.Sources) != 0 {
		t.Fatalf("expected empty sources when model refuses, got %+v", resp.Sources)
	}
}

func TestAskMapsUpstreamErrors(t *testing.T) {
	hTimeout := NewHandler(&stubSearcher{err: context.DeadlineExceeded}, &stubGenerator{}, DefaultMinScore).Routes()
	req1 := httptest.NewRequest(http.MethodPost, "/api/ask", bytes.NewBufferString(`{"question":"bm25"}`))
	rec1 := httptest.NewRecorder()
	hTimeout.ServeHTTP(rec1, req1)
	if rec1.Code != http.StatusGatewayTimeout {
		t.Fatalf("expected 504 on retrieval timeout, got %d", rec1.Code)
	}

	hLLMDown := NewHandler(&stubSearcher{
		results: []retrieval.SearchResult{{Score: 2.0, Chunk: retrieval.Chunk{ID: "a:0", DocName: "a", Content: "x"}}},
	}, &stubGenerator{err: errors.New("connection refused")}, DefaultMinScore).Routes()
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
				Score: 2.0,
				Chunk: retrieval.Chunk{
					ID:      "notes.txt:0",
					DocName: "notes.txt",
					Content: "BM25 defaults k1=1.2.",
				},
			},
		},
	}, llmStub, DefaultMinScore).Routes()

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

func TestAskStreamClearsSourcesOnModelRefusal(t *testing.T) {
	llmStub := &stubGenerator{streamTokens: []string{"The provided documents ", "do not contain the answer."}}
	h := NewHandler(&stubSearcher{
		results: []retrieval.SearchResult{
			{Score: 2.0, Chunk: retrieval.Chunk{ID: "notes.txt:0", DocName: "notes.txt", Content: "BM25 notes"}},
		},
	}, llmStub, DefaultMinScore).Routes()

	req := httptest.NewRequest(http.MethodPost, "/api/ask/stream", bytes.NewBufferString(`{"question":"Who won?"}`))
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)

	body := rec.Body.String()
	if !strings.Contains(body, `event: sources`+"\n"+`data: {"question":"Who won?","sources":[]}`) {
		t.Fatalf("expected trailing empty sources event on model refusal, got:\n%s", body)
	}
}

func TestAskStreamEmitsErrorEventOnMidStreamFailure(t *testing.T) {
	llmStub := &stubGenerator{
		streamTokens: []string{"partial "},
		err:          errors.New("upstream reset"),
	}
	h := NewHandler(&stubSearcher{
		results: []retrieval.SearchResult{{Score: 2.0, Chunk: retrieval.Chunk{ID: "a:0", DocName: "a", Content: "x"}}},
	}, llmStub, DefaultMinScore).Routes()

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

func TestDocumentsProxiesList(t *testing.T) {
	h := NewHandler(&stubSearcher{
		docs: []retrieval.DocumentSummary{{Name: "notes.txt", Chunks: 1}},
	}, &stubGenerator{}, DefaultMinScore).Routes()

	req := httptest.NewRequest(http.MethodGet, "/api/documents", nil)
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d: %s", rec.Code, rec.Body.String())
	}
	if !strings.Contains(rec.Body.String(), `"name":"notes.txt"`) {
		t.Fatalf("unexpected body: %s", rec.Body.String())
	}
}

func TestAskIntentSkipsSearchAndLLM(t *testing.T) {
	searcher := &stubSearcher{
		docs: []retrieval.DocumentSummary{{Name: "notes.txt", Chunks: 1}},
	}
	llmStub := &stubGenerator{answer: "should not run"}
	h := NewHandler(searcher, llmStub, DefaultMinScore).Routes()

	req := httptest.NewRequest(http.MethodPost, "/api/ask", bytes.NewBufferString(`{"question":"hello"}`))
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d: %s", rec.Code, rec.Body.String())
	}
	if searcher.searchCalled || llmStub.called {
		t.Fatalf("expected search and LLM to be skipped for Greeting (search=%v, llm=%v)", searcher.searchCalled, llmStub.called)
	}

	var resp AskResponse
	if err := json.NewDecoder(rec.Body).Decode(&resp); err != nil {
		t.Fatalf("decode response: %v", err)
	}
	if !strings.Contains(resp.Answer, "notes.txt") || len(resp.Sources) != 0 {
		t.Fatalf("unexpected greeting response: %+v", resp)
	}
}

func TestAskIntentStillRepliesWhenRustUnreachable(t *testing.T) {
	searcher := &stubSearcher{docsErr: errors.New("connection refused")}
	llmStub := &stubGenerator{}
	h := NewHandler(searcher, llmStub, DefaultMinScore).Routes()

	req := httptest.NewRequest(http.MethodPost, "/api/ask", bytes.NewBufferString(`{"question":"hello"}`))
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200 even when Rust /documents fails, got %d", rec.Code)
	}
	var resp AskResponse
	_ = json.NewDecoder(rec.Body).Decode(&resp)
	if !strings.Contains(resp.Answer, "unavailable right now") || len(resp.Sources) != 0 {
		t.Fatalf("unexpected fallback reply: %+v", resp)
	}
}

func TestAskStreamIntentEmitsTokenAndDone(t *testing.T) {
	searcher := &stubSearcher{
		docs: []retrieval.DocumentSummary{{Name: "overview.md", Chunks: 2}},
	}
	llmStub := &stubGenerator{}
	h := NewHandler(searcher, llmStub, DefaultMinScore).Routes()

	req := httptest.NewRequest(http.MethodPost, "/api/ask/stream", bytes.NewBufferString(`{"question":"what files do you have?"}`))
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d", rec.Code)
	}
	if searcher.searchCalled || llmStub.called {
		t.Fatal("expected search and LLM to be skipped on stream intent")
	}
	body := rec.Body.String()
	if !strings.Contains(body, "event: token\n") || !strings.Contains(body, "overview.md") || !strings.Contains(body, "event: done\n") {
		t.Fatalf("unexpected SSE body:\n%s", body)
	}
	if strings.Contains(body, "event: sources\n") {
		t.Fatalf("did not expect sources event for canned SSE reply:\n%s", body)
	}
}

func TestAskNormalPhraseWithGreetingPrefixUsesRAG(t *testing.T) {
	searcher := &stubSearcher{
		results: []retrieval.SearchResult{
			{Score: 2.2, Chunk: retrieval.Chunk{ID: "a:0", DocName: "a.md", Content: "Rust hello world"}},
		},
	}
	llmStub := &stubGenerator{answer: "A Rust hello world program prints hello [1]."}
	h := NewHandler(searcher, llmStub, DefaultMinScore).Routes()

	req := httptest.NewRequest(http.MethodPost, "/api/ask", bytes.NewBufferString(`{"question":"hello world program in rust"}`))
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)

	if !searcher.searchCalled || !llmStub.called {
		t.Fatal("expected 'hello world program in rust' to run normal RAG")
	}
}
