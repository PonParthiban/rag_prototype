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

	"pinchain/backend/internal/llm"
	"pinchain/backend/internal/reqid"
	"pinchain/backend/internal/retrieval"
)

type stubSearcher struct {
	results      []retrieval.SearchResult
	docs         []retrieval.DocumentSummary
	err          error
	docsErr      error
	healthErr    error
	searchCalled bool
	lastQuery    string
}

func (s *stubSearcher) Search(_ context.Context, query string, _ int) ([]retrieval.SearchResult, error) {
	s.searchCalled = true
	s.lastQuery = query
	return s.results, s.err
}

func (s *stubSearcher) Documents(_ context.Context) ([]retrieval.DocumentSummary, error) {
	if s.docsErr != nil {
		return nil, s.docsErr
	}
	return s.docs, s.err
}

func (s *stubSearcher) Health(_ context.Context) error {
	return s.healthErr
}

type stubGenerator struct {
	answer         string
	streamTokens   []string
	err            error
	healthErr      error
	called         bool
	lastUserPrompt string
	started        chan struct{}
	release        chan struct{}
}

func (g *stubGenerator) Generate(_ context.Context, _, userPrompt string) (string, error) {
	g.called = true
	g.lastUserPrompt = userPrompt
	if g.started != nil {
		close(g.started)
	}
	if g.release != nil {
		<-g.release
	}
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

func (g *stubGenerator) Health(_ context.Context) error {
	return g.healthErr
}

type stubRewriter struct {
	out    string
	err    error
	called bool
}

func (r *stubRewriter) Rewrite(_ context.Context, _ []llm.Message, question string) (string, error) {
	r.called = true
	if r.out == "" {
		return question, r.err
	}
	return r.out, r.err
}

func testConfig() Config {
	cfg := DefaultConfig()
	cfg.RateLimitRPS = 0 // disable rate limit unless specifically tested
	return cfg
}

func TestAskValidation(t *testing.T) {
	h := NewHandler(&stubSearcher{}, &stubGenerator{}, nil, testConfig()).Routes()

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
		{"invalid history role", `{"question":"bm25","history":[{"role":"system","content":"hi"}]}`, http.StatusBadRequest},
		{"empty history content", `{"question":"bm25","history":[{"role":"user","content":"  "}]}`, http.StatusBadRequest},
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

func TestAskHistoryTruncatesAndKeepsLastFour(t *testing.T) {
	searcher := &stubSearcher{
		results: []retrieval.SearchResult{
			{Score: 2.0, Chunk: retrieval.Chunk{ID: "notes.txt:0", DocName: "notes.txt", Content: "b is 0.75."}},
		},
	}
	llmStub := &stubGenerator{answer: "b is 0.75 [1]."}
	rw := &stubRewriter{out: "What is BM25 parameter b?"}
	h := NewHandler(searcher, llmStub, rw, testConfig()).Routes()

	longMsg := strings.Repeat("a", 550)
	body := `{
		"question": "what about b?",
		"history": [
			{"role":"user","content":"MSG_1_DROPPED"},
			{"role":"assistant","content":"MSG_2_DROPPED"},
			{"role":"user","content":"MSG_3_KEPT"},
			{"role":"assistant","content":"` + longMsg + `"},
			{"role":"user","content":"MSG_5_KEPT"},
			{"role":"assistant","content":"MSG_6_KEPT"}
		]
	}`
	req := httptest.NewRequest(http.MethodPost, "/api/ask", bytes.NewBufferString(body))
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d: %s", rec.Code, rec.Body.String())
	}
	if searcher.lastQuery != "What is BM25 parameter b?" {
		t.Fatalf("expected Rust searched with rewritten query, got %q", searcher.lastQuery)
	}
	if !strings.HasSuffix(llmStub.lastUserPrompt, "Question: what about b?") {
		t.Fatalf("expected prompt to keep original question, got:\n%s", llmStub.lastUserPrompt)
	}
	if strings.Contains(llmStub.lastUserPrompt, "MSG_1_DROPPED") || strings.Contains(llmStub.lastUserPrompt, "MSG_2_DROPPED") {
		t.Fatalf("expected only last 4 history messages kept:\n%s", llmStub.lastUserPrompt)
	}

	var resp AskResponse
	_ = json.NewDecoder(rec.Body).Decode(&resp)
	if resp.SearchedFor != "What is BM25 parameter b?" {
		t.Fatalf("expected searched_for in JSON response, got %q", resp.SearchedFor)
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
	}, llmStub, nil, testConfig()).Routes()

	req := httptest.NewRequest(http.MethodPost, "/api/ask", bytes.NewBufferString(`{"question":"What does Go do?","top_k":5}`))
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d: %s", rec.Code, rec.Body.String())
	}
	if rec.Header().Get(reqid.Header) == "" {
		t.Fatalf("expected %s header on response", reqid.Header)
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
	if resp.SearchedFor != "" {
		t.Fatalf("expected no searched_for without rewrite, got %q", resp.SearchedFor)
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
	}, llmStub, nil, testConfig()).Routes()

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
	if resp.Answer != NoContextAnswer || len(resp.Sources) != 0 {
		t.Fatalf("unexpected refusal response: %+v", resp)
	}
}

func TestAskModelRefusalClearsSources(t *testing.T) {
	llmStub := &stubGenerator{answer: "The provided documents do not contain the answer."}
	h := NewHandler(&stubSearcher{
		results: []retrieval.SearchResult{
			{Score: 2.0, Chunk: retrieval.Chunk{ID: "a:0", DocName: "a.txt", Content: "unrelated"}},
		},
	}, llmStub, nil, testConfig()).Routes()

	req := httptest.NewRequest(http.MethodPost, "/api/ask", bytes.NewBufferString(`{"question":"Capital of France?"}`))
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)

	var resp AskResponse
	_ = json.NewDecoder(rec.Body).Decode(&resp)
	if len(resp.Sources) != 0 {
		t.Fatalf("expected empty sources when model refuses, got %+v", resp.Sources)
	}
}

func TestAskMapsUpstreamErrors(t *testing.T) {
	hTimeout := NewHandler(&stubSearcher{err: context.DeadlineExceeded}, &stubGenerator{}, nil, testConfig()).Routes()
	req1 := httptest.NewRequest(http.MethodPost, "/api/ask", bytes.NewBufferString(`{"question":"bm25"}`))
	rec1 := httptest.NewRecorder()
	hTimeout.ServeHTTP(rec1, req1)
	if rec1.Code != http.StatusGatewayTimeout {
		t.Fatalf("expected 504 on retrieval timeout, got %d", rec1.Code)
	}

	hLLMDown := NewHandler(&stubSearcher{
		results: []retrieval.SearchResult{{Score: 2.0, Chunk: retrieval.Chunk{ID: "a:0", DocName: "a", Content: "x"}}},
	}, &stubGenerator{err: errors.New("connection refused")}, nil, testConfig()).Routes()
	req2 := httptest.NewRequest(http.MethodPost, "/api/ask", bytes.NewBufferString(`{"question":"bm25"}`))
	rec2 := httptest.NewRecorder()
	hLLMDown.ServeHTTP(rec2, req2)
	if rec2.Code != http.StatusBadGateway {
		t.Fatalf("expected 502 on LLM failure, got %d", rec2.Code)
	}
}

func TestAskStreamEmitsSourcesSearchedForTokensAndDone(t *testing.T) {
	llmStub := &stubGenerator{streamTokens: []string{"b is ", "0.75 [1]."}}
	rw := &stubRewriter{out: "BM25 parameter b"}
	h := NewHandler(&stubSearcher{
		results: []retrieval.SearchResult{
			{
				Score: 2.0,
				Chunk: retrieval.Chunk{
					ID:      "notes.txt:0",
					DocName: "notes.txt",
					Content: "BM25 defaults k1=1.2, b=0.75.",
				},
			},
		},
	}, llmStub, rw, testConfig()).Routes()

	req := httptest.NewRequest(http.MethodPost, "/api/ask/stream", bytes.NewBufferString(`{
		"question":"what about b?",
		"history":[{"role":"user","content":"What are the default BM25 parameters?"}]
	}`))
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
		"event: searched_for\n",
		`"query":"BM25 parameter b"`,
		"event: token\n",
		`"token":"b is "`,
		`"token":"0.75 [1]."`,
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
	}, llmStub, nil, testConfig()).Routes()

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
	}, llmStub, nil, testConfig()).Routes()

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
	}, &stubGenerator{}, nil, testConfig()).Routes()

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

func TestAskIntentSkipsSearchRewriteAndLLM(t *testing.T) {
	searcher := &stubSearcher{
		docs: []retrieval.DocumentSummary{{Name: "notes.txt", Chunks: 1}},
	}
	llmStub := &stubGenerator{answer: "should not run"}
	rw := &stubRewriter{out: "should not rewrite"}
	h := NewHandler(searcher, llmStub, rw, testConfig()).Routes()

	req := httptest.NewRequest(http.MethodPost, "/api/ask", bytes.NewBufferString(`{
		"question":"hello",
		"history":[{"role":"user","content":"What is BM25?"}]
	}`))
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d: %s", rec.Code, rec.Body.String())
	}
	if searcher.searchCalled || llmStub.called || rw.called {
		t.Fatalf("expected search, rewrite, and LLM skipped for Greeting (search=%v, rw=%v, llm=%v)", searcher.searchCalled, rw.called, llmStub.called)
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
	h := NewHandler(searcher, llmStub, nil, testConfig()).Routes()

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
	h := NewHandler(searcher, llmStub, nil, testConfig()).Routes()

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
	h := NewHandler(searcher, llmStub, nil, testConfig()).Routes()

	req := httptest.NewRequest(http.MethodPost, "/api/ask", bytes.NewBufferString(`{"question":"hello world program in rust"}`))
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)

	if !searcher.searchCalled || !llmStub.called {
		t.Fatal("expected 'hello world program in rust' to run normal RAG")
	}
}

func TestAskHidesDocPathAndStripsInvalidCitations(t *testing.T) {
	searcher := &stubSearcher{
		results: []retrieval.SearchResult{
			{
				Score: 2.5,
				Chunk: retrieval.Chunk{
					ID:      "notes.txt:0",
					DocName: "notes.txt",
					DocPath: "/secret/internal/docs/notes.txt",
					Content: "k1 is 1.2.",
				},
			},
		},
	}
	llmStub := &stubGenerator{answer: "k1 is 1.2 [1] and b is 0.75 [9]."}
	h := NewHandler(searcher, llmStub, nil, testConfig()).Routes()

	req := httptest.NewRequest(http.MethodPost, "/api/ask", bytes.NewBufferString(`{"question":"What is k1?"}`))
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)

	rawBody := rec.Body.String()
	if strings.Contains(rawBody, "doc_path") || strings.Contains(rawBody, "/secret/internal") {
		t.Fatalf("response must not expose doc_path: %s", rawBody)
	}

	var resp AskResponse
	if err := json.NewDecoder(strings.NewReader(rawBody)).Decode(&resp); err != nil {
		t.Fatalf("decode response: %v", err)
	}
	if resp.Answer != "k1 is 1.2 [1] and b is 0.75." {
		t.Fatalf("expected invalid [9] stripped, got %q", resp.Answer)
	}
	if len(resp.Sources) != 1 || resp.Sources[0].DocName != "notes.txt" {
		t.Fatalf("expected doc_name preserved, got %+v", resp.Sources)
	}
}

func TestAskStreamHidesDocPathAndEmitsCorrectedAnswerWhenInvalidCitationRemoved(t *testing.T) {
	searcher := &stubSearcher{
		results: []retrieval.SearchResult{
			{
				Score: 2.5,
				Chunk: retrieval.Chunk{
					ID:      "notes.txt:0",
					DocName: "notes.txt",
					DocPath: "/secret/internal/docs/notes.txt",
					Content: "k1 is 1.2.",
				},
			},
		},
	}
	llmStub := &stubGenerator{streamTokens: []string{"k1 is 1.2 [1]", " [4]."}}
	h := NewHandler(searcher, llmStub, nil, testConfig()).Routes()

	req := httptest.NewRequest(http.MethodPost, "/api/ask/stream", bytes.NewBufferString(`{"question":"What is k1?"}`))
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)

	body := rec.Body.String()
	if strings.Contains(body, "doc_path") || strings.Contains(body, "/secret/internal") {
		t.Fatalf("SSE output must not expose doc_path:\n%s", body)
	}
	if !strings.Contains(body, `event: corrected_answer`+"\n"+`data: {"answer":"k1 is 1.2 [1]."}`) {
		t.Fatalf("expected corrected_answer SSE event, got:\n%s", body)
	}
}

func TestAskStreamSkipsCorrectedAnswerWhenAllCitationsValid(t *testing.T) {
	searcher := &stubSearcher{
		results: []retrieval.SearchResult{
			{Score: 2.5, Chunk: retrieval.Chunk{ID: "notes.txt:0", DocName: "notes.txt", Content: "k1 is 1.2."}},
		},
	}
	llmStub := &stubGenerator{streamTokens: []string{"k1 is 1.2 [1]."}}
	h := NewHandler(searcher, llmStub, nil, testConfig()).Routes()

	req := httptest.NewRequest(http.MethodPost, "/api/ask/stream", bytes.NewBufferString(`{"question":"What is k1?"}`))
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)

	if strings.Contains(rec.Body.String(), "event: corrected_answer") {
		t.Fatalf("did not expect corrected_answer when citations are valid:\n%s", rec.Body.String())
	}
}

func TestHealthReportsUpstreamReachability(t *testing.T) {
	hOK := NewHandler(&stubSearcher{}, &stubGenerator{}, nil, testConfig()).Routes()
	req := httptest.NewRequest(http.MethodGet, "/health", nil)
	rec := httptest.NewRecorder()
	hOK.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200 when both upstreams ok, got %d", rec.Code)
	}

	hDeg := NewHandler(&stubSearcher{}, &stubGenerator{healthErr: errors.New("down")}, nil, testConfig()).Routes()
	rec2 := httptest.NewRecorder()
	hDeg.ServeHTTP(rec2, req)
	if rec2.Code != http.StatusServiceUnavailable {
		t.Fatalf("expected 503 when llm unreachable, got %d", rec2.Code)
	}
	var hr HealthResponse
	_ = json.NewDecoder(rec2.Body).Decode(&hr)
	if hr.Status != "degraded" || !hr.Retrieval.Reachable || hr.LLM.Reachable {
		t.Fatalf("unexpected health response: %+v", hr)
	}
}

func TestConcurrencyLimitRejectsSecondGenerationWith429(t *testing.T) {
	started := make(chan struct{})
	release := make(chan struct{})
	llmStub := &stubGenerator{answer: "ok [1].", started: started, release: release}
	searcher := &stubSearcher{
		results: []retrieval.SearchResult{{Score: 2.0, Chunk: retrieval.Chunk{ID: "a:0", DocName: "a", Content: "x"}}},
	}
	h := NewHandler(searcher, llmStub, nil, testConfig()).Routes()

	done := make(chan int, 1)
	go func() {
		req := httptest.NewRequest(http.MethodPost, "/api/ask", bytes.NewBufferString(`{"question":"first"}`))
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		done <- rec.Code
	}()

	<-started

	req2 := httptest.NewRequest(http.MethodPost, "/api/ask", bytes.NewBufferString(`{"question":"second"}`))
	rec2 := httptest.NewRecorder()
	h.ServeHTTP(rec2, req2)

	close(release)
	if firstCode := <-done; firstCode != http.StatusOK {
		t.Fatalf("expected first request 200, got %d", firstCode)
	}
	if rec2.Code != http.StatusTooManyRequests || !strings.Contains(rec2.Body.String(), "busy, try again") {
		t.Fatalf("expected 429 busy, try again for concurrent request, got %d: %s", rec2.Code, rec2.Body.String())
	}
}

func TestRateLimitAndCORSOrigin(t *testing.T) {
	cfg := testConfig()
	cfg.RateLimitRPS = 0.001
	cfg.RateLimitBurst = 2
	cfg.CORSOrigin = "http://127.0.0.1:5173"

	h := NewHandler(&stubSearcher{}, &stubGenerator{}, nil, cfg).Routes()

	for i := 0; i < 2; i++ {
		req := httptest.NewRequest(http.MethodPost, "/api/ask", bytes.NewBufferString(`{"question":"thanks"}`))
		req.RemoteAddr = "10.0.0.5:1234"
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("burst request %d expected 200, got %d", i+1, rec.Code)
		}
		if got := rec.Header().Get("Access-Control-Allow-Origin"); got != "http://127.0.0.1:5173" {
			t.Fatalf("unexpected CORS origin: %q", got)
		}
	}

	req3 := httptest.NewRequest(http.MethodPost, "/api/ask", bytes.NewBufferString(`{"question":"thanks"}`))
	req3.RemoteAddr = "10.0.0.5:9999"
	rec3 := httptest.NewRecorder()
	h.ServeHTTP(rec3, req3)
	if rec3.Code != http.StatusTooManyRequests {
		t.Fatalf("expected 429 after burst exhausted, got %d", rec3.Code)
	}
}
