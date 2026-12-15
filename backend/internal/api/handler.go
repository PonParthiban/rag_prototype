package api

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
	"unicode/utf8"

	"pinchain/backend/internal/intent"
	"pinchain/backend/internal/llm"
	"pinchain/backend/internal/prompt"
	"pinchain/backend/internal/reqid"
	"pinchain/backend/internal/retrieval"
)

const (
	MaxQuestionChars    = 500
	DefaultTopK         = 4
	MaxTopK             = 10
	MaxPromptChunks     = 3
	DefaultMinScore     = 1.5
	DefaultCORSOrigin   = "http://localhost:5173"
	DefaultRateLimitRPS = 2.0
	DefaultRateBurst    = 5
	MaxRequestBytes     = 24 * 1024
	MaxHistoryInput     = 20
	MaxHistoryKept      = 4
	MaxHistoryItemChars = 500
	RetrievalTimeout    = 5 * time.Second
	LLMTimeout          = 90 * time.Second
	HealthTimeout       = 2 * time.Second
	NoContextAnswer     = "The provided documents do not contain the answer."
)

type Config struct {
	MinScore         float64
	CORSOrigin       string
	RetrievalTimeout time.Duration
	LLMTimeout       time.Duration
	MaxQuestionChars int
	MaxPromptChunks  int
	RateLimitRPS     float64
	RateLimitBurst   int
}

func DefaultConfig() Config {
	return Config{
		MinScore:         DefaultMinScore,
		CORSOrigin:       DefaultCORSOrigin,
		RetrievalTimeout: RetrievalTimeout,
		LLMTimeout:       LLMTimeout,
		MaxQuestionChars: MaxQuestionChars,
		MaxPromptChunks:  MaxPromptChunks,
		RateLimitRPS:     DefaultRateLimitRPS,
		RateLimitBurst:   DefaultRateBurst,
	}
}

// Searcher decouples HTTP handlers from the concrete retrieval client for testing.
type Searcher interface {
	Search(ctx context.Context, query string, topK int) ([]retrieval.SearchResult, error)
	Documents(ctx context.Context) ([]retrieval.DocumentSummary, error)
	Health(ctx context.Context) error
}

// Generator decouples HTTP handlers from the llama.cpp client for testing.
type Generator interface {
	Generate(ctx context.Context, systemPrompt, userPrompt string) (string, error)
	StreamChat(ctx context.Context, systemPrompt, userPrompt string, onToken func(string) error) error
	Health(ctx context.Context) error
}

// QueryRewriter rewrites follow-up questions into standalone search queries.
type QueryRewriter interface {
	Rewrite(ctx context.Context, history []llm.Message, question string) (string, error)
}

type AskRequest struct {
	Question string        `json:"question"`
	TopK     int           `json:"top_k,omitempty"`
	History  []llm.Message `json:"history,omitempty"`
}

type Source struct {
	Label    int     `json:"label"`
	ChunkID  string  `json:"chunk_id"`
	DocName  string  `json:"doc_name"`
	Position int     `json:"position"`
	Heading  *string `json:"heading,omitempty"`
	Score    float64 `json:"score"`
	Content  string  `json:"content"`
}

type AskResponse struct {
	Question    string   `json:"question"`
	Answer      string   `json:"answer"`
	Sources     []Source `json:"sources"`
	SearchedFor string   `json:"searched_for,omitempty"`
}

type ErrorResponse struct {
	Error string `json:"error"`
}

type UpstreamStatus struct {
	Reachable bool   `json:"reachable"`
	Error     string `json:"error,omitempty"`
}

type HealthResponse struct {
	Status    string         `json:"status"`
	Retrieval UpstreamStatus `json:"retrieval"`
	LLM       UpstreamStatus `json:"llm"`
}

type Handler struct {
	retriever Searcher
	llm       Generator
	rewriter  QueryRewriter
	cfg       Config
	genSem    chan struct{}
	limiter   *ipLimiter
}

func NewHandler(retriever Searcher, llm Generator, rewriter QueryRewriter, cfg Config) *Handler {
	if cfg.RetrievalTimeout <= 0 {
		cfg.RetrievalTimeout = RetrievalTimeout
	}
	if cfg.LLMTimeout <= 0 {
		cfg.LLMTimeout = LLMTimeout
	}
	if cfg.MaxQuestionChars <= 0 {
		cfg.MaxQuestionChars = MaxQuestionChars
	}
	if cfg.MaxPromptChunks <= 0 {
		cfg.MaxPromptChunks = MaxPromptChunks
	}
	if strings.TrimSpace(cfg.CORSOrigin) == "" {
		cfg.CORSOrigin = DefaultCORSOrigin
	}
	return &Handler{
		retriever: retriever,
		llm:       llm,
		rewriter:  rewriter,
		cfg:       cfg,
		genSem:    make(chan struct{}, 1),
		limiter:   newIPLimiter(cfg.RateLimitRPS, cfg.RateLimitBurst),
	}
}

func (h *Handler) Routes() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /health", h.handleHealth)
	mux.HandleFunc("GET /api/documents", h.handleDocuments)
	mux.Handle("POST /api/ask", h.withRateLimit(http.HandlerFunc(h.handleAsk)))
	mux.Handle("POST /api/ask/stream", h.withRateLimit(http.HandlerFunc(h.handleAskStream)))
	return h.withRequestID(withCORS(h.cfg.CORSOrigin, mux))
}

func (h *Handler) handleHealth(w http.ResponseWriter, r *http.Request) {
	ctx, cancel := context.WithTimeout(r.Context(), HealthTimeout)
	defer cancel()

	retStatus := UpstreamStatus{Reachable: true}
	if err := h.retriever.Health(ctx); err != nil {
		retStatus = UpstreamStatus{Reachable: false, Error: err.Error()}
	}

	llmStatus := UpstreamStatus{Reachable: true}
	if err := h.llm.Health(ctx); err != nil {
		llmStatus = UpstreamStatus{Reachable: false, Error: err.Error()}
	}

	status := http.StatusOK
	overall := "ok"
	if !retStatus.Reachable || !llmStatus.Reachable {
		status = http.StatusServiceUnavailable
		overall = "degraded"
	}

	writeJSON(w, status, HealthResponse{
		Status:    overall,
		Retrieval: retStatus,
		LLM:       llmStatus,
	})
}

func (h *Handler) handleDocuments(w http.ResponseWriter, r *http.Request) {
	ctx, cancel := context.WithTimeout(r.Context(), h.cfg.RetrievalTimeout)
	defer cancel()

	docs, err := h.retriever.Documents(ctx)
	if err != nil {
		handleUpstreamError(w, r.Context(), "retrieval service", err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"documents": docs})
}

func (h *Handler) handleAsk(w http.ResponseWriter, r *http.Request) {
	logger := reqid.Logger(r.Context())

	question, topK, history, ok := h.parseAndValidateAsk(w, r)
	if !ok {
		return
	}

	kind := intent.Classify(question)
	logger.Debug("classified question intent", "intent", kind.String())
	if kind != intent.Normal {
		reply, ok := h.buildIntentReply(r.Context(), kind)
		if !ok {
			return
		}
		writeJSON(w, http.StatusOK, AskResponse{
			Question: question,
			Answer:   reply,
			Sources:  []Source{},
		})
		return
	}

	var releaseGen func()
	if h.needsRewrite(history) {
		rel, ok := h.tryAcquireGenSlot(w, logger)
		if !ok {
			return
		}
		releaseGen = rel
		defer releaseGen()
	}

	searchQuery, searchedFor, ok := h.rewriteQuery(r.Context(), history, question)
	if !ok {
		return
	}

	results, ok := h.retrieveFilteredChunks(w, r, searchQuery, topK)
	if !ok {
		return
	}

	sources := buildSources(results)
	if len(sources) == 0 {
		writeJSON(w, http.StatusOK, AskResponse{
			Question: question,
			Answer:   NoContextAnswer,
			Sources:  []Source{},
		})
		return
	}

	if releaseGen == nil {
		rel, ok := h.tryAcquireGenSlot(w, logger)
		if !ok {
			return
		}
		defer rel()
	}

	sysPrompt, userPrompt := prompt.BuildWithHistory(question, results, history)
	llmCtx, llmCancel := context.WithTimeout(r.Context(), h.cfg.LLMTimeout)
	defer llmCancel()

	answer, err := h.llm.Generate(llmCtx, sysPrompt, userPrompt)
	if err != nil {
		handleUpstreamError(w, r.Context(), "llm service", err)
		return
	}

	answer, invalid := sanitizeCitations(answer, len(sources))
	if len(invalid) > 0 {
		logger.Warn("stripped invalid citations", "invalid_labels", invalid, "max_label", len(sources))
	}

	if isRefusal(answer) {
		sources = []Source{}
	}

	writeJSON(w, http.StatusOK, AskResponse{
		Question:    question,
		Answer:      answer,
		Sources:     sources,
		SearchedFor: searchedFor,
	})
}

func (h *Handler) handleAskStream(w http.ResponseWriter, r *http.Request) {
	logger := reqid.Logger(r.Context())

	question, topK, history, ok := h.parseAndValidateAsk(w, r)
	if !ok {
		return
	}

	kind := intent.Classify(question)
	logger.Debug("classified question intent", "intent", kind.String())
	if kind != intent.Normal {
		reply, ok := h.buildIntentReply(r.Context(), kind)
		if !ok {
			return
		}
		flusher, ok := prepareSSE(w)
		if !ok {
			return
		}
		_ = writeSSEEvent(w, flusher, "token", map[string]string{"token": reply})
		_ = writeSSEEvent(w, flusher, "done", map[string]bool{"done": true})
		return
	}

	var releaseGen func()
	if h.needsRewrite(history) {
		rel, ok := h.tryAcquireGenSlot(w, logger)
		if !ok {
			return
		}
		releaseGen = rel
		defer releaseGen()
	}

	searchQuery, searchedFor, ok := h.rewriteQuery(r.Context(), history, question)
	if !ok {
		return
	}

	results, ok := h.retrieveFilteredChunks(w, r, searchQuery, topK)
	if !ok {
		return
	}

	sources := buildSources(results)
	if len(sources) > 0 && releaseGen == nil {
		rel, ok := h.tryAcquireGenSlot(w, logger)
		if !ok {
			return
		}
		defer rel()
	}

	flusher, ok := prepareSSE(w)
	if !ok {
		return
	}

	if err := writeSSEEvent(w, flusher, "sources", map[string]any{
		"question": question,
		"sources":  sources,
	}); err != nil {
		return
	}

	if len(sources) == 0 {
		_ = writeSSEEvent(w, flusher, "token", map[string]string{"token": NoContextAnswer})
		_ = writeSSEEvent(w, flusher, "done", map[string]bool{"done": true})
		return
	}

	if searchedFor != "" {
		if err := writeSSEEvent(w, flusher, "searched_for", map[string]string{"query": searchedFor}); err != nil {
			return
		}
	}

	sysPrompt, userPrompt := prompt.BuildWithHistory(question, results, history)
	llmCtx, llmCancel := context.WithTimeout(r.Context(), h.cfg.LLMTimeout)
	defer llmCancel()

	var fullAnswer strings.Builder
	err := h.llm.StreamChat(llmCtx, sysPrompt, userPrompt, func(token string) error {
		fullAnswer.WriteString(token)
		return writeSSEEvent(w, flusher, "token", map[string]string{"token": token})
	})
	if err != nil {
		if errors.Is(err, context.Canceled) || errors.Is(r.Context().Err(), context.Canceled) {
			return
		}
		msg := "llm streaming failed"
		if errors.Is(err, context.DeadlineExceeded) {
			msg = "llm service timed out"
		}
		logger.Warn("llm streaming error", "error", err)
		_ = writeSSEEvent(w, flusher, "error", ErrorResponse{Error: msg})
		return
	}

	finalAnswer, invalid := sanitizeCitations(fullAnswer.String(), len(sources))
	if len(invalid) > 0 {
		logger.Warn("stripped invalid citations", "invalid_labels", invalid, "max_label", len(sources))
		_ = writeSSEEvent(w, flusher, "corrected_answer", map[string]string{"answer": finalAnswer})
	}

	if isRefusal(finalAnswer) {
		_ = writeSSEEvent(w, flusher, "sources", map[string]any{
			"question": question,
			"sources":  []Source{},
		})
	}

	_ = writeSSEEvent(w, flusher, "done", map[string]bool{"done": true})
}

func (h *Handler) needsRewrite(history []llm.Message) bool {
	return h.rewriter != nil && len(history) > 0
}

func (h *Handler) tryAcquireGenSlot(w http.ResponseWriter, logger interface{ Warn(string, ...any) }) (func(), bool) {
	select {
	case h.genSem <- struct{}{}:
		return func() { <-h.genSem }, true
	default:
		logger.Warn("rejected concurrent generation request")
		writeJSON(w, http.StatusTooManyRequests, ErrorResponse{Error: "busy, try again"})
		return nil, false
	}
}

func (h *Handler) rewriteQuery(ctx context.Context, history []llm.Message, question string) (searchQuery string, searchedFor string, ok bool) {
	if !h.needsRewrite(history) {
		return question, "", true
	}

	rewritten, err := h.rewriter.Rewrite(ctx, history, question)
	if errors.Is(ctx.Err(), context.Canceled) {
		return "", "", false
	}

	usedFallback := err != nil
	reqid.Logger(ctx).Debug("query rewrite",
		"original_question", question,
		"rewritten_query", rewritten,
		"fallback_used", usedFallback,
	)

	if rewritten == "" {
		return question, "", true
	}
	if rewritten != question {
		return rewritten, rewritten, true
	}
	return question, "", true
}

func (h *Handler) buildIntentReply(ctx context.Context, kind intent.Intent) (string, bool) {
	if kind == intent.Thanks || kind == intent.Goodbye {
		return intent.BuildReply(kind, nil, nil), true
	}

	docCtx, cancel := context.WithTimeout(ctx, h.cfg.RetrievalTimeout)
	defer cancel()

	docs, err := h.retriever.Documents(docCtx)
	if errors.Is(ctx.Err(), context.Canceled) {
		return "", false
	}
	return intent.BuildReply(kind, docs, err), true
}

func prepareSSE(w http.ResponseWriter) (http.Flusher, bool) {
	flusher, ok := w.(http.Flusher)
	if !ok {
		writeJSON(w, http.StatusInternalServerError, ErrorResponse{Error: "streaming unsupported"})
		return nil, false
	}

	// Clear the server-wide WriteTimeout for this SSE response; llmCtx bounds duration.
	rc := http.NewResponseController(w)
	_ = rc.SetWriteDeadline(time.Time{})

	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.WriteHeader(http.StatusOK)
	return flusher, true
}

func (h *Handler) retrieveFilteredChunks(w http.ResponseWriter, r *http.Request, question string, topK int) ([]retrieval.SearchResult, bool) {
	retCtx, retCancel := context.WithTimeout(r.Context(), h.cfg.RetrievalTimeout)
	defer retCancel()

	logger := reqid.Logger(r.Context())
	results, err := h.retriever.Search(retCtx, question, topK)
	if err != nil {
		handleUpstreamError(w, r.Context(), "retrieval service", err)
		return nil, false
	}

	kept := make([]retrieval.SearchResult, 0, min(len(results), h.cfg.MaxPromptChunks))
	for _, res := range results {
		pass := res.Score >= h.cfg.MinScore
		logger.Debug("retrieved chunk score",
			"chunk_id", res.Chunk.ID,
			"score", res.Score,
			"min_score", h.cfg.MinScore,
			"kept", pass,
		)
		if pass && len(kept) < h.cfg.MaxPromptChunks {
			kept = append(kept, res)
		}
	}

	return kept, true
}

func isRefusal(answer string) bool {
	lower := strings.ToLower(strings.TrimSpace(answer))
	return strings.Contains(lower, "do not contain the answer") ||
		strings.Contains(lower, "don't contain the answer")
}

func (h *Handler) parseAndValidateAsk(w http.ResponseWriter, r *http.Request) (string, int, []llm.Message, bool) {
	r.Body = http.MaxBytesReader(w, r.Body, MaxRequestBytes)

	var req AskRequest
	dec := json.NewDecoder(r.Body)
	dec.DisallowUnknownFields()
	if err := dec.Decode(&req); err != nil {
		var maxErr *http.MaxBytesError
		if errors.As(err, &maxErr) {
			writeJSON(w, http.StatusRequestEntityTooLarge, ErrorResponse{Error: "request body too large"})
			return "", 0, nil, false
		}
		writeJSON(w, http.StatusBadRequest, ErrorResponse{Error: "invalid JSON request body"})
		return "", 0, nil, false
	}
	if err := dec.Decode(&struct{}{}); !errors.Is(err, io.EOF) {
		writeJSON(w, http.StatusBadRequest, ErrorResponse{Error: "request body must contain a single JSON object"})
		return "", 0, nil, false
	}

	question := strings.TrimSpace(req.Question)
	if question == "" {
		writeJSON(w, http.StatusBadRequest, ErrorResponse{Error: "question must not be empty"})
		return "", 0, nil, false
	}
	if utf8.RuneCountInString(question) > h.cfg.MaxQuestionChars {
		writeJSON(w, http.StatusBadRequest, ErrorResponse{Error: fmt.Sprintf("question exceeds %d characters", h.cfg.MaxQuestionChars)})
		return "", 0, nil, false
	}

	topK := req.TopK
	if topK == 0 {
		topK = DefaultTopK
	}
	if topK < 1 || topK > MaxTopK {
		writeJSON(w, http.StatusBadRequest, ErrorResponse{Error: "top_k must be between 1 and 10"})
		return "", 0, nil, false
	}

	history, errMsg := validateHistory(req.History)
	if errMsg != "" {
		writeJSON(w, http.StatusBadRequest, ErrorResponse{Error: errMsg})
		return "", 0, nil, false
	}

	return question, topK, history, true
}

func validateHistory(raw []llm.Message) ([]llm.Message, string) {
	if len(raw) == 0 {
		return nil, ""
	}
	if len(raw) > MaxHistoryInput {
		return nil, "history exceeds maximum length"
	}

	cleaned := make([]llm.Message, 0, len(raw))
	for _, msg := range raw {
		if msg.Role != "user" && msg.Role != "assistant" {
			return nil, "history role must be user or assistant"
		}
		content := strings.TrimSpace(msg.Content)
		if content == "" {
			return nil, "history content must not be empty"
		}
		if utf8.RuneCountInString(content) > MaxHistoryItemChars {
			runes := []rune(content)
			content = string(runes[:MaxHistoryItemChars])
		}
		cleaned = append(cleaned, llm.Message{
			Role:    msg.Role,
			Content: content,
		})
	}

	if len(cleaned) > MaxHistoryKept {
		cleaned = cleaned[len(cleaned)-MaxHistoryKept:]
	}
	return cleaned, ""
}

func writeSSEEvent(w http.ResponseWriter, flusher http.Flusher, event string, payload any) error {
	data, err := json.Marshal(payload)
	if err != nil {
		return err
	}
	if _, err := fmt.Fprintf(w, "event: %s\ndata: %s\n\n", event, data); err != nil {
		return err
	}
	flusher.Flush()
	return nil
}

func buildSources(results []retrieval.SearchResult) []Source {
	sources := make([]Source, 0, len(results))
	for i, res := range results {
		sources = append(sources, Source{
			Label:    i + 1,
			ChunkID:  res.Chunk.ID,
			DocName:  res.Chunk.DocName,
			Position: res.Chunk.Position,
			Heading:  res.Chunk.Heading,
			Score:    res.Score,
			Content:  res.Chunk.Content,
		})
	}
	return sources
}

func handleUpstreamError(w http.ResponseWriter, ctx context.Context, service string, err error) {
	logger := reqid.Logger(ctx)
	switch {
	case errors.Is(err, context.Canceled):
		return
	case errors.Is(err, context.DeadlineExceeded):
		logger.Warn("upstream timeout", "service", service, "error", err)
		writeJSON(w, http.StatusGatewayTimeout, ErrorResponse{Error: service + " timed out"})
	default:
		logger.Warn("upstream error", "service", service, "error", err)
		writeJSON(w, http.StatusBadGateway, ErrorResponse{Error: service + " unavailable"})
	}
}

func (h *Handler) withRequestID(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		id := reqid.Sanitize(r.Header.Get(reqid.Header))
		ctx := reqid.WithContext(r.Context(), id)
		w.Header().Set(reqid.Header, id)

		reqid.Logger(ctx).Debug("incoming request", "method", r.Method, "path", r.URL.Path)
		next.ServeHTTP(w, r.WithContext(ctx))
	})
}

func (h *Handler) withRateLimit(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !h.limiter.allow(clientIP(r)) {
			reqid.Logger(r.Context()).Warn("rate limit exceeded", "ip", clientIP(r))
			writeJSON(w, http.StatusTooManyRequests, ErrorResponse{Error: "rate limit exceeded, try again shortly"})
			return
		}
		next.ServeHTTP(w, r)
	})
}

func writeJSON(w http.ResponseWriter, status int, payload any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(payload)
}

func withCORS(allowedOrigin string, next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Access-Control-Allow-Origin", allowedOrigin)
		w.Header().Set("Vary", "Origin")
		w.Header().Set("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
		w.Header().Set("Access-Control-Allow-Headers", "Content-Type, X-Request-ID")
		if r.Method == http.MethodOptions {
			w.WriteHeader(http.StatusNoContent)
			return
		}
		next.ServeHTTP(w, r)
	})
}
