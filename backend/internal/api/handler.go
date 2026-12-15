package api

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"strings"
	"time"
	"unicode/utf8"

	"pinchain/backend/internal/intent"
	"pinchain/backend/internal/prompt"
	"pinchain/backend/internal/retrieval"
)

const (
	MaxQuestionChars = 500
	DefaultTopK      = 4
	MaxTopK          = 10
	MaxPromptChunks  = 3
	DefaultMinScore  = 1.5
	MaxRequestBytes  = 16 * 1024
	RetrievalTimeout = 5 * time.Second
	LLMTimeout       = 90 * time.Second
	NoContextAnswer  = "The provided documents do not contain the answer."
)

// Searcher decouples HTTP handlers from the concrete retrieval client for testing.
type Searcher interface {
	Search(ctx context.Context, query string, topK int) ([]retrieval.SearchResult, error)
	Documents(ctx context.Context) ([]retrieval.DocumentSummary, error)
}

// Generator decouples HTTP handlers from the llama.cpp client for testing.
type Generator interface {
	Generate(ctx context.Context, systemPrompt, userPrompt string) (string, error)
	StreamChat(ctx context.Context, systemPrompt, userPrompt string, onToken func(string) error) error
}

type AskRequest struct {
	Question string `json:"question"`
	TopK     int    `json:"top_k,omitempty"`
}

type Source struct {
	Label    int     `json:"label"`
	ChunkID  string  `json:"chunk_id"`
	DocName  string  `json:"doc_name"`
	DocPath  string  `json:"doc_path"`
	Position int     `json:"position"`
	Heading  *string `json:"heading,omitempty"`
	Score    float64 `json:"score"`
	Content  string  `json:"content"`
}

type AskResponse struct {
	Question string   `json:"question"`
	Answer   string   `json:"answer"`
	Sources  []Source `json:"sources"`
}

type ErrorResponse struct {
	Error string `json:"error"`
}

type Handler struct {
	retriever Searcher
	llm       Generator
	minScore  float64
}

func NewHandler(retriever Searcher, llm Generator, minScore float64) *Handler {
	return &Handler{
		retriever: retriever,
		llm:       llm,
		minScore:  minScore,
	}
}

func (h *Handler) Routes() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /health", h.handleHealth)
	mux.HandleFunc("GET /api/documents", h.handleDocuments)
	mux.HandleFunc("POST /api/ask", h.handleAsk)
	mux.HandleFunc("POST /api/ask/stream", h.handleAskStream)
	return withCORS(mux)
}

func (h *Handler) handleHealth(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, map[string]string{"status": "ok"})
}

func (h *Handler) handleDocuments(w http.ResponseWriter, r *http.Request) {
	ctx, cancel := context.WithTimeout(r.Context(), RetrievalTimeout)
	defer cancel()

	docs, err := h.retriever.Documents(ctx)
	if err != nil {
		handleUpstreamError(w, "retrieval service", err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"documents": docs})
}

func (h *Handler) handleAsk(w http.ResponseWriter, r *http.Request) {
	question, topK, ok := parseAndValidateAsk(w, r)
	if !ok {
		return
	}

	kind := intent.Classify(question)
	slog.Debug("classified question intent", "intent", kind.String())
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

	results, ok := h.retrieveFilteredChunks(w, r, question, topK)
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

	sysPrompt, userPrompt := prompt.Build(question, results)
	llmCtx, llmCancel := context.WithTimeout(r.Context(), LLMTimeout)
	defer llmCancel()

	answer, err := h.llm.Generate(llmCtx, sysPrompt, userPrompt)
	if err != nil {
		handleUpstreamError(w, "llm service", err)
		return
	}

	if isRefusal(answer) {
		sources = []Source{}
	}

	writeJSON(w, http.StatusOK, AskResponse{
		Question: question,
		Answer:   answer,
		Sources:  sources,
	})
}

func (h *Handler) handleAskStream(w http.ResponseWriter, r *http.Request) {
	question, topK, ok := parseAndValidateAsk(w, r)
	if !ok {
		return
	}

	kind := intent.Classify(question)
	slog.Debug("classified question intent", "intent", kind.String())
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

	results, ok := h.retrieveFilteredChunks(w, r, question, topK)
	if !ok {
		return
	}

	flusher, ok := prepareSSE(w)
	if !ok {
		return
	}

	sources := buildSources(results)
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

	sysPrompt, userPrompt := prompt.Build(question, results)
	llmCtx, llmCancel := context.WithTimeout(r.Context(), LLMTimeout)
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
		_ = writeSSEEvent(w, flusher, "error", ErrorResponse{Error: msg})
		return
	}

	if isRefusal(fullAnswer.String()) {
		_ = writeSSEEvent(w, flusher, "sources", map[string]any{
			"question": question,
			"sources":  []Source{},
		})
	}

	_ = writeSSEEvent(w, flusher, "done", map[string]bool{"done": true})
}

func (h *Handler) buildIntentReply(ctx context.Context, kind intent.Intent) (string, bool) {
	if kind == intent.Thanks || kind == intent.Goodbye {
		return intent.BuildReply(kind, nil, nil), true
	}

	docCtx, cancel := context.WithTimeout(ctx, RetrievalTimeout)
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
	retCtx, retCancel := context.WithTimeout(r.Context(), RetrievalTimeout)
	defer retCancel()

	results, err := h.retriever.Search(retCtx, question, topK)
	if err != nil {
		handleUpstreamError(w, "retrieval service", err)
		return nil, false
	}

	kept := make([]retrieval.SearchResult, 0, min(len(results), MaxPromptChunks))
	for _, res := range results {
		pass := res.Score >= h.minScore
		slog.Debug("retrieved chunk score",
			"chunk_id", res.Chunk.ID,
			"score", res.Score,
			"min_score", h.minScore,
			"kept", pass,
		)
		if pass && len(kept) < MaxPromptChunks {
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

func parseAndValidateAsk(w http.ResponseWriter, r *http.Request) (string, int, bool) {
	r.Body = http.MaxBytesReader(w, r.Body, MaxRequestBytes)

	var req AskRequest
	dec := json.NewDecoder(r.Body)
	dec.DisallowUnknownFields()
	if err := dec.Decode(&req); err != nil {
		var maxErr *http.MaxBytesError
		if errors.As(err, &maxErr) {
			writeJSON(w, http.StatusRequestEntityTooLarge, ErrorResponse{Error: "request body too large"})
			return "", 0, false
		}
		writeJSON(w, http.StatusBadRequest, ErrorResponse{Error: "invalid JSON request body"})
		return "", 0, false
	}
	if err := dec.Decode(&struct{}{}); !errors.Is(err, io.EOF) {
		writeJSON(w, http.StatusBadRequest, ErrorResponse{Error: "request body must contain a single JSON object"})
		return "", 0, false
	}

	question := strings.TrimSpace(req.Question)
	if question == "" {
		writeJSON(w, http.StatusBadRequest, ErrorResponse{Error: "question must not be empty"})
		return "", 0, false
	}
	if utf8.RuneCountInString(question) > MaxQuestionChars {
		writeJSON(w, http.StatusBadRequest, ErrorResponse{Error: "question exceeds 500 characters"})
		return "", 0, false
	}

	topK := req.TopK
	if topK == 0 {
		topK = DefaultTopK
	}
	if topK < 1 || topK > MaxTopK {
		writeJSON(w, http.StatusBadRequest, ErrorResponse{Error: "top_k must be between 1 and 10"})
		return "", 0, false
	}

	return question, topK, true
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
			DocPath:  res.Chunk.DocPath,
			Position: res.Chunk.Position,
			Heading:  res.Chunk.Heading,
			Score:    res.Score,
			Content:  res.Chunk.Content,
		})
	}
	return sources
}

func handleUpstreamError(w http.ResponseWriter, service string, err error) {
	switch {
	case errors.Is(err, context.Canceled):
		return
	case errors.Is(err, context.DeadlineExceeded):
		writeJSON(w, http.StatusGatewayTimeout, ErrorResponse{Error: service + " timed out"})
	default:
		writeJSON(w, http.StatusBadGateway, ErrorResponse{Error: service + " unavailable"})
	}
}

func writeJSON(w http.ResponseWriter, status int, payload any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(payload)
}

func withCORS(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Access-Control-Allow-Origin", "*")
		w.Header().Set("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
		w.Header().Set("Access-Control-Allow-Headers", "Content-Type")
		if r.Method == http.MethodOptions {
			w.WriteHeader(http.StatusNoContent)
			return
		}
		next.ServeHTTP(w, r)
	})
}
