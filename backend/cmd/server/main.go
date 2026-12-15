package main

import (
	"context"
	"errors"
	"log"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"strconv"
	"strings"
	"syscall"
	"time"

	"pinchain/backend/internal/api"
	"pinchain/backend/internal/llm"
	"pinchain/backend/internal/retrieval"
	"pinchain/backend/internal/rewrite"
)

func main() {
	configureLogger()

	addr := envOr("PINCHAIN_ADDR", "127.0.0.1:8080")
	retrievalURL := envOr("PINCHAIN_RETRIEVAL_URL", "http://127.0.0.1:8081")
	llmURL := envOr("PINCHAIN_LLM_URL", "http://127.0.0.1:8082")
	llmModel := envOr("PINCHAIN_LLM_MODEL", "qwen3-4b")

	cfg := api.Config{
		MinScore:         parseFloatEnv("PINCHAIN_MIN_SCORE", api.DefaultMinScore),
		CORSOrigin:       envOr("PINCHAIN_CORS_ORIGIN", api.DefaultCORSOrigin),
		RetrievalTimeout: parseDurationEnv("PINCHAIN_RETRIEVAL_TIMEOUT", api.RetrievalTimeout),
		LLMTimeout:       parseDurationEnv("PINCHAIN_LLM_TIMEOUT", api.LLMTimeout),
		MaxQuestionChars: parseIntEnv("PINCHAIN_MAX_QUESTION_CHARS", api.MaxQuestionChars),
		MaxPromptChunks:  parseIntEnv("PINCHAIN_MAX_PROMPT_CHUNKS", api.MaxPromptChunks),
		RateLimitRPS:     parseFloatEnv("PINCHAIN_RATE_LIMIT_RPS", api.DefaultRateLimitRPS),
		RateLimitBurst:   parseIntEnv("PINCHAIN_RATE_LIMIT_BURST", api.DefaultRateBurst),
	}

	retriever := retrieval.NewClient(retrievalURL, cfg.RetrievalTimeout)
	generator := llm.NewClient(llmURL, llmModel, cfg.LLMTimeout)
	rewriter := rewrite.New(generator)
	handler := api.NewHandler(retriever, generator, rewriter, cfg)

	srv := &http.Server{
		Addr:              addr,
		Handler:           handler.Routes(),
		ReadHeaderTimeout: 5 * time.Second,
		WriteTimeout:      cfg.LLMTimeout + 30*time.Second,
		IdleTimeout:       60 * time.Second,
	}

	go func() {
		log.Printf(
			"Pinchain Go backend listening on http://%s (retrieval=%s, llm=%s, min_score=%.2f, cors=%s)",
			addr, retrievalURL, llmURL, cfg.MinScore, cfg.CORSOrigin,
		)
		if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
			log.Fatalf("server error: %v", err)
		}
	}()

	stop := make(chan os.Signal, 1)
	signal.Notify(stop, syscall.SIGINT, syscall.SIGTERM)
	<-stop

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := srv.Shutdown(ctx); err != nil {
		log.Printf("graceful shutdown failed: %v", err)
	}
}

func configureLogger() {
	level := slog.LevelInfo
	switch strings.ToLower(strings.TrimSpace(os.Getenv("PINCHAIN_LOG_LEVEL"))) {
	case "debug":
		level = slog.LevelDebug
	case "warn":
		level = slog.LevelWarn
	case "error":
		level = slog.LevelError
	}
	slog.SetDefault(slog.New(slog.NewTextHandler(os.Stderr, &slog.HandlerOptions{Level: level})))
}

func parseFloatEnv(key string, fallback float64) float64 {
	raw := strings.TrimSpace(os.Getenv(key))
	if raw == "" {
		return fallback
	}
	val, err := strconv.ParseFloat(raw, 64)
	if err != nil {
		log.Fatalf("invalid %s=%q: %v", key, raw, err)
	}
	return val
}

func parseIntEnv(key string, fallback int) int {
	raw := strings.TrimSpace(os.Getenv(key))
	if raw == "" {
		return fallback
	}
	val, err := strconv.Atoi(raw)
	if err != nil {
		log.Fatalf("invalid %s=%q: %v", key, raw, err)
	}
	return val
}

func parseDurationEnv(key string, fallback time.Duration) time.Duration {
	raw := strings.TrimSpace(os.Getenv(key))
	if raw == "" {
		return fallback
	}
	val, err := time.ParseDuration(raw)
	if err != nil {
		log.Fatalf("invalid %s=%q: %v", key, raw, err)
	}
	return val
}

func envOr(key, fallback string) string {
	if val := os.Getenv(key); val != "" {
		return val
	}
	return fallback
}
