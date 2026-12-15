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
)

func main() {
	configureLogger()

	addr := envOr("PINCHAIN_ADDR", "127.0.0.1:8080")
	retrievalURL := envOr("PINCHAIN_RETRIEVAL_URL", "http://127.0.0.1:8081")
	llmURL := envOr("PINCHAIN_LLM_URL", "http://127.0.0.1:8082")
	llmModel := envOr("PINCHAIN_LLM_MODEL", "qwen3-4b")
	minScore := parseFloatEnv("PINCHAIN_MIN_SCORE", api.DefaultMinScore)

	retriever := retrieval.NewClient(retrievalURL, api.RetrievalTimeout)
	generator := llm.NewClient(llmURL, llmModel, api.LLMTimeout)
	handler := api.NewHandler(retriever, generator, minScore)

	srv := &http.Server{
		Addr:              addr,
		Handler:           handler.Routes(),
		ReadHeaderTimeout: 5 * time.Second,
		WriteTimeout:      90 * time.Second,
		IdleTimeout:       60 * time.Second,
	}

	go func() {
		log.Printf(
			"Pinchain Go backend listening on http://%s (retrieval=%s, llm=%s, min_score=%.2f)",
			addr, retrievalURL, llmURL, minScore,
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
	if strings.EqualFold(os.Getenv("PINCHAIN_LOG_LEVEL"), "debug") {
		level = slog.LevelDebug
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

func envOr(key, fallback string) string {
	if val := os.Getenv(key); val != "" {
		return val
	}
	return fallback
}
