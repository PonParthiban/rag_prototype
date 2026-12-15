package llm

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func TestGenerateSuccess(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/chat/completions" || r.Method != http.MethodPost {
			t.Fatalf("unexpected request: %s %s", r.Method, r.URL.Path)
		}
		var req chatRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Fatalf("decode request: %v", err)
		}
		if req.Stream {
			t.Fatal("expected stream=false for Generate")
		}
		if len(req.Messages) != 2 {
			t.Fatalf("expected 2 messages, got %d", len(req.Messages))
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{
			"choices": [{"message": {"role": "assistant", "content": "Default k1 is 1.2 [1]."}}]
		}`))
	}))
	defer srv.Close()

	client := NewClient(srv.URL, "qwen3-4b", 2*time.Second)
	ans, err := client.Generate(context.Background(), "sys", "usr")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if ans != "Default k1 is 1.2 [1]." {
		t.Fatalf("unexpected answer: %q", ans)
	}
}

func TestGenerateEmptyChoicesReturnsError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[]}`))
	}))
	defer srv.Close()

	client := NewClient(srv.URL, "qwen3-4b", 2*time.Second)
	if _, err := client.Generate(context.Background(), "sys", "usr"); err == nil {
		t.Fatal("expected error for empty choices")
	}
}

func TestStreamChatTokensAndDone(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)

		events := []string{
			`data: {"choices":[{"delta":{"content":"BM25 "}}]}`,
			`data: {"choices":[{"delta":{"content":"uses k1=1.2 [1]."}}]}`,
			`data: [DONE]`,
		}
		for _, ev := range events {
			fmt.Fprintf(w, "%s\n\n", ev)
			if flusher != nil {
				flusher.Flush()
			}
		}
	}))
	defer srv.Close()

	client := NewClient(srv.URL, "qwen3-4b", 2*time.Second)
	var collected strings.Builder
	err := client.StreamChat(context.Background(), "sys", "usr", func(tok string) error {
		collected.WriteString(tok)
		return nil
	})
	if err != nil {
		t.Fatalf("unexpected stream error: %v", err)
	}
	if collected.String() != "BM25 uses k1=1.2 [1]." {
		t.Fatalf("unexpected streamed text: %q", collected.String())
	}
}

func TestStreamChatDetectsTruncatedStream(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n")
	}))
	defer srv.Close()

	client := NewClient(srv.URL, "qwen3-4b", 2*time.Second)
	err := client.StreamChat(context.Background(), "sys", "usr", func(string) error { return nil })
	if err == nil {
		t.Fatal("expected error when stream ends without [DONE]")
	}
}

func TestStreamChatContextCancel(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)
		fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"one\"}}]}\n\n")
		if flusher != nil {
			flusher.Flush()
		}
		<-r.Context().Done()
	}))
	defer srv.Close()

	ctx, cancel := context.WithCancel(context.Background())
	client := NewClient(srv.URL, "qwen3-4b", 2*time.Second)

	err := client.StreamChat(ctx, "sys", "usr", func(tok string) error {
		cancel()
		return nil
	})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled, got %v", err)
	}
}

func TestHealthSuccess(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/health" {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	client := NewClient(srv.URL, "qwen3-4b", 2*time.Second)
	if err := client.Health(context.Background()); err != nil {
		t.Fatalf("expected health ok, got %v", err)
	}
}
