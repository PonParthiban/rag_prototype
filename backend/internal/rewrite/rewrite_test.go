package rewrite

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	"pinchain/backend/internal/llm"
)

type fakeCompleter struct {
	reply  string
	err    error
	delay  time.Duration
	called bool
}

func (f *fakeCompleter) Complete(ctx context.Context, _ []llm.Message, _ float64, _ int) (string, error) {
	f.called = true
	if f.delay > 0 {
		select {
		case <-time.After(f.delay):
		case <-ctx.Done():
			return "", ctx.Err()
		}
	}
	return f.reply, f.err
}

func TestRewriteSkippedWithoutHistory(t *testing.T) {
	fake := &fakeCompleter{reply: "should not be used"}
	rw := New(fake)

	got, err := rw.Rewrite(context.Background(), nil, "what about b?")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if fake.called {
		t.Fatal("expected rewrite to be skipped when history is empty")
	}
	if got != "what about b?" {
		t.Fatalf("got %q, want original question", got)
	}
}

func TestRewriteSkippedForSelfContainedQuestions(t *testing.T) {
	fake := &fakeCompleter{reply: "should not be used"}
	rw := New(fake)
	history := []llm.Message{{Role: "user", Content: "Tell me about Go."}}

	q := "What is the default chunk size and word overlap in Pinchain?"
	got, err := rw.Rewrite(context.Background(), history, q)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if fake.called {
		t.Fatal("expected rewrite to be skipped for self-contained question")
	}
	if got != q {
		t.Fatalf("got %q, want %q", got, q)
	}
}

func TestRewriteCalledForFollowUpAndSanitizesOutput(t *testing.T) {
	fake := &fakeCompleter{reply: "  Query: \"What is the default BM25 parameter b?\"\nExtra explanation ignored"}
	rw := New(fake)
	history := []llm.Message{
		{Role: "user", Content: "What are the default BM25 parameters?"},
		{Role: "assistant", Content: "Default k1 is 1.2 [1]."},
	}

	got, err := rw.Rewrite(context.Background(), history, "what about b?")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !fake.called {
		t.Fatal("expected LLM rewrite to be called for follow-up")
	}
	if got != "What is the default BM25 parameter b?" {
		t.Fatalf("unexpected sanitized rewrite: %q", got)
	}
}

func TestRewriteFallbackOnErrorAndEmptyOutput(t *testing.T) {
	history := []llm.Message{
		{Role: "user", Content: "What are the default BM25 parameters?"},
		{Role: "assistant", Content: "k1 is 1.2 [1]."},
	}

	rwErr := New(&fakeCompleter{err: errors.New("connection refused")})
	got, err := rwErr.Rewrite(context.Background(), history, "what about b?")
	if err == nil {
		t.Fatal("expected error signaling fallback")
	}
	if got != "What are the default BM25 parameters? what about b?" {
		t.Fatalf("unexpected fallback query: %q", got)
	}

	rwOdd := New(&fakeCompleter{reply: "Query: \"\""})
	got2, err2 := rwOdd.Rewrite(context.Background(), history, "what about b?")
	if err2 == nil {
		t.Fatal("expected error for empty sanitized rewrite")
	}
	if got2 != "What are the default BM25 parameters? what about b?" {
		t.Fatalf("unexpected fallback on empty output: %q", got2)
	}
}

func TestRewriteFallbackOnTimeout(t *testing.T) {
	history := []llm.Message{{Role: "user", Content: "Explain SSE streaming"}}
	rw := New(&fakeCompleter{delay: 200 * time.Millisecond, reply: "slow"})

	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Millisecond)
	defer cancel()

	got, err := rw.Rewrite(ctx, history, "why?")
	if err == nil {
		t.Fatal("expected timeout error")
	}
	if !strings.Contains(got, "Explain SSE streaming") || !strings.Contains(got, "why?") {
		t.Fatalf("unexpected timeout fallback: %q", got)
	}
}
