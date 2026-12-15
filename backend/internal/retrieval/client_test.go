package retrieval

import (
	"context"
	"errors"
	"net"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"pinchain/backend/internal/reqid"
)

func TestSearchSuccessAndForwardsRequestID(t *testing.T) {
	var seenReqID string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/search" || r.Method != http.MethodPost {
			t.Fatalf("unexpected request: %s %s", r.Method, r.URL.Path)
		}
		seenReqID = r.Header.Get(reqid.Header)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{
			"query": "bm25",
			"results": [{
				"score": 1.25,
				"chunk": {
					"id": "notes.txt:0",
					"doc_name": "notes.txt",
					"doc_path": "../docs/notes.txt",
					"position": 0,
					"heading": null,
					"content": "BM25 uses k1 and b."
				}
			}]
		}`))
	}))
	defer srv.Close()

	client := NewClient(srv.URL, 2*time.Second)
	ctx := reqid.WithContext(context.Background(), "abc123")
	results, err := client.Search(ctx, "bm25", 3)
	if err != nil {
		t.Fatalf("expected no error, got %v", err)
	}
	if seenReqID != "abc123" {
		t.Fatalf("expected %s=abc123 forwarded to Rust, got %q", reqid.Header, seenReqID)
	}
	if len(results) != 1 || results[0].Chunk.ID != "notes.txt:0" {
		t.Fatalf("unexpected results: %+v", results)
	}
}

func TestSearchUpstreamErrorDoesNotRetry(t *testing.T) {
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{"error":"query must not be empty"}`))
	}))
	defer srv.Close()

	client := NewClient(srv.URL, 2*time.Second)
	_, err := client.Search(context.Background(), "", 3)

	var upErr *UpstreamError
	if !errors.As(err, &upErr) {
		t.Fatalf("expected UpstreamError, got %v", err)
	}
	if calls.Load() != 1 {
		t.Fatalf("expected no retry on 400 error, got %d calls", calls.Load())
	}
}

func TestSearchTimeoutDoesNotRetry(t *testing.T) {
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		select {
		case <-time.After(200 * time.Millisecond):
			w.WriteHeader(http.StatusOK)
		case <-r.Context().Done():
		}
	}))
	defer srv.Close()

	client := NewClient(srv.URL, 30*time.Millisecond)
	_, err := client.Search(context.Background(), "slow", 3)
	if err == nil {
		t.Fatal("expected timeout error, got nil")
	}
	if calls.Load() != 1 {
		t.Fatalf("expected no retry on timeout, got %d calls", calls.Load())
	}
}

func TestSearchRetriesOnceOnConnectionError(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	defer ln.Close()

	var attempts atomic.Int32
	srv := &http.Server{
		Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"query":"bm25","results":[]}`))
		}),
	}
	go func() {
		for {
			conn, err := ln.Accept()
			if err != nil {
				return
			}
			if attempts.Add(1) == 1 {
				// First connection resets immediately to simulate a transient connection error.
				_ = conn.Close()
				continue
			}
			// Hand second connection to standard http.Server via a one-conn listener.
			single := &singleConnListener{conn: conn, addr: ln.Addr()}
			_ = srv.Serve(single)
			return
		}
	}()

	client := NewClient("http://"+ln.Addr().String(), 2*time.Second)
	res, err := client.Search(context.Background(), "bm25", 3)
	if err != nil {
		t.Fatalf("expected retry to succeed, got %v", err)
	}
	if len(res) != 0 || attempts.Load() != 2 {
		t.Fatalf("expected 2 attempts and empty results, got attempts=%d res=%+v", attempts.Load(), res)
	}
}

type singleConnListener struct {
	conn net.Conn
	addr net.Addr
	done atomic.Bool
}

func (l *singleConnListener) Accept() (net.Conn, error) {
	if l.done.Swap(true) {
		return nil, net.ErrClosed
	}
	return l.conn, nil
}
func (l *singleConnListener) Close() error   { return nil }
func (l *singleConnListener) Addr() net.Addr { return l.addr }

func TestDocumentsAndHealthSuccess(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/documents":
			_, _ = w.Write([]byte(`{"documents":[{"name":"notes.txt","chunks":1}]}`))
		case "/health":
			_, _ = w.Write([]byte(`{"status":"ok","chunks":1,"terms":5}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	client := NewClient(srv.URL, 2*time.Second)
	if err := client.Health(context.Background()); err != nil {
		t.Fatalf("expected health ok, got %v", err)
	}
	docs, err := client.Documents(context.Background())
	if err != nil {
		t.Fatalf("expected no error, got %v", err)
	}
	if len(docs) != 1 || docs[0].Name != "notes.txt" || docs[0].Chunks != 1 {
		t.Fatalf("unexpected documents: %+v", docs)
	}
}
