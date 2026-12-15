package retrieval

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

func TestSearchSuccess(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/search" || r.Method != http.MethodPost {
			t.Fatalf("unexpected request: %s %s", r.Method, r.URL.Path)
		}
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
	results, err := client.Search(context.Background(), "bm25", 3)
	if err != nil {
		t.Fatalf("expected no error, got %v", err)
	}
	if len(results) != 1 || results[0].Chunk.ID != "notes.txt:0" {
		t.Fatalf("unexpected results: %+v", results)
	}
}

func TestSearchUpstreamError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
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
	if upErr.StatusCode != http.StatusBadRequest {
		t.Fatalf("expected 400, got %d", upErr.StatusCode)
	}
}

func TestSearchTimeout(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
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
}

func TestDocumentsSuccess(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/documents" || r.Method != http.MethodGet {
			t.Fatalf("unexpected request: %s %s", r.Method, r.URL.Path)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"documents":[{"name":"notes.txt","chunks":1}]}`))
	}))
	defer srv.Close()

	client := NewClient(srv.URL, 2*time.Second)
	docs, err := client.Documents(context.Background())
	if err != nil {
		t.Fatalf("expected no error, got %v", err)
	}
	if len(docs) != 1 || docs[0].Name != "notes.txt" || docs[0].Chunks != 1 {
		t.Fatalf("unexpected documents: %+v", docs)
	}
}
