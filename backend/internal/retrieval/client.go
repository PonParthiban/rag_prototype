package retrieval

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

// Chunk mirrors the chunk metadata returned by the Rust retrieval service.
type Chunk struct {
	ID       string  `json:"id"`
	DocName  string  `json:"doc_name"`
	DocPath  string  `json:"doc_path"`
	Position int     `json:"position"`
	Heading  *string `json:"heading"`
	Content  string  `json:"content"`
}

// SearchResult is a single BM25-scored chunk from Rust.
type SearchResult struct {
	Score float64 `json:"score"`
	Chunk Chunk   `json:"chunk"`
}

// DocumentSummary describes an indexed document and its chunk count.
type DocumentSummary struct {
	Name   string `json:"name"`
	Chunks int    `json:"chunks"`
}

type documentsResponse struct {
	Documents []DocumentSummary `json:"documents"`
}

type searchRequest struct {
	Query string `json:"query"`
	TopK  int    `json:"top_k"`
}

type searchResponse struct {
	Query   string         `json:"query"`
	Results []SearchResult `json:"results"`
}

type errorResponse struct {
	Error string `json:"error"`
}

// UpstreamError represents a non-200 response from the Rust retrieval service.
type UpstreamError struct {
	StatusCode int
	Message    string
}

func (e *UpstreamError) Error() string {
	return fmt.Sprintf("retrieval service returned %d: %s", e.StatusCode, e.Message)
}

// Client calls the Rust BM25 HTTP service.
type Client struct {
	baseURL    string
	httpClient *http.Client
}

// NewClient creates a retrieval HTTP client with sensible transport timeouts.
func NewClient(baseURL string, timeout time.Duration) *Client {
	return &Client{
		baseURL: strings.TrimRight(baseURL, "/"),
		httpClient: &http.Client{
			Timeout: timeout,
		},
	}
}

// Search queries the Rust /search endpoint using ctx for cancellation and deadlines.
func (c *Client) Search(ctx context.Context, query string, topK int) ([]SearchResult, error) {
	bodyBytes, err := json.Marshal(searchRequest{
		Query: query,
		TopK:  topK,
	})
	if err != nil {
		return nil, fmt.Errorf("marshal search request: %w", err)
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.baseURL+"/search", bytes.NewReader(bodyBytes))
	if err != nil {
		return nil, fmt.Errorf("build search request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := c.httpClient.Do(req)
	if err != nil {
		return nil, fmt.Errorf("call retrieval service: %w", err)
	}
	defer resp.Body.Close()

	limited := io.LimitReader(resp.Body, 2<<20) // 2 MiB safety cap
	if resp.StatusCode != http.StatusOK {
		var errBody errorResponse
		if decErr := json.NewDecoder(limited).Decode(&errBody); decErr == nil && errBody.Error != "" {
			return nil, &UpstreamError{StatusCode: resp.StatusCode, Message: errBody.Error}
		}
		return nil, &UpstreamError{StatusCode: resp.StatusCode, Message: http.StatusText(resp.StatusCode)}
	}

	var parsed searchResponse
	if err := json.NewDecoder(limited).Decode(&parsed); err != nil {
		return nil, fmt.Errorf("decode retrieval response: %w", err)
	}
	if parsed.Results == nil {
		return []SearchResult{}, nil
	}
	if errors.Is(ctx.Err(), context.Canceled) {
		return nil, ctx.Err()
	}
	return parsed.Results, nil
}

// Documents fetches the indexed documents list from the Rust /documents endpoint.
func (c *Client) Documents(ctx context.Context) ([]DocumentSummary, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.baseURL+"/documents", nil)
	if err != nil {
		return nil, fmt.Errorf("build documents request: %w", err)
	}

	resp, err := c.httpClient.Do(req)
	if err != nil {
		return nil, fmt.Errorf("call retrieval service: %w", err)
	}
	defer resp.Body.Close()

	limited := io.LimitReader(resp.Body, 1<<20)
	if resp.StatusCode != http.StatusOK {
		return nil, &UpstreamError{StatusCode: resp.StatusCode, Message: http.StatusText(resp.StatusCode)}
	}

	var parsed documentsResponse
	if err := json.NewDecoder(limited).Decode(&parsed); err != nil {
		return nil, fmt.Errorf("decode documents response: %w", err)
	}
	if parsed.Documents == nil {
		return []DocumentSummary{}, nil
	}
	return parsed.Documents, nil
}
