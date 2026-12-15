package retrieval

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"strings"
	"syscall"
	"time"

	"pinchain/backend/internal/reqid"
)

const DefaultTimeout = 5 * time.Second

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

// NewClient creates a retrieval HTTP client with an explicit timeout (default 5s).
func NewClient(baseURL string, timeout time.Duration) *Client {
	if timeout <= 0 {
		timeout = DefaultTimeout
	}
	return &Client{
		baseURL: strings.TrimRight(baseURL, "/"),
		httpClient: &http.Client{
			Timeout: timeout,
		},
	}
}

// Health checks GET /health on the Rust retrieval service.
func (c *Client) Health(ctx context.Context) error {
	resp, err := c.doWithRetry(ctx, func() (*http.Request, error) {
		return http.NewRequestWithContext(ctx, http.MethodGet, c.baseURL+"/health", nil)
	})
	if err != nil {
		return fmt.Errorf("call retrieval health: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return &UpstreamError{StatusCode: resp.StatusCode, Message: http.StatusText(resp.StatusCode)}
	}
	return nil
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

	resp, err := c.doWithRetry(ctx, func() (*http.Request, error) {
		req, reqErr := http.NewRequestWithContext(ctx, http.MethodPost, c.baseURL+"/search", bytes.NewReader(bodyBytes))
		if reqErr != nil {
			return nil, reqErr
		}
		req.Header.Set("Content-Type", "application/json")
		return req, nil
	})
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
	resp, err := c.doWithRetry(ctx, func() (*http.Request, error) {
		return http.NewRequestWithContext(ctx, http.MethodGet, c.baseURL+"/documents", nil)
	})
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

func (c *Client) doWithRetry(ctx context.Context, buildReq func() (*http.Request, error)) (*http.Response, error) {
	const maxAttempts = 2
	var lastErr error

	for attempt := 0; attempt < maxAttempts; attempt++ {
		req, err := buildReq()
		if err != nil {
			return nil, err
		}
		if id := reqid.FromContext(ctx); id != "" {
			req.Header.Set(reqid.Header, id)
		}

		resp, err := c.httpClient.Do(req)
		if err == nil {
			return resp, nil
		}
		lastErr = err

		if attempt == maxAttempts-1 || !isConnectionError(err) {
			break
		}

		select {
		case <-time.After(40 * time.Millisecond):
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}

	return nil, lastErr
}

func isConnectionError(err error) bool {
	if err == nil || errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return false
	}
	var netErr net.Error
	if errors.As(err, &netErr) && netErr.Timeout() {
		return false
	}
	var opErr *net.OpError
	return errors.As(err, &opErr) ||
		errors.Is(err, io.EOF) ||
		errors.Is(err, syscall.ECONNREFUSED) ||
		errors.Is(err, syscall.ECONNRESET)
}
