package main

import (
	"context"
	"fmt"
	"log"
	"os"
	"time"

	"pinchain/backend/internal/retrieval"
)

type sample struct {
	kind     string
	question string
}

func main() {
	retrievalURL := os.Getenv("PINCHAIN_RETRIEVAL_URL")
	if retrievalURL == "" {
		retrievalURL = "http://127.0.0.1:8081"
	}

	client := retrieval.NewClient(retrievalURL, 5*time.Second)

	samples := []sample{
		// Good (in-scope) questions
		{"GOOD", "What are the default BM25 parameters k1 and b?"},
		{"GOOD", "How does BM25 score and rank matching terms?"},
		{"GOOD", "What is the default chunk size and word overlap?"},
		{"GOOD", "Are scanned images and OCR supported when extracting PDFs?"},
		{"GOOD", "What does the Go backend coordinator validate and build?"},
		{"GOOD", "Which Qwen model quantization is used in llama.cpp?"},
		{"GOOD", "How does Pinchain handle disconnected browsers during streaming?"},
		{"GOOD", "How should the model cite retrieved chunks?"},
		{"GOOD", "Which bash commands copy, move, and delete files in a folder?"},
		{"GOOD", "How do you modify file permissions with chmod in Linux?"},
		{"GOOD", "Which hashing and compression properties does Module 2 extract?"},
		{"GOOD", "Why can image compression and resizing hurt existing AI detectors?"},

		// Bad (out-of-scope) questions
		{"BAD ", "What is the capital of France?"},
		{"BAD ", "How do I configure Kubernetes Helm charts?"},
		{"BAD ", "How do you bake sourdough bread at home?"},
		{"BAD ", "Which PostgreSQL index type is fastest for JSONB queries?"},
		{"BAD ", "What is the weather in Tokyo tomorrow?"},
		{"BAD ", "How do I install Python packages with pip?"},
		{"BAD ", "Explain React server components in Next.js"},
		{"BAD ", "What does chmod mean in Windows registry?"},
	}

	minGoodTop1 := 1e9
	maxBadTop1 := 0.0

	for _, s := range samples {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		results, err := client.Search(ctx, s.question, 3)
		cancel()
		if err != nil {
			log.Fatalf("search failed for %q (is Rust retrieval running at %s?): %v", s.question, retrievalURL, err)
		}

		fmt.Printf("[%s] %s\n", s.kind, s.question)
		if len(results) == 0 {
			fmt.Println("  (no matches)")
			if s.kind == "GOOD" && 0 < minGoodTop1 {
				minGoodTop1 = 0
			}
			continue
		}

		for i, res := range results {
			fmt.Printf("  #%d score=%.4f  id=%s\n", i+1, res.Score, res.Chunk.ID)
		}

		top := results[0].Score
		if s.kind == "GOOD" && top < minGoodTop1 {
			minGoodTop1 = top
		}
		if s.kind == "BAD " && top > maxBadTop1 {
			maxBadTop1 = top
		}
	}

	fmt.Printf("\nSummary: min GOOD #1 score = %.4f | max BAD #1 score = %.4f\n", minGoodTop1, maxBadTop1)
}
