package rewrite

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"

	"pinchain/backend/internal/intent"
	"pinchain/backend/internal/llm"
)

const (
	RewriteTimeout  = 10 * time.Second
	MaxRewriteChars = 200
	rewriteSystem   = `Rewrite the latest user question into a concise standalone search query using the conversation history.
Output ONLY the rewritten search query, with no quotes, labels, or explanation.`
)

// Completer abstracts non-streaming chat completion calls for testing.
type Completer interface {
	Complete(ctx context.Context, messages []llm.Message, temperature float64, maxTokens int) (string, error)
}

type Rewriter struct {
	llm Completer
}

func New(completer Completer) *Rewriter {
	return &Rewriter{llm: completer}
}

var refWords = map[string]bool{
	"it": true, "its": true, "they": true, "them": true, "their": true,
	"that": true, "this": true, "those": true, "these": true,
	"he": true, "him": true, "his": true, "she": true, "her": true,
	"more": true, "again": true, "why": true,
}

var refPhrases = []string{"the second", "the first", "how so", "what about"}

// Rewrite converts a context-dependent follow-up question into a standalone search query.
// When skipped, it returns (question, nil). When LLM rewriting fails or returns unusable output,
// it returns (fallbackQuery, err) so the caller can still search and log fallback usage.
func (r *Rewriter) Rewrite(ctx context.Context, history []llm.Message, question string) (string, error) {
	if len(history) == 0 || intent.Classify(question) != intent.Normal || looksSelfContained(question) {
		return question, nil
	}
	if r == nil || r.llm == nil {
		return fallbackQuery(history, question), errors.New("rewriter llm not configured")
	}

	var b strings.Builder
	b.WriteString("Conversation:\n")
	for _, msg := range history {
		role := "User"
		if msg.Role == "assistant" {
			role = "Assistant"
		}
		fmt.Fprintf(&b, "%s: %s\n", role, msg.Content)
	}
	fmt.Fprintf(&b, "\nLatest question: %s", question)

	rwCtx, cancel := context.WithTimeout(ctx, RewriteTimeout)
	defer cancel()

	raw, err := r.llm.Complete(rwCtx, []llm.Message{
		{Role: "system", Content: rewriteSystem},
		{Role: "user", Content: b.String()},
	}, 0, 64)
	if err != nil {
		return fallbackQuery(history, question), err
	}

	cleaned := sanitizeOutput(raw)
	if cleaned == "" {
		return fallbackQuery(history, question), errors.New("empty rewrite output")
	}
	return cleaned, nil
}

func looksSelfContained(question string) bool {
	words := normalizeWords(question)
	if len(words) <= 6 {
		return false
	}
	for _, w := range words {
		if refWords[w] {
			return false
		}
	}
	joined := strings.Join(words, " ")
	for _, phrase := range refPhrases {
		if strings.Contains(" "+joined+" ", " "+phrase+" ") {
			return false
		}
	}
	return true
}

func normalizeWords(input string) []string {
	cleaned := strings.Map(func(r rune) rune {
		if unicode.IsLetter(r) || unicode.IsDigit(r) || unicode.IsSpace(r) {
			return unicode.ToLower(r)
		}
		return ' '
	}, input)
	return strings.Fields(cleaned)
}

func sanitizeOutput(raw string) string {
	firstLine := ""
	for _, line := range strings.Split(strings.ReplaceAll(raw, "\r\n", "\n"), "\n") {
		trimmed := strings.TrimSpace(line)
		if trimmed != "" {
			firstLine = trimmed
			break
		}
	}
	if firstLine == "" {
		return ""
	}

	for _, prefix := range []string{"standalone search query:", "standalone query:", "rewritten query:", "search query:", "query:"} {
		if len(firstLine) >= len(prefix) && strings.EqualFold(firstLine[:len(prefix)], prefix) {
			firstLine = strings.TrimSpace(firstLine[len(prefix):])
			break
		}
	}

	firstLine = strings.Trim(firstLine, "\"'`")
	firstLine = strings.TrimSpace(firstLine)
	if firstLine == "" || !hasAlphanumeric(firstLine) {
		return ""
	}

	lower := strings.ToLower(firstLine)
	if strings.HasPrefix(lower, "i cannot") || strings.HasPrefix(lower, "sorry") {
		return ""
	}

	if utf8.RuneCountInString(firstLine) > MaxRewriteChars {
		runes := []rune(firstLine)
		firstLine = strings.TrimSpace(string(runes[:MaxRewriteChars]))
	}
	return firstLine
}

func hasAlphanumeric(s string) bool {
	for _, r := range s {
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			return true
		}
	}
	return false
}

func fallbackQuery(history []llm.Message, question string) string {
	for i := len(history) - 1; i >= 0; i-- {
		if history[i].Role == "user" && strings.TrimSpace(history[i].Content) != "" {
			return strings.TrimSpace(history[i].Content) + " " + strings.TrimSpace(question)
		}
	}
	return question
}
