package prompt

import (
	"fmt"
	"strings"
	"unicode/utf8"

	"pinchain/backend/internal/llm"
	"pinchain/backend/internal/retrieval"
)

const MaxHistoryPromptChars = 800

const SystemPrompt = `You are a precise question-answering assistant.
Answer ONLY using the numbered context chunks below.
Never use the earlier conversation as a source of facts or citations.
Cite facts inline with bracketed numbers like [1] or [2].
If the numbered context chunks do not contain the answer, reply: "The provided documents do not contain the answer."
Keep your answer concise and do not invent information.`

// Build formats retrieved chunks into numbered [1], [2], ... context blocks
// followed by the user's question (without conversation history).
func Build(question string, results []retrieval.SearchResult) (system string, user string) {
	return BuildWithHistory(question, results, nil)
}

// BuildWithHistory formats retrieved chunks, optional conversation history
// (capped at 800 chars, dropping oldest messages first), and the user's question.
func BuildWithHistory(question string, results []retrieval.SearchResult, history []llm.Message) (system string, user string) {
	var b strings.Builder
	b.WriteString("Context:\n")

	for i, res := range results {
		label := i + 1
		location := res.Chunk.DocName
		if res.Chunk.Heading != nil && strings.TrimSpace(*res.Chunk.Heading) != "" {
			location = fmt.Sprintf("%s > %s", res.Chunk.DocName, *res.Chunk.Heading)
		}
		fmt.Fprintf(&b, "[%d] (%s)\n%s\n\n", label, location, strings.TrimSpace(res.Chunk.Content))
	}

	if historyBlock := formatHistory(history, MaxHistoryPromptChars); historyBlock != "" {
		b.WriteString("Earlier conversation (for reference only; do not cite or use as a source of facts):\n")
		b.WriteString(historyBlock)
		b.WriteString("\n")
	}

	fmt.Fprintf(&b, "Question: %s", question)
	return SystemPrompt, b.String()
}

func formatHistory(history []llm.Message, maxChars int) string {
	if len(history) == 0 || maxChars <= 0 {
		return ""
	}

	// Walk newest -> oldest so oldest turns drop first when exceeding maxChars.
	var kept []string
	used := 0
	for i := len(history) - 1; i >= 0; i-- {
		msg := history[i]
		content := strings.TrimSpace(msg.Content)
		if content == "" {
			continue
		}
		role := "User"
		if msg.Role == "assistant" {
			role = "Assistant"
		}
		line := fmt.Sprintf("%s: %s\n", role, content)
		lineLen := utf8.RuneCountInString(line)
		if used+lineLen > maxChars {
			continue
		}
		kept = append(kept, line)
		used += lineLen
	}

	if len(kept) == 0 {
		return ""
	}

	// Reverse back to chronological (oldest -> newest) order.
	var out strings.Builder
	for i := len(kept) - 1; i >= 0; i-- {
		out.WriteString(kept[i])
	}
	return out.String()
}
