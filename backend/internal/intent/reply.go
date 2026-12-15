package intent

import (
	"fmt"
	"strings"

	"pinchain/backend/internal/retrieval"
)

// BuildReply returns a canned response for non-Normal intents without calling the LLM.
// If docsErr != nil (e.g. Rust retrieval is down), it still replies and notes the list is unavailable.
func BuildReply(kind Intent, docs []retrieval.DocumentSummary, docsErr error) string {
	switch kind {
	case Greeting:
		var b strings.Builder
		b.WriteString("Hello! I'm **Ask Query**, a local assistant that answers questions from your indexed documents with citations.\n\n")
		writeDocumentSection(&b, docs, docsErr)
		examples := exampleQuestions(docs)
		b.WriteString("\nTry asking:\n")
		for _, ex := range examples {
			fmt.Fprintf(&b, "- %s\n", ex)
		}
		return strings.TrimSpace(b.String())

	case Capabilities, ListDocuments:
		var b strings.Builder
		b.WriteString("I'm **Ask Query**. I answer questions strictly from your indexed documents and include inline citations like `[1]`.\n\n")
		writeDocumentSection(&b, docs, docsErr)
		return strings.TrimSpace(b.String())

	case Thanks:
		return "You're welcome! Let me know if you have any questions about your documents."

	case Goodbye:
		return "Goodbye! Come back anytime if you have more questions."

	default:
		return ""
	}
}

func writeDocumentSection(b *strings.Builder, docs []retrieval.DocumentSummary, docsErr error) {
	if docsErr != nil {
		b.WriteString("The document list is unavailable right now (retrieval service unreachable).\n")
		return
	}
	if len(docs) == 0 {
		b.WriteString("No documents are indexed yet.\n")
		return
	}
	b.WriteString("**Indexed documents:**\n")
	for _, doc := range docs {
		unit := "chunks"
		if doc.Chunks == 1 {
			unit = "chunk"
		}
		fmt.Fprintf(b, "- `%s` (%d %s)\n", doc.Name, doc.Chunks, unit)
	}
}

func exampleQuestions(docs []retrieval.DocumentSummary) []string {
	var examples []string
	seen := make(map[string]bool)
	add := func(q string) {
		if !seen[q] && len(examples) < 3 {
			seen[q] = true
			examples = append(examples, q)
		}
	}

	for _, doc := range docs {
		switch doc.Name {
		case "notes.txt":
			add("What are the default BM25 parameters k1 and b?")
		case "pipeline.md":
			add("Which Qwen model quantization and top-K does Ask Query use?")
		case "operations.txt":
			add("What chunk size and overlap does Ask Query use?")
		case "overview.md":
			add("What are the main components in the Ask Query architecture?")
		default:
			add(fmt.Sprintf("What key details are covered in %s?", doc.Name))
		}
	}

	fallbacks := []string{
		"What are the default BM25 parameters?",
		"How does SSE streaming handle client cancellation?",
		"How should retrieved chunks be cited?",
	}
	for _, fb := range fallbacks {
		add(fb)
	}
	return examples
}
