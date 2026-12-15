package prompt

import (
	"fmt"
	"strings"

	"pinchain/backend/internal/retrieval"
)

const SystemPrompt = `You are a precise question-answering assistant.
Answer ONLY using the numbered context chunks provided by the user.
Cite facts inline with bracketed numbers like [1] or [2].
If the context does not contain the answer, reply: "The provided documents do not contain the answer."
Keep your answer concise and do not invent information.`

// Build formats retrieved chunks into numbered [1], [2], ... context blocks
// followed by the user's question.
func Build(question string, results []retrieval.SearchResult) (system string, user string) {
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

	fmt.Fprintf(&b, "Question: %s", question)
	return SystemPrompt, b.String()
}
