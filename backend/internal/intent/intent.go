package intent

import (
	"strings"
	"unicode"
)

type Intent int

const (
	Normal Intent = iota
	Greeting
	Capabilities
	ListDocuments
	Thanks
	Goodbye
)

func (i Intent) String() string {
	switch i {
	case Greeting:
		return "greeting"
	case Capabilities:
		return "capabilities"
	case ListDocuments:
		return "list_documents"
	case Thanks:
		return "thanks"
	case Goodbye:
		return "goodbye"
	default:
		return "normal"
	}
}

const maxIntentWords = 8

var fillerWords = map[string]bool{
	"please":   true,
	"pls":      true,
	"there":    true,
	"bot":      true,
	"pinchain": true,
	"me":       true,
}

var exactPhrases = map[string]Intent{
	// Greeting
	"hi":             Greeting,
	"hello":          Greeting,
	"hey":            Greeting,
	"yo":             Greeting,
	"good morning":   Greeting,
	"good afternoon": Greeting,
	"good evening":   Greeting,

	// Capabilities
	"what can you do":    Capabilities,
	"what do you do":     Capabilities,
	"what u do":          Capabilities,
	"who are you":        Capabilities,
	"help":               Capabilities,
	"how does this work": Capabilities,
	"what can i ask":     Capabilities,

	// ListDocuments
	"what files":             ListDocuments,
	"what files do you have": ListDocuments,
	"which documents":        ListDocuments,
	"what docs":              ListDocuments,
	"what file u hv":         ListDocuments,
	"list documents":         ListDocuments,
	"what do you know":       ListDocuments,

	// Thanks
	"thanks":    Thanks,
	"thank you": Thanks,
	"thx":       Thanks,

	// Goodbye
	"bye":     Goodbye,
	"goodbye": Goodbye,
	"see you": Goodbye,
}

// Classify inspects short conversational inputs and maps exact normalized phrases
// (allowing harmless filler words) to a canned intent, defaulting to Normal.
func Classify(question string) Intent {
	words := normalizeWords(question)
	if len(words) == 0 || len(words) > maxIntentWords {
		return Normal
	}

	core := make([]string, 0, len(words))
	for i := 0; i < len(words); i++ {
		if i+1 < len(words) && words[i] == "ask" && words[i+1] == "query" {
			i++
			continue
		}
		if !fillerWords[words[i]] {
			core = append(core, words[i])
		}
	}
	if len(core) == 0 {
		return Normal
	}

	if matched, ok := exactPhrases[strings.Join(core, " ")]; ok {
		return matched
	}
	return Normal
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
