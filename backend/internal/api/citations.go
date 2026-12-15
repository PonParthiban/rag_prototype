package api

import (
	"regexp"
	"strconv"
	"strings"
)

var citationPattern = regexp.MustCompile(`\[(\d+)\]`)

// sanitizeCitations strips any [n] citation marker outside 1..=maxLabel and
// returns the cleaned answer alongside the invalid label numbers found.
func sanitizeCitations(answer string, maxLabel int) (string, []int) {
	var invalid []int
	changed := false

	replaced := citationPattern.ReplaceAllStringFunc(answer, func(match string) string {
		numStr := match[1 : len(match)-1]
		n, err := strconv.Atoi(numStr)
		if err != nil || n < 1 || n > maxLabel {
			invalid = append(invalid, n)
			changed = true
			return ""
		}
		return match
	})

	if !changed {
		return answer, nil
	}

	return cleanPunctuationSpacing(replaced), invalid
}

func cleanPunctuationSpacing(text string) string {
	lines := strings.Split(text, "\n")
	for i, line := range lines {
		// Collapse horizontal double spaces introduced when removing [n].
		for strings.Contains(line, "  ") {
			line = strings.ReplaceAll(line, "  ", " ")
		}
		for _, p := range []string{".", ",", ";", ":", "!", "?"} {
			line = strings.ReplaceAll(line, " "+p, p)
		}
		lines[i] = strings.TrimSpace(line)
	}
	return strings.TrimSpace(strings.Join(lines, "\n"))
}
