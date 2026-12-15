const STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by", "can", "could",
    "did", "do", "does", "doing", "done", "for", "from", "had", "has", "have", "having", "he",
    "her", "here", "hers", "him", "his", "how", "i", "if", "in", "into", "is", "it", "its", "may",
    "me", "might", "more", "most", "my", "no", "not", "of", "on", "or", "our", "out", "s", "shall",
    "she", "should", "so", "some", "such", "than", "that", "the", "their", "them", "then",
    "there", "these", "they", "this", "those", "through", "to", "too", "under", "up", "very",
    "was", "we", "were", "what", "when", "where", "which", "while", "who", "whom", "why", "will",
    "with", "would", "you", "your",
];

/// Splits text into normalized, stopword-filtered, lightly stemmed tokens.
/// If every token is a stopword, falls back to keeping all tokens so queries
/// like "to be or not" still produce searchable terms.
pub fn tokenize(text: &str) -> Vec<String> {
    let raw: Vec<String> = text
        .split(|c: char| !c.is_alphanumeric())
        .filter(|part| !part.is_empty())
        .map(str::to_lowercase)
        .collect();

    if raw.is_empty() {
        return raw;
    }

    let filtered: Vec<String> = raw
        .iter()
        .filter(|tok| !is_stopword(tok))
        .map(|tok| light_stem(tok))
        .collect();

    if filtered.is_empty() {
        raw.iter().map(|tok| light_stem(tok)).collect()
    } else {
        filtered
    }
}

fn is_stopword(word: &str) -> bool {
    STOPWORDS.binary_search(&word).is_ok()
}

fn light_stem(word: &str) -> String {
    if word.len() <= 3 || word.bytes().any(|b| b.is_ascii_digit()) {
        return word.to_string();
    }

    // 1. Plurals / third-person singular
    if word.len() > 4 && word.ends_with("ies") {
        return format!("{}y", &word[..word.len() - 3]);
    }
    if word.len() > 4
        && (word.ends_with("ches")
            || word.ends_with("shes")
            || word.ends_with("sses")
            || word.ends_with("xes")
            || word.ends_with("zes"))
    {
        return word[..word.len() - 2].to_string();
    }
    if word.ends_with('s')
        && !word.ends_with("ss")
        && !word.ends_with("us")
        && !word.ends_with("is")
    {
        return word[..word.len() - 1].to_string();
    }

    // 2. Gerunds & past tense
    if word.len() > 5 && word.ends_with("ied") {
        return format!("{}y", &word[..word.len() - 3]);
    }
    if word.len() > 5 && word.ends_with("ing") {
        return strip_doubled_tail(&word[..word.len() - 3]);
    }
    if word.len() > 4 && word.ends_with("ed") && !word.ends_with("eed") {
        return strip_doubled_tail(&word[..word.len() - 2]);
    }

    word.to_string()
}

fn strip_doubled_tail(stem: &str) -> String {
    let bytes = stem.as_bytes();
    if bytes.len() >= 3 && bytes[bytes.len() - 1] == bytes[bytes.len() - 2] {
        let ch = bytes[bytes.len() - 1];
        if matches!(ch, b'b' | b'd' | b'g' | b'm' | b'n' | b'p' | b'r' | b't') {
            return stem[..stem.len() - 1].to_string();
        }
    }
    stem.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_stopwords_and_stems() {
        let tokens = tokenize("BM25's k1=1.2, and Rust-lang chunks!");
        assert_eq!(tokens, vec!["bm25", "k1", "1", "2", "rust", "lang", "chunk"]);
    }

    #[test]
    fn stems_plurals_and_verb_suffixes() {
        assert_eq!(
            tokenize("hashes queries extracting disconnected stopped"),
            vec!["hash", "query", "extract", "disconnect", "stop"]
        );
    }

    #[test]
    fn keeps_tokens_when_query_is_only_stopwords() {
        assert_eq!(tokenize("to be or not"), vec!["to", "be", "or", "not"]);
    }

    #[test]
    fn handles_empty_or_punctuation_only() {
        assert!(tokenize("  --- !!! ").is_empty());
    }
}
