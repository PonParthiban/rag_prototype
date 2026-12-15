/// Splits text into lowercase alphanumeric tokens.
/// Both indexing and querying must call this exact function so terms match.
pub fn tokenize(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|part| !part.is_empty())
        .map(str::to_lowercase)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_case_and_punctuation() {
        let tokens = tokenize("BM25's k1=1.2, and Rust-lang!");
        assert_eq!(tokens, vec!["bm25", "s", "k1", "1", "2", "and", "rust", "lang"]);
    }

    #[test]
    fn handles_empty_or_punctuation_only() {
        assert!(tokenize("  --- !!! ").is_empty());
    }
}
