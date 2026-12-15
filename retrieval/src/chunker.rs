use crate::loader::{DocFormat, Document};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy)]
pub struct ChunkConfig {
    pub max_words: usize,
    pub overlap_words: usize,
}

impl Default for ChunkConfig {
    fn default() -> Self {
        Self {
            max_words: 300,
            overlap_words: 40,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Chunk {
    pub id: String,
    pub doc_name: String,
    pub doc_path: String,
    pub position: usize,
    pub heading: Option<String>,
    pub content: String,
}

#[derive(Debug)]
struct Section {
    heading: Option<String>,
    paragraphs: Vec<String>,
}

/// Splits a cleaned `Document` into overlapping chunks while preserving
/// Markdown heading boundaries and paragraph structure where possible.
pub fn chunk_document(doc: &Document, config: ChunkConfig) -> Vec<Chunk> {
    let max_words = config.max_words.max(1);
    let overlap_words = config.overlap_words.min(max_words.saturating_sub(1));

    let sections = match doc.format {
        DocFormat::Markdown => split_markdown_sections(&doc.content),
        DocFormat::Txt | DocFormat::Pdf => vec![Section {
            heading: None,
            paragraphs: split_paragraphs(&doc.content),
        }],
    };

    let mut chunks = Vec::new();
    let doc_path = doc.path.to_string_lossy().into_owned();

    for section in sections {
        let section_texts = pack_paragraphs(&section.paragraphs, max_words, overlap_words);
        for text in section_texts {
            let position = chunks.len();
            chunks.push(Chunk {
                id: format!("{}:{}", doc.name, position),
                doc_name: doc.name.clone(),
                doc_path: doc_path.clone(),
                position,
                heading: section.heading.clone(),
                content: text,
            });
        }
    }

    chunks
}

/// Splits Markdown into sections on ATX headings (`#`..`######`), ignoring `#` inside code fences.
fn split_markdown_sections(content: &str) -> Vec<Section> {
    let mut sections = Vec::new();
    let mut current_heading: Option<String> = None;
    let mut current_lines: Vec<&str> = Vec::new();
    let mut in_code_fence = false;

    for line in content.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") {
            in_code_fence = !in_code_fence;
        }

        if !in_code_fence && let Some(heading_title) = parse_atx_heading(trimmed) {
            flush_section(&mut sections, current_heading.take(), &current_lines);
            current_heading = Some(heading_title.to_string());
            current_lines.clear();
            // Keep the heading line in the section body so BM25 indexes heading terms too.
            current_lines.push(line);
            continue;
        }

        current_lines.push(line);
    }

    flush_section(&mut sections, current_heading, &current_lines);

    sections
}

fn flush_section(sections: &mut Vec<Section>, heading: Option<String>, lines: &[&str]) {
    let body_start = usize::from(heading.is_some());
    let has_body = lines
        .iter()
        .skip(body_start)
        .any(|line| !line.trim().is_empty());
    if !has_body {
        return;
    }

    let body = lines.join("\n");
    let paragraphs = split_paragraphs(&body);
    if !paragraphs.is_empty() {
        sections.push(Section {
            heading,
            paragraphs,
        });
    }
}

fn parse_atx_heading(line: &str) -> Option<&str> {
    let hashes = line.bytes().take_while(|&b| b == b'#').count();
    if !(1..=6).contains(&hashes) {
        return None;
    }
    let rest = &line[hashes..];
    if !rest.starts_with(' ') && !rest.starts_with('\t') {
        return None;
    }
    let title = rest.trim().trim_end_matches('#').trim();
    if title.is_empty() { None } else { Some(title) }
}

fn split_paragraphs(text: &str) -> Vec<String> {
    text.split("\n\n")
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .map(ToOwned::to_owned)
        .collect()
}

/// Packs paragraphs up to `max_words`, adding `overlap_words` from the previous chunk.
fn pack_paragraphs(paragraphs: &[String], max_words: usize, overlap_words: usize) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut current_parts: Vec<String> = Vec::new();
    let mut current_words = 0usize;

    for para in paragraphs {
        let para_words = word_count(para);

        // If a single paragraph exceeds max_words, flush what we have and slice it by words.
        if para_words > max_words {
            if !current_parts.is_empty() {
                chunks.push(current_parts.join("\n\n"));
                current_parts.clear();
                current_words = 0;
            }
            chunks.extend(split_long_text(para, max_words, overlap_words));
            continue;
        }

        if current_words > 0 && current_words + para_words > max_words {
            let finished = current_parts.join("\n\n");
            let overlap = tail_words(&finished, overlap_words);
            chunks.push(finished);

            current_parts.clear();
            current_words = 0;

            if !overlap.is_empty() {
                let overlap_len = word_count(&overlap);
                if overlap_len + para_words <= max_words {
                    current_parts.push(overlap);
                    current_words = overlap_len;
                }
            }
        }

        current_parts.push(para.clone());
        current_words += para_words;
    }

    if !current_parts.is_empty() {
        chunks.push(current_parts.join("\n\n"));
    }

    chunks
}

fn split_long_text(text: &str, max_words: usize, overlap_words: usize) -> Vec<String> {
    let words: Vec<&str> = text.split_whitespace().collect();
    let step = max_words.saturating_sub(overlap_words).max(1);
    let mut out = Vec::new();
    let mut start = 0usize;

    while start < words.len() {
        let end = (start + max_words).min(words.len());
        out.push(words[start..end].join(" "));
        if end == words.len() {
            break;
        }
        start += step;
    }

    out
}

fn tail_words(text: &str, count: usize) -> String {
    if count == 0 {
        return String::new();
    }
    let words: Vec<&str> = text.split_whitespace().collect();
    let start = words.len().saturating_sub(count);
    words[start..].join(" ")
}

fn word_count(text: &str) -> usize {
    text.split_whitespace().count()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn make_doc(name: &str, format: DocFormat, content: &str) -> Document {
        Document {
            name: name.to_string(),
            path: PathBuf::from(format!("docs/{name}")),
            format,
            content: content.to_string(),
        }
    }

    #[test]
    fn splits_markdown_by_headings_and_records_metadata() {
        let md = "# Intro\n\nFirst section.\n\n## Details\n\nSecond section.";
        let doc = make_doc("guide.md", DocFormat::Markdown, md);

        let chunks = chunk_document(&doc, ChunkConfig::default());
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].id, "guide.md:0");
        assert_eq!(chunks[0].position, 0);
        assert_eq!(chunks[0].heading.as_deref(), Some("Intro"));
        assert_eq!(chunks[1].id, "guide.md:1");
        assert_eq!(chunks[1].position, 1);
        assert_eq!(chunks[1].heading.as_deref(), Some("Details"));
    }

    #[test]
    fn packs_paragraphs_with_word_overlap() {
        let txt = "one two three four five six\n\nseven eight nine ten eleven twelve";
        let doc = make_doc("notes.txt", DocFormat::Txt, txt);
        let cfg = ChunkConfig {
            max_words: 8,
            overlap_words: 2,
        };

        let chunks = chunk_document(&doc, cfg);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].content, "one two three four five six");
        assert_eq!(
            chunks[1].content,
            "five six\n\nseven eight nine ten eleven twelve"
        );
    }

    #[test]
    fn splits_oversized_paragraph_with_overlap() {
        let txt = "w1 w2 w3 w4 w5 w6 w7 w8 w9 w10";
        let doc = make_doc("long.txt", DocFormat::Txt, txt);
        let cfg = ChunkConfig {
            max_words: 4,
            overlap_words: 1,
        };

        let chunks = chunk_document(&doc, cfg);
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].content, "w1 w2 w3 w4");
        assert_eq!(chunks[1].content, "w4 w5 w6 w7");
        assert_eq!(chunks[2].content, "w7 w8 w9 w10");
    }
}
