use std::fs;
use std::io;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DocFormat {
    Txt,
    Markdown,
}

#[derive(Debug, Clone)]
pub struct Document {
    pub name: String,
    pub path: PathBuf,
    pub format: DocFormat,
    pub content: String,
}

/// Recursively loads and cleans all `.txt` and `.md` files under `dir`.
pub fn load_documents(dir: &Path) -> io::Result<Vec<Document>> {
    if !dir.is_dir() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("directory not found: {}", dir.display()),
        ));
    }

    let mut paths = Vec::new();
    collect_files(dir, &mut paths)?;
    paths.sort();

    let mut docs = Vec::new();
    for path in paths {
        let Some(format) = detect_format(&path) else {
            continue;
        };

        let raw = fs::read_to_string(&path).map_err(|err| {
            io::Error::new(err.kind(), format!("failed to read {}: {err}", path.display()))
        })?;

        let content = clean_text(&raw, format);
        if content.is_empty() {
            continue;
        }

        let name = path
            .strip_prefix(dir)
            .unwrap_or(&path)
            .to_string_lossy()
            .into_owned();

        docs.push(Document {
            name,
            path,
            format,
            content,
        });
    }

    Ok(docs)
}

fn collect_files(dir: &Path, out: &mut Vec<PathBuf>) -> io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            collect_files(&path, out)?;
        } else if path.is_file() {
            out.push(path);
        }
    }
    Ok(())
}

fn detect_format(path: &Path) -> Option<DocFormat> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    match ext.as_str() {
        "txt" => Some(DocFormat::Txt),
        "md" | "markdown" => Some(DocFormat::Markdown),
        _ => None,
    }
}

/// Normalizes line endings, strips control characters, and collapses excess blank lines
/// while keeping paragraph boundaries (`\n\n`) and Markdown headings intact for chunking.
pub fn clean_text(raw: &str, format: DocFormat) -> String {
    let without_bom = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    let normalized = without_bom.replace("\r\n", "\n").replace('\r', "\n");

    let mut cleaned_lines: Vec<String> = Vec::new();
    let mut consecutive_blanks = 0usize;

    for line in normalized.lines() {
        let sanitized: String = line
            .chars()
            .filter(|&c| c == '\t' || !c.is_control())
            .collect();

        let trimmed = match format {
            DocFormat::Txt => collapse_spaces(sanitized.trim()),
            DocFormat::Markdown => sanitized.trim_end().to_string(),
        };

        if trimmed.is_empty() {
            consecutive_blanks += 1;
            if consecutive_blanks == 1 && !cleaned_lines.is_empty() {
                cleaned_lines.push(String::new());
            }
        } else {
            consecutive_blanks = 0;
            cleaned_lines.push(trimmed);
        }
    }

    while cleaned_lines.last().is_some_and(String::is_empty) {
        cleaned_lines.pop();
    }

    cleaned_lines.join("\n")
}

fn collapse_spaces(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut prev_space = false;

    for ch in input.chars() {
        if ch.is_whitespace() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cleans_txt_whitespace_and_blank_lines() {
        let raw = "\u{feff}  Hello   world  \r\n\r\n\r\n  Second\t\tline  \r\n";
        let cleaned = clean_text(raw, DocFormat::Txt);
        assert_eq!(cleaned, "Hello world\n\nSecond line");
    }

    #[test]
    fn preserves_markdown_structure() {
        let raw = "# Heading   \r\n\r\n\r\n- item one  \n  - nested\n\n";
        let cleaned = clean_text(raw, DocFormat::Markdown);
        assert_eq!(cleaned, "# Heading\n\n- item one\n  - nested");
    }
}
