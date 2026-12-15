use std::collections::HashMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DocFormat {
    Txt,
    Markdown,
    Pdf,
}

#[derive(Debug, Clone)]
pub struct Document {
    pub name: String,
    pub path: PathBuf,
    pub format: DocFormat,
    pub content: String,
}

/// Recursively loads and cleans `.txt`, `.md`, and `.pdf` files under `dir`.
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

        let content = match format {
            DocFormat::Txt | DocFormat::Markdown => {
                let raw = fs::read_to_string(&path).map_err(|err| {
                    io::Error::new(err.kind(), format!("failed to read {}: {err}", path.display()))
                })?;
                clean_text(&raw, format)
            }
            DocFormat::Pdf => {
                let pages = pdf_extract::extract_text_by_pages(&path).map_err(|err| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("failed to extract PDF {}: {err}", path.display()),
                    )
                })?;
                let cleaned = clean_pdf_pages(&pages);
                if !has_meaningful_text(&cleaned) {
                    eprintln!(
                        "Warning: skipping scanned/image-only PDF (no extractable text; OCR is out of scope): {}",
                        path.display()
                    );
                    continue;
                }
                cleaned
            }
        };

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
        "pdf" => Some(DocFormat::Pdf),
        _ => None,
    }
}

fn has_meaningful_text(text: &str) -> bool {
    text.chars().filter(|c| c.is_alphanumeric()).count() >= 10
}

/// Cleans extracted PDF pages: removes repeating headers/footers and page numbers,
/// rejoins line-wrap hyphenation, and normalizes paragraphs for chunking.
pub fn clean_pdf_pages(pages: &[String]) -> String {
    let mut page_lines: Vec<Vec<String>> = pages
        .iter()
        .map(|p| {
            p.replace("\r\n", "\n")
                .replace('\r', "\n")
                .lines()
                .map(|l| l.trim().to_string())
                .collect()
        })
        .collect();

    strip_headers_and_footers(&mut page_lines);

    let mut cleaned_pages = Vec::new();
    for lines in page_lines {
        let rejoined = refold_and_dehyphenate(&lines);
        if !rejoined.is_empty() {
            cleaned_pages.push(rejoined);
        }
    }

    clean_text(&cleaned_pages.join("\n\n"), DocFormat::Txt)
}

fn strip_headers_and_footers(pages: &mut [Vec<String>]) {
    let non_empty_pages: Vec<Vec<&str>> = pages
        .iter()
        .map(|lines| {
            lines
                .iter()
                .filter(|l| !l.is_empty())
                .map(String::as_str)
                .collect::<Vec<&str>>()
        })
        .filter(|lines| !lines.is_empty())
        .collect();

    let min_repeats = (non_empty_pages.len() / 2).max(2);
    let mut top_counts: HashMap<String, usize> = HashMap::new();
    let mut bottom_counts: HashMap<String, usize> = HashMap::new();

    if non_empty_pages.len() >= 2 {
        for lines in &non_empty_pages {
            if let Some(first) = lines.first() {
                *top_counts.entry(normalize_edge_line(first)).or_insert(0) += 1;
            }
            if lines.len() > 1
                && let Some(last) = lines.last()
            {
                *bottom_counts.entry(normalize_edge_line(last)).or_insert(0) += 1;
            }
        }
    }

    for lines in pages.iter_mut() {
        while lines.first().is_some_and(String::is_empty) {
            lines.remove(0);
        }
        while lines.last().is_some_and(String::is_empty) {
            lines.pop();
        }
        if lines.is_empty() {
            continue;
        }

        if let Some(first) = lines.first()
            && (is_page_number_line(first)
                || top_counts
                    .get(&normalize_edge_line(first))
                    .is_some_and(|&c| c >= min_repeats))
        {
            lines.remove(0);
        }

        if let Some(last) = lines.last()
            && (is_page_number_line(last)
                || bottom_counts
                    .get(&normalize_edge_line(last))
                    .is_some_and(|&c| c >= min_repeats))
        {
            lines.pop();
        }
    }
}

fn normalize_edge_line(line: &str) -> String {
    line.chars()
        .map(|c| if c.is_ascii_digit() { '#' } else { c.to_ascii_lowercase() })
        .collect()
}

fn is_page_number_line(line: &str) -> bool {
    let trimmed = line.trim().trim_matches(|c| c == '-' || c == '|').trim();
    if trimmed.is_empty() {
        return false;
    }
    if trimmed.chars().all(|c| c.is_ascii_digit()) {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    if let Some(rest) = lower.strip_prefix("page ") {
        return rest
            .split_whitespace()
            .all(|part| part == "of" || part.chars().all(|c| c.is_ascii_digit()));
    }
    false
}

fn refold_and_dehyphenate(lines: &[String]) -> String {
    let mut paragraphs: Vec<String> = Vec::new();
    let mut current = String::new();

    for line in lines {
        if line.is_empty() {
            if !current.is_empty() {
                paragraphs.push(std::mem::take(&mut current));
            }
            continue;
        }

        if current.is_empty() {
            current.push_str(line);
            continue;
        }

        if ends_with_word_hyphen(&current) && starts_with_lowercase_word(line) {
            current.pop(); // remove trailing '-'
            current.push_str(line);
        } else {
            current.push(' ');
            current.push_str(line);
        }
    }

    if !current.is_empty() {
        paragraphs.push(current);
    }

    paragraphs.join("\n\n")
}

fn ends_with_word_hyphen(s: &str) -> bool {
    let bytes = s.as_bytes();
    bytes.len() >= 2
        && bytes[bytes.len() - 1] == b'-'
        && bytes[bytes.len() - 2].is_ascii_alphabetic()
}

fn starts_with_lowercase_word(s: &str) -> bool {
    s.chars().next().is_some_and(|c| c.is_ascii_lowercase())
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
            DocFormat::Txt | DocFormat::Pdf => collapse_spaces(sanitized.trim()),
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
    use std::time::{SystemTime, UNIX_EPOCH};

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

    #[test]
    fn cleans_pdf_headers_footers_and_hyphenation() {
        let pages = vec![
            "Pinchain Guide\nBM25 performs fast retriev-\nal across chunks.\nPage 1 of 2".to_string(),
            "Pinchain Guide\nTokens are normalized at in-\ngest and query time.\nPage 2 of 2".to_string(),
        ];

        let cleaned = clean_pdf_pages(&pages);
        assert!(!cleaned.contains("Pinchain Guide"));
        assert!(!cleaned.contains("Page 1 of 2"));
        assert!(cleaned.contains("retrieval across chunks."));
        assert!(cleaned.contains("ingest and query time."));
    }

    #[test]
    fn skips_scanned_pdf_without_extractable_text() {
        let blank_pdf = build_minimal_pdf(&[""]);
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("pinchain_scanned_pdf_{stamp}"));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("scanned.pdf"), blank_pdf).unwrap();

        let docs = load_documents(&dir).expect("load should not crash on scanned PDF");
        let _ = fs::remove_dir_all(&dir);
        assert!(docs.is_empty());
    }

    #[test]
    fn extracts_real_pdf_file_via_loader() {
        let pdf_bytes = build_minimal_pdf(&[
            "Pinchain Spec\nPinchain supports PDF text extrac-\ntion in Phase 6.\nPage 1",
            "Pinchain Spec\nScanned PDFs need OCR.\nPage 2",
        ]);
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("pinchain_real_pdf_{stamp}"));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("sample.pdf"), pdf_bytes).unwrap();

        let docs = load_documents(&dir).expect("load should extract PDF text");
        let _ = fs::remove_dir_all(&dir);

        assert_eq!(docs.len(), 1);
        assert_eq!(docs[0].format, DocFormat::Pdf);
        assert!(docs[0].content.contains("PDF text extraction in Phase 6."));
        assert!(docs[0].content.contains("Scanned PDFs need OCR."));
        assert!(!docs[0].content.contains("Pinchain Spec"));
    }

    fn build_minimal_pdf(pages: &[&str]) -> Vec<u8> {
        let mut pdf = String::from("%PDF-1.4\n");
        let mut offsets = vec![0usize];

        let page_count = pages.len();
        let first_page_id = 3;
        let font_id = first_page_id + page_count * 2;

        // 1: Catalog
        offsets.push(pdf.len());
        pdf.push_str("1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");

        // 2: Pages
        let kids: Vec<String> = (0..page_count)
            .map(|i| format!("{} 0 R", first_page_id + i * 2))
            .collect();
        offsets.push(pdf.len());
        pdf.push_str(&format!(
            "2 0 obj\n<< /Type /Pages /Kids [{}] /Count {} >>\nendobj\n",
            kids.join(" "),
            page_count
        ));

        for (i, page_text) in pages.iter().enumerate() {
            let page_id = first_page_id + i * 2;
            let content_id = page_id + 1;

            offsets.push(pdf.len());
            pdf.push_str(&format!(
                "{page_id} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {content_id} 0 R /Resources << /Font << /F1 {font_id} 0 R >> >> >>\nendobj\n"
            ));

            let mut stream = String::from("BT\n/F1 12 Tf\n72 720 Td\n");
            for line in page_text.lines() {
                let escaped = line.replace('\\', "\\\\").replace('(', "\\(").replace(')', "\\)");
                stream.push_str(&format!("({escaped}) Tj\n0 -16 Td\n"));
            }
            stream.push_str("ET\n");

            offsets.push(pdf.len());
            pdf.push_str(&format!(
                "{content_id} 0 obj\n<< /Length {} >>\nstream\n{stream}endstream\nendobj\n",
                stream.len()
            ));
        }

        // Font
        offsets.push(pdf.len());
        pdf.push_str(&format!(
            "{font_id} 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
        ));

        let xref_offset = pdf.len();
        pdf.push_str(&format!("xref\n0 {}\n0000000000 65535 f \n", offsets.len()));
        for off in offsets.iter().skip(1) {
            pdf.push_str(&format!("{off:010} 00000 n \n"));
        }
        pdf.push_str(&format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n",
            offsets.len()
        ));

        pdf.into_bytes()
    }
}
