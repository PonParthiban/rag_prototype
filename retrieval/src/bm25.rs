use crate::chunker::Chunk;
use crate::tokenizer;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter};
use std::path::Path;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Posting {
    pub doc_id: usize,
    pub tf: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct SearchResult {
    pub score: f64,
    pub chunk: Chunk,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DocumentSummary {
    pub name: String,
    pub chunks: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Bm25Index {
    pub k1: f64,
    pub b: f64,
    pub chunks: Vec<Chunk>,
    pub doc_lengths: Vec<usize>,
    pub avgdl: f64,
    pub inverted_index: BTreeMap<String, Vec<Posting>>,
}

impl Bm25Index {
    /// Builds a BM25 inverted index from chunked documents.
    pub fn build(chunks: Vec<Chunk>, k1: f64, b: f64) -> Self {
        let mut doc_lengths = Vec::with_capacity(chunks.len());
        let mut inverted_index: BTreeMap<String, Vec<Posting>> = BTreeMap::new();
        let mut total_tokens = 0usize;

        for (doc_id, chunk) in chunks.iter().enumerate() {
            let tokens = tokenizer::tokenize(&chunk.content);
            let len = tokens.len();
            doc_lengths.push(len);
            total_tokens += len;

            let mut tf_map: HashMap<String, usize> = HashMap::new();
            for token in tokens {
                *tf_map.entry(token).or_insert(0) += 1;
            }

            for (term, tf) in tf_map {
                inverted_index
                    .entry(term)
                    .or_default()
                    .push(Posting { doc_id, tf });
            }
        }

        let avgdl = if chunks.is_empty() {
            0.0
        } else {
            total_tokens as f64 / chunks.len() as f64
        };

        Self {
            k1,
            b,
            chunks,
            doc_lengths,
            avgdl,
            inverted_index,
        }
    }

    pub fn num_chunks(&self) -> usize {
        self.chunks.len()
    }

    pub fn num_terms(&self) -> usize {
        self.inverted_index.len()
    }

    /// Returns unique indexed document names sorted alphabetically with chunk counts.
    pub fn documents(&self) -> Vec<DocumentSummary> {
        let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
        for chunk in &self.chunks {
            *counts.entry(chunk.doc_name.as_str()).or_insert(0) += 1;
        }
        counts
            .into_iter()
            .map(|(name, chunks)| DocumentSummary {
                name: name.to_string(),
                chunks,
            })
            .collect()
    }

    /// Persists the pre-built index as JSON on disk.
    pub fn save(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }

        let file = File::create(path)?;
        let writer = BufWriter::new(file);
        serde_json::to_writer_pretty(writer, self)
            .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))
    }

    /// Loads a previously persisted BM25 index from JSON on disk.
    pub fn load(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let reader = BufReader::new(file);
        serde_json::from_reader(reader)
            .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))
    }

    /// Scores chunks against `query` with BM25 and returns the top `top_k` matches.
    pub fn search(&self, query: &str, top_k: usize) -> Vec<SearchResult> {
        if top_k == 0 || self.chunks.is_empty() || self.avgdl == 0.0 {
            return Vec::new();
        }

        let query_terms: HashSet<String> = tokenizer::tokenize(query).into_iter().collect();
        if query_terms.is_empty() {
            return Vec::new();
        }

        let n = self.chunks.len() as f64;
        let mut scores: HashMap<usize, f64> = HashMap::new();

        for term in query_terms {
            let Some(postings) = self.inverted_index.get(&term) else {
                continue;
            };

            let df = postings.len() as f64;
            let idf = ((n - df + 0.5) / (df + 0.5) + 1.0).ln();

            for posting in postings {
                let dl = self.doc_lengths[posting.doc_id] as f64;
                let tf = posting.tf as f64;
                let norm = 1.0 - self.b + self.b * (dl / self.avgdl);
                let denom = tf + self.k1 * norm;
                if denom > 0.0 {
                    let term_score = idf * (tf * (self.k1 + 1.0)) / denom;
                    *scores.entry(posting.doc_id).or_insert(0.0) += term_score;
                }
            }
        }

        let mut ranked: Vec<(usize, f64)> = scores.into_iter().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(top_k);

        ranked
            .into_iter()
            .map(|(doc_id, score)| SearchResult {
                score,
                chunk: self.chunks[doc_id].clone(),
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn sample_chunks() -> Vec<Chunk> {
        vec![
            Chunk {
                id: "doc1.md:0".to_string(),
                doc_name: "doc1.md".to_string(),
                doc_path: "docs/doc1.md".to_string(),
                position: 0,
                heading: Some("Intro".to_string()),
                content: "Rust builds fast retrieval engines".to_string(),
            },
            Chunk {
                id: "doc2.txt:0".to_string(),
                doc_name: "doc2.txt".to_string(),
                doc_path: "docs/doc2.txt".to_string(),
                position: 0,
                heading: None,
                content: "BM25 ranks documents using fast scoring".to_string(),
            },
        ]
    }

    #[test]
    fn builds_inverted_index_and_stats() {
        let index = Bm25Index::build(sample_chunks(), 1.2, 0.75);
        assert_eq!(index.num_chunks(), 2);
        assert_eq!(index.doc_lengths, vec![5, 6]);
        assert!((index.avgdl - 5.5).abs() < f64::EPSILON);
        assert_eq!(
            index.inverted_index.get("fast"),
            Some(&vec![
                Posting { doc_id: 0, tf: 1 },
                Posting { doc_id: 1, tf: 1 },
            ])
        );
    }

    #[test]
    fn saves_and_loads_index_roundtrip() {
        let index = Bm25Index::build(sample_chunks(), 1.2, 0.75);
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("pinchain_test_{stamp}.json"));

        index.save(&path).expect("save should succeed");
        let loaded = Bm25Index::load(&path).expect("load should succeed");
        let _ = fs::remove_file(&path);

        assert_eq!(loaded.num_chunks(), index.num_chunks());
        assert_eq!(loaded.num_terms(), index.num_terms());
        assert_eq!(loaded.chunks, index.chunks);
        assert_eq!(loaded.inverted_index, index.inverted_index);
    }

    #[test]
    fn ranks_more_relevant_and_shorter_chunks_higher() {
        let chunks = vec![
            Chunk {
                id: "a.txt:0".to_string(),
                doc_name: "a.txt".to_string(),
                doc_path: "docs/a.txt".to_string(),
                position: 0,
                heading: None,
                content: "bm25 ranking notes with extra filler words here today".to_string(),
            },
            Chunk {
                id: "b.txt:0".to_string(),
                doc_name: "b.txt".to_string(),
                doc_path: "docs/b.txt".to_string(),
                position: 0,
                heading: None,
                content: "bm25 bm25 ranking".to_string(),
            },
        ];
        let index = Bm25Index::build(chunks, 1.2, 0.75);

        let results = index.search("bm25 ranking", 5);
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].chunk.id, "b.txt:0");
        assert!(results[0].score > results[1].score);
    }

    #[test]
    fn handles_missing_terms_and_respects_top_k() {
        let index = Bm25Index::build(sample_chunks(), 1.2, 0.75);
        assert!(index.search("nonexistent", 5).is_empty());
        assert_eq!(index.search("fast", 1).len(), 1);
    }

    #[test]
    fn lists_unique_documents_with_chunk_counts() {
        let mut chunks = sample_chunks();
        chunks.push(Chunk {
            id: "doc1.md:1".to_string(),
            doc_name: "doc1.md".to_string(),
            doc_path: "docs/doc1.md".to_string(),
            position: 1,
            heading: Some("More".to_string()),
            content: "Second chunk in doc1".to_string(),
        });
        let index = Bm25Index::build(chunks, 1.2, 0.75);

        assert_eq!(
            index.documents(),
            vec![
                DocumentSummary {
                    name: "doc1.md".to_string(),
                    chunks: 2,
                },
                DocumentSummary {
                    name: "doc2.txt".to_string(),
                    chunks: 1,
                },
            ]
        );
    }
}
