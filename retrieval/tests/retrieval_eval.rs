use pinchain_retrieval::bm25::Bm25Index;
use pinchain_retrieval::chunker::{self, ChunkConfig};
use pinchain_retrieval::loader;
use std::path::Path;

struct EvalCase {
    question: &'static str,
    expected_chunk_id: Option<&'static str>,
}

#[test]
fn evaluates_retrieval_quality_on_pinchain_docs() {
    let docs_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../docs");
    let docs = loader::load_documents(&docs_dir).expect("docs directory should load");

    let mut chunks = Vec::new();
    for doc in &docs {
        chunks.extend(chunker::chunk_document(doc, ChunkConfig::default()));
    }

    let index = Bm25Index::build(chunks, 1.2, 0.75);

    let cases = [
        EvalCase {
            question: "What are the default BM25 parameters k1 and b?",
            expected_chunk_id: Some("notes.txt:0"),
        },
        EvalCase {
            question: "What is the default chunk size and word overlap?",
            expected_chunk_id: Some("operations.txt:0"),
        },
        EvalCase {
            question: "Are scanned image-only PDFs and OCR supported?",
            expected_chunk_id: Some("operations.txt:0"),
        },
        EvalCase {
            question: "What does the Go backend coordinator validate and build?",
            expected_chunk_id: Some("pipeline.md:0"),
        },
        EvalCase {
            question: "Which Qwen model quantization is used in llama.cpp?",
            expected_chunk_id: Some("pipeline.md:1"),
        },
        EvalCase {
            question: "How does SSE handle client disconnect cancellation?",
            expected_chunk_id: Some("pipeline.md:2"),
        },
        EvalCase {
            question: "How should the model cite retrieved chunks and handle missing answers?",
            expected_chunk_id: Some("pipeline.md:3"),
        },
        EvalCase {
            question: "Kubernetes Helm deployment yaml",
            expected_chunk_id: None,
        },
    ];

    let top_k = 3;
    let mut hits_at_1 = 0usize;
    let mut hits_at_3 = 0usize;
    let mut positive_cases = 0usize;

    for case in &cases {
        let results = index.search(case.question, top_k);
        let returned_ids: Vec<&str> = results.iter().map(|r| r.chunk.id.as_str()).collect();

        match case.expected_chunk_id {
            Some(expected) => {
                positive_cases += 1;
                if returned_ids.first().copied() == Some(expected) {
                    hits_at_1 += 1;
                }
                if returned_ids.contains(&expected) {
                    hits_at_3 += 1;
                }
                assert!(
                    returned_ids.contains(&expected),
                    "Question {:?} missed expected chunk {:?}; got {:?}",
                    case.question,
                    expected,
                    returned_ids
                );
            }
            None => {
                assert!(
                    results.is_empty(),
                    "Out-of-scope question {:?} unexpectedly matched {:?}",
                    case.question,
                    returned_ids
                );
            }
        }
    }

    println!(
        "Retrieval eval passed: {hits_at_1}/{positive_cases} Hit@1, {hits_at_3}/{positive_cases} Hit@{top_k} (plus 1 out-of-scope check)"
    );
}
