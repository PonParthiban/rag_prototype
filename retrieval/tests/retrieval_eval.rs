use pinchain_retrieval::bm25::Bm25Index;
use pinchain_retrieval::chunker::{self, ChunkConfig};
use pinchain_retrieval::loader;
use std::path::Path;

struct EvalCase {
    question: &'static str,
    expected_chunk_ids: &'static [&'static str],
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
            expected_chunk_ids: &["notes.txt:0"],
        },
        EvalCase {
            question: "How does BM25 score and rank matching terms?",
            expected_chunk_ids: &["notes.txt:0"],
        },
        EvalCase {
            question: "What is the default chunk size and word overlap?",
            expected_chunk_ids: &["operations.txt:0"],
        },
        EvalCase {
            question: "Are scanned images and OCR supported when extracting PDFs?",
            expected_chunk_ids: &["operations.txt:0"],
        },
        EvalCase {
            question: "When is the search index rebuilt during ingestion?",
            expected_chunk_ids: &["operations.txt:0"],
        },
        EvalCase {
            question: "What does the Go backend coordinator validate and build?",
            expected_chunk_ids: &["pipeline.md:0"],
        },
        EvalCase {
            question: "Which component enforces character limits on incoming user queries?",
            expected_chunk_ids: &["pipeline.md:0"],
        },
        EvalCase {
            question: "Which Qwen model quantization is used in llama.cpp?",
            expected_chunk_ids: &["pipeline.md:1"],
        },
        EvalCase {
            question: "How many chunks fit in the small model's context window?",
            expected_chunk_ids: &["pipeline.md:1"],
        },
        EvalCase {
            question: "How does SSE handle client disconnect cancellation?",
            expected_chunk_ids: &["pipeline.md:2"],
        },
        EvalCase {
            question: "How does Pinchain handle disconnected browsers during streaming?",
            expected_chunk_ids: &["pipeline.md:2", "overview.md:1"],
        },
        EvalCase {
            question: "How should the model cite retrieved chunks and handle missing answers?",
            expected_chunk_ids: &["pipeline.md:3"],
        },
        EvalCase {
            question: "What technologies make up the Pinchain stack?",
            expected_chunk_ids: &["overview.md:0", "overview.md:1"],
        },
        EvalCase {
            question: "Which bash commands copy, move, and delete files in a folder?",
            expected_chunk_ids: &["Linux_Prog3_and_Prog4.pdf:0"],
        },
        EvalCase {
            question: "How do you modify file permissions with chmod in Linux?",
            expected_chunk_ids: &["Linux_Prog3_and_Prog4.pdf:0"],
        },
        EvalCase {
            question: "Which hashing and compression properties does Module 2 extract?",
            expected_chunk_ids: &["AI_Generated_Image_Detection_Digital_Forensics.pdf:2"],
        },
        EvalCase {
            question: "What does the Forensic Report Module 5 store for reviewing past analyses?",
            expected_chunk_ids: &["AI_Generated_Image_Detection_Digital_Forensics.pdf:3"],
        },
        EvalCase {
            question: "Why can image compression and resizing hurt existing AI detectors?",
            expected_chunk_ids: &["AI_Generated_Image_Detection_Digital_Forensics.pdf:4"],
        },
        EvalCase {
            question: "What are the limitations of manual visual inspection and existing detectors?",
            expected_chunk_ids: &[
                "AI_Generated_Image_Detection_Digital_Forensics.pdf:1",
                "AI_Generated_Image_Detection_Digital_Forensics.pdf:4",
            ],
        },
        EvalCase {
            question: "How does the proposed deep-learning platform analyze uploaded images?",
            expected_chunk_ids: &["AI_Generated_Image_Detection_Digital_Forensics.pdf:5"],
        },
        // Out-of-scope questions
        EvalCase {
            question: "How do I configure Kubernetes Helm charts?",
            expected_chunk_ids: &[],
        },
        EvalCase {
            question: "What is the capital of France?",
            expected_chunk_ids: &[],
        },
        EvalCase {
            question: "How do you bake sourdough bread at home?",
            expected_chunk_ids: &[],
        },
        EvalCase {
            question: "Which PostgreSQL index type is fastest for JSONB queries?",
            expected_chunk_ids: &[],
        },
    ];

    let top_k = 3;
    let mut hits_at_1 = 0usize;
    let mut hits_at_3 = 0usize;
    let mut positive_cases = 0usize;
    let mut max_oos_score = 0.0f64;

    for case in &cases {
        let results = index.search(case.question, top_k);
        let returned_ids: Vec<&str> = results.iter().map(|r| r.chunk.id.as_str()).collect();

        if case.expected_chunk_ids.is_empty() {
            if let Some(top) = results.first() {
                if top.score > max_oos_score {
                    max_oos_score = top.score;
                }
                println!(
                    "OOS {:?} -> top={} score={:.4}",
                    case.question, top.chunk.id, top.score
                );
            } else {
                println!("OOS {:?} -> no match (score=0.0000)", case.question);
            }
            continue;
        }

        positive_cases += 1;
        let hit1 = returned_ids
            .first()
            .is_some_and(|id| case.expected_chunk_ids.contains(id));
        let hit3 = returned_ids
            .iter()
            .any(|id| case.expected_chunk_ids.contains(id));

        if hit1 {
            hits_at_1 += 1;
        }
        if hit3 {
            hits_at_3 += 1;
        } else {
            println!(
                "MISS@3 {:?} -> expected {:?}, got {:?}",
                case.question, case.expected_chunk_ids, returned_ids
            );
        }
    }

    println!(
        "Retrieval eval: Hit@1={hits_at_1}/{positive_cases}, Hit@3={hits_at_3}/{positive_cases}, Out-of-scope top score={max_oos_score:.4}"
    );
    assert!(
        hits_at_3 >= positive_cases - 2,
        "Too many retrieval misses: Hit@3={hits_at_3}/{positive_cases}"
    );
}
