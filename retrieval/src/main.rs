use pinchain_retrieval::bm25::Bm25Index;
use pinchain_retrieval::chunker::{self, ChunkConfig};
use pinchain_retrieval::{loader, server};
use std::env;
use std::path::Path;
use std::process;

const DEFAULT_INDEX_PATH: &str = "index.json";
const DEFAULT_TOP_K: usize = 5;
const DEFAULT_ADDR: &str = "127.0.0.1:8081";

fn default_index_path() -> String {
    env::var("PINCHAIN_INDEX_PATH")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_INDEX_PATH.to_string())
}

fn default_addr() -> String {
    env::var("PINCHAIN_RETRIEVAL_ADDR")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_ADDR.to_string())
}

#[tokio::main]
async fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        print_usage_and_exit();
    };

    match cmd {
        "ingest" => {
            let docs_dir = args.get(1).unwrap_or_else(|| print_usage_and_exit());
            let index_path = args
                .get(2)
                .cloned()
                .unwrap_or_else(default_index_path);
            run_ingest(Path::new(docs_dir), Path::new(&index_path));
        }
        "search" => {
            let (query, top_k, index_path) = parse_search_args(&args[1..]);
            run_search(&query, top_k, Path::new(&index_path));
        }
        "serve" => {
            let (index_path, addr) = parse_serve_args(&args[1..]);
            run_serve(Path::new(&index_path), &addr).await;
        }
        _ => print_usage_and_exit(),
    }
}

fn parse_search_args(args: &[String]) -> (String, usize, String) {
    let mut query: Option<String> = None;
    let mut top_k = DEFAULT_TOP_K;
    let mut index_path = default_index_path();
    let mut i = 0;

    while i < args.len() {
        match args[i].as_str() {
            "--top-k" => {
                let val = args.get(i + 1).unwrap_or_else(|| print_usage_and_exit());
                top_k = val.parse().unwrap_or_else(|_| {
                    eprintln!("Invalid --top-k value: {val}");
                    process::exit(1);
                });
                i += 2;
            }
            "--index" => {
                index_path = args
                    .get(i + 1)
                    .unwrap_or_else(|| print_usage_and_exit())
                    .clone();
                i += 2;
            }
            arg if !arg.starts_with("--") && query.is_none() => {
                query = Some(arg.to_string());
                i += 1;
            }
            _ => print_usage_and_exit(),
        }
    }

    let query = query.unwrap_or_else(|| print_usage_and_exit());
    (query, top_k, index_path)
}

fn parse_serve_args(args: &[String]) -> (String, String) {
    let mut index_path = default_index_path();
    let mut addr = default_addr();
    let mut i = 0;

    while i < args.len() {
        match args[i].as_str() {
            "--index" => {
                index_path = args
                    .get(i + 1)
                    .unwrap_or_else(|| print_usage_and_exit())
                    .clone();
                i += 2;
            }
            "--addr" => {
                addr = args
                    .get(i + 1)
                    .unwrap_or_else(|| print_usage_and_exit())
                    .clone();
                i += 2;
            }
            _ => print_usage_and_exit(),
        }
    }

    (index_path, addr)
}

fn run_ingest(docs_dir: &Path, index_path: &Path) {
    let docs = match loader::load_documents(docs_dir) {
        Ok(docs) => docs,
        Err(err) => {
            eprintln!("Error loading documents: {err}");
            process::exit(1);
        }
    };

    let config = ChunkConfig::default();
    let mut chunks = Vec::new();
    for doc in &docs {
        chunks.extend(chunker::chunk_document(doc, config));
    }

    let index = Bm25Index::build(chunks, 1.2, 0.75);
    if let Err(err) = index.save(index_path) {
        eprintln!("Error saving index to {}: {err}", index_path.display());
        process::exit(1);
    }

    println!(
        "Indexed {} document(s) -> {} chunk(s), {} unique term(s), avgdl={:.2}",
        docs.len(),
        index.num_chunks(),
        index.num_terms(),
        index.avgdl
    );
    println!("Saved BM25 index to {}", index_path.display());
}

fn run_search(query: &str, top_k: usize, index_path: &Path) {
    let index = load_index_or_exit(index_path);
    let results = index.search(query, top_k);

    if results.is_empty() {
        println!("No matching chunks for {query:?}.");
        return;
    }

    println!("Top {} result(s) for {query:?}:", results.len());
    for (idx, res) in results.iter().enumerate() {
        let heading = res.chunk.heading.as_deref().unwrap_or("-");
        println!(
            "\n[{}] score={:.4} | id={} | doc={} | pos={} | heading={:?}",
            idx + 1,
            res.score,
            res.chunk.id,
            res.chunk.doc_name,
            res.chunk.position,
            heading
        );
        println!("{}", res.chunk.content);
    }
}

async fn run_serve(index_path: &Path, addr: &str) {
    let index = load_index_or_exit(index_path);
    if let Err(err) = server::serve(index, addr).await {
        eprintln!("Server error: {err}");
        process::exit(1);
    }
}

fn load_index_or_exit(index_path: &Path) -> Bm25Index {
    match Bm25Index::load(index_path) {
        Ok(index) => index,
        Err(err) => {
            eprintln!("Error loading index {}: {err}", index_path.display());
            process::exit(1);
        }
    }
}

fn print_usage_and_exit() -> ! {
    eprintln!("Usage:");
    eprintln!("  pinchain-retrieval ingest <docs_dir> [index_path]");
    eprintln!("  pinchain-retrieval search <query> [--top-k N] [--index PATH]");
    eprintln!("  pinchain-retrieval serve [--index PATH] [--addr HOST:PORT]");
    process::exit(1);
}
