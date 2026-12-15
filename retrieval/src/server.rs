use crate::bm25::{Bm25Index, DocumentSummary, SearchResult};
use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderValue, Request, StatusCode};
use axum::middleware::{self, Next};
use axum::response::Response;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use std::io;
use std::sync::Arc;
use tokio::net::TcpListener;

const DEFAULT_TOP_K: usize = 5;
const MAX_TOP_K: usize = 20;
const REQUEST_ID_HEADER: &str = "x-request-id";

#[derive(Debug, Deserialize)]
pub struct SearchRequest {
    pub query: String,
    pub top_k: Option<usize>,
}

#[derive(Debug, Serialize)]
pub struct SearchResponse {
    pub query: String,
    pub results: Vec<SearchResult>,
}

#[derive(Debug, Serialize)]
pub struct HealthResponse {
    pub status: &'static str,
    pub chunks: usize,
    pub terms: usize,
}

#[derive(Debug, Serialize)]
pub struct DocumentsResponse {
    pub documents: Vec<DocumentSummary>,
}

#[derive(Debug, Serialize)]
pub struct ErrorResponse {
    pub error: String,
}

pub fn router(index: Arc<Bm25Index>) -> Router {
    Router::new()
        .route("/health", get(health_handler))
        .route("/documents", get(documents_handler))
        .route("/search", post(search_handler))
        .layer(middleware::from_fn(request_id_logger))
        .with_state(index)
}

async fn request_id_logger(req: Request<Body>, next: Next) -> Response {
    let req_id = req
        .headers()
        .get(REQUEST_ID_HEADER)
        .and_then(|v| v.to_str().ok())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("none")
        .to_string();
    let method = req.method().clone();
    let path = req.uri().path().to_string();

    let mut resp = next.run(req).await;
    if let Ok(val) = HeaderValue::from_str(&req_id) {
        resp.headers_mut().insert(REQUEST_ID_HEADER, val);
    }

    eprintln!(
        "request_id={} method={} path={} status={}",
        req_id,
        method,
        path,
        resp.status().as_u16()
    );
    resp
}

pub async fn serve(index: Bm25Index, addr: &str) -> io::Result<()> {
    let listener = TcpListener::bind(addr).await?;
    println!(
        "Pinchain retrieval service listening on http://{addr} ({} chunks, {} terms)",
        index.num_chunks(),
        index.num_terms()
    );
    let app = router(Arc::new(index));
    axum::serve(listener, app).await
}

async fn health_handler(State(index): State<Arc<Bm25Index>>) -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok",
        chunks: index.num_chunks(),
        terms: index.num_terms(),
    })
}

async fn documents_handler(State(index): State<Arc<Bm25Index>>) -> Json<DocumentsResponse> {
    Json(DocumentsResponse {
        documents: index.documents(),
    })
}

async fn search_handler(
    State(index): State<Arc<Bm25Index>>,
    Json(payload): Json<SearchRequest>,
) -> Result<Json<SearchResponse>, (StatusCode, Json<ErrorResponse>)> {
    let query = payload.query.trim();
    if query.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: "query must not be empty".to_string(),
            }),
        ));
    }

    let top_k = match payload.top_k {
        Some(0) => {
            return Err((
                StatusCode::BAD_REQUEST,
                Json(ErrorResponse {
                    error: "top_k must be at least 1".to_string(),
                }),
            ));
        }
        Some(k) => k.min(MAX_TOP_K),
        None => DEFAULT_TOP_K,
    };

    let results = index.search(query, top_k);
    Ok(Json(SearchResponse {
        query: query.to_string(),
        results,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunker::Chunk;

    fn test_index() -> Arc<Bm25Index> {
        let chunks = vec![
            Chunk {
                id: "notes.txt:0".to_string(),
                doc_name: "notes.txt".to_string(),
                doc_path: "docs/notes.txt".to_string(),
                position: 0,
                heading: None,
                content: "BM25 default parameters are k1=1.2 and b=0.75".to_string(),
            },
            Chunk {
                id: "overview.md:0".to_string(),
                doc_name: "overview.md".to_string(),
                doc_path: "docs/overview.md".to_string(),
                position: 0,
                heading: Some("Pinchain".to_string()),
                content: "Go backend calls Rust retrieval service over HTTP".to_string(),
            },
        ];
        Arc::new(Bm25Index::build(chunks, 1.2, 0.75))
    }

    #[tokio::test]
    async fn health_returns_index_counts() {
        let Json(resp) = health_handler(State(test_index())).await;
        assert_eq!(resp.status, "ok");
        assert_eq!(resp.chunks, 2);
        assert!(resp.terms > 0);
    }

    #[tokio::test]
    async fn search_returns_ranked_json_results() {
        let req = SearchRequest {
            query: "bm25 parameters".to_string(),
            top_k: Some(1),
        };
        let Json(resp) = search_handler(State(test_index()), Json(req))
            .await
            .expect("valid query should succeed");
        assert_eq!(resp.results.len(), 1);
        assert_eq!(resp.results[0].chunk.id, "notes.txt:0");
    }

    #[tokio::test]
    async fn search_rejects_empty_query() {
        let req = SearchRequest {
            query: "   ".to_string(),
            top_k: None,
        };
        let (status, Json(err)) = search_handler(State(test_index()), Json(req))
            .await
            .expect_err("empty query should fail");
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(err.error, "query must not be empty");
    }

    #[tokio::test]
    async fn documents_returns_unique_doc_counts() {
        let Json(resp) = documents_handler(State(test_index())).await;
        assert_eq!(
            resp.documents,
            vec![
                DocumentSummary {
                    name: "notes.txt".to_string(),
                    chunks: 1,
                },
                DocumentSummary {
                    name: "overview.md".to_string(),
                    chunks: 1,
                },
            ]
        );
    }
}
