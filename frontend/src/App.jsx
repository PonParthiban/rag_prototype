import { useEffect, useMemo, useRef, useState } from 'react';
import { fetchDocuments, streamAsk } from './api.js';
import { MarkdownAnswer } from './markdown.jsx';

const MAX_QUESTION_CHARS = 500;

function buildExampleQuestions(documents) {
  const names = new Set(documents.map((d) => d.name));
  const examples = [];

  if (names.has('notes.txt')) {
    examples.push('What are the default BM25 parameters k1 and b?');
  }
  if (names.has('pipeline.md')) {
    examples.push('Which Qwen model quantization and top-K does Pinchain use?');
  }
  if (names.has('operations.txt')) {
    examples.push('What chunk size and overlap does Pinchain use, and are scanned PDFs supported?');
  }
  if (names.has('overview.md') && examples.length < 3) {
    examples.push('What are the main components in Pinchain architecture?');
  }

  for (const doc of documents) {
    if (examples.length >= 3) break;
    const q = `What key details are covered in ${doc.name}?`;
    if (!examples.includes(q)) examples.push(q);
  }

  const fallbacks = [
    'What are the default BM25 parameters?',
    'How does SSE streaming handle client cancellation?',
    'How should retrieved chunks be cited?',
  ];
  for (const fb of fallbacks) {
    if (examples.length >= 3) break;
    if (!examples.includes(fb)) examples.push(fb);
  }

  return examples.slice(0, 3);
}

export default function App() {
  const [question, setQuestion] = useState('');
  const [topK, setTopK] = useState(4);
  const [messages, setMessages] = useState([]);
  const [isStreaming, setIsStreaming] = useState(false);

  const [documents, setDocuments] = useState([]);
  const [docsLoading, setDocsLoading] = useState(true);
  const [docsError, setDocsError] = useState('');
  const [docsOpen, setDocsOpen] = useState(true);

  const [highlightedSource, setHighlightedSource] = useState(null);
  const [openSources, setOpenSources] = useState({});
  const [copiedId, setCopiedId] = useState(null);

  const abortRef = useRef(null);
  const bottomRef = useRef(null);
  const shouldAutoScrollRef = useRef(true);
  const highlightTimerRef = useRef(null);

  useEffect(() => {
    const controller = new AbortController();
    setDocsLoading(true);
    fetchDocuments(controller.signal)
      .then((docs) => {
        setDocuments(docs);
        setDocsError('');
      })
      .catch((err) => {
        if (err.name !== 'AbortError') {
          setDocsError(err.message || 'Unable to load documents');
        }
      })
      .finally(() => setDocsLoading(false));

    return () => controller.abort();
  }, []);

  // Stop auto-scrolling if the user scrolls up manually; resume near bottom.
  useEffect(() => {
    function onScroll() {
      const distanceFromBottom =
        document.documentElement.scrollHeight - window.innerHeight - window.scrollY;
      shouldAutoScrollRef.current = distanceFromBottom < 80;
    }
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => window.removeEventListener('scroll', onScroll);
  }, []);

  useEffect(() => {
    if (isStreaming && shouldAutoScrollRef.current) {
      bottomRef.current?.scrollIntoView({ behavior: 'auto', block: 'end' });
    }
  }, [messages, isStreaming]);

  const exampleQuestions = useMemo(() => buildExampleQuestions(documents), [documents]);

  const trimmed = question.trim();
  const charCount = [...question].length;
  const isTooLong = charCount > MAX_QUESTION_CHARS;
  const canSubmit = !isStreaming && trimmed.length > 0 && !isTooLong;

  async function runQuestion(userQuestion, retryTargetId = null) {
    if (isStreaming || !userQuestion) return;

    setHighlightedSource(null);
    shouldAutoScrollRef.current = true;
    setIsStreaming(true);

    const entryId = retryTargetId ?? Date.now();
    const initialEntry = {
      id: entryId,
      question: userQuestion,
      answer: '',
      sources: [],
      status: 'searching', // searching -> generating -> streaming -> done | stopped | error
      error: '',
    };

    setMessages((prev) =>
      retryTargetId
        ? prev.map((m) => (m.id === retryTargetId ? initialEntry : m))
        : [...prev, initialEntry]
    );

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      await streamAsk(
        { question: userQuestion, topK, signal: controller.signal },
        {
          onSources: (sources) => {
            setMessages((prev) =>
              prev.map((m) => {
                if (m.id !== entryId) return m;
                const nextStatus =
                  m.status === 'searching' ? 'generating' : m.status;
                return { ...m, sources, status: nextStatus };
              })
            );
          },
          onToken: (token) => {
            if (!token) return;
            setMessages((prev) =>
              prev.map((m) =>
                m.id === entryId
                  ? { ...m, answer: m.answer + token, status: 'streaming' }
                  : m
              )
            );
          },
          onDone: () => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === entryId && m.status !== 'error' ? { ...m, status: 'done' } : m
              )
            );
          },
          onError: (errMsg) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === entryId ? { ...m, status: 'error', error: errMsg } : m
              )
            );
          },
        }
      );
    } catch (err) {
      if (err.name === 'AbortError') {
        setMessages((prev) =>
          prev.map((m) => (m.id === entryId ? { ...m, status: 'stopped' } : m))
        );
      } else {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === entryId
              ? {
                  ...m,
                  status: 'error',
                  error: err.message || 'Failed to connect to Pinchain backend',
                }
              : m
          )
        );
      }
    } finally {
      abortRef.current = null;
      setIsStreaming(false);
    }
  }

  function handleSubmit(e) {
    e?.preventDefault();
    if (!canSubmit) return;
    const text = trimmed;
    setQuestion('');
    runQuestion(text);
  }

  function handleKeyDown(e) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSubmit();
    }
  }

  function handleStop() {
    abortRef.current?.abort();
  }

  function handleClearChat() {
    if (isStreaming) return;
    setMessages([]);
    setOpenSources({});
    setHighlightedSource(null);
  }

  function handleCopy(msgId, text) {
    navigator.clipboard?.writeText(text).then(() => {
      setCopiedId(msgId);
      setTimeout(() => {
        setCopiedId((cur) => (cur === msgId ? null : cur));
      }, 1500);
    });
  }

  function jumpToSource(entryId, label) {
    const key = `${entryId}-${label}`;
    setOpenSources((prev) => ({ ...prev, [key]: true }));
    setHighlightedSource(key);
    clearTimeout(highlightTimerRef.current);
    highlightTimerRef.current = setTimeout(() => {
      setHighlightedSource((cur) => (cur === key ? null : cur));
    }, 2000);

    requestAnimationFrame(() => {
      document.getElementById(key)?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    });
  }

  function toggleSource(key, nextOpen) {
    setOpenSources((prev) => ({ ...prev, [key]: nextOpen }));
  }

  return (
    <div className="shell">
      <header className="header">
        <div>
          <h1>Pinchain</h1>
          <p className="subtitle">Local BM25 + Qwen 4B RAG Prototype</p>
        </div>

        <div className="header-actions">
          <label className="topk-control">
            Top-K
            <select
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
              disabled={isStreaming}
            >
              {[3, 4, 5].map((k) => (
                <option key={k} value={k}>
                  {k} chunks
                </option>
              ))}
            </select>
          </label>
          <button
            type="button"
            className="btn-secondary"
            onClick={handleClearChat}
            disabled={isStreaming || messages.length === 0}
          >
            Clear chat
          </button>
        </div>
      </header>

      <div className="workspace">
        <aside className="docs-panel">
          <button
            type="button"
            className="docs-toggle"
            onClick={() => setDocsOpen((o) => !o)}
            aria-expanded={docsOpen}
          >
            <span>Indexed documents ({documents.length})</span>
            <span>{docsOpen ? '▾' : '▸'}</span>
          </button>

          {docsOpen && (
            <div className="docs-body">
              {docsLoading && <p className="muted small">Loading documents...</p>}
              {docsError && <p className="docs-error">{docsError}</p>}
              {!docsLoading && !docsError && documents.length === 0 && (
                <p className="muted small">No indexed documents found.</p>
              )}
              {!docsLoading && documents.length > 0 && (
                <ul className="docs-list">
                  {documents.map((doc) => (
                    <li key={doc.name}>
                      <span className="doc-name" title={doc.name}>
                        {doc.name}
                      </span>
                      <span className="doc-chunks">
                        {doc.chunks} {doc.chunks === 1 ? 'chunk' : 'chunks'}
                      </span>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          )}
        </aside>

        <div className="chat-column">
          <main className="thread">
            {messages.length === 0 && (
              <div className="empty-state">
                <p>Ask a question grounded in your indexed documents:</p>
                <div className="examples">
                  {exampleQuestions.map((ex) => (
                    <button
                      key={ex}
                      type="button"
                      className="example-chip"
                      onClick={() => runQuestion(ex)}
                    >
                      {ex}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {messages.map((msg) => (
              <article key={msg.id} className="qa-card">
                <div className="question-row">
                  <span className="badge">Q</span>
                  <p className="question-text">{msg.question}</p>
                </div>

                <div className="answer-row">
                  <span className="badge badge-a">A</span>
                  <div className="answer-body">
                    {msg.status === 'searching' && (
                      <p className="phase-status">Searching documents...</p>
                    )}
                    {msg.status === 'generating' && !msg.answer && (
                      <p className="phase-status">Generating...</p>
                    )}

                    {msg.answer && (
                      <MarkdownAnswer
                        text={msg.answer}
                        streaming={msg.status === 'streaming'}
                        onCiteClick={(label) => jumpToSource(msg.id, label)}
                      />
                    )}

                    {msg.status === 'error' && (
                      <div className="inline-error" role="alert">
                        <span>{msg.error}</span>
                        <button
                          type="button"
                          className="btn-retry"
                          onClick={() => runQuestion(msg.question, msg.id)}
                          disabled={isStreaming}
                        >
                          Retry
                        </button>
                      </div>
                    )}

                    <div className="answer-footer">
                      {msg.status === 'stopped' && (
                        <span className="status-stopped">Stopped</span>
                      )}
                      {msg.answer && msg.status !== 'streaming' && (
                        <button
                          type="button"
                          className="btn-copy"
                          onClick={() => handleCopy(msg.id, msg.answer)}
                        >
                          {copiedId === msg.id ? 'Copied' : 'Copy'}
                        </button>
                      )}
                    </div>
                  </div>
                </div>

                {msg.sources.length > 0 && (
                  <section className="sources">
                    <h2>Sources</h2>
                    <div className="source-list">
                      {msg.sources.map((src) => {
                        const domId = `${msg.id}-${src.label}`;
                        const active = highlightedSource === domId;
                        const expanded = Boolean(openSources[domId]);
                        return (
                          <details
                            key={src.chunk_id}
                            id={domId}
                            open={expanded}
                            onToggle={(e) => toggleSource(domId, e.currentTarget.open)}
                            className={`source-item ${active ? 'highlighted' : ''}`}
                          >
                            <summary>
                              <span className="source-label">[{src.label}]</span>
                              <span className="source-doc">{src.doc_name}</span>
                              {src.heading && (
                                <span className="source-heading">› {src.heading}</span>
                              )}
                              <span className="source-meta">
                                #{src.position} · score {src.score.toFixed(2)}
                              </span>
                            </summary>
                            <pre className="source-content">{src.content}</pre>
                          </details>
                        );
                      })}
                    </div>
                  </section>
                )}
              </article>
            ))}
            <div ref={bottomRef} />
          </main>

          <form className="composer" onSubmit={handleSubmit}>
            <div className="input-wrap">
              <textarea
                rows={2}
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                onKeyDown={handleKeyDown}
                placeholder="Ask a question... (Enter to send, Shift+Enter for newline)"
                disabled={isStreaming}
              />
              <span className={`char-count ${isTooLong ? 'over' : ''}`}>
                {charCount}/{MAX_QUESTION_CHARS}
              </span>
            </div>

            {isStreaming ? (
              <button type="button" className="btn btn-stop" onClick={handleStop}>
                Stop
              </button>
            ) : (
              <button type="submit" className="btn" disabled={!canSubmit}>
                Send
              </button>
            )}
          </form>
        </div>
      </div>
    </div>
  );
}
