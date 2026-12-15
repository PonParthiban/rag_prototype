import { useRef, useState } from 'react';
import { streamAsk } from './api.js';

const MAX_QUESTION_CHARS = 500;

function renderAnswerWithCitations(text, onCiteClick) {
  if (!text) return null;
  const parts = text.split(/(\[\d+\])/g);
  return parts.map((part, idx) => {
    const match = part.match(/^\[(\d+)\]$/);
    if (!match) return <span key={idx}>{part}</span>;
    const label = Number(match[1]);
    return (
      <button
        key={idx}
        type="button"
        className="cite-pill"
        onClick={() => onCiteClick(label)}
        title={`Jump to source [${label}]`}
      >
        {part}
      </button>
    );
  });
}

export default function App() {
  const [question, setQuestion] = useState('');
  const [topK, setTopK] = useState(4);
  const [messages, setMessages] = useState([]);
  const [isStreaming, setIsStreaming] = useState(false);
  const [error, setError] = useState('');
  const [highlightedSource, setHighlightedSource] = useState(null);
  const abortRef = useRef(null);

  const trimmed = question.trim();
  const charCount = [...question].length;
  const isTooLong = charCount > MAX_QUESTION_CHARS;
  const canSubmit = !isStreaming && trimmed.length > 0 && !isTooLong;

  async function handleSubmit(e) {
    e.preventDefault();
    if (!canSubmit) return;

    setError('');
    setHighlightedSource(null);

    const entryId = Date.now();
    const userQuestion = trimmed;
    setQuestion('');
    setIsStreaming(true);

    setMessages((prev) => [
      ...prev,
      { id: entryId, question: userQuestion, answer: '', sources: [], status: 'streaming' },
    ]);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      await streamAsk(
        { question: userQuestion, topK, signal: controller.signal },
        {
          onSources: (sources) => {
            setMessages((prev) =>
              prev.map((m) => (m.id === entryId ? { ...m, sources } : m))
            );
          },
          onToken: (token) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === entryId ? { ...m, answer: m.answer + token } : m
              )
            );
          },
          onDone: () => {
            setMessages((prev) =>
              prev.map((m) => (m.id === entryId ? { ...m, status: 'done' } : m))
            );
          },
          onError: (errMsg) => {
            setError(errMsg);
            setMessages((prev) =>
              prev.map((m) => (m.id === entryId ? { ...m, status: 'error' } : m))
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
        setError(err.message || 'Failed to connect to Pinchain backend');
        setMessages((prev) =>
          prev.map((m) => (m.id === entryId ? { ...m, status: 'error' } : m))
        );
      }
    } finally {
      abortRef.current = null;
      setIsStreaming(false);
    }
  }

  function handleStop() {
    abortRef.current?.abort();
  }

  function jumpToSource(entryId, label) {
    const key = `${entryId}-${label}`;
    setHighlightedSource(key);
    document.getElementById(key)?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }

  return (
    <div className="page">
      <header className="header">
        <div>
          <h1>Pinchain</h1>
          <p className="subtitle">Local BM25 + Qwen 4B RAG Prototype</p>
        </div>
        <label className="topk-control">
          Top-K:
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
      </header>

      {error && (
        <div className="error-banner" role="alert">
          <span>{error}</span>
          <button type="button" onClick={() => setError('')}>
            Dismiss
          </button>
        </div>
      )}

      <main className="thread">
        {messages.length === 0 && (
          <div className="empty-state">
            Ask a question about your indexed documents (e.g.,{' '}
            <code>What are the default BM25 parameters?</code>).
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
                {msg.answer ? (
                  <p className="answer-text">
                    {renderAnswerWithCitations(msg.answer, (label) =>
                      jumpToSource(msg.id, label)
                    )}
                    {msg.status === 'streaming' && <span className="cursor" />}
                  </p>
                ) : (
                  <p className="muted">
                    {msg.status === 'streaming' ? 'Retrieving & generating...' : 'No answer.'}
                  </p>
                )}
                {msg.status === 'stopped' && (
                  <span className="status-tag">Generation stopped</span>
                )}
              </div>
            </div>

            {msg.sources.length > 0 && (
              <section className="sources">
                <h2>Sources</h2>
                <div className="source-list">
                  {msg.sources.map((src) => {
                    const domId = `${msg.id}-${src.label}`;
                    const active = highlightedSource === domId;
                    return (
                      <details
                        key={src.chunk_id}
                        id={domId}
                        className={`source-item ${active ? 'highlighted' : ''}`}
                      >
                        <summary>
                          <span className="source-label">[{src.label}]</span>
                          <span className="source-doc">{src.doc_name}</span>
                          {src.heading && (
                            <span className="source-heading">› {src.heading}</span>
                          )}
                          <span className="source-meta">
                            chunk #{src.position} · score {src.score.toFixed(2)}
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
      </main>

      <form className="composer" onSubmit={handleSubmit}>
        <div className="input-wrap">
          <input
            type="text"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="Ask a question about your documents..."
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
            Ask
          </button>
        )}
      </form>
    </div>
  );
}
