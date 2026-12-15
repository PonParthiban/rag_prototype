const API_BASE = import.meta.env.VITE_API_BASE || '';

export async function fetchDocuments(signal) {
  const response = await fetch(`${API_BASE}/api/documents`, { signal });
  if (!response.ok) {
    let message = `Failed to load documents (${response.status})`;
    try {
      const errJson = await response.json();
      if (errJson?.error) message = errJson.error;
    } catch {
      // Ignore non-JSON error body
    }
    throw new Error(message);
  }
  const data = await response.json();
  return Array.isArray(data?.documents) ? data.documents : [];
}

/**
 * Streams a question to POST /api/ask/stream and invokes callbacks as SSE events arrive.
 */
export async function streamAsk(
  { question, topK = 4, history = [], signal },
  { onSources, onSearchedFor, onToken, onCorrectedAnswer, onDone, onError }
) {
  const payload = { question, top_k: topK };
  if (history.length > 0) {
    payload.history = history;
  }

  const response = await fetch(`${API_BASE}/api/ask/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
    signal,
  });

  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try {
      const errJson = await response.json();
      if (errJson?.error) message = errJson.error;
    } catch {
      // Ignore non-JSON error body
    }
    throw new Error(message);
  }

  if (!response.body) {
    throw new Error('Streaming response body unavailable');
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  const callbacks = { onSources, onSearchedFor, onToken, onCorrectedAnswer, onDone, onError };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, '\n');

    let boundary;
    while ((boundary = buffer.indexOf('\n\n')) !== -1) {
      const rawEvent = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      dispatchEvent(rawEvent, callbacks);
    }
  }

  if (buffer.trim()) {
    dispatchEvent(buffer, callbacks);
  }
}

function dispatchEvent(rawEvent, { onSources, onSearchedFor, onToken, onCorrectedAnswer, onDone, onError }) {
  let eventName = 'message';
  const dataLines = [];

  for (const line of rawEvent.split('\n')) {
    if (line.startsWith('event:')) {
      eventName = line.slice(6).trim();
    } else if (line.startsWith('data:')) {
      dataLines.push(line.slice(5).trim());
    }
  }

  if (dataLines.length === 0) return;
  const payload = JSON.parse(dataLines.join('\n'));

  if (eventName === 'sources') {
    onSources?.(payload.sources || []);
  } else if (eventName === 'searched_for') {
    onSearchedFor?.(payload.query || '');
  } else if (eventName === 'token') {
    onToken?.(payload.token || '');
  } else if (eventName === 'corrected_answer') {
    onCorrectedAnswer?.(payload.answer || '');
  } else if (eventName === 'done') {
    onDone?.();
  } else if (eventName === 'error') {
    onError?.(payload.error || 'Stream error');
  }
}
