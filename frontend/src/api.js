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
  { question, topK = 4, signal },
  { onSources, onToken, onDone, onError }
) {
  const response = await fetch(`${API_BASE}/api/ask/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question, top_k: topK }),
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

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, '\n');

    let boundary;
    while ((boundary = buffer.indexOf('\n\n')) !== -1) {
      const rawEvent = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      dispatchEvent(rawEvent, { onSources, onToken, onDone, onError });
    }
  }

  if (buffer.trim()) {
    dispatchEvent(buffer, { onSources, onToken, onDone, onError });
  }
}

function dispatchEvent(rawEvent, { onSources, onToken, onDone, onError }) {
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
  } else if (eventName === 'token') {
    onToken?.(payload.token || '');
  } else if (eventName === 'done') {
    onDone?.();
  } else if (eventName === 'error') {
    onError?.(payload.error || 'Stream error');
  }
}
