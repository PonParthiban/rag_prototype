import { Fragment } from 'react';

function renderInline(text, onCiteClick) {
  // Split inline code (`...`), bold (**...**), and citations ([1])
  const tokenRegex = /(`[^`]+`|\*\*[^*]+\*\*|\[\d+\])/g;
  const parts = text.split(tokenRegex);

  return parts.map((part, idx) => {
    if (!part) return null;

    if (part.startsWith('`') && part.endsWith('`') && part.length >= 2) {
      return (
        <code key={idx} className="inline-code">
          {part.slice(1, -1)}
        </code>
      );
    }

    if (part.startsWith('**') && part.endsWith('**') && part.length >= 4) {
      return <strong key={idx}>{renderInline(part.slice(2, -2), onCiteClick)}</strong>;
    }

    const cite = part.match(/^\[(\d+)\]$/);
    if (cite) {
      const label = Number(cite[1]);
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
    }

    return <Fragment key={idx}>{part}</Fragment>;
  });
}

export function MarkdownAnswer({ text, onCiteClick, streaming }) {
  if (!text) return null;

  const lines = text.replace(/\r\n/g, '\n').split('\n');
  const blocks = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];

    // Fenced code block (supports unclosed fence while streaming)
    if (line.trimStart().startsWith('```')) {
      const codeLines = [];
      i += 1;
      while (i < lines.length && !lines[i].trimStart().startsWith('```')) {
        codeLines.push(lines[i]);
        i += 1;
      }
      if (i < lines.length) i += 1;
      blocks.push(
        <pre key={blocks.length} className="md-code-block">
          <code>{codeLines.join('\n')}</code>
        </pre>
      );
      continue;
    }

    if (!line.trim()) {
      i += 1;
      continue;
    }

    // Heading
    const headingMatch = line.match(/^(#{1,3})\s+(.+)$/);
    if (headingMatch) {
      const level = headingMatch[1].length;
      const Tag = level === 1 ? 'h3' : level === 2 ? 'h4' : 'h5';
      blocks.push(
        <Tag key={blocks.length} className="md-heading">
          {renderInline(headingMatch[2], onCiteClick)}
        </Tag>
      );
      i += 1;
      continue;
    }

    // Unordered list
    if (/^\s*[-*]\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*[-*]\s+/, ''));
        i += 1;
      }
      blocks.push(
        <ul key={blocks.length} className="md-list">
          {items.map((item, idx) => (
            <li key={idx}>{renderInline(item, onCiteClick)}</li>
          ))}
        </ul>
      );
      continue;
    }

    // Ordered list
    if (/^\s*\d+\.\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*\d+\.\s+/, ''));
        i += 1;
      }
      blocks.push(
        <ol key={blocks.length} className="md-list">
          {items.map((item, idx) => (
            <li key={idx}>{renderInline(item, onCiteClick)}</li>
          ))}
        </ol>
      );
      continue;
    }

    // Paragraph (collect consecutive non-special lines)
    const paraLines = [];
    while (
      i < lines.length &&
      lines[i].trim() !== '' &&
      !lines[i].trimStart().startsWith('```') &&
      !/^#{1,3}\s+/.test(lines[i]) &&
      !/^\s*[-*]\s+/.test(lines[i]) &&
      !/^\s*\d+\.\s+/.test(lines[i])
    ) {
      paraLines.push(lines[i]);
      i += 1;
    }
    blocks.push(
      <p key={blocks.length} className="md-para">
        {renderInline(paraLines.join(' '), onCiteClick)}
      </p>
    );
  }

  return (
    <div className="md-root">
      {blocks}
      {streaming && <span className="cursor" aria-hidden="true" />}
    </div>
  );
}
