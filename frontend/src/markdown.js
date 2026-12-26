/** The small part of Markdown that AI models use in notes. It returns data, never HTML. */

export function inlineParts(text) {
  return String(text)
    .split(/(\*\*[^*]+\*\*)/)
    .filter(Boolean)
    .map((part) =>
      /^\*\*[^*]+\*\*$/.test(part) ? { bold: true, text: part.slice(2, -2) } : { bold: false, text: part },
    );
}

export function blocks(text) {
  const found = [];
  for (const raw of String(text ?? '').split(/\r?\n/)) {
    const line = raw.trim();
    const last = found[found.length - 1];
    const heading = /^#{1,6}\s+(.*?)\s*#*$/.exec(line);
    const item = /^(?:[*+\-\u2022]|(\d{1,3})[.)])\s+(.*)$/.exec(line);
    if (!line || /^(?:-{3,}|\*{3,})$/.test(line)) {
      found.push({ type: 'space' });
    } else if (heading) {
      found.push({ type: 'heading', text: heading[1].replaceAll('**', '') });
    } else if (item) {
      const type = item[1] ? 'numbers' : 'bullets';
      if (last?.type === type) last.items.push(item[2]);
      else found.push({ type, start: item[1] ? Number(item[1]) : undefined, items: [item[2]] });
    } else if (last?.type === 'text') {
      last.text += `\n${line}`;
    } else {
      found.push({ type: 'text', text: line });
    }
  }
  return found.filter((block) => block.type !== 'space');
}
