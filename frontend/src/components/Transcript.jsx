import { useDeferredValue, useState } from 'react';
import { clock } from '../time';

export default function Transcript({ segments, seen = [], heardSet, onSeek, onEditLines, canEdit }) {
  const [search, setSearch] = useState('');
  const [anchor, setAnchor] = useState(null);
  const [selected, setSelected] = useState([]);
  const term = useDeferredValue(search).trim().toLowerCase();
  const indexed = segments.map((line, index) => ({ ...line, index }));
  const shown = term
    ? indexed.filter((line) => line.text.toLowerCase().includes(term))
    : indexed;
  const pictureHits = term
    ? seen.filter(
        (shot) =>
          (shot.description || '').toLowerCase().includes(term) ||
          (shot.screen_text || '').toLowerCase().includes(term),
      )
    : [];

  const selectRange = (from, to) => {
    const low = Math.min(from, to);
    const high = Math.max(from, to);
    const list = [];
    for (let i = low; i <= high; i++) list.push(i);
    setSelected(list);
  };

  const handleClick = (event, index, start) => {
    if (event.shiftKey && anchor !== null) {
      selectRange(anchor, index);
    } else {
      setAnchor(index);
      setSelected([index]);
      onSeek(start);
    }
  };

  const handleKeyDown = (event, index) => {
    if (!event.shiftKey) return;
    if (event.key === 'ArrowDown' && index + 1 < segments.length) {
      event.preventDefault();
      const base = anchor === null ? index : anchor;
      if (anchor === null) setAnchor(index);
      selectRange(base, index + 1);
    } else if (event.key === 'ArrowUp' && index > 0) {
      event.preventDefault();
      const base = anchor === null ? index : anchor;
      if (anchor === null) setAnchor(index);
      selectRange(base, index - 1);
    }
  };

  // One name for all lines says nothing.
  const severalPeople = new Set(segments.map((line) => line.speaker).filter((who) => who != null)).size > 1;
  const newSpeaker = (line) =>
    severalPeople && line.speaker != null && line.speaker !== segments.slice(0, line.index).findLast((l) => l.speaker != null)?.speaker;

  const hasSelection = selected.length > 0;
  const first = hasSelection ? Math.min(...selected) : 0;
  const last = hasSelection ? Math.max(...selected) : 0;
  const anyHeard = hasSelection && selected.some((i) => heardSet.has(i));
  const anyCut = hasSelection && selected.some((i) => !heardSet.has(i));

  const runAction = (action) => {
    onEditLines({ action, first, last });
    setSelected([]);
  };

  return (
    <section className="panel transcript" aria-label="Transcript">
      <div className="panel-top">
        <h2>Transcript</h2>
        <input type="search" aria-label="Search the transcript" placeholder="Search" value={search} onChange={(event) => setSearch(event.target.value)} />
      </div>
      {canEdit && hasSelection && (
        <div className="transcript-bar" role="toolbar" aria-label="Edit selected lines">
          <span className="hint">{selected.length === 1 ? `Line ${first + 1}` : `Lines ${first + 1}–${last + 1}`}</span>
          {anyHeard && <button type="button" className="button quiet tl-btn" onClick={() => runAction('remove')}>Cut</button>}
          {anyCut && <button type="button" className="button quiet tl-btn" onClick={() => runAction('add')}>Bring back</button>}
        </div>
      )}
      <ol>
        {shown.map((line) => {
          const isHeard = !heardSet || heardSet.has(line.index);
          const isSelected = selected.includes(line.index);
          return (
            <li key={`${line.start}-${line.index}`}>
              <button
                type="button"
                className={`${isHeard ? 'kept' : 'cut'}${isSelected ? ' is-selected' : ''}`}
                aria-pressed={isSelected}
                onClick={(event) => handleClick(event, line.index, line.start)}
                onKeyDown={(event) => handleKeyDown(event, line.index)}
              >
                <time>{clock(line.start)}</time>
                <span>
                  {newSpeaker(line) && <span className="speaker">Speaker {line.speaker + 1}</span>}
                  {line.text}
                  {!isHeard && <span className="hidden"> Cut</span>}
                </span>
                {isHeard && <b>Kept</b>}
              </button>
            </li>
          );
        })}
      </ol>
      {pictureHits.length > 0 && (
        <ol className="picture-hits" aria-label="Picture matches">
          {pictureHits.map((shot, idx) => (
            <li key={`pic-${idx}`}>
              <button type="button" onClick={() => onSeek(shot.start)}>
                <time>{clock(shot.start)}</time>
                <span>Picture: {shot.description || shot.screen_text}</span>
              </button>
            </li>
          ))}
        </ol>
      )}
      {!shown.length && !pictureHits.length && <p className="empty">{term ? `No line contains “${search.trim()}”.` : 'No speech was found.'}</p>}
    </section>
  );
}
