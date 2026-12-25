import { useDeferredValue, useState } from 'react';
import { clock } from '../time';

export default function Transcript({ segments, keptStarts, onSeek }) {
  const [search, setSearch] = useState('');
  const term = useDeferredValue(search).trim().toLowerCase();
  const shown = term ? segments.filter((line) => line.text.toLowerCase().includes(term)) : segments;
  return (
    <section className="panel transcript" aria-label="Transcript">
      <div className="panel-top">
        <h2>Transcript</h2>
        <input type="search" aria-label="Search the transcript" placeholder="Search" value={search} onChange={(event) => setSearch(event.target.value)} />
      </div>
      <ol>
        {shown.map((line) => (
          <li key={line.start}>
            <button type="button" className={keptStarts.has(line.start) ? 'kept' : undefined} onClick={() => onSeek(line.start)}>
              <time>{clock(line.start)}</time>
              <span>{line.text}</span>
              {keptStarts.has(line.start) && <b>Kept</b>}
            </button>
          </li>
        ))}
      </ol>
      {!shown.length && <p className="empty">{term ? `No line contains “${search.trim()}”.` : 'No speech was found.'}</p>}
    </section>
  );
}
