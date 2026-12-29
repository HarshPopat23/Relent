import { Play } from 'lucide-react';

/** The same clip with other starts and stops. One click takes another one. */
export default function VersionPicker({ versions, chosen, segments, busy, onChoose, onListen }) {
  return (
    <section className="clip-versions" aria-label="Versions of this clip">
      <p className="hint">{versions.length} versions. Pick the one that starts and ends best.</p>
      {versions.map((version, index) => {
        const first = segments[version.lines[0]];
        const last = segments[version.lines[version.lines.length - 1]];
        if (!first || !last) return null;
        const here = index === chosen;
        return (
          <article key={index} className={`clip-version${here ? ' is-kept' : ''}`}>
            <strong>Version {index + 1}, {Math.round(version.seconds)} seconds</strong>
            <p><span className="review-tag">Starts</span> {first.text}</p>
            <p><span className="review-tag">Ends</span> {last.text}</p>
            <div className="review-card-actions">
              <button type="button" className={`button tl-btn${here ? '' : ' quiet'}`} aria-pressed={here} disabled={busy || here} onClick={() => onChoose(index)}>
                {here ? 'Chosen' : `Use version ${index + 1}`}
              </button>
              <button type="button" className="button quiet tl-btn" aria-label={`Listen to version ${index + 1}`} onClick={() => onListen(first.start, last.end)}>
                <Play size={14} aria-hidden="true" /> Listen
              </button>
            </div>
          </article>
        );
      })}
    </section>
  );
}
