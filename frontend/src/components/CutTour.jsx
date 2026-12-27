import { Play, Square } from 'lucide-react';
import { framesToSeconds } from '../timelineMath';

/** Plays a few seconds around every cut. Only a person can be sure that the meaning is right. */
export default function CutTour({ cuts, at, playing, timeline, segments, onPlay, onStop }) {
  if (!cuts.length) return null;
  if (at === null) {
    return (
      <button type="button" className="button quiet tl-btn" onClick={() => onPlay(0)}>
        <Play size={14} aria-hidden="true" /> Listen to every cut ({cuts.length})
      </button>
    );
  }
  const cut = cuts[Math.min(at, cuts.length - 1)];
  const from = framesToSeconds(timeline, cut.from);
  const to = framesToSeconds(timeline, cut.to);
  const missing = segments
    .filter((line) => (line.start + line.end) / 2 > from && (line.start + line.end) / 2 < to)
    .map((line) => line.text.trim())
    .join(' ');
  return (
    <div className="cut-tour" role="group" aria-label="Listen to every cut">
      <p aria-live="polite"><strong>Cut {at + 1} of {cuts.length}</strong>{playing ? ', playing' : ''}</p>
      {missing && <p className="hint">Not heard: “{missing.length > 260 ? `${missing.slice(0, 260)}…` : missing}”</p>}
      {to < from && <p className="hint">The order changes here.</p>}
      <p className="hint">Would the speaker agree with what you hear now?</p>
      <div className="review-card-actions">
        <button type="button" className="button quiet tl-btn" onClick={() => onPlay(at)}>
          <Play size={14} aria-hidden="true" /> Again
        </button>
        {at + 1 < cuts.length && (
          <button type="button" className="button quiet tl-btn" onClick={() => onPlay(at + 1)}>Next cut</button>
        )}
        <button type="button" className="button quiet tl-btn" onClick={onStop}>
          <Square size={12} aria-hidden="true" /> {at + 1 < cuts.length ? 'Stop' : 'Done'}
        </button>
      </div>
    </div>
  );
}
