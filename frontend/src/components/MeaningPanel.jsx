import { AlertTriangle, Play } from 'lucide-react';
import { leftoverText } from '../leftovers';
import CutTour from './CutTour';
import JudgeBox from './JudgeBox';
import JudgeFinding from './JudgeFinding';
import MeaningStatus from './MeaningStatus';

/** What the meaning check says about the edit as it is now, also after changes by hand. */
export default function MeaningPanel({
  state, segments, busy, progress, note, blocked,
  onCheck, onKeepLine, onCutLine, onListen, onFine, onAnyway, tour,
  onKeepLines, onCutLines, onSheet, onAnswer, onRepair,
}) {
  if (!state) return null;
  const found = state.found || [];
  const leftovers = state.leftovers || [];
  const judge = state.judge || { places: 0, judged: 0, found: [] };
  const all = [...judge.found, ...found, ...leftovers, ...(state.words || [])];
  const open = all.filter((item) => !item.fine);
  const fine = all.length - open.length;
  if (!open.length && !fine && !state.checked && !state.waiting && !tour?.cuts.length) return null;

  const listen = (line) => {
    const words = segments[line];
    if (words) onListen(Math.max(0, words.start - 6), words.end + 6);
  };

  return (
    <section className="meaning-panel" aria-label="Meaning check">
      <h3>Meaning check</h3>
      {blocked && open.length > 0 && (
        <div className="problem review-stale" role="alert">
          <p>The video is not made yet. Look at these places first.</p>
          <button type="button" className="button quiet tl-btn" disabled={busy} onClick={onAnyway}>
            Make the video anyway
          </button>
        </div>
      )}
      {state.on && (
        <MeaningStatus
          checked={state.checked}
          waiting={state.waiting}
          model={state.model}
          note={note}
          progress={progress}
          onCheck={onCheck}
        />
      )}
      {state.on && !open.length && !state.waiting && state.checked > 0 && (
        <p className="hint">No warning. The check still misses many changed meanings, so listen to every cut before you post.</p>
      )}
      {tour && <CutTour {...tour} segments={segments} />}
      {tour && (
        <JudgeBox places={judge.places} judged={judge.judged} found={judge.found} busy={busy} onSheet={onSheet} onAnswer={onAnswer} onRepair={onRepair} />
      )}
      {open.map((item) => {
        if (item.bring_back) {
          return (
            <JudgeFinding
              key={item.key}
              item={item}
              segments={segments}
              busy={busy}
              onKeepLines={onKeepLines}
              onCutLines={onCutLines}
              onListen={listen}
              onFine={onFine}
            />
          );
        }
        const isLeftover = Boolean(item.why);
        const isWord = !isLeftover && Boolean(item.text);
        const missing = item.why === 'no end' ? item.line + 1 : item.line - 1;
        return (
          <div key={item.key} className="review-warning">
            <AlertTriangle size={16} aria-hidden="true" />
            <div>
              {isLeftover ? (
                <p><strong>{leftoverText(item)}</strong> “{item.text}”</p>
              ) : isWord ? (
                <p>{item.text}</p>
              ) : (
                <>
                  <p><strong>This may change the meaning.</strong> A listener may think: “{item.believes}”</p>
                  <p>Cut sentence: “{segments[item.line]?.text}”</p>
                </>
              )}
              <div className="review-card-actions">
                {isLeftover && (
                  <button type="button" className="button quiet tl-btn" disabled={busy} onClick={() => onCutLine(item.line)}>
                    Cut this sentence too
                  </button>
                )}
                <button
                  type="button"
                  className="button quiet tl-btn"
                  disabled={busy}
                  onClick={() => onKeepLine(isLeftover ? missing : item.line)}
                >
                  {isLeftover ? 'Bring the missing part back' : 'Bring this sentence back'}
                </button>
                <button type="button" className="button quiet tl-btn" onClick={() => listen(item.line)}>
                  <Play size={14} aria-hidden="true" /> Listen
                </button>
                <button type="button" className="button quiet tl-btn" disabled={busy} onClick={() => onFine(item.key, true)}>
                  It is fine
                </button>
              </div>
            </div>
          </div>
        );
      })}
      {fine > 0 && (
        <p className="hint">
          You said that {fine} {fine === 1 ? 'place is' : 'places are'} fine.{' '}
          <button
            type="button"
            className="link-btn"
            onClick={() => all.filter((item) => item.fine).forEach((item) => onFine(item.key, false))}
          >
            Show again
          </button>
        </p>
      )}
    </section>
  );
}
