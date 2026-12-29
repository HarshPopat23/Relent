import { useEffect, useRef, useState } from 'react';
import { AlertTriangle, Play } from 'lucide-react';
import { clock } from '../time';
import { framesToSeconds, opRange } from '../timelineMath';
import { leftoverText } from '../leftovers';
import ClipSign from './ClipSign';
import JudgeBox from './JudgeBox';
import JudgeFinding from './JudgeFinding';
import MeaningStatus from './MeaningStatus';
import VersionPicker from './VersionPicker';

function sentenceRange(change, segments, kept) {
  const isRemoval = change.op?.type === 'remove' || ((change.removed?.length ?? 0) > 0 && !(change.added?.length ?? 0));
  const ids = isRemoval ? (change.removed || []) : (change.added || []);
  if (!ids.length) return { isRemoval, before: null, first: null, last: null, after: null, all: [] };
  const firstIdx = Math.min(...ids);
  const lastIdx = Math.max(...ids);
  return {
    isRemoval,
    before: firstIdx > 0 ? segments[firstIdx - 1]?.text : null,
    beforeKept: kept.has(firstIdx - 1),
    afterKept: kept.has(lastIdx + 1),
    first: segments[firstIdx]?.text ?? null,
    last: lastIdx !== firstIdx ? segments[lastIdx]?.text ?? null : null,
    after: lastIdx + 1 < segments.length ? segments[lastIdx + 1]?.text : null,
    all: ids.map((i) => segments[i]?.text).filter(Boolean),
  };
}

// "Keep" on a cut could mean "keep these words", so every button says what it does to the video.
function choiceWords(change) {
  if (change.op?.type === 'remove') return ['Cut it', 'Do not cut'];
  if (change.op?.type === 'remove_parts') return ['Cut them', 'Do not cut'];
  if (change.op?.type === 'add') return ['Bring it back', 'Leave it out'];
  if (change.op?.type === 'keep_part') return ['Keep', 'Leave out'];
  return ['Do it', 'Do not do it'];
}

// Many small cuts, such as all pauses. The list of places is more useful than the words around them.
function PlaceList({ timeline, parts, onListen }) {
  const shown = parts.slice(0, 8);
  return (
    <div className="review-places">
      <span>Listen to</span>
      {shown.map((part) => {
        const start = framesToSeconds(timeline, part.in);
        return (
          <button
            key={part.in}
            type="button"
            className="link-btn"
            onClick={() => onListen(Math.max(0, start - 2), framesToSeconds(timeline, part.out) + 2)}
          >
            {clock(start)}
          </button>
        );
      })}
      {parts.length > shown.length && <span>and {parts.length - shown.length} more</span>}
    </div>
  );
}

export default function ReviewPanel({
  proposal,
  timeline,
  segments,
  revision,
  seconds,
  busy,
  error,
  onToggle,
  onToggleAll,
  onMoveEdge,
  onListen,
  onPreview,
  onApply,
  onDiscard,
  onAskAgain,
  onChooseVersion,
  onCheckMeaning,
  checking,
  checkNote,
  judging,
}) {
  const [expanded, setExpanded] = useState({});
  const panelRef = useRef(null);
  const cardRefs = useRef([]);

  useEffect(() => {
    panelRef.current?.focus();
  }, [proposal?.id]);

  const changes = proposal.changes || [];
  const keptLines = new Set(changes.filter((c) => c.accepted).flatMap((c) => c.added || []));
  const keptCount = changes.filter((c) => c.accepted).length;
  const isClip = changes.every((c) => c.op?.type === 'keep_part');
  const stale = proposal.revision !== revision;
  const anyWarning = changes.some((c) => ['warnings', 'meaning', 'leftovers'].some((kind) => c[kind]?.length > 0));
  const checked = proposal.meaning;
  const displaySeconds =
    typeof seconds === 'number'
      ? Math.round(seconds)
      : timeline
        ? Math.round(framesToSeconds(timeline, proposal.frames_after || 0))
        : 0;

  const handleCardKey = (event, index, change) => {
    const key = event.key.toLowerCase();
    if (event.key === 'ArrowDown' && index + 1 < changes.length) {
      event.preventDefault();
      cardRefs.current[index + 1]?.focus();
    } else if (event.key === 'ArrowUp' && index > 0) {
      event.preventDefault();
      cardRefs.current[index - 1]?.focus();
    } else if (key === 'k') {
      event.preventDefault();
      onToggle(change.id, true);
    } else if (key === 'x') {
      event.preventDefault();
      onToggle(change.id, false);
    }
  };

  return (
    <section
      ref={panelRef}
      tabIndex={-1}
      className="review-panel"
      aria-label="Review suggestion"
    >
      <div className="review-head">
        <h3>{proposal.title}</h3>
        <p className="hint" aria-live="polite">
          {isClip
            ? `${keptCount} of ${changes.length} passages, ${displaySeconds} seconds`
            : `${keptCount} of ${changes.length} changes chosen, video length ${clock(displaySeconds)}`}
        </p>
        {proposal.reply && (
          <p className="review-reply">
            <span className="review-tag">Relent</span> {proposal.reply}
          </p>
        )}
      </div>
      {(proposal.problems || []).map((problem, idx) => (
        <p key={idx} className="hint" role="status">{problem}</p>
      ))}

      {stale && (
        <div className="problem review-stale" role="alert">
          <p>You changed the edit after this suggestion was made.</p>
          <button type="button" className="button quiet tl-btn" onClick={() => onAskAgain(proposal.title)}>
            Ask again
          </button>
        </div>
      )}

      {isClip && !stale && <ClipSign check={proposal.check} />}

      {isClip && !stale && onChooseVersion && proposal.versions?.length > 1 && (
        <VersionPicker
          versions={proposal.versions}
          chosen={proposal.version}
          segments={segments}
          busy={busy}
          onChoose={onChooseVersion}
          onListen={onListen}
        />
      )}

      {anyWarning && (
        <p className="hint">
          These checks can miss a problem, so listen before you post.
        </p>
      )}
      {checked && (
        <MeaningStatus
          checked={checked.checked}
          waiting={checked.waiting || 0}
          model={checked.model}
          note={checkNote || checked.note}
          progress={checking}
          onCheck={onCheckMeaning}
        />
      )}

      {isClip && !stale && proposal.judge?.places > 0 && (
        <section className="review-judge" aria-label="Judge the cuts">
          <JudgeBox
            places={proposal.judge.places}
            judged={proposal.judge.judged}
            found={proposal.judge.found}
            busy={busy}
            onSheet={judging.onSheet}
            onAnswer={judging.onAnswer}
            onRepair={judging.onRepair}
          />
          {proposal.judge.found.filter((item) => !item.fine).map((item) => (
            <JudgeFinding
              key={item.key}
              item={item}
              segments={segments}
              busy={busy}
              onListen={(line) => segments[line] && onListen(Math.max(0, segments[line].start - 6), segments[line].end + 6)}
              onFine={judging.onFine}
              onRepair={judging.onRepair}
            />
          ))}
        </section>
      )}

      <div className="review-bulk">
        <button type="button" className="button quiet tl-btn" disabled={busy} onClick={() => onToggleAll(true)}>
          {isClip ? 'Keep all' : 'Choose all'}
        </button>
        <button type="button" className="button quiet tl-btn" disabled={busy} onClick={() => onToggleAll(false)}>
          {isClip ? 'Leave out all' : 'Choose none'}
        </button>
      </div>

      <ol className="review-cards">
        {changes.map((change, index) => {
          const lines = sentenceRange(change, segments, keptLines);
          const isOpen = Boolean(expanded[change.id]);
          const places = change.op?.type === 'remove_parts' ? change.op.parts : null;
          const range = opRange(change.op);
          const startSec = range ? framesToSeconds(timeline, range[0]) : 0;
          const endSec = range ? framesToSeconds(timeline, range[1]) : 0;
          // The word check may have found the same sentence. One warning is enough.
          const told = [...(change.meaning || []), ...(change.leftovers || [])]
            .map((finding) => segments[finding.line]?.text?.trim()).filter(Boolean);
          const warnings = (change.warnings || []).filter((text) => !told.some((line) => text.includes(line)));
          return (
            <li
              key={change.id}
              ref={(el) => { cardRefs.current[index] = el; }}
              tabIndex={0}
              className={`review-card${change.accepted ? ' is-kept' : ' is-out'}`}
              onKeyDown={(e) => handleCardKey(e, index, change)}
            >
              <div className="review-card-top">
                <strong>{change.label}</strong>
                {!places && range && <time>{clock(startSec)} – {clock(endSec)}</time>}
              </div>
              {change.reason && <p className="hint">{change.reason}</p>}

              {places && timeline && <PlaceList timeline={timeline} parts={places} onListen={onListen} />}
              {!places && <div className="review-words">
                {lines.before && (
                  <p className="review-context">
                    <span className="review-tag">{lines.isRemoval ? 'Before' : lines.beforeKept ? 'Also kept' : 'Left out'}</span> {lines.before}
                  </p>
                )}
                {lines.isRemoval ? (
                  lines.all.map((text, idx) => <p key={idx} className="review-removed">{text}</p>)
                ) : !isOpen ? (
                  <>
                    {lines.first && <p>{lines.first}</p>}
                    {lines.last && <p>{lines.last}</p>}
                  </>
                ) : (
                  lines.all.map((text, idx) => <p key={idx}>{text}</p>)
                )}
                {lines.after && (
                  <p className="review-context">
                    <span className="review-tag">{lines.isRemoval ? 'After' : lines.afterKept ? 'Also kept' : 'Left out'}</span> {lines.after}
                  </p>
                )}
                {!lines.isRemoval && lines.all.length > 2 && (
                  <button
                    type="button"
                    className="link-btn"
                    onClick={() => setExpanded((prev) => ({ ...prev, [change.id]: !isOpen }))}
                  >
                    {isOpen ? 'Hide full text' : 'Show full text'}
                  </button>
                )}
              </div>}

              {(change.meaning || []).map((finding) => (
                <div key={finding.line} className="review-warning">
                  <AlertTriangle size={16} aria-hidden="true" />
                  <div>
                    <p><strong>This may change the meaning.</strong> A listener may think: “{finding.believes}”</p>
                    <p>Cut sentence: “{segments[finding.line]?.text}”</p>
                    {typeof finding.start === 'number' && (
                      <button
                        type="button"
                        className="button quiet tl-btn"
                        disabled={busy}
                        onClick={() => onMoveEdge(change.id, finding.start, finding.end)}
                      >
                        Keep this sentence too
                      </button>
                    )}
                  </div>
                </div>
              ))}
              {(change.leftovers || []).map((item) => (
                <div key={`${item.line}-${item.why}`} className="review-warning">
                  <AlertTriangle size={16} aria-hidden="true" />
                  <div>
                    <p><strong>{leftoverText(item)}</strong> “{item.text}”</p>
                    {typeof item.start === 'number' && (
                      <button
                        type="button"
                        className="button quiet tl-btn"
                        disabled={busy}
                        onClick={() => onMoveEdge(change.id, item.start, item.end)}
                      >
                        {change.op?.type === 'remove' ? 'Cut this sentence too' : 'Keep the missing part too'}
                      </button>
                    )}
                  </div>
                </div>
              ))}
              {warnings.map((warning, wIdx) => (
                <p key={wIdx} className="review-warning">
                  <AlertTriangle size={16} aria-hidden="true" />
                  <span><strong>Check this:</strong> {warning}</span>
                </p>
              ))}

              {(['remove', 'add', 'keep_part'].includes(change.op?.type) || change.op?.parts?.length === 1) && (
                <div className="review-edges">
                  {[
                    ['Start', [['1 line earlier', -1, 0], ['1 line later', 1, 0]]],
                    ['End', [['1 line earlier', 0, -1], ['1 line later', 0, 1]]],
                  ].map(([edge, moves]) => (
                    <div key={edge} className="review-edge" role="group" aria-label={`${edge} of ${change.label}`}>
                      <span>{edge}</span>
                      {moves.map(([words, start, end]) => (
                        <button
                          key={words}
                          type="button"
                          className="link-btn"
                          disabled={busy}
                          onClick={() => onMoveEdge(change.id, start, end)}
                        >
                          {words}
                        </button>
                      ))}
                    </div>
                  ))}
                </div>
              )}

              <div className="review-card-actions">
                <button
                  type="button"
                  className={`button tl-btn${change.accepted ? '' : ' quiet'}`}
                  aria-pressed={Boolean(change.accepted)}
                  disabled={busy}
                  onClick={() => onToggle(change.id, true)}
                >
                  {choiceWords(change)[0]}
                </button>
                <button
                  type="button"
                  className={`button tl-btn${!change.accepted ? '' : ' quiet'}`}
                  aria-pressed={!change.accepted}
                  disabled={busy}
                  onClick={() => onToggle(change.id, false)}
                >
                  {choiceWords(change)[1]}
                </button>
                {!places && range && (
                  <button
                    type="button"
                    className="button quiet tl-btn"
                    onClick={() => onListen(Math.max(0, startSec - 3), endSec + 3)}
                  >
                    <Play size={14} aria-hidden="true" /> Listen
                  </button>
                )}
              </div>
            </li>
          );
        })}
      </ol>

      {error && <p className="problem" role="alert">{error}</p>}

      <button
        type="button"
        className="button quiet"
        disabled={busy || keptCount === 0}
        onClick={onPreview}
      >
        Play with these choices
      </button>

      <div className="review-footer">
        <button
          type="button"
          className="button"
          disabled={busy || keptCount === 0 || stale}
          onClick={onApply}
        >
          Apply
        </button>
        <button
          type="button"
          className="button quiet"
          disabled={busy}
          onClick={onDiscard}
        >
          Discard
        </button>
      </div>
    </section>
  );
}
