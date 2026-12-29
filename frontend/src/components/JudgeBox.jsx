import CopyPaste from './CopyPaste';

/** The user asks Claude in a chat to judge the cuts: copy the words, then paste the answer. */
export default function JudgeBox({ places, judged, found = [], busy, onSheet, onAnswer, onRepair }) {
  if (!places) return null;
  const toRepair = found.filter((item) => !item.fine && (item.bring_back.length > 0 || item.cut_too.length > 0));
  const openCount = found.filter((item) => !item.fine).length;

  const copy = async () => {
    const made = await onSheet();
    return { text: made.text, note: `Copied ${made.places} ${made.places === 1 ? 'place' : 'places'}.` };
  };

  return (
    <div className="judge-box">
      <p className="hint">
        {judged > 0 ? `Judged by Claude: ${judged} of ${places} ${places === 1 ? 'place' : 'places'}.` : 'Claude can judge these cuts in a chat. Relent sends nothing by itself.'}
      </p>
      {judged >= places && openCount === 0 && (
        <p className="judge-done" role="status">Every cut is judged, and nothing is open.</p>
      )}
      {judged > 0 && judged < places && (
        <p className="hint">{places - judged === 1 ? '1 new place has' : `${places - judged} new places have`} no answer yet. Copy again to check {places - judged === 1 ? 'it' : 'them'}.</p>
      )}
      {toRepair.length > 1 && (
        <button type="button" className="button tl-btn" disabled={busy} onClick={() => onRepair()}>
          Repair all {toRepair.length} places
        </button>
      )}
      <CopyPaste
        copyLabel={judged >= places ? 'Copy again for Claude' : 'Copy for Claude'}
        placeholder={'Paste the answer of Claude here. It starts with {"places":'}
        busy={busy}
        onSheet={copy}
        onAnswer={onAnswer}
      />
    </div>
  );
}
