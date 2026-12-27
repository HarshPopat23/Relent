/** One line that always says the truth: what was checked, what was not, and what went wrong. */
export default function MeaningStatus({ checked, waiting, model, note, progress, onCheck }) {
  const places = (count) => `${count} ${count === 1 ? 'place' : 'places'}`;
  return (
    <div className="meaning-status" aria-live="polite">
      <p className="hint">
        {progress
          ? progress
          : waiting > 0
            ? `${places(waiting)} not checked for the meaning yet.`
            : checked > 0
              ? `Meaning checked in ${places(checked)} by ${model}.`
              : ''}
      </p>
      {note && !progress && <p className="hint" role="status">{note}</p>}
      {waiting > 0 && !progress && (
        <button type="button" className="button quiet tl-btn" onClick={onCheck}>Check now</button>
      )}
    </div>
  );
}
