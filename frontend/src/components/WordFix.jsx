import { useEffect, useRef, useState } from 'react';
import { otherPlaces, partsOf, wordsOf } from '../words';

/** The words of one line as buttons. Click a wrong one, write the right one, and save. */
export default function WordFix({ segments, line, onSave, onClose }) {
  const words = wordsOf(segments[line]);
  const [place, setPlace] = useState(null);
  const [text, setText] = useState('');
  const [everywhere, setEverywhere] = useState(true);
  const [error, setError] = useState('');
  const [saving, setSaving] = useState(false);
  const field = useRef(null);
  const first = useRef(null);
  const others = place === null ? 0 : otherPlaces(segments, line, place);

  useEffect(() => { first.current?.focus(); }, []);
  useEffect(() => {
    if (place === null) return;
    field.current?.select();
    // A long line has many words, and the field is under them.
    field.current?.form?.scrollIntoView({ block: 'nearest' });
  }, [place]);

  const choose = (index) => {
    setPlace(index);
    setText(partsOf(words[index])[1]);
    setError('');
  };
  const save = async (event) => {
    event.preventDefault();
    if (saving) return;
    setSaving(true);
    setError('');
    try {
      await onSave({ line, word: place, was: words[place], text, everywhere: others > 0 && everywhere });
    } catch (problem) {
      setError(problem.message);
      setSaving(false);
    }
  };
  const unchanged = place !== null && text.trim() === partsOf(words[place])[1];

  return (
    <div
      className="word-fix"
      role="group"
      aria-label="Correct a word"
      onKeyDown={(event) => {
        if (event.key === 'Escape') onClose();
      }}
    >
      <p className="hint">Click the wrong word.</p>
      <div className="word-fix-words">
        {words.map((word, index) => (
          <button
            key={`${index}-${word}`}
            ref={index === 0 ? first : undefined}
            type="button"
            aria-pressed={place === index}
            onClick={() => choose(index)}
          >
            {word}
          </button>
        ))}
      </div>
      {place !== null && (
        <form onSubmit={save}>
          <label>
            Right word
            <input ref={field} type="text" value={text} maxLength={60} autoComplete="off" onChange={(event) => setText(event.target.value)} />
          </label>
          {others > 0 && (
            <label className="word-fix-all">
              <input type="checkbox" checked={everywhere} onChange={(event) => setEverywhere(event.target.checked)} />
              {others === 1 ? 'Also in 1 other place' : `Also in ${others} other places`}
            </label>
          )}
          {error && <p className="problem" role="alert">{error}</p>}
          <div className="word-fix-end">
            <button type="submit" className="button" disabled={saving || unchanged || !text.trim()}>{saving ? 'Saving' : 'Save'}</button>
            <button type="button" className="button quiet" onClick={onClose}>Close</button>
          </div>
        </form>
      )}
      {place === null && (
        <div className="word-fix-end">
          <button type="button" className="button quiet" onClick={onClose}>Close</button>
        </div>
      )}
    </div>
  );
}
