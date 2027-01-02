import { useEffect, useRef, useState } from 'react';
import { getJson, postJson } from '../api';
import { clock } from '../time';
import { partsOf } from '../words';

const ACTIVE = new Set(['waiting', 'running', 'cancelling']);
const letters = (word) => partsOf(word.was)[1].toLowerCase();
const nameOf = (word) => `${word.line}-${word.word}-${word.was}`;

/** The words that the user said are right. They stay right after a reload. */
function readRight(projectId) {
  try {
    return new Set(JSON.parse(localStorage.getItem(`relent-right-${projectId}`)) || []);
  } catch {
    return new Set();
  }
}

/** Words of the edit that are in no word list, such as "Morganen". Relent can hear them again. */
export default function WordCheck({ projectId, segments, heardSet, onCorrect, onFix, onSeek }) {
  const [words, setWords] = useState([]);
  const [answers, setAnswers] = useState({});
  const [right, setRight] = useState(() => readRight(projectId));
  const [stage, setStage] = useState('');
  const [error, setError] = useState('');
  const [open, setOpen] = useState(false);
  const alive = useRef(true);
  const url = `/api/projects/${encodeURIComponent(projectId)}/word-check`;

  useEffect(() => {
    alive.current = true;
    return () => { alive.current = false; };
  }, []);
  useEffect(() => {
    let wanted = true;
    getJson(url).then((data) => { if (wanted) setWords(data.words || []); }).catch(() => {});
    return () => { wanted = false; };
    // Another edit or a corrected word has other words.
  }, [url, segments, heardSet]);

  // The same word at several places is one question. The answer counts for all of them.
  const places = Map.groupBy(words.filter((word) => !right.has(letters(word))), letters);
  const left = [...places.values()].map(([first]) => first);
  if (!left.length) return null;

  const keep = (list) => {
    const next = new Set([...right, ...list.map(letters)]);
    setRight(next);
    try {
      localStorage.setItem(`relent-right-${projectId}`, JSON.stringify([...next]));
    } catch { /* Then the words are shown again after a reload. */ }
  };
  const listen = async (second) => {
    setError('');
    setStage('Starting');
    try {
      const asked = second ? left.filter((word) => !answers[nameOf(word)]?.second) : left;
      const { job_id: id } = await postJson(url, { words: asked, second });
      let job;
      do {
        await new Promise((resolve) => { setTimeout(resolve, 700); });
        if (!alive.current) return;
        job = await getJson(`/api/jobs/${encodeURIComponent(id)}`);
        if (!alive.current) return;
        setStage(job.status === 'waiting' ? 'Waiting for the current job' : job.stage || 'Listening again');
      } while (ACTIVE.has(job.status));
      if (job.status !== 'done') throw new Error(job.error || 'Relent could not hear these words.');
      const found = job.result.words;
      setAnswers((old) => ({ ...old, ...Object.fromEntries(found.map((word) => [nameOf(word), { ...word, second }])) }));
      // Another model heard the same: the word is right, for example a rare name.
      if (second) keep(found.filter((word) => word.result === 'same'));
    } catch (problem) {
      if (alive.current) setError(problem.message);
    } finally {
      if (alive.current) setStage('');
    }
  };
  const use = async (list) => {
    setError('');
    const changes = list.flatMap((answer) => places.get(letters(answer)).map(({ line, word, was }) => {
      // Each place keeps its own signs around the word.
      const [before, , after] = partsOf(was);
      return { line, word, was, text: `${before}${partsOf(answer.text)[1]}${after}` };
    }));
    try {
      await onCorrect({ changes });
    } catch (problem) {
      if (alive.current) setError(problem.message);
    }
  };

  const better = left.map((word) => answers[nameOf(word)]).filter((answer) => answer?.text);
  const heard = left.some((word) => answers[nameOf(word)]);
  const unsolved = left.some((word) => !answers[nameOf(word)]?.second);
  return (
    <div className="word-check" role="group" aria-label="Words to check">
      <p>
        {left.length === 1 ? '1 word may be wrong: ' : `${left.length} words may be wrong: `}
        <b>{left.slice(0, 3).map((word) => partsOf(word.was)[1]).join(', ')}</b>{left.length > 3 ? ' ...' : ''}
      </p>
      {!open && <button type="button" className="button quiet tl-btn" onClick={() => setOpen(true)}>Check</button>}
      {open && (
        <>
          <ul>
            {left.map((word) => {
              const answer = answers[nameOf(word)];
              return (
                <li key={nameOf(word)}>
                  <button type="button" className="word-check-place" onClick={() => onSeek(segments[word.line]?.start ?? 0)}>
                    <time>{clock(segments[word.line]?.start ?? 0)}</time> {partsOf(word.was)[1]}{places.get(letters(word)).length > 1 ? ` (${places.get(letters(word)).length} times)` : ''}
                  </button>
                  {answer?.text
                    ? <button type="button" className="button tl-btn" disabled={Boolean(stage)} onClick={() => use([answer])}>Use “{partsOf(answer.text)[1]}”</button>
                    : <button type="button" className="button quiet tl-btn" onClick={() => onFix(word.line)}>Correct it</button>}
                  <button type="button" className="button quiet tl-btn" onClick={() => keep([word])}>It is right</button>
                </li>
              );
            })}
          </ul>
          {stage && <p className="hint" role="status">{stage}</p>}
          {error && <p className="problem" role="alert">{error}</p>}
          {!stage && (
            <div className="word-fix-end">
              {!heard && <button type="button" className="button tl-btn" onClick={() => listen(false)}>Listen again</button>}
              {better.length > 1 && <button type="button" className="button tl-btn" onClick={() => use(better)}>Use all {better.length}</button>}
              {heard && unsolved && <button type="button" className="button quiet tl-btn" onClick={() => listen(true)}>Ask a second model</button>}
              <button type="button" className="button quiet tl-btn" onClick={() => setOpen(false)}>Close</button>
            </div>
          )}
          {heard && unsolved && !stage && <p className="hint">The second model is free and runs on this computer. The first time it downloads about 1 GB.</p>}
        </>
      )}
    </div>
  );
}
