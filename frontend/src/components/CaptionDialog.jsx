import { useEffect, useRef, useState } from 'react';
import { getJson, postJson } from '../api';
import { CAPTION_COLORS, FIRST_COLORS } from '../captionPlan';

// The ids are the same as CAPTION_STYLES in core/timeline.py.
const STYLES = [
  {
    id: 'big_small',
    name: 'Big and small',
    about: 'White words of two sizes, above and below the face. Each word comes when it is said.',
    sample: (
      <>
        <span className="cap-top">you know</span>
        <span className="cap-low"><small>the one</small>question</span>
      </>
    ),
  },
  {
    id: 'spotlight',
    name: 'Spotlight',
    about: 'Short bold lines. The word that is said gets a color.',
    sample: (color) => {
      const [bright, other] = CAPTION_COLORS[color];
      return <span className="cap-spot" style={{ color: other }}>you know the<br />one <span style={{ color: bright }}>question</span></span>;
    },
  },
  {
    id: 'signature',
    name: 'Signature',
    about: 'The word that matters is large and red. A line drawn by hand ends the sentence.',
    sample: (color) => (
      <span className="cap-sign">
        <b>you know</b>
        <em style={{ color: CAPTION_COLORS[color][0] }}>the one</em>
        <strong>question.</strong>
        <svg viewBox="0 0 100 20" aria-hidden="true"><path d="M1 3C40 0 99-2 99 4S18 8 18 13S60 14 74 19" /></svg>
      </span>
    ),
  },
  {
    id: 'magazine',
    name: 'Magazine',
    about: 'Like the title of a magazine: a large yellow word between small capitals.',
    sample: (color) => (
      <span className="cap-mag">
        <b>YOU KNOW THE</b>
        <em style={{ color: CAPTION_COLORS[color][0] }}>one</em>
        <strong>QUESTION</strong>
      </span>
    ),
  },
  {
    id: 'marker',
    name: 'Marker',
    about: 'Written by hand with a thick marker. The word that matters is large and yellow.',
    sample: (color) => (
      <span className="cap-mark">
        <b>you know the one</b>
        <em style={{ color: CAPTION_COLORS[color][0] }}>question</em>
        <svg viewBox="0 0 100 20" aria-hidden="true"><path style={{ stroke: CAPTION_COLORS[color][0] }} d="M1 3C40 0 99-2 99 4S18 8 18 13S60 14 74 19" /></svg>
      </span>
    ),
  },
  {
    id: 'script',
    name: 'Script',
    about: 'Round letters that hold each other, like a sign above a shop.',
    sample: (color) => (
      <span className="cap-script">
        <b>you know the one</b>
        <em style={{ color: CAPTION_COLORS[color][0] }}>question</em>
      </span>
    ),
  },
  {
    id: 'clean',
    name: 'Clean',
    about: 'One line at the bottom, white with a black edge.',
    sample: <span className="cap-clean">You know the one question</span>,
  },
];
const COLOR_NAMES = { yellow: 'Yellow', red: 'Red', green: 'Green', white: 'White' };
const ACTIVE = new Set(['waiting', 'running', 'cancelling']);

/** Opened by /caption: pick a style, see it on five seconds of the video, then use it. */
export default function CaptionDialog({ projectId, timeline, editFrame, onApply, onClose }) {
  const dialog = useRef(null);
  const run = useRef({ number: 0, job: null });
  const now = timeline?.captions ? timeline.caption_style || 'clean' : null;
  const [style, setStyle] = useState(now || STYLES[0].id);
  // A style that the user did not use yet starts with its own color.
  const colorFor = (id) => (id === now && CAPTION_COLORS[timeline?.caption_color] ? timeline.caption_color : FIRST_COLORS[id] || 'yellow');
  const [colors, setColors] = useState({});
  const color = colors[style] || colorFor(style);
  const [stage, setStage] = useState('');
  const [preview, setPreview] = useState(null);
  const [error, setError] = useState('');
  const [saving, setSaving] = useState(false);

  // Forget the preview that is being made, also on the server, so nothing waits for it.
  const stop = () => {
    const { job } = run.current;
    run.current = { number: run.current.number + 1, job: null };
    if (job) postJson(`/api/jobs/${encodeURIComponent(job)}/cancel`, {}).catch(() => {});
    setStage('');
  };

  useEffect(() => {
    const element = dialog.current;
    if (!element.open) element.showModal();
    const state = run;
    return () => {
      const { job } = state.current;
      state.current = { number: state.current.number + 1, job: null };
      if (job) postJson(`/api/jobs/${encodeURIComponent(job)}/cancel`, {}).catch(() => {});
    };
  }, []);

  const choose = (id, nextColor) => {
    stop();
    setStyle(id);
    if (nextColor) setColors((old) => ({ ...old, [id]: nextColor }));
    setPreview(null);
    setError('');
  };

  const show = async () => {
    stop();
    const { number } = run.current;
    const here = () => run.current.number === number;
    setError('');
    setPreview(null);
    setStage('Starting the preview');
    try {
      const { job_id: id } = await postJson(
        `/api/projects/${encodeURIComponent(projectId)}/caption-preview`,
        { style, color, at: Math.max(0, Math.round(editFrame || 0)) },
      );
      if (!here()) {
        postJson(`/api/jobs/${encodeURIComponent(id)}/cancel`, {}).catch(() => {});
        return;
      }
      run.current.job = id;
      let job;
      do {
        await new Promise((resolve) => { setTimeout(resolve, 700); });
        if (!here()) return;
        job = await getJson(`/api/jobs/${encodeURIComponent(id)}`);
        if (!here()) return;
        setStage(job.status === 'waiting' ? 'Waiting for the current job' : job.stage || 'Making the preview');
      } while (ACTIVE.has(job.status));
      run.current.job = null;
      if (job.status !== 'done') throw new Error(job.error || 'The preview was not made.');
      setPreview(job.result.preview_url);
    } catch (problem) {
      if (here()) setError(problem.message);
    } finally {
      if (here()) setStage('');
    }
  };

  const save = async (settings, label) => {
    stop();
    setSaving(true);
    await onApply(settings, label);
    onClose();
  };
  const chosen = STYLES.find((item) => item.id === style);

  return (
    <dialog
      ref={dialog}
      className="export-dialog caption-dialog"
      aria-labelledby="caption-title"
      onCancel={(event) => {
        event.preventDefault();
        onClose();
      }}
    >
      <div className="export-body">
        <h2 id="caption-title">Captions</h2>
        <div className="caption-cards" role="radiogroup" aria-labelledby="caption-title">
          {STYLES.map((item) => (
            <label key={item.id} className="caption-card">
              <input
                type="radio"
                name="caption-style"
                checked={style === item.id}
                onChange={() => choose(item.id)}
              />
              <span className="caption-sample" aria-hidden="true">{typeof item.sample === 'function' ? item.sample(colors[item.id] || colorFor(item.id)) : item.sample}</span>
              <span className="caption-name">
                {item.name}
                {now === item.id && <span className="review-tag">In use</span>}
              </span>
              <span className="hint">{item.about}</span>
            </label>
          ))}
        </div>
        {FIRST_COLORS[style] && (
          <fieldset className="caption-colors">
            <legend>{style === 'spotlight' ? 'Color of the word' : 'Color of the large word'}</legend>
            {Object.entries(COLOR_NAMES).map(([id, name]) => (
              <label key={id}>
                <input type="radio" name="caption-color" checked={color === id} onChange={() => choose(style, id)} />
                <i style={{ background: CAPTION_COLORS[id][0] }} aria-hidden="true" />
                {name}
              </label>
            ))}
          </fieldset>
        )}
        {preview && (
          <video key={preview} className="caption-preview" src={preview} controls autoPlay loop playsInline aria-label={`Preview of ${chosen.name}`} />
        )}
        <div aria-live="polite">
          {stage && <p className="hint">{stage}. This can take up to a minute.</p>}
          {error && <p className="problem" role="alert">{error}</p>}
        </div>
        <div className="review-footer">
          <button type="button" className="button" disabled={saving} onClick={() => save({ captions: true, caption_style: style, ...(FIRST_COLORS[style] ? { caption_color: color } : {}) }, chosen.name)}>
            Use on the whole video
          </button>
          <button type="button" className="button quiet" disabled={Boolean(stage) || saving} onClick={show}>
            {stage ? 'Making the preview' : 'Preview 5 seconds'}
          </button>
          {now && (
            <button type="button" className="button quiet" disabled={saving} onClick={() => save({ captions: false }, '')}>
              Turn off
            </button>
          )}
          <button type="button" className="button quiet" onClick={onClose}>Close</button>
        </div>
      </div>
    </dialog>
  );
}
