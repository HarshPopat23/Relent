import { useEffect, useRef, useState } from 'react';
import { getJson, postJson } from '../api';

// The ids are the same as ZOOM_KINDS in core/timeline.py. "auto" mixes them.
const CHOICES = [
  { id: 'auto', name: 'Automatic', about: 'Relent picks the important words. With several people, it shows who speaks.' },
  { id: 'punch', name: 'Punch', about: 'Goes in fast on a key word.' },
  { id: 'smooth', name: 'Smooth', about: 'Glides in, stays, glides out.' },
  { id: 'push', name: 'Slow push', about: 'Slowly closer, for a long calm sentence.' },
  { id: 'angle', name: 'Camera angles', about: 'One camera looks like three, on the person who speaks.' },
  { id: 'pull', name: 'Pull back', about: 'Starts close, then opens.' },
];
const STRENGTHS = { soft: 'Soft', normal: 'Normal', strong: 'Strong' };
const OFTEN = { few: 'Few', normal: 'Normal', many: 'Many' };
const ACTIVE = new Set(['waiting', 'running', 'cancelling']);

function Choice({ legend, name, options, value, onChange, disabled }) {
  return (
    <fieldset className="caption-colors" disabled={disabled}>
      <legend>{legend}</legend>
      {Object.entries(options).map(([id, label]) => (
        <label key={id}>
          <input type="radio" name={name} checked={value === id} onChange={() => onChange(id)} />
          {label}
        </label>
      ))}
    </fieldset>
  );
}

/** Opened by /zoom: choose a zoom, how strong and how often. Relent finds the places. */
export default function ZoomDialog({ projectId, timeline, onApply, onClose }) {
  const dialog = useRef(null);
  const run = useRef({ number: 0, job: null });
  const [kind, setKind] = useState('auto');
  const [strength, setStrength] = useState('normal');
  const [often, setOften] = useState('normal');
  const [stage, setStage] = useState('');
  const [error, setError] = useState('');
  const [saving, setSaving] = useState(false);
  const count = timeline?.zooms?.length ?? 0;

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

  const save = async (zooms, label) => {
    setSaving(true);
    await onApply(zooms, label);
    onClose();
  };

  const find = async () => {
    const number = run.current.number + 1;
    run.current = { number, job: null };
    const here = () => run.current.number === number;
    setError('');
    setStage('Starting');
    try {
      const { job_id: id } = await postJson(`/api/projects/${encodeURIComponent(projectId)}/zoom-auto`, { kind, strength, often });
      if (!here()) {
        postJson(`/api/jobs/${encodeURIComponent(id)}/cancel`, {}).catch(() => {});
        return;
      }
      run.current.job = id;
      let job;
      do {
        await new Promise((resolve) => { setTimeout(resolve, 500); });
        if (!here()) return;
        job = await getJson(`/api/jobs/${encodeURIComponent(id)}`);
        if (!here()) return;
        setStage(job.status === 'waiting' ? 'Waiting for the current job' : job.stage || 'Looking at the video');
      } while (ACTIVE.has(job.status));
      run.current.job = null;
      if (job.status !== 'done') throw new Error(job.error || 'Relent found no zooms.');
      const { zooms } = job.result;
      if (!zooms.length) throw new Error('There is no good place for this zoom. It needs a face and some speech. Try “Automatic” or “Many”.');
      await save(zooms, CHOICES.find((item) => item.id === kind).name);
    } catch (problem) {
      if (here()) setError(problem.message);
    } finally {
      if (here()) setStage('');
    }
  };

  const busy = Boolean(stage) || saving;
  return (
    <dialog
      ref={dialog}
      className="export-dialog caption-dialog"
      aria-labelledby="zoom-title"
      onCancel={(event) => {
        event.preventDefault();
        onClose();
      }}
    >
      <div className="export-body">
        <h2 id="zoom-title">Zooms</h2>
        <div className="caption-cards zoom-cards" role="radiogroup" aria-labelledby="zoom-title">
          {CHOICES.map((item) => (
            <label key={item.id} className="caption-card">
              <input type="radio" name="zoom-kind" checked={kind === item.id} disabled={busy} onChange={() => { setKind(item.id); setError(''); }} />
              <span className={`zoom-sample is-${item.id}`} aria-hidden="true"><span><i /><b /></span></span>
              <span className="caption-name">{item.name}</span>
              <span className="hint">{item.about}</span>
            </label>
          ))}
        </div>
        <Choice legend="How strong" name="zoom-strength" options={STRENGTHS} value={strength} onChange={setStrength} disabled={busy} />
        <Choice legend="How often" name="zoom-often" options={OFTEN} value={often} onChange={setOften} disabled={busy} />
        <p className="hint">You can move, change or delete each zoom on the timeline after this. The face always stays in the picture, and captions never change.</p>
        {count > 0 && <p className="hint">New zooms take the place of the {count} that {count === 1 ? 'is' : 'are'} there now. Undo brings them back.</p>}
        <div aria-live="polite">
          {stage && <p className="hint">{stage}. The first time in a video can take a minute.</p>}
          {error && <p className="problem" role="alert">{error}</p>}
        </div>
        <div className="review-footer">
          <button type="button" className="button" disabled={busy} onClick={find}>{stage ? 'Finding the places' : 'Use on the whole video'}</button>
          {count > 0 && <button type="button" className="button quiet" disabled={busy} onClick={() => save([], '')}>Remove all zooms</button>}
          <button type="button" className="button quiet" onClick={onClose}>{stage ? 'Cancel' : 'Close'}</button>
        </div>
      </div>
    </dialog>
  );
}
