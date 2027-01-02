import { useEffect, useRef, useState } from 'react';
import { askColors, hasColor } from '../color';

// The ids are the same as COLOR_LOOKS in core/timeline.py.
const LOOKS = [
  { id: 'clean', name: 'Clean', about: 'Natural. Only repairs what is wrong.' },
  { id: 'warm', name: 'Warm', about: 'Soft and friendly. Podcasts, vlogs.' },
  { id: 'cinema', name: 'Cinema', about: 'Blue-green shadows, warm skin. Like a film.' },
  { id: 'bright', name: 'Bright', about: 'Light and fresh. Reels, teaching.' },
  { id: 'moody', name: 'Moody', about: 'Dark and strong. Motivation.' },
  { id: 'mono', name: 'Black and white', about: 'Classic. Emotional stories.' },
];
const START = { strength: 75, warmth: 0, light: 0 };

function Slider({ label, value, onChange, min, max, left, right, disabled }) {
  return (
    <label className="color-slider">
      <span>{label}</span>
      <small>{left}</small>
      <input type="range" min={min} max={max} step="5" value={value} disabled={disabled} onChange={(event) => onChange(Number(event.target.value))} />
      <small>{right}</small>
      <output>{min < 0 && value > 0 ? `+${value}` : value}{min < 0 ? '' : '%'}</output>
    </label>
  );
}

const MATCHED = 'matched to the other cameras';

/** What Relent found in the cameras of this edit, in simple words. */
function found(cameras) {
  const reasons = [...new Set(cameras.flatMap((one) => one.why))].filter((why) => why !== MATCHED);
  const wrong = cameras.filter((one) => one.why.some((why) => why !== MATCHED)).length;
  const matched = cameras.some((one) => one.why.includes(MATCHED)) ? ' Skin looks the same in all cameras.' : '';
  if (!wrong) return `${cameras.length === 1 ? 'The picture is' : `All ${cameras.length} cameras are`} good already, so there is nothing to repair.${matched}`;
  const many = cameras.length === 1 ? 'this' : `${wrong} of ${cameras.length} cameras`;
  return `Relent also repairs ${many}: ${reasons.join(', ')}.${matched}`;
}

/** Opened by /color: the user's own video in every look. */
export default function ColorDialog({ projectId, timeline, at, onApply, onClose }) {
  const dialog = useRef(null);
  const [look, setLook] = useState(timeline.color?.look || 'cinema');
  const [settings, setSettings] = useState(() => {
    const { strength, warmth, light } = timeline.color || START;
    return { strength: timeline.color?.look === 'clean' ? START.strength : strength, warmth, light };
  });
  const [where, setWhere] = useState('all');
  const [options, setOptions] = useState(null);
  const [before, setBefore] = useState(false);
  const [stage, setStage] = useState('');
  const [error, setError] = useState('');
  const [saving, setSaving] = useState(false);
  const place = useRef(at);

  useEffect(() => {
    const element = dialog.current;
    if (!element.open) element.showModal();
  }, []);

  useEffect(() => {
    let stopped = false;
    // Wait until the slider stands still.
    const timer = setTimeout(async () => {
      setError('');
      try {
        const answer = await askColors(projectId, 'color-options', { at: place.current, ...settings }, () => !stopped, (job) => {
          setStage(job.status === 'waiting' ? 'Waiting for the current job' : job.stage || 'Looking at the colors');
        });
        if (stopped) return;
        if (!answer?.looks?.length) throw new Error('Relent could not read the colors of this video.');
        setOptions(answer);
      } catch (problem) {
        if (!stopped) setError(problem.message);
      } finally {
        if (!stopped) setStage('');
      }
    }, options ? 180 : 0);
    return () => {
      stopped = true;
      clearTimeout(timer);
    };
    // "options" only decides how long to wait.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [projectId, settings]);

  const save = async (change, label) => {
    setSaving(true);
    await onApply(change, label);
    onClose();
  };
  const change = (name) => (value) => setSettings((old) => ({ ...old, [name]: value }));
  const pictures = Object.fromEntries((options?.looks || []).map((one) => [one.look, one]));
  const chosen = LOOKS.find((item) => item.id === look);
  const piece = where === 'piece' && options ? { clip: options.clip } : {};
  const number = timeline.clips.findIndex((clip) => clip.id === options?.clip) + 1;
  return (
    <dialog
      ref={dialog}
      className="export-dialog caption-dialog color-dialog"
      aria-labelledby="color-title"
      onCancel={(event) => {
        event.preventDefault();
        onClose();
      }}
    >
      <div className="export-body">
        <h2 id="color-title">Color</h2>
        <div className="color-stage">
          {options && <img src={before ? options.before : pictures[look].picture} alt={before ? 'Your video before' : `Your video in the look ${chosen.name}`} />}
          {options && (
            <button
              type="button"
              className="button quiet tl-btn"
              aria-pressed={before}
              onClick={() => setBefore(!before)}
            >
              {before ? 'Show the new color' : 'Show before'}
            </button>
          )}
          {!options && !error && <p className="hint">{stage || 'Looking at your video'}. The first time in a video can take a minute.</p>}
        </div>
        <div className="caption-cards color-cards" role="radiogroup" aria-labelledby="color-title">
          {LOOKS.map((item) => (
            <label key={item.id} className="caption-card">
              <input type="radio" name="color-look" checked={look === item.id} onChange={() => { setLook(item.id); setBefore(false); }} />
              <span className="color-sample" aria-hidden="true">{pictures[item.id] && <img src={pictures[item.id].picture} alt="" />}</span>
              <span className="caption-name">
                {item.name}
                {timeline.color?.look === item.id && <span className="review-tag">In use</span>}
              </span>
              <span className="hint">{item.about}</span>
            </label>
          ))}
        </div>
        <div className="color-sliders">
          <Slider label="Strength" value={look === 'clean' ? 100 : settings.strength} min={0} max={100} left="soft" right="strong" disabled={look === 'clean'} onChange={change('strength')} />
          <Slider label="Warmth" value={settings.warmth} min={-50} max={50} left="cooler" right="warmer" disabled={look === 'mono'} onChange={change('warmth')} />
          <Slider label="Light" value={settings.light} min={-50} max={50} left="darker" right="lighter" onChange={change('light')} />
        </div>
        {timeline.clips.length > 1 && (
          <fieldset className="caption-colors">
            <legend>Where</legend>
            <label><input type="radio" name="color-where" checked={where === 'all'} onChange={() => setWhere('all')} />Whole video</label>
            <label><input type="radio" name="color-where" checked={where === 'piece'} onChange={() => setWhere('piece')} />Only piece {number || ''} (where the playhead is)</label>
          </fieldset>
        )}
        <div aria-live="polite">
          {options && <p className="hint">{found(options.cameras)}{pictures[look]?.softer ? ` ${chosen.name} is a little softer here, so that skin and details stay natural.` : ''} Captions keep their own colors.</p>}
          {error && <p className="problem" role="alert">{error}</p>}
        </div>
        <div className="review-footer">
          <button type="button" className="button" disabled={saving || !options} onClick={() => save({ look, ...settings, ...(look === 'clean' ? { strength: 100 } : {}), ...(look === 'mono' ? { warmth: 0 } : {}), ...piece }, chosen.name)}>
            {where === 'piece' ? `Use on piece ${number || ''}` : 'Use on the whole video'}
          </button>
          {hasColor(timeline) && (
            <button type="button" className="button quiet" disabled={saving || !options} onClick={() => save({ look: null, ...piece }, '')}>
              {where === 'piece' ? 'No color on this piece' : 'Turn the color off'}
            </button>
          )}
          <button type="button" className="button quiet" onClick={onClose}>Close</button>
        </div>
      </div>
    </dialog>
  );
}
