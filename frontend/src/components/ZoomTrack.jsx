import { useEffect, useRef, useState } from 'react';
import { clock } from '../time';
import { framesToSeconds, parseRate, totalFrames } from '../timelineMath';
import { BIGGEST_ZOOM, SMALLEST_ZOOM, WHO, ZOOM_KINDS, dragZoom, whoOf, zoomBlocks } from '../zoom';

const percent = (size) => `${Math.round(size * 100)}%`;

/** The zooms of the edit as blocks: drag one to move it, drag an edge to change its length. */
export function ZoomTrack({ timeline, chosen, onChoose, onEdit, onSeekEdit, busy }) {
  const [drag, setDrag] = useState(null); // { zoom, edge, x, width, now }
  const total = totalFrames(timeline);
  const shown = drag?.now
    ? { ...timeline, zooms: timeline.zooms.map((one) => (one.id === drag.zoom.id ? { ...one, ...drag.now } : one)) }
    : timeline;

  const start = (event, zoom, edge) => {
    event.stopPropagation();
    if (event.button !== 0) return;
    onChoose(zoom.id);
    if (busy) return;
    event.currentTarget.setPointerCapture?.(event.pointerId);
    setDrag({ zoom, edge, x: event.clientX, width: event.currentTarget.closest('.zoom-track').clientWidth, now: null });
  };
  const move = (event) => {
    if (!drag) return;
    const frames = ((event.clientX - drag.x) / drag.width) * total;
    // A click is never exactly still.
    if (!drag.now && Math.abs(event.clientX - drag.x) < 3) return;
    setDrag({ ...drag, now: dragZoom(timeline, drag.zoom, drag.edge, frames) });
  };
  const end = async () => {
    if (!drag) return;
    const { zoom, now } = drag;
    if (now && (now.in !== zoom.in || now.out !== zoom.out)) await onEdit({ type: 'zoom_edit', zoom: zoom.id, ...now });
    setDrag(null);
  };
  const key = (event, zoom) => {
    const way = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
    if (event.key === 'Escape') setDrag(null);
    else if (event.key === 'Delete' || event.key === 'Backspace') onEdit({ type: 'zoom_remove', zoom: zoom.id });
    else if (way) {
      const now = dragZoom(timeline, zoom, event.shiftKey ? 'out' : 'all', way * Math.round(parseRate(timeline.rate).fps / 10));
      if (now.in !== zoom.in || now.out !== zoom.out) onEdit({ type: 'zoom_edit', zoom: zoom.id, ...now });
    } else return;
    // The same keys move the playhead or delete a whole piece when they reach the page.
    event.preventDefault();
    event.stopPropagation();
  };

  return (
    <div className="zoom-track" role="group" aria-label="Zooms">
      {zoomBlocks(shown).map((block) => {
        const { name } = ZOOM_KINDS[block.zoom.kind];
        return (
          <div
            key={block.key}
            role="button"
            tabIndex={0}
            className={`zoom-block is-${block.zoom.kind}${chosen === block.zoom.id ? ' is-selected' : ''}`}
            aria-pressed={chosen === block.zoom.id}
            aria-label={`${name}, ${percent(block.zoom.size)}, at ${clock(framesToSeconds(timeline, block.start))}`}
            title={`${name} ${percent(block.zoom.size)}`}
            style={{ left: `${(block.start / total) * 100}%`, width: `${(block.length / total) * 100}%` }}
            onPointerDown={(event) => start(event, timeline.zooms.find((one) => one.id === block.zoom.id), 'all')}
            onPointerMove={move}
            onPointerUp={end}
            onPointerCancel={() => setDrag(null)}
            onClick={(event) => {
              event.stopPropagation();
              if (!drag?.now) onSeekEdit(block.start);
            }}
            onFocus={() => onChoose(block.zoom.id)}
            onKeyDown={(event) => key(event, block.zoom)}
          >
            <i className="zoom-edge left" aria-hidden="true" onPointerDown={(event) => start(event, timeline.zooms.find((one) => one.id === block.zoom.id), 'in')} />
            <span>{name}</span>
            <i className="zoom-edge right" aria-hidden="true" onPointerDown={(event) => start(event, timeline.zooms.find((one) => one.id === block.zoom.id), 'out')} />
          </div>
        );
      })}
    </div>
  );
}

/** What the chosen zoom does, with its kind, its size and a button to delete it. */
export function ZoomSettings({ timeline, zoom, moves, onEdit, onClose, busy }) {
  const [size, setSize] = useState(null);
  // Several presses of a key are one change, so one Undo takes it back.
  const timer = useRef(null);
  const now = size ?? zoom.size;
  const real = (moves || []).filter((move) => move.zoom === zoom.id);
  const smaller = moves && (!real.length || real[0].size < zoom.size - 0.015);
  const change = (values) => onEdit({ type: 'zoom_edit', zoom: zoom.id, ...values });
  useEffect(() => () => clearTimeout(timer.current), []);
  const saveSize = async () => {
    clearTimeout(timer.current);
    if (size === null) return;
    if (size !== zoom.size) await change({ size });
    setSize(null);
  };
  return (
    <div className="zoom-settings" role="group" aria-label="Chosen zoom">
      <label className="hidden" htmlFor="zoom-kind">Kind of zoom</label>
      <select id="zoom-kind" className="tl-select" value={zoom.kind} disabled={busy} onChange={(event) => change({ kind: event.target.value })}>
        {Object.entries(ZOOM_KINDS).map(([id, { name }]) => <option key={id} value={id}>{name}</option>)}
      </select>
      <label className="hidden" htmlFor="zoom-who">Who is in the zoom</label>
      <select id="zoom-who" className="tl-select" value={whoOf(zoom)} disabled={busy} onChange={(event) => change({ who: WHO[event.target.value].at })}>
        {Object.entries(WHO).map(([id, { name }]) => <option key={id} value={id}>{name}</option>)}
      </select>
      <label htmlFor="zoom-size">Size {percent(now)}</label>
      <input
        id="zoom-size"
        type="range"
        min={SMALLEST_ZOOM}
        max={BIGGEST_ZOOM}
        step="0.01"
        value={now}
        onChange={(event) => setSize(Number(event.target.value))}
        onPointerUp={saveSize}
        onKeyUp={() => { clearTimeout(timer.current); timer.current = setTimeout(saveSize, 500); }}
        onBlur={saveSize}
      />
      <span className="hint">{framesToSeconds(timeline, zoom.out - zoom.in).toFixed(1)} s</span>
      <button type="button" className="button quiet tl-btn" disabled={busy} onClick={() => onEdit({ type: 'zoom_remove', zoom: zoom.id })}>Delete zoom</button>
      <button type="button" className="button quiet tl-btn" onClick={onClose}>Done</button>
      {smaller && (
        <span className="hint">
          {real.length ? `It goes only to ${percent(real[0].size)} here, so the face stays in the picture and covers no caption.` : 'There is no room to zoom here: the face would leave the picture or cover a caption.'}
        </span>
      )}
    </div>
  );
}
