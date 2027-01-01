import { useMemo, useRef, useState } from 'react';
import { clock } from '../time';
import { newZoom } from '../zoom';
import { ZoomSettings, ZoomTrack } from './ZoomTrack';
import {
  clampTrim,
  clipLayouts,
  clipPreviewText,
  editFrameToSource,
  framesToSeconds,
  nextZoom,
  totalFrames,
} from '../timelineMath';

export default function Timeline({
  timeline,
  proposal,
  segments,
  sourceDuration,
  sourceTime,
  editFrame,
  selectedClipId,
  onSelectClip,
  onSeekSource,
  onSeekEdit,
  onEdit,
  canUndo,
  canRedo,
  undoLabel,
  onUndo,
  onRedo,
  onSaveVersion,
  versions = [],
  onListVersions,
  onRestoreVersion,
  moves,
  cropCenter = 0.5,
  cropDrag,
  onCropDrag,
  busy,
}) {
  const [zoom, setZoom] = useState(1);
  const [drag, setDrag] = useState(null); // { clipId, edge: 'in'|'out', startX, original, preview, trackWidth }
  const [versionOpen, setVersionOpen] = useState(false);
  const [versionName, setVersionName] = useState('');
  const [reorderId, setReorderId] = useState(null);
  const [zoomId, setZoomId] = useState(null);
  const trackRef = useRef(null);

  const layouts = useMemo(() => clipLayouts(timeline), [timeline]);
  const editTotal = useMemo(() => totalFrames(timeline), [timeline]);
  const fullSeconds = sourceDuration || (timeline ? framesToSeconds(timeline, timeline.length) : 1);
  const editSeconds = timeline ? framesToSeconds(timeline, editTotal) : 0;

  if (!timeline) return null;

  const jumpSource = (event) => {
    const box = event.currentTarget.getBoundingClientRect();
    const ratio = Math.min(1, Math.max(0, (event.clientX - box.left) / box.width));
    onSeekSource(ratio * fullSeconds);
  };

  const startTrim = (event, clip, edge) => {
    event.stopPropagation();
    event.preventDefault();
    const box = trackRef.current?.getBoundingClientRect();
    if (!box || !editTotal) return;
    event.currentTarget.setPointerCapture?.(event.pointerId);
    onSelectClip(clip.id);
    setDrag({
      clipId: clip.id,
      edge,
      startX: event.clientX,
      original: clip[edge],
      preview: clip[edge],
      trackWidth: box.width,
      clip,
    });
  };

  const moveTrim = (event) => {
    if (!drag) return;
    const deltaPx = event.clientX - drag.startX;
    const deltaFrames = (deltaPx / drag.trackWidth) * editTotal;
    const target = clampTrim(timeline, drag.clip, drag.edge, drag.original + deltaFrames);
    setDrag((prev) => (prev ? { ...prev, preview: target } : null));
  };

  const endTrim = () => {
    if (!drag) return;
    const finished = drag;
    setDrag(null);
    if (finished.preview !== finished.original) {
      onEdit({ type: 'trim', clip: finished.clipId, [finished.edge]: finished.preview });
    }
  };

  const cancelTrim = () => setDrag(null);

  const handlePieceKey = (event, clip, index) => {
    if (event.key === 'Escape' && drag) {
      event.preventDefault();
      cancelTrim();
      return;
    }
    if (event.altKey && event.key === 'ArrowLeft' && index > 0) {
      event.preventDefault();
      onEdit({ type: 'move', clip: clip.id, to: index - 1 });
    } else if (event.altKey && event.key === 'ArrowRight' && index < layouts.length - 1) {
      event.preventDefault();
      onEdit({ type: 'move', clip: clip.id, to: index + 1 });
    }
  };

  const handleDropOnPiece = (targetIndex) => {
    if (reorderId === null) return;
    const fromIndex = layouts.findIndex((c) => c.id === reorderId);
    setReorderId(null);
    if (fromIndex !== -1 && fromIndex !== targetIndex) {
      onEdit({ type: 'move', clip: reorderId, to: targetIndex });
    }
  };

  // One finished movement of the slider is one edit, so one Undo takes it back.
  const saveCrop = () => {
    if (cropDrag === null || cropDrag === undefined) return;
    const value = cropDrag;
    Promise.resolve(value === timeline.crop_x ? null : onEdit({ type: 'set', crop_x: value })).finally(() => onCropDrag(null));
  };

  const activeClip = layouts.find((c) => c.id === selectedClipId) || layouts[0] || null;
  const playheadAt = editFrameToSource(timeline, editFrame);
  const canSplit = Boolean(
    playheadAt &&
      activeClip &&
      playheadAt.clip.id === activeClip.id &&
      playheadAt.sourceFrame > activeClip.in + Math.round(0.4 * (timeline.length / fullSeconds)) &&
      playheadAt.sourceFrame < activeClip.out - Math.round(0.4 * (timeline.length / fullSeconds)),
  );

  const chosenZoom = timeline.zooms?.find((one) => one.id === zoomId);
  const zoomHere = newZoom(timeline, editFrame);
  const addZoom = async () => {
    const known = new Set((timeline.zooms || []).map((one) => one.id));
    const saved = await onEdit(zoomHere);
    setZoomId(saved?.timeline?.zooms?.find((one) => !known.has(one.id))?.id ?? null);
  };

  const submitVersion = async (event) => {
    event.preventDefault();
    const clean = versionName.trim();
    if (!clean) return;
    await onSaveVersion(clean);
    setVersionName('');
  };

  return (
    <div
      className="timeline-wrap"
      onPointerMove={moveTrim}
      onPointerUp={endTrim}
      onPointerCancel={cancelTrim}
      onKeyDown={(e) => {
        if (e.key === 'Escape' && drag) cancelTrim();
      }}
    >
      {/* Top row: Whole video */}
      <div className="tl-row-head">
        <span>Whole video</span>
        <span className="strip-times">
          {clock(sourceTime)} / {clock(fullSeconds)}
        </span>
      </div>
      <div className="strip" onClick={jumpSource} role="presentation">
        {segments.map((line, i) => (
          <i
            key={`${line.start}-${i}`}
            style={{
              left: `${(line.start / fullSeconds) * 100}%`,
              width: `${((line.end - line.start) / fullSeconds) * 100}%`,
            }}
          />
        ))}
        {layouts.map((clip) => (
          <i
            key={`kept-${clip.id}`}
            className="kept"
            style={{
              left: `${(framesToSeconds(timeline, clip.in) / fullSeconds) * 100}%`,
              width: `max(3px, ${(framesToSeconds(timeline, clip.length) / fullSeconds) * 100}%)`,
            }}
          />
        ))}
        {(proposal?.changes || [])
          .filter((change) => change.accepted && typeof change.op?.in === 'number' && typeof change.op?.out === 'number')
          .map((change) => (
            <i
              key={`prop-${change.id}`}
              className="proposed"
              style={{
                left: `${(framesToSeconds(timeline, change.op.in) / fullSeconds) * 100}%`,
                width: `max(4px, ${(framesToSeconds(timeline, change.op.out - change.op.in) / fullSeconds) * 100}%)`,
              }}
            />
          ))}
        <em style={{ left: `${Math.min(100, (sourceTime / fullSeconds) * 100)}%` }} />
      </div>

      {/* Main row: Your edit */}
      <div className="tl-toolbar">
        <div className="tl-actions">
          <span className="tl-label">Your edit</span>
          <button
            type="button"
            className="button quiet tl-btn"
            disabled={!canSplit || busy}
            onClick={() => playheadAt && onEdit({ type: 'split', clip: playheadAt.clip.id, at: playheadAt.sourceFrame })}
          >
            Split
          </button>
          <button
            type="button"
            className="button quiet tl-btn"
            disabled={!activeClip || layouts.length <= 1 || busy}
            onClick={() => activeClip && onEdit({ type: 'delete', clip: activeClip.id })}
          >
            Delete
          </button>
          <button
            type="button"
            className="button quiet tl-btn"
            disabled={!zoomHere || busy}
            title={zoomHere ? 'Add a zoom at the playhead' : 'There is a zoom here already, or too little room'}
            onClick={addZoom}
          >
            Add zoom
          </button>
          <button
            type="button"
            className="button quiet tl-btn"
            disabled={!canUndo || busy}
            title={undoLabel ? `Undo: ${undoLabel}` : 'Undo'}
            onClick={onUndo}
          >
            Undo
          </button>
          <button
            type="button"
            className="button quiet tl-btn"
            disabled={!canRedo || busy}
            onClick={onRedo}
          >
            Redo
          </button>
          <button
            type="button"
            className="button quiet tl-btn"
            disabled={busy}
            aria-expanded={versionOpen}
            onClick={() => {
              if (!versionOpen) onListVersions?.();
              setVersionOpen((v) => !v);
            }}
          >
            Versions
          </button>
        </div>
        <div className="tl-zoom">
          <button
            type="button"
            className="button quiet tl-btn"
            aria-pressed={Boolean(timeline.captions)}
            disabled={busy}
            onClick={() => onEdit({ type: 'set', captions: !timeline.captions })}
          >
            Captions
          </button>
          <label className="hidden" htmlFor="tl-shape">Shape</label>
          <select
            id="tl-shape"
            className="tl-select"
            value={timeline.shape || 'source'}
            disabled={busy}
            onChange={(e) => onEdit({ type: 'set', shape: e.target.value })}
          >
            <option value="source">Original</option>
            <option value="vertical">Vertical 9:16</option>
            <option value="square">Square 1:1</option>
          </select>
          {(timeline.shape === 'vertical' || timeline.shape === 'square') && (
            <div className="crop-controls">
              <label className="hidden" htmlFor="crop-slider">Crop position</label>
              <input
                id="crop-slider"
                type="range"
                min="0"
                max="1"
                step="0.01"
                aria-label="Crop position"
                value={cropCenter}
                onChange={(e) => onCropDrag(Number(e.target.value))}
                onPointerUp={saveCrop}
                onKeyUp={saveCrop}
                onBlur={saveCrop}
              />
              <button
                type="button"
                className="button quiet tl-btn"
                disabled={busy || timeline.crop_x === null || timeline.crop_x === undefined}
                onClick={() => onEdit({ type: 'set', crop_x: null })}
              >
                Automatic
              </button>
            </div>
          )}
          <button type="button" className="button quiet tl-btn" aria-label="Zoom out" onClick={() => setZoom((z) => nextZoom(z, 0.7))}>-</button>
          <button type="button" className="button quiet tl-btn" onClick={() => setZoom(1)}>Fit</button>
          <button type="button" className="button quiet tl-btn" aria-label="Zoom in" onClick={() => setZoom((z) => nextZoom(z, 1.4))}>+</button>
        </div>
      </div>

      {versionOpen && (
        <form className="project-inline tl-version" onSubmit={submitVersion}>
          <label className="hidden" htmlFor="version-name">Version name</label>
          <input
            id="version-name"
            value={versionName}
            maxLength={120}
            autoFocus
            placeholder="Version name"
            onChange={(e) => setVersionName(e.target.value)}
          />
          <button type="submit" className="button tl-btn" disabled={!versionName.trim()}>Save</button>
          <button type="button" className="button quiet tl-btn" onClick={() => setVersionOpen(false)}>Close</button>
        </form>
      )}
      {versionOpen && versions.length > 0 && (
        <ul className="versions" aria-label="Saved versions">
          {versions.map((version) => (
            <li key={version.id}>
              <span title={version.name}>{version.name}</span>
              <button type="button" className="button quiet tl-btn" disabled={busy} aria-label={`Restore ${version.name}`} onClick={() => onRestoreVersion(version.id)}>Restore</button>
            </li>
          ))}
        </ul>
      )}

      {drag && (
        <p className="tl-drag-readout" role="status">
          {drag.edge === 'in' ? 'Start' : 'End'}: {clock(framesToSeconds(timeline, drag.preview))}
        </p>
      )}

      {chosenZoom && (
        <ZoomSettings key={chosenZoom.id} timeline={timeline} zoom={chosenZoom} moves={moves} onEdit={onEdit} onClose={() => setZoomId(null)} busy={busy} />
      )}

      <div className="tl-scroll">
        <div
          ref={trackRef}
          className="tl-track"
          style={{ width: `${zoom * 100}%` }}
          onClick={(event) => {
            const box = event.currentTarget.getBoundingClientRect();
            const ratio = Math.min(1, Math.max(0, (event.clientX - box.left) / box.width));
            onSeekEdit(Math.round(ratio * editTotal));
          }}
        >
          {layouts.map((clip) => {
            const isSelected = clip.id === activeClip?.id;
            const label = clipPreviewText(clip, timeline, segments) || `Piece ${clip.index + 1}`;
            const startDisplay = drag && drag.clipId === clip.id && drag.edge === 'in' ? drag.preview : clip.in;
            const endDisplay = drag && drag.clipId === clip.id && drag.edge === 'out' ? drag.preview : clip.out;
            const widthPct = editTotal ? (clip.length / editTotal) * 100 : 0;
            return (
              <div
                key={clip.id}
                role="button"
                tabIndex={0}
                draggable={!drag}
                aria-pressed={isSelected}
                aria-label={`${label}, ${clock(framesToSeconds(timeline, startDisplay))} to ${clock(framesToSeconds(timeline, endDisplay))}`}
                className={`tl-piece${isSelected ? ' is-selected' : ''}`}
                style={{ width: `${widthPct}%` }}
                onClick={(e) => {
                  e.stopPropagation();
                  onSelectClip(clip.id);
                  const box = e.currentTarget.getBoundingClientRect();
                  const ratio = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width));
                  onSeekEdit(clip.editStart + Math.round(ratio * clip.length));
                }}
                onKeyDown={(e) => handlePieceKey(e, clip, clip.index)}
                onDragStart={() => setReorderId(clip.id)}
                onDragOver={(e) => e.preventDefault()}
                onDrop={(e) => {
                  e.preventDefault();
                  handleDropOnPiece(clip.index);
                }}
              >
                <span
                  className="tl-handle left"
                  role="presentation"
                  aria-hidden="true"
                  onPointerDown={(e) => startTrim(e, clip, 'in')}
                />
                <span className="tl-piece-text">{label}</span>
                <span className="tl-piece-len">{clock(framesToSeconds(timeline, clip.length))}</span>
                <span
                  className="tl-handle right"
                  role="presentation"
                  aria-hidden="true"
                  onPointerDown={(e) => startTrim(e, clip, 'out')}
                />
              </div>
            );
          })}
          {editTotal > 0 && (
            <em
              className="tl-playhead"
              style={{ left: `${Math.min(100, (editFrame / editTotal) * 100)}%` }}
            />
          )}
        </div>
        {timeline.zooms?.length > 0 && (
          <div style={{ width: `${zoom * 100}%`, minWidth: '100%' }}>
            <ZoomTrack timeline={timeline} chosen={zoomId} onChoose={setZoomId} onEdit={onEdit} onSeekEdit={onSeekEdit} busy={busy} />
          </div>
        )}
      </div>

      <p className="strip-times">
        <span>{clock(framesToSeconds(timeline, editFrame))}</span>
        <span>{layouts.length} {layouts.length === 1 ? 'piece' : 'pieces'}</span>
        <span>{clock(editSeconds)}</span>
      </p>
    </div>
  );
}
