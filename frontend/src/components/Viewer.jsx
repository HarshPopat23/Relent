import { useEffect, useRef, useState } from 'react';
import { isStyled } from '../captionPlan';
import { hasColor } from '../color';
import CaptionLayer from './CaptionLayer';
import ColorLayer from './ColorLayer';
import Timeline from './Timeline';
import ZoomVideo from './ZoomVideo';
import {
  automaticCrop,
  cropBox,
  editFrameToSource,
  frameForEdit,
  framesToSeconds,
  nextPlaybackTarget,
  plannedCenter,
  secondsToFrames,
  sourceFrameToEdit,
  totalFrames,
} from '../timelineMath';

// Until the server has found out what the zooms do.
const NO_MOVES = { moves: [], crops: null };

export default function Viewer({
  video,
  videoUrl,
  clipUrl,
  view,
  onView,
  segments,
  seen = [],
  versions,
  onListVersions,
  onRestoreVersion,
  timeline,
  proposal,
  captionPlan,
  colorPlan,
  isTrial,
  time,
  onTime,
  onSeek,
  selectedClipId,
  onSelectClip,
  onEdit,
  canUndo,
  canRedo,
  undoLabel,
  onUndo,
  onRedo,
  onSaveVersion,
  editBusy,
  editFrame,
  onEditFrame,
}) {
  const [duration, setDuration] = useState(0);
  const [picture, setPicture] = useState({ width: 0, height: 0 });
  const [cropDrag, setCropDrag] = useState(null);
  const [failedUrl, setFailedUrl] = useState(null);
  const colored = useRef(null);
  const activePieceRef = useRef(0);
  const editFrameRef = useRef(editFrame);
  editFrameRef.current = editFrame;
  const showRendered = Boolean(view === 'clip' && clipUrl);
  const previewEdit = view === 'edit' && Boolean(timeline?.clips?.length);

  // Seamless-ish preview of "Your edit" without rendering (works out of source order).
  // "Your edit" opens with a picture of the edit, not with the start of the whole video.
  useEffect(() => {
    const el = video.current;
    if (!el || !previewEdit) return undefined;
    const show = () => {
      if (!el.paused) return;
      const place = frameForEdit(timeline, secondsToFrames(timeline, el.currentTime), editFrameRef.current);
      if (!place) return;
      el.currentTime = framesToSeconds(timeline, place.sourceFrame);
      onEditFrame(place.editFrame);
    };
    if (el.readyState >= 1) show();
    else el.addEventListener('loadedmetadata', show, { once: true });
    return () => el.removeEventListener('loadedmetadata', show);
  }, [video, videoUrl, previewEdit, timeline, onEditFrame]);

  useEffect(() => {
    const el = video.current;
    if (!el || !previewEdit || !timeline?.clips?.length) return undefined;

    let rafId = null;
    let rvfcId = null;
    let stopped = false;

    const step = () => {
      if (stopped) return;
      const elNow = video.current;
      if (elNow && !elNow.paused) {
        const curFrame = secondsToFrames(timeline, elNow.currentTime);
        const decision = nextPlaybackTarget(timeline, curFrame, activePieceRef.current);
        if (decision.done) {
          elNow.pause();
        } else if (decision.seekFrame !== null) {
          activePieceRef.current = decision.clipIndex;
          // After a split the next piece simply goes on. A jump there would only make a short stop.
          const goesOn = curFrame >= decision.seekFrame && curFrame <= decision.seekFrame + 2;
          if (!goesOn) elNow.currentTime = framesToSeconds(timeline, decision.seekFrame);
        } else {
          const clip = timeline.clips[activePieceRef.current];
          if (clip) {
            const ef = sourceFrameToEdit(timeline, curFrame);
            if (ef !== null) onEditFrame(ef);
          }
        }
      }
      if (typeof el.requestVideoFrameCallback === 'function') {
        rvfcId = el.requestVideoFrameCallback(step);
      } else {
        rafId = requestAnimationFrame(step);
      }
    };

    const onPlay = () => {
      const curFrame = secondsToFrames(timeline, el.currentTime);
      const found = timeline.clips.findIndex((c) => curFrame >= c.in && curFrame < c.out);
      if (found === -1) {
        activePieceRef.current = 0;
        el.currentTime = framesToSeconds(timeline, timeline.clips[0].in);
      } else {
        activePieceRef.current = found;
      }
    };

    // A piece can end where the video ends. The browser then stops, so go on to the next piece.
    const onEnded = () => {
      const next = activePieceRef.current + 1;
      if (next >= timeline.clips.length) return;
      activePieceRef.current = next;
      el.currentTime = framesToSeconds(timeline, timeline.clips[next].in);
      el.play().catch(() => {});
    };

    el.addEventListener('play', onPlay);
    el.addEventListener('ended', onEnded);
    if (typeof el.requestVideoFrameCallback === 'function') {
      rvfcId = el.requestVideoFrameCallback(step);
    } else {
      rafId = requestAnimationFrame(step);
    }

    return () => {
      stopped = true;
      el.removeEventListener('play', onPlay);
      el.removeEventListener('ended', onEnded);
      if (rvfcId !== null && typeof el.cancelVideoFrameCallback === 'function') {
        el.cancelVideoFrameCallback(rvfcId);
      }
      if (rafId !== null) cancelAnimationFrame(rafId);
    };
  }, [video, previewEdit, timeline, onEditFrame]);

  const seekEdit = (targetEditFrame) => {
    if (!timeline?.clips?.length) return;
    let cursor = 0;
    for (let i = 0; i < timeline.clips.length; i++) {
      const clip = timeline.clips[i];
      const len = clip.out - clip.in;
      if (targetEditFrame <= cursor + len || i === timeline.clips.length - 1) {
        const offset = Math.min(len, Math.max(0, targetEditFrame - cursor));
        activePieceRef.current = i;
        onEditFrame(cursor + offset);
        onSelectClip(clip.id);
        onSeek(framesToSeconds(timeline, clip.in + offset));
        break;
      }
      cursor += len;
    }
  };

  const shape = timeline?.shape || 'source';
  const frameNow = timeline ? secondsToFrames(timeline, time) : 0;
  const pieceNow = timeline?.clips?.find((clip) => frameNow >= clip.in && frameNow < clip.out) || timeline?.clips?.[0];
  const cropCenter = cropDrag ?? timeline?.crop_x ?? plannedCenter(timeline, captionPlan?.crops, frameNow) ?? automaticCrop(timeline, pieceNow, seen);
  const crop = cropBox(shape, cropCenter, picture.width, picture.height);
  const showCaptions = Boolean(timeline?.captions && !showRendered);
  const styled = showCaptions && isStyled(timeline);
  const currentCaption = showCaptions && !(styled && captionPlan)
    ? segments.find((line) => time >= line.start && time <= line.end)?.text || ''
    : '';
  // The whole video stays as it is. Only "Your edit" zooms and has colors.
  const coloring = Boolean(previewEdit && hasColor(timeline));
  const zooming = Boolean(previewEdit && timeline.zooms?.length) || coloring;
  const showOverlayHint = Boolean(!showRendered && (timeline?.captions || shape !== 'source' || timeline?.zooms?.length || coloring));

  return (
    <section className="viewer" aria-label="Video">
      {(videoUrl || clipUrl) && (
        <div className="switch-wrap">
          <div className="switch" role="group" aria-label="Choose what to watch">
            <button type="button" aria-pressed={view === 'source'} onClick={() => onView('source')}>Whole video</button>
            {timeline && (
              <button type="button" aria-pressed={view === 'edit'} onClick={() => onView('edit')}>Your edit</button>
            )}
            {clipUrl && (
              <button type="button" aria-pressed={showRendered} onClick={() => onView('clip')}>Finished video</button>
            )}
          </div>
          {view === 'edit' && (
            <p className="hint switch-hint">The preview can pause for a moment at a cut. The finished video does not.</p>
          )}
          {showOverlayHint && (
            <p className="hint switch-hint">
              {styled && !captionPlan && 'Finding a place for the words. Until then you see simple captions.'}
              {!styled && timeline.zooms?.length > 0 && !captionPlan && (isTrial ? 'You see the zooms after you press Apply.' : 'Getting the zooms ready.')}
              {coloring && !colorPlan?.ready && (isTrial ? 'You see the colors after you press Apply. ' : 'Getting the colors ready. ')}
              {(captionPlan || !(styled || timeline.zooms?.length)) && 'Preview. The finished video can look slightly different.'}
            </p>
          )}
        </div>
      )}
      <div className="screen">
        {showRendered && <video key={clipUrl} src={clipUrl} controls />}
        {videoUrl ? (
          <video
            ref={video}
            src={videoUrl}
            controls={!zooming}
            hidden={Boolean(showRendered)}
            onLoadedMetadata={(event) => {
              if (Number.isFinite(event.target.duration)) setDuration(event.target.duration);
              setPicture({ width: event.target.videoWidth, height: event.target.videoHeight });
            }}
            onTimeUpdate={(event) => {
              const t = event.target.currentTime;
              onTime(t);
              // While "Your edit" plays, step() above does this. A paused video can be moved too.
              if (timeline && (!previewEdit || event.target.paused)) {
                const now = secondsToFrames(timeline, t);
                // The same picture can be in the edit two times. Then the playhead stays where it is.
                if (previewEdit && editFrameToSource(timeline, editFrame)?.sourceFrame === now) return;
                const ef = sourceFrameToEdit(timeline, now);
                if (ef !== null) onEditFrame(ef);
              }
            }}
            onError={() => setFailedUrl(videoUrl)}
          />
        ) : !showRendered && <p className="empty">There is no picture for this source. The transcript and notes still work.</p>}
        {coloring && colorPlan && <ColorLayer video={video} canvas={colored} timeline={timeline} plan={colorPlan} />}
        {!showRendered && crop && (
          <svg className="crop-overlay" viewBox={`0 0 ${picture.width} ${picture.height}`} preserveAspectRatio="xMidYMid meet" width="100%" height="100%" aria-hidden="true">
            <path
              className="crop-shade"
              fillRule="evenodd"
              d={`M0 0H${picture.width}V${picture.height}H0Z M${(crop.left * picture.width) / 100} ${(crop.top * picture.height) / 100}h${(crop.width * picture.width) / 100}v${(crop.height * picture.height) / 100}h${(-crop.width * picture.width) / 100}Z`}
            />
          </svg>
        )}
        {zooming && (
          <ZoomVideo
            video={video}
            also={colored}
            timeline={timeline}
            plan={captionPlan?.moves ? captionPlan : NO_MOVES}
            picture={picture}
            center={cropDrag}
            editFrame={editFrame}
            total={totalFrames(timeline)}
          />
        )}
        {styled && captionPlan && (
          <CaptionLayer video={video} timeline={timeline} plan={captionPlan} picture={picture} />
        )}
        {showCaptions && currentCaption && (
          <div className="caption-overlay" aria-hidden="true">{currentCaption}</div>
        )}
      </div>
      {failedUrl && failedUrl === videoUrl && !showRendered && (
        <p className="problem" role="alert">Your browser cannot play this video format. The transcript and clips still work.</p>
      )}
      <Timeline
        timeline={timeline}
        proposal={proposal}
        segments={segments}
        sourceDuration={duration}
        sourceTime={time}
        editFrame={editFrame}
        selectedClipId={selectedClipId}
        onSelectClip={onSelectClip}
        onSeekSource={onSeek}
        onSeekEdit={seekEdit}
        onEdit={onEdit}
        canUndo={canUndo}
        canRedo={canRedo}
        undoLabel={undoLabel}
        onUndo={onUndo}
        onRedo={onRedo}
        onSaveVersion={onSaveVersion}
        versions={versions}
        onListVersions={onListVersions}
        onRestoreVersion={onRestoreVersion}
        moves={captionPlan?.moves}
        cropCenter={cropCenter}
        cropDrag={cropDrag}
        onCropDrag={setCropDrag}
        busy={editBusy}
      />
    </section>
  );
}
