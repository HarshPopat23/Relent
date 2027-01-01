/** Pure timeline math helpers (no React) so they can be unit-tested with node --test. */

export const MIN_CLIP_SECONDS = 0.4;
export const MIN_ZOOM = 1;
export const MAX_ZOOM = 16;

export function parseRate(rate = '30/1') {
  const [n, d] = String(rate).split('/').map(Number);
  const num = Number.isFinite(n) && n > 0 ? n : 30;
  const den = Number.isFinite(d) && d > 0 ? d : 1;
  return { num, den, fps: num / den };
}

export function totalFrames(timeline) {
  if (!timeline?.clips?.length) return 0;
  return timeline.clips.reduce((sum, clip) => sum + (clip.out - clip.in), 0);
}

export function framesToSeconds(timeline, frames) {
  const { fps } = parseRate(timeline?.rate);
  return frames / fps;
}

export function secondsToFrames(timeline, seconds) {
  const { fps } = parseRate(timeline?.rate);
  const raw = Math.round(seconds * fps);
  const max = timeline?.length ?? raw;
  return Math.min(max, Math.max(0, raw));
}

/** First and last source frame of a change, or null when it has no place in the video. */
export function opRange(op) {
  if (typeof op?.in === 'number' && typeof op?.out === 'number') return [op.in, op.out];
  const parts = op?.parts || [];
  if (!parts.length) return null;
  return [Math.min(...parts.map((part) => part.in)), Math.max(...parts.map((part) => part.out))];
}

export function clipLayouts(timeline) {
  if (!timeline?.clips?.length) return [];
  let cursor = 0;
  return timeline.clips.map((clip, index) => {
    const length = clip.out - clip.in;
    const item = {
      ...clip,
      index,
      length,
      editStart: cursor,
      editEnd: cursor + length,
    };
    cursor += length;
    return item;
  });
}

export function editFrameToSource(timeline, editFrame) {
  const layouts = clipLayouts(timeline);
  if (!layouts.length) return null;
  const total = layouts[layouts.length - 1].editEnd;
  const clamped = Math.min(total, Math.max(0, Math.round(editFrame)));
  for (const item of layouts) {
    if (clamped < item.editEnd || item.index === layouts.length - 1) {
      const offset = Math.min(item.length, Math.max(0, clamped - item.editStart));
      return {
        clip: item,
        clipIndex: item.index,
        sourceFrame: item.in + offset,
        editFrame: clamped,
      };
    }
  }
  return null;
}

export function sourceFrameToEdit(timeline, sourceFrame) {
  const layouts = clipLayouts(timeline);
  for (const item of layouts) {
    if (sourceFrame >= item.in && sourceFrame <= item.out) {
      return item.editStart + (sourceFrame - item.in);
    }
  }
  return null;
}

/** The frame of the video to show when "Your edit" opens, or null when the picture that is there
 * already belongs to the edit. Without this, the first picture could be one that was cut away. */
export function frameForEdit(timeline, sourceFrame, editFrame = 0) {
  if (!timeline?.clips?.length) return null;
  if (timeline.clips.some((clip) => sourceFrame >= clip.in && sourceFrame < clip.out)) return null;
  return editFrameToSource(timeline, editFrame);
}

/** Decide whether preview playback keeps going, jumps to the next piece, or stops. */
export function nextPlaybackTarget(timeline, currentSourceFrame, activeClipIndex = 0) {
  const clips = timeline?.clips ?? [];
  if (!clips.length) return { done: true, clipIndex: 0, seekFrame: null };
  const idx = Math.min(clips.length - 1, Math.max(0, activeClipIndex));
  const current = clips[idx];
  if (currentSourceFrame < current.out - 0.5) {
    return { done: false, clipIndex: idx, seekFrame: null };
  }
  const next = idx + 1;
  if (next < clips.length) {
    return { done: false, clipIndex: next, seekFrame: clips[next].in };
  }
  return { done: true, clipIndex: idx, seekFrame: null };
}

/** Every place where something is cut out: the edit frame of the cut, and what is missing there. */
export function cutPlaces(timeline) {
  const layouts = clipLayouts(timeline);
  return layouts.slice(1).flatMap((next, index) => {
    const before = layouts[index];
    return before.out === next.in ? [] : [{ frame: next.editStart, from: before.out, to: next.in }];
  });
}

/** The part of the source picture that stays in a vertical or square video, in percent. */
export function cropBox(shape, center, width, height) {
  const ratio = { vertical: 9 / 16, square: 1 }[shape];
  if (!ratio || !width || !height) return null;
  const w = Math.min(1, (height * ratio) / width);
  const h = Math.min(1, width / ratio / height);
  const left = Math.min(1 - w, Math.max(0, center - w / 2));
  return { left: left * 100, top: ((1 - h) / 2) * 100, width: w * 100, height: h * 100 };
}

/** The second of the edit that shows this moment of the original, or null when it is cut out. */
export function editSecond(timeline, sourceSecond) {
  const { fps } = parseRate(timeline?.rate);
  const frame = sourceSecond * fps;
  const item = clipLayouts(timeline).find((clip) => frame >= clip.in - 0.01 && frame < clip.out);
  return item ? (item.editStart + frame - item.in) / fps : null;
}

/** The crop center that the finished video has at this frame of the original, or null. */
export function plannedCenter(timeline, crops, sourceFrame) {
  const index = timeline?.clips?.findIndex((clip) => sourceFrame >= clip.in && sourceFrame < clip.out) ?? -1;
  const steps = crops?.[index];
  if (!steps?.length) return null;
  const inside = sourceFrame - timeline.clips[index].in;
  // A third number means that the crop slides there, in so many frames. Like center_at in core/zoom.py.
  return steps.reduce((center, [first, next, slow]) => {
    if (first > inside) return center;
    const way = slow ? 0.5 - 0.5 * Math.cos(Math.PI * Math.min(1, (inside - first + 1) / slow)) : 1;
    return center + (next - center) * way;
  }, steps[0][1]);
}

/** Same rule as crop_for in core/vision.py: the middle face position in one piece. */
export function automaticCrop(timeline, clip, seen = []) {
  if (!clip) return 0.5;
  const start = framesToSeconds(timeline, clip.in);
  const end = framesToSeconds(timeline, clip.out);
  const faces = seen
    .filter((shot) => shot.face_x !== null && shot.face_x !== undefined && shot.start < end && shot.end > start)
    .map((shot) => shot.face_x)
    .sort((a, b) => a - b);
  return faces.length ? faces[Math.floor(faces.length / 2)] : 0.5;
}

export function clampZoom(zoom) {
  if (!Number.isFinite(zoom)) return MIN_ZOOM;
  return Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, zoom));
}

export function nextZoom(zoom, factor) {
  return clampZoom(Number((zoom * factor).toFixed(2)));
}

export function clampTrim(timeline, clip, edge, targetFrame, minSeconds = MIN_CLIP_SECONDS) {
  const { fps } = parseRate(timeline?.rate);
  const minFrames = Math.max(1, Math.round(minSeconds * fps));
  const maxLength = timeline?.length ?? clip.out;
  if (edge === 'in') {
    return Math.min(clip.out - minFrames, Math.max(0, Math.round(targetFrame)));
  }
  if (edge === 'out') {
    return Math.max(clip.in + minFrames, Math.min(maxLength, Math.round(targetFrame)));
  }
  return Math.round(targetFrame);
}

export function clipPreviewText(clip, timeline, segments = []) {
  const { fps } = parseRate(timeline?.rate);
  for (const line of segments) {
    const start = Math.round(line.start * fps);
    const end = Math.round(line.end * fps);
    const overlap = Math.min(end, clip.out) - Math.max(start, clip.in);
    if (overlap > 0 && overlap >= (end - start) / 2) {
      const words = String(line.text || '').trim().split(/\s+/).filter(Boolean);
      return words.slice(0, 6).join(' ');
    }
  }
  return '';
}
