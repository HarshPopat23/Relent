/** Zooms in the player and on the timeline. The moves come from core/zoom.py, and the finished video
 * uses the same ones, so part() and zoomAt() must count like part_at() and box_at() there. */
import { clipLayouts, editFrameToSource, parseRate } from './timelineMath.js';

export const ZOOM_KINDS = {
  punch: { name: 'Punch', size: 1.25, seconds: 1.5 },
  smooth: { name: 'Smooth', size: 1.25, seconds: 2.5 },
  push: { name: 'Slow push', size: 1.18, seconds: 4 },
  angle: { name: 'Camera angle', size: 1.25, seconds: 3 },
  pull: { name: 'Pull back', size: 1.3, seconds: 3 },
};
export const SMALLEST_ZOOM = 1.05;
export const BIGGEST_ZOOM = 1.8;
// While a zoom stays, it still comes this part of the way closer.
const CREEP = 0.1;

/** Who a zoom shows when several people are in the picture. at: the place from left (0) to right (1).
 * The zoom goes to the face that is nearest to it. */
export const WHO = {
  all: { name: 'Everybody', at: null },
  left: { name: 'Person on the left', at: 0 },
  middle: { name: 'Person in the middle', at: 0.5 },
  right: { name: 'Person on the right', at: 1 },
};
export function whoOf(zoom) {
  if (zoom.who === undefined || zoom.who === null) return 'all';
  if (zoom.who < 0.42) return 'left';
  return zoom.who > 0.58 ? 'right' : 'middle';
}

const glide = (way) => 0.5 - 0.5 * Math.cos(Math.PI * Math.min(1, Math.max(0, way)));

/** How much of a zoom is there at this frame of the original: 0 is nothing, 1 is all. */
export function part(move, frame) {
  if (frame < move.in || frame >= move.out) return 0;
  const gone = move.fall ? glide((move.out - frame) / move.fall) : 1;
  const step = (frame - move.in) / Math.max(1, move.out - move.in - 1);
  if (move.curve === 'hold' || move.curve === 'snap') {
    const come = move.rise ? Math.min(1, (frame - move.in + 1) / move.rise) : 1;
    const near = move.curve === 'snap' ? 1 - (1 - come) ** 3 : glide(come);
    return near * gone * (1 - CREEP + CREEP * step);
  }
  const way = glide(move.begin + (move.finish - move.begin) * step);
  return gone * (move.curve === 'push' ? way : 1 - way);
}

/** {scale, x, y}: how much bigger the picture is, and the point that stays. null without a zoom. */
export function zoomAt(moves, frame) {
  const move = (moves || []).find((one) => frame >= one.in && frame < one.out);
  if (!move) return null;
  const scale = 1 / (1 - (1 - 1 / move.size) * part(move, frame));
  return scale > 1.0001 ? { scale, x: move.x, y: move.y } : null;
}

/** Style for the video element. box: the size of the element. crop: the part that is seen, in
 * percent, or null. The picture stays inside its own frame: the black bars next to it stay black. */
export function videoStyle(zoom, box, picture, crop) {
  if (!zoom || !picture.width || !box.width) return { transform: '', transformOrigin: '', clipPath: '' };
  const fit = Math.min(box.width / picture.width, box.height / picture.height);
  const wide = picture.width * fit;
  const high = picture.height * fit;
  const left = (box.width - wide) / 2;
  const top = (box.height - high) / 2;
  const seen = crop || { left: 0, top: 0, width: 100, height: 100 };
  const x = left + (wide * (seen.left + seen.width * zoom.x)) / 100;
  const y = top + (high * (seen.top + seen.height * zoom.y)) / 100;
  // The edges of the frame, as they are before the element gets bigger.
  const back = (edge, point) => point + (edge - point) / zoom.scale;
  const inset = [
    back(top, y),
    box.width - back(left + wide, x),
    box.height - back(top + high, y),
    back(left, x),
  ].map((value) => `${value.toFixed(2)}px`).join(' ');
  return {
    transform: `scale(${zoom.scale.toFixed(5)})`,
    transformOrigin: `${x.toFixed(2)}px ${y.toFixed(2)}px`,
    clipPath: `inset(${inset})`,
  };
}

/** The blocks on the timeline: one for each piece of the edit where a zoom is seen. */
export function zoomBlocks(timeline) {
  const blocks = [];
  for (const clip of clipLayouts(timeline)) {
    for (const zoom of timeline.zooms || []) {
      const start = Math.max(zoom.in, clip.in);
      const end = Math.min(zoom.out, clip.out);
      if (start < end) {
        blocks.push({ key: `${zoom.id}-${clip.id}`, zoom, start: clip.editStart + start - clip.in, length: end - start });
      }
    }
  }
  return blocks;
}

const shortest = (timeline) => Math.max(1, Math.round(0.4 * parseRate(timeline.rate).fps));

/** Where a zoom can go without touching another one: [first frame, last frame] of the original. */
function roomFor(timeline, zoom) {
  const others = (timeline.zooms || []).filter((one) => one.id !== zoom.id);
  const before = others.filter((one) => one.out <= zoom.in).map((one) => one.out);
  const after = others.filter((one) => one.in >= zoom.out).map((one) => one.in);
  return [Math.max(0, ...before), Math.min(timeline.length, ...after)];
}

/** The new in and out after the user drags a block. edge: 'in', 'out' or 'all'. */
export function dragZoom(timeline, zoom, edge, frames) {
  const [low, high] = roomFor(timeline, zoom);
  const move = Math.round(frames);
  const least = shortest(timeline);
  if (edge === 'in') return { in: Math.min(zoom.out - least, Math.max(low, zoom.in + move)), out: zoom.out };
  if (edge === 'out') return { in: zoom.in, out: Math.max(zoom.in + least, Math.min(high, zoom.out + move)) };
  const safe = Math.min(high - zoom.out, Math.max(low - zoom.in, move));
  return { in: zoom.in + safe, out: zoom.out + safe };
}

/** The change that adds a zoom at the playhead, or null when there is no room for one. */
export function newZoom(timeline, editFrame, kind = 'smooth') {
  const at = editFrameToSource(timeline, editFrame);
  if (!at) return null;
  const zooms = timeline.zooms || [];
  const start = at.sourceFrame;
  if (zooms.some((one) => one.in <= start && start < one.out)) return null;
  const next = Math.min(at.clip.out, ...zooms.filter((one) => one.in > start).map((one) => one.in));
  const end = Math.min(next, start + Math.round(ZOOM_KINDS[kind].seconds * parseRate(timeline.rate).fps));
  return end - start >= shortest(timeline) ? { type: 'zoom_add', in: start, out: end, kind } : null;
}
