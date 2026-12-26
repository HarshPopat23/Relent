import assert from 'node:assert/strict';
import test from 'node:test';
import {
  clampTrim,
  clampZoom,
  editFrameToSource,
  nextPlaybackTarget,
  nextZoom,
  sourceFrameToEdit,
  totalFrames,
} from './timelineMath.js';

const TIMELINE = {
  rate: '25/1',
  length: 1000,
  clips: [
    { id: 2, in: 500, out: 600 }, // 100 frames, out of order (second in source, first in edit)
    { id: 1, in: 100, out: 250 }, // 150 frames
  ],
};

test('editFrameToSource and sourceFrameToEdit round-trip out-of-order pieces', () => {
  assert.equal(totalFrames(TIMELINE), 250);
  const first = editFrameToSource(TIMELINE, 25);
  assert.equal(first.clipIndex, 0);
  assert.equal(first.sourceFrame, 525);
  assert.equal(sourceFrameToEdit(TIMELINE, 525), 25);

  const second = editFrameToSource(TIMELINE, 140);
  assert.equal(second.clipIndex, 1);
  assert.equal(second.sourceFrame, 140);
  assert.equal(sourceFrameToEdit(TIMELINE, 140), 140);

  assert.equal(sourceFrameToEdit(TIMELINE, 350), null);
});

test('nextPlaybackTarget jumps to next piece even when out of source order', () => {
  assert.deepEqual(nextPlaybackTarget(TIMELINE, 550, 0), { done: false, clipIndex: 0, seekFrame: null });
  assert.deepEqual(nextPlaybackTarget(TIMELINE, 600, 0), { done: false, clipIndex: 1, seekFrame: 100 });
  assert.deepEqual(nextPlaybackTarget(TIMELINE, 249.8, 1), { done: true, clipIndex: 1, seekFrame: null });
});

test('zoom stays inside bounds', () => {
  assert.equal(clampZoom(0.2), 1);
  assert.equal(clampZoom(99), 16);
  assert.equal(nextZoom(1, 1.5), 1.5);
  assert.equal(nextZoom(14, 2), 16);
  assert.equal(nextZoom(1.2, 0.5), 1);
});

test('clampTrim enforces 0.4s minimum and video bounds', () => {
  const clip = { id: 1, in: 100, out: 200 };
  // 25 fps * 0.4s = 10 frames minimum
  assert.equal(clampTrim(TIMELINE, clip, 'in', 195), 190);
  assert.equal(clampTrim(TIMELINE, clip, 'in', -20), 0);
  assert.equal(clampTrim(TIMELINE, clip, 'out', 105), 110);
  assert.equal(clampTrim(TIMELINE, clip, 'out', 5000), 1000);
});
