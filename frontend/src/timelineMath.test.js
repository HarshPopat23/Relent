import assert from 'node:assert/strict';
import test from 'node:test';
import {
  clampTrim,
  clampZoom,
  cutPlaces,
  editFrameToSource,
  editSecond,
  frameForEdit,
  nextPlaybackTarget,
  nextZoom,
  opRange,
  plannedCenter,
  sourceFrameToEdit,
  totalFrames,
  automaticCrop,
  cropBox,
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

test('crop preview matches the finished vertical and square video', () => {
  const near = (value, wanted) => assert.ok(Math.abs(value - wanted) < 0.01, `${value} is not ${wanted}`);
  near(cropBox('vertical', 0.5, 1920, 1080).width, 31.64);
  near(cropBox('vertical', 0, 1920, 1080).left, 0);
  near(cropBox('vertical', 1, 1920, 1080).left, 68.36);
  near(cropBox('square', 0.5, 1080, 1920).height, 56.25);
  assert.equal(cropBox('source', 0.5, 1920, 1080), null);
  const timeline = { rate: '10/1', length: 200, clips: [] };
  const seen = [
    { start: 0, end: 5, face_x: 0.2 },
    { start: 5, end: 9, face_x: 0.3 },
    { start: 9, end: 20, face_x: null },
  ];
  assert.equal(automaticCrop(timeline, { in: 0, out: 90 }, seen), 0.3);
  assert.equal(automaticCrop(timeline, { in: 90, out: 200 }, seen), 0.5);
});

test('opRange gives the place of every kind of change', () => {
  assert.deepEqual(opRange({ type: 'remove', in: 5, out: 9 }), [5, 9]);
  assert.deepEqual(opRange({ type: 'keep_only', parts: [{ in: 40, out: 50 }, { in: 7, out: 20 }] }), [7, 50]);
  assert.equal(opRange({ type: 'set', captions: true }), null);
  assert.equal(opRange(undefined), null);
});

test('cutPlaces finds every cut, and no cut where a piece was only split', () => {
  const clips = [{ id: 1, in: 0, out: 100 }, { id: 2, in: 100, out: 200 }, { id: 3, in: 300, out: 400 }, { id: 4, in: 50, out: 90 }];
  assert.deepEqual(cutPlaces({ rate: '25/1', length: 1000, clips }), [
    { frame: 200, from: 200, to: 300 },
    { frame: 300, from: 400, to: 50 },
  ]);
  assert.deepEqual(cutPlaces(null), []);
});

test('captions follow the edit, also after a cut', () => {
  const timeline = { rate: '25/1', length: 500, clips: [{ id: 1, in: 100, out: 150 }, { id: 2, in: 50, out: 75 }] };
  assert.equal(editSecond(timeline, 4), 0);
  assert.equal(editSecond(timeline, 5), 1);
  assert.equal(editSecond(timeline, 2), 2);
  assert.equal(editSecond(timeline, 6), null);
});

test('the crop of the finished video, for each camera', () => {
  const timeline = { rate: '25/1', length: 500, clips: [{ id: 1, in: 100, out: 150 }, { id: 2, in: 50, out: 75 }] };
  const crops = [[[0, 0.2], [30, 0.7]], [[0, 0.5]]];
  assert.equal(plannedCenter(timeline, crops, 110), 0.2);
  assert.equal(plannedCenter(timeline, crops, 131), 0.7);
  assert.equal(plannedCenter(timeline, crops, 60), 0.5);
  assert.equal(plannedCenter(timeline, crops, 200), null);
  assert.equal(plannedCenter(timeline, null, 110), null);
});

test('"Your edit" opens on a picture of the edit', () => {
  const timeline = { rate: '25/1', length: 500, clips: [{ id: 1, in: 100, out: 150 }, { id: 2, in: 50, out: 75 }] };
  // A project opens at 0:00 of the whole video, which was cut away.
  assert.equal(frameForEdit(timeline, 0).sourceFrame, 100);
  assert.equal(frameForEdit(timeline, 0).editFrame, 0);
  // The picture that is there is part of the edit, so it stays.
  assert.equal(frameForEdit(timeline, 120), null);
  assert.equal(frameForEdit(timeline, 60), null);
  // The piece at the playhead was deleted: stay at the same place of the edit.
  assert.equal(frameForEdit(timeline, 300, 60).sourceFrame, 60);
  assert.equal(frameForEdit({ clips: [] }, 0), null);
});
