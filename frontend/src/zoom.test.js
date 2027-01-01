import assert from 'node:assert/strict';
import test from 'node:test';
import { dragZoom, newZoom, part, videoStyle, whoOf, zoomAt, zoomBlocks } from './zoom.js';
import { plannedCenter } from './timelineMath.js';

const timeline = {
  rate: '30/1',
  length: 900,
  clips: [{ id: 1, in: 300, out: 600 }, { id: 2, in: 0, out: 150 }],
  zooms: [{ id: 7, in: 30, out: 90, kind: 'punch', size: 1.2 }, { id: 8, in: 330, out: 420, kind: 'smooth', size: 1.2 }],
};
const hold = { in: 100, out: 160, size: 1.25, x: 0.6, y: 0.3, curve: 'hold', rise: 10, fall: 10 };

test('a smooth zoom comes, stays and goes', () => {
  assert.equal(part(hold, 99), 0);
  assert.ok(part(hold, 100) > 0 && part(hold, 100) < 0.05);
  assert.ok(Math.abs(part(hold, 104) - 0.453) < 1e-3);
  // It stays, and comes a little closer all the time.
  assert.ok(part(hold, 130) > 0.94 && part(hold, 145) > part(hold, 130));
  assert.ok(part(hold, 159) < 0.05);
  assert.equal(part(hold, 160), 0);
  // A punch is faster, and is there to the end when the camera changes.
  const snap = { ...hold, curve: 'snap', rise: 7, fall: 0 };
  assert.ok(part(snap, 102) > part(hold, 102) + 0.4);
  assert.equal(part(snap, 159), 1);
});

test('a slow push grows, a pull back gets smaller', () => {
  const push = { in: 0, out: 101, size: 1.1, x: 0, y: 0, curve: 'push', begin: 0, finish: 1 };
  assert.ok(Math.abs(part(push, 50) - 0.5) < 1e-9);
  assert.equal(part({ ...push, curve: 'pull' }, 0), 1);
  assert.ok(part({ ...push, curve: 'pull' }, 100) < 1e-9);
  assert.equal(zoomAt([push], 100).scale.toFixed(3), '1.100');
  assert.equal(zoomAt([push], 0), null);
});

test('the picture stays inside its own frame', () => {
  const style = videoStyle({ scale: 2, x: 0.5, y: 0.5 }, { width: 1000, height: 500 }, { width: 800, height: 400 }, null);
  assert.equal(style.transformOrigin, '500.00px 250.00px');
  assert.equal(style.clipPath, 'inset(125.00px 250.00px 125.00px 250.00px)');
  // Black bars left and right: the picture is 500 wide in the middle.
  const bars = videoStyle({ scale: 2, x: 0, y: 0 }, { width: 1000, height: 500 }, { width: 400, height: 400 }, null);
  assert.equal(bars.transformOrigin, '250.00px 0.00px');
  assert.equal(bars.clipPath, 'inset(0.00px 500.00px 250.00px 250.00px)');
  assert.equal(videoStyle(null, { width: 1, height: 1 }, { width: 1, height: 1 }, null).transform, '');
});

test('blocks stand where the zoom is seen in the edit', () => {
  const blocks = zoomBlocks(timeline);
  assert.deepEqual(blocks.map((b) => [b.zoom.id, b.start, b.length]), [[8, 30, 90], [7, 330, 60]]);
});

test('a block never goes over another one', () => {
  const [first, second] = timeline.zooms;
  assert.deepEqual(dragZoom(timeline, second, 'all', -500), { in: 90, out: 180 });
  assert.deepEqual(dragZoom(timeline, first, 'out', 900), { in: 30, out: 330 });
  assert.deepEqual(dragZoom(timeline, first, 'in', 900), { in: 78, out: 90 });
  assert.deepEqual(dragZoom(timeline, first, 'all', -900), { in: 0, out: 60 });
});

test('a new zoom fits between the others', () => {
  assert.deepEqual(newZoom(timeline, 0), { type: 'zoom_add', in: 300, out: 330, kind: 'smooth' });
  assert.equal(newZoom(timeline, 40), null);
  assert.equal(newZoom(timeline, 298), null);
});

test('the crop slides when a step says so', () => {
  const one = { clips: [{ in: 0, out: 100 }] };
  const crops = [[[0, 0.4], [50, 0.6, 10]]];
  assert.equal(plannedCenter(one, crops, 49), 0.4);
  assert.ok(Math.abs(plannedCenter(one, crops, 54) - 0.5) < 1e-9);
  assert.ok(Math.abs(plannedCenter(one, crops, 80) - 0.6) < 1e-9);
});

test('the person of a zoom', () => {
  assert.equal(whoOf({}), 'all');
  assert.equal(whoOf({ who: null }), 'all');
  assert.equal(whoOf({ who: 0.18 }), 'left');
  assert.equal(whoOf({ who: 0.5 }), 'middle');
  assert.equal(whoOf({ who: 0.74 }), 'right');
});
