import assert from 'node:assert/strict';
import test from 'node:test';
import { tableAt } from './colorMath.js';

const timeline = { clips: [{ id: 1, in: 100, out: 200 }, { id: 2, in: 200, out: 260, color: null }, { id: 3, in: 400, out: 500 }] };
const plan = {
  cameras: [
    { spans: [[100, 150], [400, 500]], table: 0 },
    { spans: [[150, 200]], table: null },
  ],
};

test('each camera has its own table, every time that it comes back', () => {
  assert.equal(tableAt(plan, timeline, 100), 0);
  assert.equal(tableAt(plan, timeline, 149), 0);
  assert.equal(tableAt(plan, timeline, 499), 0);
  assert.equal(tableAt(plan, timeline, 150), null);
});

test('a piece without color stays as it is, from its first frame', () => {
  assert.equal(tableAt(plan, timeline, 200), null);
  assert.equal(tableAt(plan, timeline, 259), null);
});

test('no flash while the player jumps to the next piece', () => {
  assert.equal(tableAt(plan, timeline, 395), 0);
  assert.equal(tableAt(plan, timeline, 501), 0);
  assert.equal(tableAt(plan, timeline, 300), null);
});
