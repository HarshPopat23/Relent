import assert from 'node:assert/strict';
import test from 'node:test';
import { blocks, inlineParts } from './markdown.js';

test('notes become headings, lists and text', () => {
  const text = '# Overview\nFirst line.\nSecond line.\n\n* **Math:** Useful\n*   Art\n\n1. One\n2. Two';
  assert.deepEqual(blocks(text), [
    { type: 'heading', text: 'Overview' },
    { type: 'text', text: 'First line.\nSecond line.' },
    { type: 'bullets', start: undefined, items: ['**Math:** Useful', 'Art'] },
    { type: 'numbers', start: 1, items: ['One', 'Two'] },
  ]);
  assert.deepEqual(inlineParts('**Math:** Useful'), [
    { bold: true, text: 'Math:' },
    { bold: false, text: ' Useful' },
  ]);
});

test('HTML in notes stays plain text, and empty notes are empty', () => {
  assert.deepEqual(blocks('<img src=x onerror=alert(1)>'), [{ type: 'text', text: '<img src=x onerror=alert(1)>' }]);
  assert.deepEqual(blocks(null), []);
});
