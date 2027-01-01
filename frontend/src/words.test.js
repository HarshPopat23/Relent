import assert from 'node:assert/strict';
import { test } from 'node:test';
import { otherPlaces, partsOf, wordsOf } from './words.js';

test('a word is shown without the signs around it', () => {
  assert.deepEqual(partsOf('\u201cMutiny,'), ['\u201c', 'Mutiny', ',']);
  assert.deepEqual(partsOf("don't"), ['', "don't", '']);
  assert.deepEqual(partsOf('$20.'), ['', '$20', '.']);
  assert.deepEqual(partsOf('\u2014'), ['', '\u2014', '']);
});

test('the same word in other places is counted, also with a big letter or an \'s', () => {
  const lines = [{ text: 'In the Kane Mutiny.' }, { text: 'Kane, and kane\u2019s ship' }, { text: 'Kanes' }];
  assert.equal(otherPlaces(lines, 0, 2), 2);
  assert.equal(otherPlaces(lines, 0, 3), 0);
});

test('a corrected word can have a space in it', () => {
  assert.deepEqual(wordsOf({ text: 'an ice cream', tokens: ['an', 'ice cream'] }), ['an', 'ice cream']);
});
