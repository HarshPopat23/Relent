/** The words of a line, one by one. The server sends "tokens" when spaces do not show them. */
export const wordsOf = (line) => line.tokens || line.text.trim().split(/\s+/);

/** The signs before a word, the word, and the signs after it. The same as in core/corrections.py. */
export function partsOf(word) {
  const found = /^([^\p{L}\p{N}_$€£#@&]*)(.*?)([^\p{L}\p{N}_%]*)$/su.exec(word);
  return found && found[2] ? [found[1], found[2], found[3]] : ['', word, ''];
}

/** In how many other places this word is, also as "Kane's". */
export function otherPlaces(segments, line, place) {
  const core = partsOf(wordsOf(segments[line])[place])[1].toLowerCase();
  let count = 0;
  segments.forEach((one, number) => wordsOf(one).forEach((word, index) => {
    if (number === line && index === place) return;
    const here = partsOf(word)[1].toLowerCase();
    if (here === core || here.replace(/['\u2019]s$/, '') === core) count += 1;
  }));
  return count;
}
