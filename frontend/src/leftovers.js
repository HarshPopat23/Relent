/** Why a kept sentence belongs to a cut. The reasons come from leftovers() in core/review.py. */
export function leftoverText(item) {
  if (item.why === 'half') return 'The first half of this sentence is cut:';
  if (item.why === 'no end') return 'The end of this sentence is cut:';
  return 'This sentence goes on with what is cut:';
}
