// The player can be a few frames past the end of a piece before it jumps to the next one.
const NEAR = 8;

/** The number of the table for this frame of the original, or null when the picture stays as it is. */
export function tableAt(plan, timeline, frame) {
  let best = null;
  let away = NEAR + 1;
  for (const { spans, table } of plan.cameras) {
    for (const [start, end] of spans) {
      if (frame >= start && frame < end) return table;
      const far = frame < start ? start - frame : frame - end + 1;
      if (far < away) {
        away = far;
        best = table;
      }
    }
  }
  // Inside a piece without a color the picture stays as it is.
  return timeline.clips.some((clip) => frame >= clip.in && frame < clip.out) ? null : best;
}
