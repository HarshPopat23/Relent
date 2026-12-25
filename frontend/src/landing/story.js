/** Which frames of the source strip end up in the finished clip. */
export const FRAME_COUNT = 26;
export const KEPT = [4, 5, 11, 12, 18, 21];

/** Smooth 0-1 ramp between two scroll positions. */
export function ramp(value, from, to) {
  const t = Math.min(1, Math.max(0, (value - from) / (to - from)));
  return t * t * (3 - 2 * t);
}

/** Position, turn and visibility of one frame at scroll progress 0-1. */
export function framePose(index, progress) {
  const slot = KEPT.indexOf(index);
  const kept = slot !== -1;
  const lift = ramp(progress, 0.3, 0.55);
  const join = ramp(progress, 0.64, 0.92);
  const along = index - (FRAME_COUNT - 1) / 2 + (0.5 - progress) * 5;

  // The source strip: a long ribbon that curves away from the viewer.
  const strip = {
    x: along * 0.98,
    y: Math.sin(along * 0.42) * 0.75,
    z: -Math.abs(along) * 0.34,
    ry: -along * 0.055,
    rz: Math.cos(along * 0.42) * 0.3,
  };
  if (!kept) {
    return { ...strip, y: strip.y - lift * 1.1, z: strip.z - lift * 1.6 - join * 4, scale: 1, mark: 0, opacity: 1 - lift * 0.55 - join * 0.45 };
  }
  const row = slot - (KEPT.length - 1) / 2;
  const up = { x: strip.x * (1 - lift * 0.45) + row * 0.55 * lift, y: strip.y * (1 - lift * 0.6) + lift * 0.75, z: strip.z + lift * 1.1 };
  return {
    x: up.x + (row * 0.6 - up.x) * join,
    y: up.y + (0 - up.y) * join,
    z: up.z + (0.3 - up.z) * join,
    ry: strip.ry * (1 - join),
    rz: strip.rz * (1 - Math.max(lift * 0.5, join)),
    scale: 1 - 0.4 * join,
    mark: ramp(progress, 0.2, 0.36) * (1 - join),
    opacity: 1,
  };
}
