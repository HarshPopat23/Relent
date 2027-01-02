import { useEffect, useState } from 'react';
import { makePainter, tableAt } from '../color';
import { parseRate } from '../timelineMath';

/** The picture of the player with its colors. The video plays under it, and captions stand over it. */
export default function ColorLayer({ video, canvas, timeline, plan }) {
  const [broken, setBroken] = useState(false);

  useEffect(() => {
    const element = video.current;
    if (!element || !canvas.current) return undefined;
    const painter = makePainter(canvas.current);
    if (!painter) {
      setBroken(true);
      return undefined;
    }
    painter.load(plan.tables, plan.points);
    const { fps } = parseRate(timeline.rate);
    const hasFrames = typeof element.requestVideoFrameCallback === 'function';
    let next = null;
    const paint = (seconds) => painter.paint(element, tableAt(plan, timeline, Math.floor(seconds * fps + 0.1)));
    const ask = () => {
      next = hasFrames ? element.requestVideoFrameCallback(step) : requestAnimationFrame(step);
    };
    const step = (_, facts) => {
      // The time of the picture that is there now. currentTime can be a little further.
      paint(facts?.mediaTime ?? element.currentTime);
      ask();
    };
    const again = (event) => { if (element.paused || event?.type === 'seeked') paint(element.currentTime); };
    again();
    ask();
    const events = ['seeked', 'pause', 'loadeddata'];
    events.forEach((name) => element.addEventListener(name, again));
    return () => {
      events.forEach((name) => element.removeEventListener(name, again));
      if (hasFrames) element.cancelVideoFrameCallback(next);
      else cancelAnimationFrame(next);
    };
  }, [video, canvas, timeline, plan]);

  if (broken) return <p className="color-broken hint">This browser cannot show the colors here. The finished video has them.</p>;
  return <canvas ref={canvas} className="color-layer" aria-hidden="true" />;
}
