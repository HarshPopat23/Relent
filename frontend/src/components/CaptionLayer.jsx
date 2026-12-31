import { useEffect, useState } from 'react';
import { cropBox, editSecond, plannedCenter, secondsToFrames } from '../timelineMath';

/** The caption words over the player, with the size and place that they have in the finished video. */
export default function CaptionLayer({ video, timeline, plan, picture }) {
  const [shown, setShown] = useState({ key: '', words: [], box: null });

  useEffect(() => {
    const element = video.current;
    if (!element || !picture.width) return undefined;
    let frame = null;
    const look = () => {
      const at = editSecond(timeline, element.currentTime);
      const words = at === null ? [] : plan.words.flatMap((word, index) => (at >= word.start && at < word.until ? [index] : []));
      const here = secondsToFrames(timeline, element.currentTime);
      const center = timeline.crop_x ?? plannedCenter(timeline, plan.crops, here) ?? 0.5;
      const key = `${words.join()} ${center}`;
      setShown((old) => (old.key === key ? old : {
        key,
        words,
        box: cropBox(timeline.shape, center, picture.width, picture.height),
      }));
      frame = element.paused ? null : requestAnimationFrame(look);
    };
    const again = () => {
      cancelAnimationFrame(frame);
      look();
    };
    look();
    const events = ['play', 'pause', 'seeked', 'timeupdate'];
    events.forEach((name) => element.addEventListener(name, again));
    return () => {
      cancelAnimationFrame(frame);
      events.forEach((name) => element.removeEventListener(name, again));
    };
  }, [video, timeline, plan, picture]);

  if (!picture.width) return null;
  const left = ((shown.box?.left ?? 0) * picture.width) / 100;
  const top = ((shown.box?.top ?? 0) * picture.height) / 100;
  const scale = ((shown.box?.width ?? 100) * picture.width) / 100 / plan.size[0];
  return (
    <svg className="caption-layer" viewBox={`0 0 ${picture.width} ${picture.height}`} preserveAspectRatio="xMidYMid meet" width="100%" height="100%" aria-hidden="true">
      <g transform={`translate(${left} ${top}) scale(${scale})`}>
        {shown.words.map((index) => {
          const word = plan.words[index];
          if (!word) return null;
          const depth = word.size * (0.05 + 0.05 * word.light);
          return (
            <text
              key={`${index}-${word.start}`}
              className={[word.dark && 'is-dark', word.still && 'is-still'].filter(Boolean).join(' ') || undefined}
              x={word.x}
              y={word.y}
              fontSize={word.size}
              textLength={word.width}
              lengthAdjust="spacing"
              style={word.dark ? undefined : { filter: `drop-shadow(0 0 ${depth}px rgb(0 0 0 / ${0.45 + 0.4 * word.light}))` }}
            >
              {word.text}
            </text>
          );
        })}
      </g>
    </svg>
  );
}
