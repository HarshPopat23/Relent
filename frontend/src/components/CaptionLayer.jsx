import { useEffect, useState } from 'react';
import { CAPTION_COLORS, paintOrder } from '../captionPlan';
import { cropBox, editSecond, plannedCenter, secondsToFrames } from '../timelineMath';

/** A word or a drawn line of the styles in core/poster.py. Its letters and colors are in the plan. */
function PosterWord({ word, name }) {
  const still = word.still ? ' is-still' : '';
  if (word.path) {
    return (
      <g className={`poster-line${still}`} fill={word.ink[0]}>
        {word.path.map((shape, number) => <polygon key={number} points={shape.map((point) => point.join()).join(' ')} />)}
      </g>
    );
  }
  const [from, to] = word.ink;
  const much = Math.min(1, Math.max(0, (word.light - 0.2) / 0.45));
  const near = `drop-shadow(0 0 ${word.size * 0.04}px rgb(0 0 0 / ${0.5 + 0.4 * much}))`;
  // On a light picture a second shadow makes the edge of the letters stronger.
  const shadow = much > 0.1 ? `drop-shadow(0 0 ${word.size * 0.02}px rgb(0 0 0 / ${0.8 * much})) ${near}` : near;
  const glow = word.glow ? ` drop-shadow(0 0 ${word.size * 0.11}px ${to}70)` : '';
  return (
    <>
      {from !== to && (
        <linearGradient id={name} gradientUnits="userSpaceOnUse" x1="0" x2="0" y1={word.y - 0.72 * word.size} y2={word.y + 0.12 * word.size}>
          <stop stopColor={from} />
          <stop offset="1" stopColor={to} />
        </linearGradient>
      )}
      <text
        className={`is-poster ${word.key ? 'is-large' : 'is-other'}${still}`}
        x={word.x}
        y={word.y}
        fontSize={word.size}
        textLength={word.width}
        lengthAdjust="spacing"
        style={{
          fontFamily: `'Relent ${word.font}', serif`,
          fill: from === to ? from : `url(#${name})`,
          filter: word.dark ? undefined : shadow + glow,
        }}
      >
        {word.text}
      </text>
    </>
  );
}

/** The caption words over the player, with the size and place that they have in the finished video. */
export default function CaptionLayer({ video, timeline, plan, picture }) {
  const [shown, setShown] = useState({ key: '', words: [], said: [], box: null });
  const [bright, other] = CAPTION_COLORS[timeline.caption_color] || CAPTION_COLORS.yellow;

  useEffect(() => {
    const element = video.current;
    if (!element || !picture.width) return undefined;
    let frame = null;
    const look = () => {
      const at = editSecond(timeline, element.currentTime);
      const words = at === null ? [] : plan.words.flatMap((word, index) => (at >= word.start && at < word.until ? [index] : []));
      const here = secondsToFrames(timeline, element.currentTime);
      const center = timeline.crop_x ?? plannedCenter(timeline, plan.crops, here) ?? 0.5;
      const said = words.filter((index) => at >= plan.words[index].on && at < plan.words[index].off);
      const key = `${words.join()} ${said.join()} ${center}`;
      setShown((old) => (old.key === key ? old : {
        key,
        words,
        said,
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
        {paintOrder(plan.words, shown.words).map((index) => {
          const word = plan.words[index];
          if (!word) return null;
          if (word.font) return <PosterWord key={`${index}-${word.start}`} word={word} name={`poster-${index}`} />;
          if (word.on !== undefined) {
            const now = shown.said.includes(index);
            return (
              <text
                key={`${index}-${word.start}`}
                className={['is-spotlight', now && 'is-said', word.still && 'is-still'].filter(Boolean).join(' ')}
                x={word.x}
                y={word.y}
                fontSize={word.size}
                textLength={word.width}
                lengthAdjust="spacing"
                style={{
                  fill: now ? bright : other,
                  strokeWidth: word.size * 0.12,
                  filter: `drop-shadow(0 0 ${word.size * 0.05}px rgb(0 0 0 / .5))`,
                }}
              >
                {word.text}
              </text>
            );
          }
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
