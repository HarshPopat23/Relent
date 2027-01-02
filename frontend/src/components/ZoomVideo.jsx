import { useEffect, useState } from 'react';
import { Pause, Play, Volume2, VolumeX } from 'lucide-react';
import { clock } from '../time';
import { videoStyle, zoomAt } from '../zoom';
import { cropBox, framesToSeconds, parseRate, plannedCenter } from '../timelineMath';

/** Zooms the player while it plays (and the colored picture over it, "also"), and gives it its own buttons: the ones of the browser would get
 * bigger with the picture. It draws nothing else, so the picture stays the real video. */
export default function ZoomVideo({ video, also, timeline, plan, picture, center, editFrame, total }) {
  const [playing, setPlaying] = useState(false);
  const [muted, setMuted] = useState(false);

  useEffect(() => {
    const element = video.current;
    if (!element) return undefined;
    const { fps } = parseRate(timeline.rate);
    let timer = null;
    const look = () => {
      // The picture that is there now, not the next one.
      const frame = Math.floor(element.currentTime * fps + 0.1);
      const middle = timeline.crop_x ?? center ?? plannedCenter(timeline, plan.crops, frame) ?? 0.5;
      const crop = cropBox(timeline.shape, middle, picture.width, picture.height);
      const size = { width: element.clientWidth, height: element.clientHeight };
      const style = videoStyle(zoomAt(plan.moves, frame), size, picture, crop);
      Object.assign(element.style, style);
      if (also?.current) Object.assign(also.current.style, style);
      timer = element.paused ? null : requestAnimationFrame(look);
    };
    const again = () => {
      cancelAnimationFrame(timer);
      setPlaying(!element.paused);
      setMuted(element.muted);
      look();
    };
    again();
    const events = ['play', 'pause', 'seeked', 'timeupdate', 'volumechange'];
    events.forEach((name) => element.addEventListener(name, again));
    window.addEventListener('resize', again);
    const click = () => {
      if (element.paused) element.play().catch(() => {});
      else element.pause();
    };
    element.addEventListener('click', click);
    return () => {
      cancelAnimationFrame(timer);
      events.forEach((name) => element.removeEventListener(name, again));
      window.removeEventListener('resize', again);
      element.removeEventListener('click', click);
      Object.assign(element.style, videoStyle(null, {}, {}, null));
    };
  }, [video, also, timeline, plan, picture, center]);

  const toggle = () => {
    const element = video.current;
    if (element.paused) element.play().catch(() => {});
    else element.pause();
  };
  return (
    <div className="player-bar">
      <button type="button" className="button icon" aria-label={playing ? 'Pause' : 'Play'} onClick={toggle}>
        {playing ? <Pause size={18} aria-hidden="true" /> : <Play size={18} aria-hidden="true" />}
      </button>
      <span>{clock(framesToSeconds(timeline, editFrame))} / {clock(framesToSeconds(timeline, total))}</span>
      <button type="button" className="button icon" aria-label={muted ? 'Sound on' : 'Sound off'} onClick={() => { video.current.muted = !video.current.muted; }}>
        {muted ? <VolumeX size={18} aria-hidden="true" /> : <Volume2 size={18} aria-hidden="true" />}
      </button>
    </div>
  );
}
