import { useState } from 'react';
import { clock } from '../time';

export default function Viewer({ video, videoUrl, clipUrl, view, onView, segments, kept, time, onTime, onSeek }) {
  const [duration, setDuration] = useState(0);
  const [failedUrl, setFailedUrl] = useState(null);
  const total = duration || segments.at(-1)?.end || 1;
  const showClip = view === 'clip' && clipUrl;
  const jump = (event) => {
    const box = event.currentTarget.getBoundingClientRect();
    onSeek(((event.clientX - box.left) / box.width) * total);
  };
  return (
    <section className="viewer" aria-label="Video">
      {clipUrl && (
        <div className="switch" role="group" aria-label="Choose what to watch">
          <button type="button" aria-pressed={!showClip} onClick={() => onView('source')}>Original</button>
          <button type="button" aria-pressed={Boolean(showClip)} onClick={() => onView('clip')}>Your clip</button>
        </div>
      )}
      <div className="screen">
        {showClip && <video key={clipUrl} src={clipUrl} controls />}
        {videoUrl ? (
          <video
            ref={video}
            src={videoUrl}
            controls
            hidden={Boolean(showClip)}
            onLoadedMetadata={(event) => Number.isFinite(event.target.duration) && setDuration(event.target.duration)}
            onTimeUpdate={(event) => onTime(event.target.currentTime)}
            onError={() => setFailedUrl(videoUrl)}
          />
        ) : !showClip && <p className="empty">There is no picture for this source. The transcript and notes still work.</p>}
      </div>
      {failedUrl && failedUrl === videoUrl && !showClip && (
        <p className="problem" role="alert">Your browser cannot play this video format. The transcript and clips still work.</p>
      )}
      <div className="strip-wrap">
        <div className="strip" onClick={jump} aria-hidden="true">
          {segments.map((line) => (
            <i key={line.start} style={{ left: `${(line.start / total) * 100}%`, width: `${((line.end - line.start) / total) * 100}%` }} />
          ))}
          {kept.map((line) => (
            <i key={`kept-${line.start}`} className="kept" style={{ left: `${(line.start / total) * 100}%`, width: `max(3px, ${((line.end - line.start) / total) * 100}%)` }} />
          ))}
          <em style={{ left: `${Math.min(100, (time / total) * 100)}%` }} />
        </div>
        <p className="strip-times"><span>{clock(time)}</span><span>{kept.length ? `${kept.length} lines kept` : `${segments.length} lines`}</span><span>{clock(total)}</span></p>
      </div>
    </section>
  );
}
