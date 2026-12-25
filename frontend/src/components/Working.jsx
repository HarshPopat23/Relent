import { useEffect, useState } from 'react';
import { clock } from '../time';

/** Honest progress: a real upload percentage, then elapsed time. The server does not report steps. */
export default function Working({ uploadPercent }) {
  const [seconds, setSeconds] = useState(0);
  useEffect(() => {
    const started = Date.now();
    const timer = setInterval(() => setSeconds((Date.now() - started) / 1000), 1000);
    return () => clearInterval(timer);
  }, []);
  const uploading = uploadPercent !== null && uploadPercent < 100;
  return (
    <section className="working">
      <h1 role="status">{uploading ? `Uploading, ${uploadPercent}%` : 'Reading your video'}</h1>
      <progress aria-label="Progress" {...(uploading ? { value: uploadPercent, max: 100 } : {})} />
      <p className="clock">{clock(seconds)}</p>
      <p className="lead">Relent transcribes the speech, writes the notes and prepares the search. A long video can take several minutes. Keep this page open.</p>
    </section>
  );
}
