import { useEffect, useState } from 'react';
import { clock } from '../time';

/** Honest progress: real upload percentage, then real background job stage and progress. */
export default function Working({ uploadPercent, job, onCancel }) {
  const [seconds, setSeconds] = useState(0);
  const created = job?.created_at;
  useEffect(() => {
    // Count from the start of the job, so a reload does not begin again at zero.
    const started = Date.parse(created ?? '') || Date.now();
    const count = () => setSeconds(Math.max(0, (Date.now() - started) / 1000));
    const first = setTimeout(count, 0);
    const timer = setInterval(count, 1000);
    return () => {
      clearTimeout(first);
      clearInterval(timer);
    };
  }, [created]);

  const uploading = uploadPercent !== null && uploadPercent < 100;
  const waiting = !uploading && job?.status === 'waiting';
  const cancelling = !uploading && job?.status === 'cancelling';
  const percent = Math.round((job?.progress ?? 0) * 100);

  let heading = 'Reading your video';
  if (uploading) heading = `Uploading, ${uploadPercent}%`;
  else if (waiting) heading = 'Waiting for the current job';
  else if (cancelling) heading = 'Cancelling';
  else if (job?.stage) heading = job.stage;

  return (
    <section className="working">
      <h1 role="status">{heading}</h1>
      <progress
        aria-label="Progress"
        {...(uploading
          ? { value: uploadPercent, max: 100 }
          : waiting
            ? {}
            : { value: percent, max: 100 })}
      />
      <p className="clock">
        {clock(seconds)}
        {!uploading && !waiting && job ? ` · ${percent}%` : ''}
      </p>
      <p className="lead">
        {waiting
          ? 'Another job is running right now. This one will start automatically.'
          : 'Relent transcribes the speech, writes the notes and prepares the search. You can reload this page and it will keep running.'}
      </p>
      {job && (
        <div className="working-actions">
          <button
            type="button"
            className="button quiet"
            disabled={cancelling}
            onClick={() => onCancel(job.id)}
          >
            {cancelling ? 'Cancelling' : 'Cancel'}
          </button>
        </div>
      )}
    </section>
  );
}
