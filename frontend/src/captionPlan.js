import { useEffect, useState } from 'react';
import { getJson, postJson } from './api';

const ACTIVE = new Set(['waiting', 'running', 'cancelling']);
// Several quick edits need only one plan.
const WAIT = 600;

/** The place of every caption word in the edit, or null until the server has found it. */
export function useCaptionPlan(result) {
  const id = result?.id;
  const revision = result?.revision;
  const needed = Boolean(id && result.timeline?.captions && result.timeline.caption_style === 'big_small');
  const [found, setFound] = useState(null);

  useEffect(() => {
    if (!needed) return undefined;
    let stopped = false;
    let timer = null;
    const pause = (time) => new Promise((resolve) => { timer = setTimeout(resolve, time); });
    const load = async () => {
      await pause(WAIT);
      // A job can still belong to the edit before this one, so ask again after it.
      for (let turn = 0; turn < 3 && !stopped; turn += 1) {
        const answer = await postJson(`/api/projects/${encodeURIComponent(id)}/caption-plan`, {});
        if (stopped) return;
        if (!answer.job_id) {
          setFound({ id, revision, plan: answer.plan });
          return;
        }
        let job;
        do {
          await pause(700);
          if (stopped) return;
          job = await getJson(`/api/jobs/${encodeURIComponent(answer.job_id)}`);
        } while (!stopped && ACTIVE.has(job.status));
        if (job.status === 'failed') return;
      }
    };
    // Without a plan, the player shows simple captions. That is not worth an error message.
    load().catch(() => {});
    return () => {
      stopped = true;
      clearTimeout(timer);
    };
  }, [id, revision, needed]);

  return needed && found?.id === id && found.revision === revision ? found.plan : null;
}
