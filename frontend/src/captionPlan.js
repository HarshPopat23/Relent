import { useEffect, useState } from 'react';
import { getJson, postJson } from './api';

const ACTIVE = new Set(['waiting', 'running', 'cancelling']);
/** True for a style whose words have their own places. "clean" is only one line at the bottom. */
export const isStyled = (timeline) => (timeline?.caption_style || 'clean') !== 'clean';
// The styles with a color, and the color that they have first. The same as in core/poster.py.
export const FIRST_COLORS = { spotlight: 'yellow', signature: 'red', magazine: 'yellow', marker: 'yellow', script: 'white' };
// The color of the word that is said, and of the other words. The same as COLORS in core/spotlight.py.
export const CAPTION_COLORS = {
  yellow: ['#FFD60A', '#FFFFFF'],
  green: ['#3DF07A', '#FFFFFF'],
  white: ['#FFFFFF', '#A9AFB6'],
  red: ['#FF3B30', '#FFFFFF'],
};
/** The words that are seen, in the order in which they are painted: small letters over the large word. */
export const paintOrder = (words, indexes) => [...indexes].sort((a, b) => Number(Boolean(words[b]?.key)) - Number(Boolean(words[a]?.key)));
// Several quick edits need only one plan.
const WAIT = 600;

/** The place of every caption word and what every zoom does, or null until the server has found it. */
export function useCaptionPlan(result) {
  const id = result?.id;
  const revision = result?.revision;
  // A corrected word needs a new plan too.
  const lines = result?.segments;
  const needed = Boolean(id && ((result.timeline?.captions && isStyled(result.timeline)) || result.timeline?.zooms?.length));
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
          setFound({ id, revision, lines, plan: answer.plan });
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
  }, [id, revision, lines, needed]);

  return needed && found?.id === id && found.revision === revision && found.lines === lines ? found.plan : null;
}
