import { useRef } from 'react';
import CopyPaste from './CopyPaste';

/** Claude finds the clip in a chat. It is slower to use than the local model, but often better. */
export default function FindBox({ request, busy, onSheet, onAnswer }) {
  // The answer belongs to the request that was copied, also when the text above changed since then.
  const copied = useRef('');
  const copy = async () => {
    const made = await onSheet(request);
    copied.current = request;
    return { text: made.text, note: 'Copied the transcript and your request.' };
  };
  return (
    <section className="judge-box" aria-label="Find with Claude">
      <p className="hint">Or let Claude find the clip in a chat. You paste the transcript there yourself.</p>
      <CopyPaste
        copyLabel="Find with Claude"
        placeholder={'Paste the answer of Claude here. It starts with {"request":'}
        busy={busy}
        canCopy={Boolean(request)}
        onSheet={copy}
        onAnswer={(text) => onAnswer(copied.current || request, text)}
      />
    </section>
  );
}
