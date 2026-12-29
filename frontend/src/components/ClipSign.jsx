import { CircleCheck, Eye } from 'lucide-react';

/** Can the user trust the start and the end of this clip? The server compared several readings. */
export default function ClipSign({ check }) {
  if (!check) return null;
  const Icon = check.sure ? CircleCheck : Eye;
  return (
    <p className={`clip-sign${check.sure ? ' is-sure' : ''}`} role="status">
      <Icon size={16} aria-hidden="true" />
      <span>
        <strong>{check.sure ? 'Sure.' : 'Please check.'}</strong> {check.why}
        {check.sure ? ' Listen once before you use it.' : ' Listen to the start and the end.'}
      </span>
    </p>
  );
}
