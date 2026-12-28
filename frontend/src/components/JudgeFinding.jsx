import { AlertTriangle, Play } from 'lucide-react';

/** One cut that Claude did not accept. With onRepair, one button does the whole repair. */
export default function JudgeFinding({ item, segments, busy, onKeepLines, onCutLines, onListen, onFine, onRepair }) {
  const name = ([first, last]) => {
    const text = segments[first]?.text.trim() ?? '';
    const short = text.length > 90 ? `${text.slice(0, 90)}…` : text;
    return last > first ? `“${short}” and ${last - first} more ${last - first === 1 ? 'line' : 'lines'}` : `“${short}”`;
  };
  return (
    <div className="review-warning">
      <AlertTriangle size={16} aria-hidden="true" />
      <div>
        {item.clumsy
          ? <p><strong>Claude: a clumsy start or end.</strong> {item.clumsy}</p>
          : <p><strong>Claude: the meaning changes.</strong>{item.believes && <> A viewer may think: “{item.believes}”</>}</p>}
        {item.meant && <p>Really: “{item.meant}”</p>}
        {item.bring_back.map((range) => (
          <div key={`back${range[0]}`}>
            <p>Missing: {name(range)}</p>
            {!onRepair && <button type="button" className="button quiet tl-btn" disabled={busy} onClick={() => onKeepLines(...range)}>Bring this back</button>}
          </div>
        ))}
        {item.cut_too.map((range) => (
          <div key={`cut${range[0]}`}>
            <p>Better without: {name(range)}</p>
            {!onRepair && <button type="button" className="button quiet tl-btn" disabled={busy} onClick={() => onCutLines(...range)}>Cut this too</button>}
          </div>
        ))}
        <div className="review-card-actions">
          {onRepair && (item.bring_back.length > 0 || item.cut_too.length > 0) && (
            <button type="button" className="button tl-btn" disabled={busy} onClick={() => onRepair(item.key)}>Repair this</button>
          )}
          <button type="button" className="button quiet tl-btn" onClick={() => onListen(item.line)}><Play size={14} aria-hidden="true" /> Listen</button>
          <button type="button" className="button quiet tl-btn" disabled={busy} onClick={() => onFine(item.key, true)}>It is fine</button>
        </div>
      </div>
    </div>
  );
}
