import { useEffect, useRef, useState } from 'react';
import { getJson, postJson } from '../api';

function meaningText(meaning) {
  const open = [...(meaning?.found || []), ...(meaning?.leftovers || []), ...(meaning?.words || [])].filter((item) => !item.fine).length;
  if (open) return `${open} ${open === 1 ? 'place' : 'places'} in this edit may change the meaning. You find them in the Clip tab, under Meaning check.`;
  if (meaning?.waiting) return `${meaning.waiting} ${meaning.waiting === 1 ? 'cut is' : 'cuts are'} not checked for the meaning yet.`;
  return '';
}

export default function ExportDialog({ open, projectId, timeline, meaning, onClose, returnFocusRef }) {
  const dialogRef = useRef(null);
  const [check, setCheck] = useState(null);
  const [error, setError] = useState('');
  const [copyBusy, setCopyBusy] = useState(false);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open) {
      if (!dialog.open) dialog.showModal();
      setError('');
      getJson(`/api/projects/${encodeURIComponent(projectId)}/export/check`)
        .then(setCheck)
        .catch((err) => setError(err.message));
    } else if (dialog.open) {
      dialog.close();
      returnFocusRef?.current?.focus();
    }
  }, [open, projectId, returnFocusRef]);

  const handleClose = () => {
    onClose();
    returnFocusRef?.current?.focus();
  };

  const makeEditingCopy = async () => {
    setCopyBusy(true);
    setError('');
    try {
      const res = await postJson(`/api/projects/${encodeURIComponent(projectId)}/export/editing-copy`, {});
      const jobId = res.job_id;
      for (let i = 0; i < 300; i++) {
        const job = await getJson(`/api/jobs/${encodeURIComponent(jobId)}`);
        if (job.status === 'done') {
          const updated = await getJson(`/api/projects/${encodeURIComponent(projectId)}/export/check`);
          setCheck(updated);
          break;
        }
        if (job.status === 'failed' || job.status === 'cancelled') {
          throw new Error(job.error || 'Could not make an editing copy.');
        }
        await new Promise((r) => setTimeout(r, 1000));
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setCopyBusy(false);
    }
  };

  const shape = timeline?.shape || 'source';
  const notIncluded = [];
  if (timeline?.captions) notIncluded.push('Captions (import the SRT file separately)');
  if (shape !== 'source') notIncluded.push(`Shape (${shape === 'vertical' ? 'Vertical 9:16' : 'Square 1:1'})`);
  if (!timeline?.captions) notIncluded.push('Captions');
  if (timeline?.zooms?.length) notIncluded.push('Zooms');
  notIncluded.push('Loudness changes');

  return (
    <dialog
      ref={dialogRef}
      className="export-dialog"
      aria-labelledby="export-title"
      onCancel={(e) => {
        e.preventDefault();
        handleClose();
      }}
    >
      <div className="export-body">
        <h2 id="export-title">Export for an editor</h2>

        {error && <p className="problem" role="alert">{error}</p>}

        {meaningText(meaning) && <p className="problem" role="alert">{meaningText(meaning)}</p>}

        {(check?.warnings || []).map((warning, idx) => (
          <p key={idx} className="problem" role="alert">{warning}</p>
        ))}

        {check?.needs_editing_copy && !check?.has_editing_copy && (
          <button
            type="button"
            className="button quiet"
            disabled={copyBusy}
            onClick={makeEditingCopy}
          >
            {copyBusy ? 'Making editing copy' : 'Make an editing copy'}
          </button>
        )}

        <div className="export-links">
          <a
            className="button"
            href={`/api/projects/${encodeURIComponent(projectId)}/export/timeline.xml`}
            download
          >
            Premiere Pro (XML)
          </a>
          <a
            className="button"
            href={`/api/projects/${encodeURIComponent(projectId)}/export/timeline.fcpxml`}
            download
          >
            DaVinci Resolve (FCPXML)
          </a>
          <a
            className="button quiet"
            href={`/api/projects/${encodeURIComponent(projectId)}/export/captions.srt`}
            download
          >
            Captions (SRT)
          </a>
        </div>

        <div className="export-notes">
          <h3>Included</h3>
          <p className="hint">Cuts, order and sound.</p>
          <h3>Not included</h3>
          <ul>
            {notIncluded.map((item) => <li key={item} className="hint">{item}</li>)}
          </ul>
          <h3>How to open</h3>
          <ol>
            <li className="hint">Premiere Pro: File, Import, choose the XML.</li>
            <li className="hint">DaVinci Resolve: File, Import, Timeline, choose the FCPXML file.</li>
            <li className="hint">Captions in DaVinci Resolve: drag the SRT into the Media Pool, right-click it, then choose Insert Selected Subtitles to, Timeline Using Timecode. In Premiere Pro, import the SRT and drag it above the video.</li>
          </ol>
          <p className="hint">
            Keep the original video where it is. If the program cannot find it, choose the folder yourself.
          </p>
        </div>

        <div className="review-footer">
          <button type="button" className="button quiet" onClick={handleClose}>Close</button>
        </div>
      </div>
    </dialog>
  );
}
