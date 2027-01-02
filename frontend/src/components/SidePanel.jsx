import { useRef, useState } from 'react';
import { Download, Send } from 'lucide-react';
import CaptionDialog from './CaptionDialog';
import ColorDialog from './ColorDialog';
import ExportDialog from './ExportDialog';
import FindBox from './FindBox';
import Markdown from './Markdown';
import MeaningPanel from './MeaningPanel';
import ReviewPanel from './ReviewPanel';
import ZoomDialog from './ZoomDialog';

const LENGTHS = [['30 seconds', '30 second'], ['1 minute', '1 minute'], ['3 minutes', '3 minute']];
const NOTES = [['summary', 'Summary'], ['action_items', 'Action items'], ['key_decisions', 'Decisions'], ['open_questions', 'Open questions']];
const FILES = [['pdf', 'PDF'], ['markdown', 'Markdown'], ['summary', 'Summary'], ['transcript', 'Transcript']];

function ClipTab({
  busy,
  error,
  clip,
  job,
  revision,
  hasTimeline,
  proposal,
  timeline,
  segments,
  proposalSeconds,
  appliedBanner,
  onUndo,
  onMake,
  onRender,
  onCancel,
  onToggleProposal,
  onMoveProposalEdge,
  onToggleAllProposal,
  onListen,
  onPreviewProposal,
  onApplyProposal,
  onDiscardProposal,
  onAskAgain,
  onChooseVersion,
  onFindSheet,
  onFindAnswer,
  meaning,
  projectId,
}) {
  const [topic, setTopic] = useState('');
  const [length, setLength] = useState('1 minute');
  const [exportOpen, setExportOpen] = useState(false);
  const exportBtnRef = useRef(null);
  const request = topic.trim() && `${length} clip about ${topic.trim()}`;
  const submit = (event) => {
    event.preventDefault();
    if (request && !busy) onMake(request);
  };
  const percent = Math.round((job?.progress ?? 0) * 100);
  const waiting = job?.status === 'waiting';
  const cancelling = job?.status === 'cancelling';
  const staleRender = Boolean(
    clip && typeof clip.revision === 'number' && typeof revision === 'number' && clip.revision !== revision,
  );

  if (proposal) {
    return (
      <ReviewPanel
        proposal={proposal}
        timeline={timeline}
        segments={segments}
        revision={revision}
        seconds={proposalSeconds}
        busy={busy}
        error={error}
        onToggle={onToggleProposal}
        onMoveEdge={onMoveProposalEdge}
        onToggleAll={onToggleAllProposal}
        onListen={onListen}
        onPreview={onPreviewProposal}
        onApply={onApplyProposal}
        onDiscard={onDiscardProposal}
        onAskAgain={onAskAgain}
        onChooseVersion={onChooseVersion}
        onCheckMeaning={meaning.onCheck}
        checking={meaning.progress}
        checkNote={meaning.note}
        judging={meaning}
      />
    );
  }

  return (
    <>
      {appliedBanner && (
        <div className="applied-bar" role="status">
          <span>Applied.</span>
          <button type="button" className="button quiet tl-btn" onClick={onUndo}>Undo</button>
        </div>
      )}
      <form className="stack" onSubmit={submit}>
        <label htmlFor="topic">What should the clip be about?</label>
        <textarea id="topic" rows="3" value={topic} onChange={(event) => setTopic(event.target.value)} maxLength={400} placeholder="For example: why ice floats on water" />
        <fieldset>
          <legend>Length</legend>
          {LENGTHS.map(([label, value]) => (
            <label key={value}><input type="radio" name="length" checked={length === value} onChange={() => setLength(value)} /><span>{label}</span></label>
          ))}
        </fieldset>
        <button className="button" disabled={!topic.trim() || busy}>{busy ? 'Working' : 'Make the clip'}</button>
      </form>
      {hasTimeline && <FindBox request={request} busy={busy} onSheet={onFindSheet} onAnswer={onFindAnswer} />}
      {hasTimeline && (
        <div className="clip-actions">
          <button type="button" className="button quiet" disabled={busy} onClick={onRender}>
            Make video
          </button>
          <button
            ref={exportBtnRef}
            type="button"
            className="button quiet"
            onClick={() => setExportOpen(true)}
          >
            Export for an editor
          </button>
        </div>
      )}
      {hasTimeline && projectId && (
        <ExportDialog
          open={exportOpen}
          projectId={projectId}
          timeline={timeline}
          meaning={meaning.state}
          onClose={() => setExportOpen(false)}
          returnFocusRef={exportBtnRef}
        />
      )}
      {hasTimeline && <MeaningPanel {...meaning} segments={segments} onListen={onListen} />}
      <div aria-live="polite">
        {busy && (
          <div className="stack">
            <progress aria-label="Making the video" {...(waiting ? {} : { value: percent, max: 100 })} />
            <p className="hint">{waiting ? 'Waiting for the current job.' : (job?.stage || 'Working on your video.')}</p>
            {job && (
              <button type="button" className="button quiet" disabled={cancelling} onClick={() => onCancel(job.id)}>
                {cancelling ? 'Cancelling' : 'Cancel'}
              </button>
            )}
          </div>
        )}
      </div>
      {error && <p className="problem" role="alert">{error}</p>}
      {staleRender && (
        <p className="hint" role="status">Your edit changed since this video was made.</p>
      )}
      {clip && (
        <div className="result">
          <a className="button" href={clip.reel_url} download="relent-clip.mp4"><Download size={18} aria-hidden="true" />Download clip</a>
          <h3>What the clip says</h3>
          <p>{clip.script}</p>
          <p className="hint">Watch the clip before you post it. A cut can drop words that change the meaning.</p>
        </div>
      )}
    </>
  );
}

function AskTab({ busy, error, history, onAsk }) {
  const [question, setQuestion] = useState('');
  const submit = async (event) => {
    event.preventDefault();
    if (!question.trim() || busy) return;
    if (await onAsk(question.trim())) setQuestion('');
  };
  return (
    <>
      <div className="answers" aria-live="polite">
        {!history.length && !busy && <p className="hint">Ask about anything said in the video. Answers come from the transcript.</p>}
        {history.map((item, index) => (
          <article key={index}><h3>{item.question}</h3><Markdown text={item.answer} /></article>
        ))}
        {busy && <p className="hint">Looking through the transcript.</p>}
      </div>
      {error && <p className="problem" role="alert">{error}</p>}
      <form className="ask" onSubmit={submit}>
        <label className="hidden" htmlFor="question">Your question</label>
        <input id="question" value={question} onChange={(event) => setQuestion(event.target.value)} placeholder="Ask a question" />
        <button className="button icon" aria-label="Ask" disabled={!question.trim() || busy}><Send size={18} aria-hidden="true" /></button>
      </form>
    </>
  );
}

function NotesTab({ result, onLook, lookBusy, lookJob, onSeek }) {
  const [describe, setDescribe] = useState(false);
  const [askPermission, setAskPermission] = useState(false);
  const seen = result.seen || [];
  const estShots = Math.max(1, Math.round((result.seconds || 60) / 20));

  const triggerLook = (allowOnline = false) => {
    if (describe && result.llm_is_local === false && !allowOnline) {
      setAskPermission(true);
      return;
    }
    setAskPermission(false);
    onLook?.({ describe, allow_online: allowOnline });
  };

  return (
    <>
      {NOTES.map(([key, label]) => result[key] && <article key={key} className="note"><h3>{label}</h3><Markdown text={result[key]} /></article>)}
      <h3>Download</h3>
      <div className="files">{FILES.map(([format, label]) => <a key={format} href={`/api/projects/${result.id}/download/${format}`} download>{label}</a>)}</div>

      {result.timeline && (
        <div className="shots-section">
          <h3>Shots</h3>
          <label className="shots-opt">
            <input type="checkbox" checked={describe} onChange={(e) => setDescribe(e.target.checked)} />
            <span>Also describe each shot (~{estShots * 7}s for ~{estShots} shots)</span>
          </label>
          <button type="button" className="button quiet" disabled={lookBusy} onClick={() => triggerLook(false)}>
            {lookBusy ? (lookJob?.stage || 'Looking at shots') : 'Look at the picture'}
          </button>
          {askPermission && (
            <div className="problem review-stale" role="alert">
              <p>Pictures would leave this computer and be sent to {result.llm_host || 'the configured AI service'}.</p>
              <div className="review-bulk">
                <button type="button" className="button tl-btn" onClick={() => triggerLook(true)}>Allow for this run</button>
                <button type="button" className="button quiet tl-btn" onClick={() => setAskPermission(false)}>Cancel</button>
              </div>
            </div>
          )}
          {seen.length > 0 && (
            <>
              <ul className="shots-list">
                {seen.map((shot, idx) => (
                  <li key={idx} className="shot-card">
                    <button type="button" className="shot-thumb-btn" onClick={() => onSeek?.(shot.start)}>
                      {shot.thumb && <img src={shot.thumb} alt={`Shot at ${Math.round(shot.start)} seconds`} />}
                    </button>
                    <div className="shot-meta">
                      <time>{Math.floor(shot.start / 60)}:{String(Math.floor(shot.start % 60)).padStart(2, '0')}</time>
                      {shot.description && <p>{shot.description}</p>}
                      {shot.screen_text && <p className="hint">{shot.screen_text}</p>}
                    </div>
                  </li>
                ))}
              </ul>
              <p className="hint">Written by AI from one picture of each shot. It can be wrong.</p>
            </>
          )}
        </div>
      )}
    </>
  );
}

const EXAMPLES = [
  '/caption',
  '/zoom',
  '/color',
  'Cut the part about ...',
  'Keep only the opening and the ending',
  'Remove pauses and ums',
  'Zoom when he says ...',
  'Make it warmer',
  'Add captions',
  'Make it vertical',
];

const CAPTION_COMMAND = /^\/captions?$/i;
const ZOOM_COMMAND = /^\/zooms?$/i;
const COLOR_COMMAND = /^\/colou?rs?$/i;

function EditTab({
  busy,
  error,
  job,
  message,
  proposal,
  timeline,
  segments,
  revision,
  proposalSeconds,
  history,
  hasTimeline,
  onSuggest,
  onCancel,
  onToggleProposal,
  onMoveProposalEdge,
  onToggleAllProposal,
  onListen,
  onPreviewProposal,
  onApplyProposal,
  onDiscardProposal,
  onAskAgain,
  meaning,
  projectId,
  editFrame,
  onSetCaptions,
  onSetZooms,
  onSetColor,
  onUndo,
}) {
  const [request, setRequest] = useState('');
  const [captionsOpen, setCaptionsOpen] = useState(false);
  const [zoomsOpen, setZoomsOpen] = useState(false);
  const [colorOpen, setColorOpen] = useState(false);
  const [note, setNote] = useState('');
  // The message belongs to one state of the edit. After any other change its Undo would undo that.
  const [noteFor, setNoteFor] = useState(null);
  const inputRef = useRef(null);

  const openCaptions = () => {
    setRequest('');
    setNote('');
    setCaptionsOpen(true);
  };
  // The window opens as soon as the whole command is there.
  const type = (text) => {
    if (hasTimeline && CAPTION_COMMAND.test(text.trim())) openCaptions();
    else if (hasTimeline && ZOOM_COMMAND.test(text.trim())) {
      setRequest('');
      setNote('');
      setZoomsOpen(true);
    } else if (hasTimeline && COLOR_COMMAND.test(text.trim())) {
      setRequest('');
      setNote('');
      setColorOpen(true);
    } else setRequest(text);
  };
  const submit = (event) => {
    event.preventDefault();
    const text = request.trim();
    if (!text || busy) return;
    if (text.startsWith('/')) {
      setNote(`Relent does not know ${text.split(/\s/)[0]}. You can use /caption, /zoom and /color.`);
      setNoteFor(null);
      return;
    }
    setNote('');
    onSuggest(text);
  };
  const applyCaptions = async (settings, label) => {
    // When it did not work, the page shows the reason at the top.
    const saved = await onSetCaptions(settings);
    if (!saved) return;
    setNote(settings.captions ? `Captions: ${label}, on the whole edit. Choose "Make video" in the Clip tab to get it.` : 'Captions are off.');
    setNoteFor(saved.revision);
  };

  const applyColor = async (settings, label) => {
    const saved = await onSetColor(settings);
    if (!saved) return;
    const where = settings.clip === undefined ? 'the whole edit' : 'this piece';
    setNote(settings.look ? `Color: ${label}, on ${where}. Play “Your edit” to see it.` : `There is no color on ${where} now.`);
    setNoteFor(saved.revision);
  };

  const applyZooms = async (zooms, label) => {
    const saved = await onSetZooms(zooms);
    if (!saved) return;
    const count = `${zooms.length} zoom${zooms.length === 1 ? '' : 's'}`;
    setNote(zooms.length ? `${label}: ${count}. Play “Your edit” to see ${zooms.length === 1 ? 'it' : 'them'}. Click a zoom under the timeline to change it.` : 'There are no zooms now.');
    setNoteFor(saved.revision);
  };

  if (proposal) {
    return (
      <ReviewPanel
        proposal={proposal}
        timeline={timeline}
        segments={segments}
        revision={revision}
        seconds={proposalSeconds}
        busy={busy}
        error={error}
        onToggle={onToggleProposal}
        onMoveEdge={onMoveProposalEdge}
        onToggleAll={onToggleAllProposal}
        onListen={onListen}
        onPreview={onPreviewProposal}
        onApply={onApplyProposal}
        onDiscard={onDiscardProposal}
        onAskAgain={onAskAgain}
        onCheckMeaning={meaning.onCheck}
        checking={meaning.progress}
        checkNote={meaning.note}
        judging={meaning}
      />
    );
  }

  return (
    <>
      <form className="stack" onSubmit={submit}>
        <label htmlFor="edit-chat-input">What should Relent change?</label>
        <textarea
          id="edit-chat-input"
          ref={inputRef}
          rows="3"
          maxLength={500}
          value={request}
          onChange={(event) => type(event.target.value)}
          placeholder="Describe an edit, or write /caption, /zoom or /color"
        />
        <p className="hint">Relent can cut, bring back, keep and reorder parts, remove pauses and ums, add captions, zooms and color, and change the shape.</p>
        <button className="button" disabled={!request.trim() || busy || !hasTimeline}>
          {busy ? 'Planning edits' : 'Suggest edits'}
        </button>
      </form>
      <div className="edit-examples" role="group" aria-label="Examples">
        {EXAMPLES.map((example) => (
          <button
            key={example}
            type="button"
            className="button quiet tl-btn"
            disabled={!hasTimeline && example.startsWith('/')}
            onClick={() => type(example)}
          >
            {example}
          </button>
        ))}
      </div>
      {busy && job && (
        <div className="stack" aria-live="polite">
          <progress aria-label="Planning edits" value={Math.round((job.progress ?? 0) * 100)} max={100} />
          <p className="hint">{job.stage || 'Planning edits.'}</p>
          <button type="button" className="button quiet tl-btn" onClick={() => onCancel(job.id)}>Cancel</button>
        </div>
      )}
      {note && (noteFor === null || noteFor === revision) && (
        <div className="applied-bar" role="status">
          <span>{note}</span>
          {noteFor !== null && (
            <button type="button" className="button quiet tl-btn" onClick={() => { setNote(''); onUndo(); }}>Undo</button>
          )}
        </div>
      )}
      {colorOpen && (
        <ColorDialog
          projectId={projectId}
          timeline={timeline}
          at={editFrame}
          onApply={applyColor}
          onClose={() => { setColorOpen(false); inputRef.current?.focus(); }}
        />
      )}
      {zoomsOpen && (
        <ZoomDialog
          projectId={projectId}
          timeline={timeline}
          onApply={applyZooms}
          onClose={() => { setZoomsOpen(false); inputRef.current?.focus(); }}
        />
      )}
      {captionsOpen && (
        <CaptionDialog
          projectId={projectId}
          timeline={timeline}
          editFrame={editFrame}
          onApply={applyCaptions}
          onClose={() => { setCaptionsOpen(false); inputRef.current?.focus(); }}
        />
      )}
      {message && <p className="hint" role="status">{message}</p>}
      {error && <p className="problem" role="alert">{error}</p>}
      {hasTimeline && <MeaningPanel {...meaning} segments={segments} onListen={onListen} />}
      {history?.length > 0 && (
        <div className="edit-history">
          <h3>Past requests</h3>
          <ul>
            {[...history].reverse().map((item, idx) => (
              <li key={idx}>
                <span>{item.request}</span>
                <span className="review-tag">{item.status}</span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </>
  );
}

export default function SidePanel(props) {
  const [tab, setTab] = useState('clip');
  const tabs = { clip: 'Clip', edit: 'Edit', ask: 'Ask', notes: 'Notes' };
  const move = (event) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
    if (!step) return;
    const names = Object.keys(tabs);
    const next = names[(names.indexOf(tab) + step + names.length) % names.length];
    setTab(next);
    document.getElementById(`tab-${next}`).focus();
  };
  return (
    <section className="panel side">
      <div className="tabs" role="tablist" aria-label="Tools" onKeyDown={move}>
        {Object.entries(tabs).map(([name, label]) => (
          <button key={name} id={`tab-${name}`} type="button" role="tab" aria-selected={tab === name} aria-controls={`panel-${name}`} tabIndex={tab === name ? 0 : -1} onClick={() => setTab(name)}>{label}</button>
        ))}
      </div>
      <div id="panel-clip" role="tabpanel" aria-labelledby="tab-clip" className="body" hidden={tab !== 'clip'}><ClipTab {...props.clip} projectId={props.result?.id} /></div>
      <div id="panel-edit" role="tabpanel" aria-labelledby="tab-edit" className="body" hidden={tab !== 'edit'}><EditTab {...props.edit} /></div>
      <div id="panel-ask" role="tabpanel" aria-labelledby="tab-ask" className="body" hidden={tab !== 'ask'}><AskTab {...props.ask} /></div>
      <div id="panel-notes" role="tabpanel" aria-labelledby="tab-notes" className="body" hidden={tab !== 'notes'}><NotesTab result={props.result} {...props.notes} /></div>
    </section>
  );
}
