import { useId, useState } from 'react';
import { FileVideo } from 'lucide-react';

// Keep this list the same as VIDEO_MEDIA_TYPES and AUDIO_ONLY_EXTS in the backend.
const ACCEPTED_EXTENSIONS = [
  '.mp4', '.mov', '.m4v', '.mkv', '.avi', '.webm',
  '.mp3', '.wav', '.m4a', '.aac', '.flac',
];

export default function InputStation({ onProcess, disabled }) {
  const [file, setFile] = useState(null);
  const [fileError, setFileError] = useState('');
  const [dragging, setDragging] = useState(false);
  const [link, setLink] = useState('');
  const [path, setPath] = useState('');
  const id = useId();

  const chooseFile = (chosen) => {
    if (!chosen) return;
    const extension = chosen.name.slice(chosen.name.lastIndexOf('.')).toLowerCase();
    const accepted = ACCEPTED_EXTENSIONS.includes(extension);
    setFile(accepted ? chosen : null);
    setFileError(accepted ? '' : 'That file type does not work here. Choose an MP4, MOV, M4V, MKV, AVI, WebM or common audio file.');
  };

  const send = (event, payload) => {
    event.preventDefault();
    if (!disabled) onProcess(payload);
  };

  return (
    <section className="start">
      <h1>Add a video</h1>
      <p className="lead">Relent writes down every sentence, then cuts the parts you ask for. English speech only.</p>
      <form onSubmit={(event) => file && send(event, { type: 'file', file })}>
        <label
          className={`drop${dragging ? ' is-over' : ''}`}
          onDragOver={(event) => { event.preventDefault(); setDragging(true); }}
          onDragLeave={() => setDragging(false)}
          onDrop={(event) => { event.preventDefault(); setDragging(false); chooseFile(event.dataTransfer.files[0]); }}
        >
          <input type="file" accept={ACCEPTED_EXTENSIONS.join(',')} onChange={(event) => chooseFile(event.target.files[0])} />
          <FileVideo size={34} strokeWidth={1.5} aria-hidden="true" />
          <strong>{file ? file.name : 'Drop a video here, or choose a file'}</strong>
          <span>{file ? `${(file.size / 1048576).toFixed(1)} MB. Choose again to change it.` : 'MP4, MOV, M4V, MKV, AVI, WebM or audio'}</span>
        </label>
        {fileError && <p className="problem" role="alert">{fileError}</p>}
        <button className="button" disabled={!file || disabled}>Read this video</button>
      </form>
      <details>
        <summary>Use a YouTube link or a file in the media folder</summary>
        <form className="line" onSubmit={(event) => send(event, { type: 'url', source: link.trim() })}>
          <label htmlFor={`${id}-link`}>YouTube link</label>
          <input id={`${id}-link`} type="url" required value={link} onChange={(event) => setLink(event.target.value)} placeholder="https://youtu.be/..." />
          <button className="button quiet" disabled={!link.trim() || disabled}>Read link</button>
          <small>Only use videos you own or have permission to edit. Uploading the original file is more reliable.</small>
        </form>
        <form className="line" onSubmit={(event) => send(event, { type: 'url', source: path.trim() })}>
          <label htmlFor={`${id}-path`}>File in the media folder</label>
          <input id={`${id}-path`} required value={path} onChange={(event) => setPath(event.target.value)} placeholder="lecture.mp4" />
          <button className="button quiet" disabled={!path.trim() || disabled}>Read file</button>
          <small>The folder is set by RELENT_MEDIA_ROOT in your .env file.</small>
        </form>
      </details>
    </section>
  );
}
