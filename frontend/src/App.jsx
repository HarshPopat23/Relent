import { useEffect, useMemo, useRef, useState } from 'react';
import InputStation from './components/InputStation';
import SidePanel from './components/SidePanel';
import Transcript from './components/Transcript';
import Viewer from './components/Viewer';
import Working from './components/Working';
import { postJson } from './api';
import { uploadVideo } from './upload';

export default function App() {
  const [online, setOnline] = useState(null);
  const [result, setResult] = useState(null);
  const [working, setWorking] = useState(false);
  const [uploadPercent, setUploadPercent] = useState(null);
  const [error, setError] = useState('');
  const [chat, setChat] = useState({ busy: false, error: '', history: [] });
  const [clip, setClip] = useState({ busy: false, error: '', data: null });
  const [view, setView] = useState('source');
  const [time, setTime] = useState(0);
  const video = useRef(null);

  useEffect(() => {
    fetch('/api/health')
      .then((response) => setOnline(response.ok))
      .catch(() => setOnline(false));
  }, []);

  const reset = () => {
    setResult(null);
    setError('');
    setChat({ busy: false, error: '', history: [] });
    setClip({ busy: false, error: '', data: null });
    setView('source');
    setTime(0);
  };

  const closeVideo = () => {
    if (window.confirm('Close this video? Its notes, answers and clip will leave this page.')) reset();
  };

  const process = async (payload) => {
    reset();
    setWorking(true);
    setUploadPercent(payload.type === 'file' ? 0 : null);
    try {
      setResult(
        payload.type === 'file'
          ? await uploadVideo('/api/process', payload.file, setUploadPercent)
          : await postJson('/api/process', { source: payload.source }),
      );
    } catch (problem) {
      setError(problem.message);
    } finally {
      setWorking(false);
    }
  };

  const ask = async (question) => {
    setChat((old) => ({ ...old, busy: true, error: '' }));
    try {
      const data = await postJson('/api/chat', { question });
      setChat({ busy: false, error: '', history: data.history });
      return true;
    } catch (problem) {
      setChat((old) => ({ ...old, busy: false, error: problem.message }));
      return false;
    }
  };

  const makeClip = async (request) => {
    setClip((old) => ({ ...old, busy: true, error: '' }));
    try {
      const data = await postJson('/api/reel', { request });
      if (!data.reel_url) throw new Error('No clip was made. Try a different topic.');
      setClip({ busy: false, error: '', data });
      video.current?.pause();
      setView('clip');
    } catch (problem) {
      setClip((old) => ({ ...old, busy: false, error: problem.message }));
    }
  };

  const seek = (seconds) => {
    setView('source');
    setTime(seconds);
    if (video.current) video.current.currentTime = seconds;
  };

  const kept = useMemo(() => clip.data?.selected_segments ?? [], [clip.data]);
  const keptStarts = useMemo(() => new Set(kept.map((line) => line.start)), [kept]);

  return (
    <div className={`app${result ? ' has-video' : ''}`}>
      <header className="top">
        <a className="wordmark" href="/">Relent</a>
        {result && <h1>{result.title || 'Untitled video'}</h1>}
        {result && <button type="button" className="button quiet" onClick={closeVideo} disabled={clip.busy || chat.busy}>New video</button>}
      </header>
      {online === false && <p className="banner" role="alert">Relent is not running. Start it with <code>python server.py</code>, then reload this page.</p>}
      {error && <p className="banner" role="alert">{error}</p>}
      <main>
        {working && <Working uploadPercent={uploadPercent} />}
        {!working && !result && <InputStation onProcess={process} disabled={online === false} />}
        {result && (
          <div className="desk">
            <Transcript segments={result.segments ?? []} keptStarts={keptStarts} onSeek={seek} />
            <Viewer
              video={video} videoUrl={result.video_url} clipUrl={clip.data?.reel_url} view={view} onView={setView}
              segments={result.segments ?? []} kept={kept} time={time} onTime={setTime} onSeek={seek}
            />
            <SidePanel
              result={result}
              clip={{ busy: clip.busy, error: clip.error, clip: clip.data, onMake: makeClip }}
              ask={{ busy: chat.busy, error: chat.error, history: chat.history, onAsk: ask }}
            />
          </div>
        )}
      </main>
    </div>
  );
}
