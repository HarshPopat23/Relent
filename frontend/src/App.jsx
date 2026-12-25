import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import InputStation from './components/InputStation';
import ProjectList from './components/ProjectList';
import SidePanel from './components/SidePanel';
import Transcript from './components/Transcript';
import Viewer from './components/Viewer';
import Working from './components/Working';
import { deleteJson, getJson, patchJson, postJson } from './api';
import { uploadVideo } from './upload';

const ACTIVE_STATUSES = new Set(['waiting', 'running', 'cancelling']);

function readProjectParam() {
  const params = new URLSearchParams(window.location.search);
  return params.get('project') || '';
}

function setProjectParam(projectId) {
  const url = new URL(window.location.href);
  if (projectId) url.searchParams.set('project', projectId);
  else url.searchParams.delete('project');
  window.history.pushState({}, '', `${url.pathname}${url.search}`);
}

export default function App() {
  const [online, setOnline] = useState(null);
  const [projects, setProjects] = useState([]);
  const [result, setResult] = useState(null);
  const [processJob, setProcessJob] = useState(null);
  const [clipJob, setClipJob] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [uploadPercent, setUploadPercent] = useState(null);
  const [error, setError] = useState('');
  const [chat, setChat] = useState({ busy: false, error: '', history: [] });
  const [clip, setClip] = useState({ busy: false, error: '', data: null });
  const [view, setView] = useState('source');
  const [time, setTime] = useState(0);
  const video = useRef(null);
  const pollTimers = useRef({});
  const unmounted = useRef(false);

  const stopPolling = useCallback((jobId) => {
    const timer = pollTimers.current[jobId];
    if (timer) {
      clearTimeout(timer);
      delete pollTimers.current[jobId];
    }
  }, []);

  const loadProjects = useCallback(async () => {
    try {
      const data = await getJson('/api/projects');
      if (!unmounted.current) setProjects(data.projects || []);
    } catch {
      // Health banner handles offline state.
    }
  }, []);

  const openProject = useCallback(async (projectId, { pushUrl = true } = {}) => {
    setError('');
    try {
      const data = await getJson(`/api/projects/${encodeURIComponent(projectId)}`);
      if (unmounted.current) return;
      setResult(data);
      setChat({ busy: false, error: '', history: data.chat_history || [] });
      const latestClip = data.clips?.length ? data.clips[data.clips.length - 1] : null;
      setClip({ busy: false, error: '', data: latestClip });
      setView('source');
      setTime(0);
      if (pushUrl) setProjectParam(data.id);
    } catch (problem) {
      if (!unmounted.current) setError(problem.message);
    }
  }, []);

  const pollJob = useCallback((jobId, kind) => {
    stopPolling(jobId);
    const tick = async () => {
      try {
        const job = await getJson(`/api/jobs/${encodeURIComponent(jobId)}`);
        if (unmounted.current) return;
        if (kind === 'process') setProcessJob(job);
        else setClipJob(job);

        if (ACTIVE_STATUSES.has(job.status)) {
          pollTimers.current[jobId] = setTimeout(tick, 1000);
          return;
        }
        stopPolling(jobId);
        if (kind === 'process') {
          setProcessJob(null);
          setUploading(false);
          setUploadPercent(null);
          if (job.status === 'done' && job.result?.project_id) {
            await loadProjects();
            await openProject(job.result.project_id);
          } else if (job.status === 'failed') {
            setError(job.error || 'Could not process this video.');
          }
        } else {
          setClipJob(null);
          if (job.status === 'done' && job.project_id) {
            const data = await getJson(`/api/projects/${encodeURIComponent(job.project_id)}`);
            if (unmounted.current) return;
            const latestClip = data.clips?.length ? data.clips[data.clips.length - 1] : null;
            setResult(data);
            setClip({ busy: false, error: '', data: latestClip });
            video.current?.pause();
            if (latestClip) setView('clip');
          } else if (job.status === 'failed') {
            setClip((old) => ({ ...old, busy: false, error: job.error || 'No clip was made.' }));
          } else {
            setClip((old) => ({ ...old, busy: false }));
          }
        }
      } catch (problem) {
        if (unmounted.current) return;
        stopPolling(jobId);
        if (kind === 'process') {
          setProcessJob(null);
          setError(problem.message);
        } else {
          setClipJob(null);
          setClip((old) => ({ ...old, busy: false, error: problem.message }));
        }
      }
    };
    pollTimers.current[jobId] = setTimeout(tick, 0);
  }, [loadProjects, openProject, stopPolling]);

  const reset = useCallback(({ pushUrl = false } = {}) => {
    setResult(null);
    setError('');
    setChat({ busy: false, error: '', history: [] });
    setClip({ busy: false, error: '', data: null });
    setView('source');
    setTime(0);
    if (pushUrl) setProjectParam('');
  }, []);

  useEffect(() => {
    unmounted.current = false;
    const timers = pollTimers.current;
    fetch('/api/health')
      .then((response) => {
        if (!unmounted.current) setOnline(response.ok);
        if (response.ok) return loadProjects();
        return null;
      })
      .then(async () => {
        try {
          const jobsData = await getJson('/api/jobs');
          if (unmounted.current) return;
          const activeProcess = (jobsData.jobs || []).find(
            (job) => job.kind === 'process' && ACTIVE_STATUSES.has(job.status),
          );
          if (activeProcess) {
            setProcessJob(activeProcess);
            pollJob(activeProcess.id, 'process');
          }
          const initialProject = readProjectParam();
          if (initialProject) {
            await openProject(initialProject, { pushUrl: false });
            const activeClip = (jobsData.jobs || []).find(
              (job) =>
                job.kind === 'clip' &&
                job.project_id === initialProject &&
                ACTIVE_STATUSES.has(job.status),
            );
            if (activeClip && !unmounted.current) {
              setClip((old) => ({ ...old, busy: true, error: '' }));
              setClipJob(activeClip);
              pollJob(activeClip.id, 'clip');
            }
          }
        } catch {
          // Offline banner handles unreachable server.
        }
      })
      .catch(() => {
        if (!unmounted.current) setOnline(false);
      });

    const onPopState = () => {
      const id = readProjectParam();
      if (id) openProject(id, { pushUrl: false });
      else reset({ pushUrl: false });
    };
    window.addEventListener('popstate', onPopState);
    return () => {
      unmounted.current = true;
      window.removeEventListener('popstate', onPopState);
      Object.values(timers).forEach(clearTimeout);
    };
  }, [loadProjects, openProject, pollJob, reset]);

  const cancelJob = async (jobId) => {
    try {
      const data = await postJson(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, {});
      if (data.job?.kind === 'process') setProcessJob(data.job);
      else if (data.job?.kind === 'clip') setClipJob(data.job);
    } catch (problem) {
      setError(problem.message);
    }
  };

  const process = async (payload) => {
    reset({ pushUrl: true });
    setUploading(payload.type === 'file');
    setUploadPercent(payload.type === 'file' ? 0 : null);
    try {
      const data =
        payload.type === 'file'
          ? await uploadVideo('/api/process', payload.file, setUploadPercent)
          : await postJson('/api/process', { source: payload.source });
      setUploading(false);
      setUploadPercent(null);
      if (data.job_id) {
        setProcessJob({ id: data.job_id, kind: 'process', status: 'waiting', stage: '', progress: 0 });
        pollJob(data.job_id, 'process');
      }
    } catch (problem) {
      setUploading(false);
      setUploadPercent(null);
      setError(problem.message);
    }
  };

  const ask = async (question) => {
    if (!result?.id) return false;
    setChat((old) => ({ ...old, busy: true, error: '' }));
    try {
      const data = await postJson(`/api/projects/${encodeURIComponent(result.id)}/chat`, { question });
      setChat({ busy: false, error: '', history: data.history });
      return true;
    } catch (problem) {
      setChat((old) => ({ ...old, busy: false, error: problem.message }));
      return false;
    }
  };

  const makeClip = async (request) => {
    if (!result?.id) return;
    setClip((old) => ({ ...old, busy: true, error: '' }));
    try {
      const data = await postJson(`/api/projects/${encodeURIComponent(result.id)}/reel`, { request });
      if (!data.job_id) throw new Error('Could not start clipping job.');
      setClipJob({ id: data.job_id, kind: 'clip', status: 'waiting', stage: '', progress: 0 });
      pollJob(data.job_id, 'clip');
    } catch (problem) {
      setClip((old) => ({ ...old, busy: false, error: problem.message }));
    }
  };

  const renameProject = async (projectId, name) => {
    await patchJson(`/api/projects/${encodeURIComponent(projectId)}`, { name });
    await loadProjects();
  };

  const deleteProject = async (projectId) => {
    await deleteJson(`/api/projects/${encodeURIComponent(projectId)}`);
    await loadProjects();
  };

  const seek = (seconds) => {
    setView('source');
    setTime(seconds);
    if (video.current) video.current.currentTime = seconds;
  };

  const working = uploading || Boolean(processJob);
  const kept = useMemo(() => clip.data?.selected_segments ?? [], [clip.data]);
  const keptStarts = useMemo(() => new Set(kept.map((line) => line.start)), [kept]);

  return (
    <div className={`app${result && !working ? ' has-video' : ''}`}>
      <header className="top">
        <a className="wordmark" href="/">Relent</a>
        {result && !working && <h1>{result.name || result.title || 'Untitled video'}</h1>}
        {result && !working && (
          <button type="button" className="button quiet" onClick={() => reset({ pushUrl: true })}>
            New video
          </button>
        )}
      </header>
      {online === false && <p className="banner" role="alert">Relent is not running. Start it with <code>python server.py</code>, then reload this page.</p>}
      {error && <p className="banner" role="alert">{error}</p>}
      <main>
        {working && <Working uploadPercent={uploadPercent} job={processJob} onCancel={cancelJob} />}
        {!working && !result && (
          <>
            <InputStation onProcess={process} disabled={online === false} />
            <ProjectList
              projects={projects}
              onOpen={openProject}
              onRename={renameProject}
              onDelete={deleteProject}
            />
          </>
        )}
        {!working && result && (
          <div className="desk">
            <Transcript segments={result.segments ?? []} keptStarts={keptStarts} onSeek={seek} />
            <Viewer
              video={video} videoUrl={result.video_url} clipUrl={clip.data?.reel_url} view={view} onView={setView}
              segments={result.segments ?? []} kept={kept} time={time} onTime={setTime} onSeek={seek}
            />
            <SidePanel
              result={result}
              clip={{ busy: clip.busy, error: clip.error, clip: clip.data, job: clipJob, onMake: makeClip, onCancel: cancelJob }}
              ask={{ busy: chat.busy, error: chat.error, history: chat.history, onAsk: ask }}
            />
          </div>
        )}
      </main>
    </div>
  );
}
