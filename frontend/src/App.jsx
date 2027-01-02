import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import InputStation from './components/InputStation';
import ProjectList from './components/ProjectList';
import SidePanel from './components/SidePanel';
import Transcript from './components/Transcript';
import Viewer from './components/Viewer';
import Working from './components/Working';
import { deleteJson, getJson, patchJson, postJson } from './api';
import { cutPlaces, editFrameToSource, framesToSeconds, parseRate, secondsToFrames, totalFrames } from './timelineMath';
import { useCaptionPlan } from './captionPlan';
import { hasColor, useColorPlan } from './color';
import { uploadVideo } from './upload';

const AUTO_CHECKS = 12;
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

function isTypingTarget(target) {
  if (!target) return false;
  const tag = target.tagName;
  // Space must press a focused button, not play the video.
  return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || target.isContentEditable;
}

// How much is heard before and after each cut.
const TOUR_SECONDS = 4;

export default function App() {
  const [online, setOnline] = useState(null);
  const [projects, setProjects] = useState([]);
  const [result, setResult] = useState(null);
  const [processJob, setProcessJob] = useState(null);
  const [clipJob, setClipJob] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [uploadPercent, setUploadPercent] = useState(null);
  const [error, setError] = useState('');
  const [editBusy, setEditBusy] = useState(false);
  const [selectedClipId, setSelectedClipId] = useState(null);
  const [editFrame, setEditFrame] = useState(0);
  const [chat, setChat] = useState({ busy: false, error: '', history: [] });
  const [clip, setClip] = useState({ busy: false, error: '', data: null });
  // The Clip and Edit tabs share one job at a time, but each shows only its own problem.
  const [errorTab, setErrorTab] = useState('clip');
  const [proposalSeconds, setProposalSeconds] = useState(null);
  const [previewTimeline, setPreviewTimeline] = useState(null);
  const [editMessage, setEditMessage] = useState('');
  const [appliedBanner, setAppliedBanner] = useState(false);
  const [view, setView] = useState('source');
  const [time, setTime] = useState(0);
  const video = useRef(null);
  const pollTimers = useRef({});
  const editQueueRef = useRef(Promise.resolve());
  const pollJobRef = useRef(null);
  const resultRef = useRef(null);
  const unmounted = useRef(false);
  const listenEnd = useRef(null);
  const [tourAt, setTourAt] = useState(null);
  const [tourPlaying, setTourPlaying] = useState(false);
  const tourEnd = useRef(null);
  const [versions, setVersions] = useState([]);
  const [meaningJob, setMeaningJob] = useState(null);
  const [meaningNote, setMeaningNote] = useState('');
  const [renderBlocked, setRenderBlocked] = useState(false);

  resultRef.current = result;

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

  const applyTimelineState = useCallback((state) => {
    // The next edit in the queue can start before the page is drawn again.
    if (resultRef.current) resultRef.current = { ...resultRef.current, timeline: state.timeline, revision: state.revision };
    setResult((prev) => {
      if (!prev) return prev;
      return {
        ...prev,
        timeline: state.timeline,
        revision: state.revision,
        can_undo: state.can_undo,
        can_redo: state.can_redo,
        undo_label: state.undo_label,
        seconds: state.seconds,
        heard: state.heard,
        meaning: state.meaning,
        proposal: state.proposal === undefined ? prev.proposal : state.proposal,
      };
    });
    if (state.timeline?.clips?.length) {
      setSelectedClipId((prev) =>
        state.timeline.clips.some((c) => c.id === prev) ? prev : state.timeline.clips[0].id,
      );
      const maxFrame = totalFrames(state.timeline);
      setEditFrame((prev) => Math.min(prev, maxFrame));
    }
  }, []);

  const openProject = useCallback(async (projectId, { pushUrl = true } = {}) => {
    setError('');
    try {
      const data = await getJson(`/api/projects/${encodeURIComponent(projectId)}`);
      if (unmounted.current) return;
      setResult(data);
      setVersions([]);
      listenEnd.current = null;
      setSelectedClipId(data.timeline?.clips?.[0]?.id ?? null);
      setEditFrame(0);
      setChat({ busy: false, error: '', history: data.chat_history || [] });
      const latestClip = data.clips?.length ? data.clips[data.clips.length - 1] : null;
      setClip({ busy: false, error: '', data: latestClip });
      setView(data.timeline?.zooms?.length || hasColor(data.timeline) ? 'edit' : 'source');
      setTime(0);
      if (pushUrl) setProjectParam(data.id);
    } catch (problem) {
      if (!unmounted.current) setError(problem.message);
    }
  }, []);

  const enqueueEdit = useCallback((actionFn) => {
    editQueueRef.current = editQueueRef.current
      .catch(() => {})
      .then(async () => {
        const current = resultRef.current;
        if (!current?.id) return;
        setEditBusy(true);
        setError('');
        try {
          const response = await actionFn(current);
          if (response.status === 409) {
            await openProject(current.id, { pushUrl: false });
            setError('This project changed in another tab. It is up to date now.');
            return;
          }
          const data = await response.json().catch(() => null);
          if (!response.ok || !data || data.error) {
            throw new Error(data?.error || 'Could not save this edit.');
          }
          applyTimelineState(data);
          return data;
        } catch (problem) {
          if (!unmounted.current) setError(problem.message);
        } finally {
          if (!unmounted.current) setEditBusy(false);
        }
        return null;
      });
    return editQueueRef.current;
  }, [applyTimelineState, openProject]);

  const sendEdit = useCallback((op) => {
    const current = resultRef.current;
    if (
      op?.type === 'set' &&
      (op.shape === 'vertical' || op.shape === 'square') &&
      current?.id &&
      !(current.seen?.length)
    ) {
      postJson(`/api/projects/${encodeURIComponent(current.id)}/look`, { describe: false })
        .then((res) => {
          if (res.job_id) pollJobRef.current?.(res.job_id, 'look');
        })
        .catch(() => {});
    }
    return enqueueEdit((curr) =>
      fetch(`/api/projects/${encodeURIComponent(curr.id)}/edits`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ revision: curr.revision, op }),
      }),
    );
  }, [enqueueEdit]);

  const sendLineEdit = useCallback((lines) => enqueueEdit((current) =>
    fetch(`/api/projects/${encodeURIComponent(current.id)}/edits`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ revision: current.revision, lines }),
    }),
  ), [enqueueEdit]);

  // {line, word, was, text, everywhere}, or {changes} to take a correction back.
  const correctWord = useCallback(async (body) => {
    const current = resultRef.current;
    if (!current?.id) return null;
    const data = await postJson(`/api/projects/${encodeURIComponent(current.id)}/words`, body);
    if (unmounted.current || resultRef.current?.id !== current.id) return null;
    applyTimelineState(data);
    setResult((prev) => (prev ? { ...prev, segments: data.segments } : prev));
    return data;
  }, [applyTimelineState]);

  const sendUndo = useCallback(() => enqueueEdit((current) =>
    fetch(`/api/projects/${encodeURIComponent(current.id)}/undo`, { method: 'POST' }),
  ), [enqueueEdit]);

  const sendRedo = useCallback(() => enqueueEdit((current) =>
    fetch(`/api/projects/${encodeURIComponent(current.id)}/redo`, { method: 'POST' }),
  ), [enqueueEdit]);

  const saveVersion = useCallback(async (name) => {
    const current = resultRef.current;
    if (!current?.id) return;
    try {
      const data = await postJson(`/api/projects/${encodeURIComponent(current.id)}/versions`, { name });
      setVersions(data.versions || []);
    } catch (problem) {
      setError(problem.message);
    }
  }, []);

  const listVersions = useCallback(async () => {
    const current = resultRef.current;
    if (!current?.id) return;
    try {
      const data = await getJson(`/api/projects/${encodeURIComponent(current.id)}/versions`);
      setVersions(data.versions || []);
    } catch (problem) {
      setError(problem.message);
    }
  }, []);

  const restoreVersion = useCallback((versionId) => enqueueEdit((current) =>
    fetch(`/api/projects/${encodeURIComponent(current.id)}/versions/${encodeURIComponent(versionId)}/restore`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ revision: current.revision }),
    }),
  ), [enqueueEdit]);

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
            setProposalSeconds(null);
            setPreviewTimeline(null);
            if (data.timeline?.clips?.length) {
              setSelectedClipId(data.timeline.clips[0].id);
            }
            setClip({ busy: false, error: '', data: latestClip });
            if (job.kind === 'edit' && !job.result?.proposal_id && job.result?.reply) {
              setEditMessage(job.result.reply);
            }
            setRenderBlocked(job.kind === 'render' && Boolean(job.result?.meaning));
            if (job.kind === 'render' && latestClip && !job.result?.meaning) {
              video.current?.pause();
              setView('clip');
            }
          } else if (job.status === 'failed') {
            setClip((old) => ({ ...old, busy: false, error: job.error || 'No suggestion was made.' }));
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

  pollJobRef.current = pollJob;

  const reset = useCallback(({ pushUrl = false } = {}) => {
    setResult(null);
    setSelectedClipId(null);
    setEditFrame(0);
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
                ['clip', 'render', 'edit', 'look'].includes(job.kind) &&
                job.project_id === initialProject &&
                ACTIVE_STATUSES.has(job.status),
            );
            if (activeClip && !unmounted.current) {
              setClip((old) => ({ ...old, busy: activeClip.kind !== 'look', error: '' }));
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

  // Global keyboard shortcuts for timeline editing (ignored while typing in a field).
  useEffect(() => {
    const onKeyDown = (event) => {
      const current = resultRef.current;
      if (!current?.timeline || isTypingTarget(event.target)) return;
      const mod = event.ctrlKey || event.metaKey;

      if (mod && event.key.toLowerCase() === 'z' && !event.shiftKey) {
        event.preventDefault();
        if (current.can_undo) sendUndo();
      } else if ((mod && event.key.toLowerCase() === 'z' && event.shiftKey) || (mod && event.key.toLowerCase() === 'y')) {
        event.preventDefault();
        if (current.can_redo) sendRedo();
      } else if (event.key.toLowerCase() === 's' && !mod) {
        const at = editFrameToSource(current.timeline, editFrame);
        if (at) {
          event.preventDefault();
          sendEdit({ type: 'split', clip: at.clip.id, at: at.sourceFrame });
        }
      } else if (event.key === 'Delete' || event.key === 'Backspace') {
        if (selectedClipId && current.timeline.clips.length > 1) {
          event.preventDefault();
          sendEdit({ type: 'delete', clip: selectedClipId });
        }
      } else if (event.key === ' ' && video.current && !event.target.closest?.('button, a, summary, video, [role="button"]')) {
        event.preventDefault();
        if (video.current.paused) video.current.play().catch(() => {});
        else video.current.pause();
      } else if (!event.altKey && !mod && (event.key === 'ArrowLeft' || event.key === 'ArrowRight') && video.current) {
        event.preventDefault();
        const { fps } = parseRate(current.timeline.rate);
        const step = (event.key === 'ArrowRight' ? 1 : -1) / fps;
        const nextTime = Math.max(0, video.current.currentTime + step);
        video.current.currentTime = nextTime;
        setTime(nextTime);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [editFrame, selectedClipId, sendEdit, sendRedo, sendUndo]);

  const cancelJob = async (jobId) => {
    try {
      const data = await postJson(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, {});
      if (data.job?.kind === 'process') setProcessJob(data.job);
      else if (data.job) setClipJob(data.job);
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
    setErrorTab('clip');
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

  const toggleProposal = (changeId, accepted) =>
    changeProposal({ accepted: { [String(changeId)]: accepted } });

  const moveProposalEdge = (change, start, end) => changeProposal({ edges: { change, start, end } });

  const changeProposal = async (body) => {
    if (!result?.id || !result?.proposal) return;
    setClip((old) => ({ ...old, error: '' }));
    try {
      const data = await patchJson(`/api/projects/${encodeURIComponent(result.id)}/proposal`, {
        id: result.proposal.id,
        ...body,
      });
      setResult((prev) => (prev ? { ...prev, proposal: data.proposal } : prev));
      setProposalSeconds(data.seconds);
      setPreviewTimeline(null);
    } catch (problem) {
      setClip((old) => ({ ...old, error: problem.message }));
    }
  };

  const toggleAllProposal = async (accepted) => {
    if (!result?.id || !result?.proposal) return;
    const map = {};
    for (const c of result.proposal.changes || []) map[String(c.id)] = accepted;
    setClip((old) => ({ ...old, error: '' }));
    try {
      const data = await patchJson(`/api/projects/${encodeURIComponent(result.id)}/proposal`, {
        id: result.proposal.id,
        accepted: map,
      });
      setResult((prev) => (prev ? { ...prev, proposal: data.proposal } : prev));
      setProposalSeconds(data.seconds);
      setPreviewTimeline(null);
    } catch (problem) {
      setClip((old) => ({ ...old, error: problem.message }));
    }
  };

  const cuts = useMemo(() => cutPlaces(result?.timeline), [result?.timeline]);
  // Another edit has other cuts.
  useEffect(() => {
    tourEnd.current = null;
    setTourAt(null);
    setTourPlaying(false);
  }, [result?.timeline]);

  const stopTour = () => {
    tourEnd.current = null;
    setTourPlaying(false);
    setTourAt(null);
    video.current?.pause();
  };

  const playCut = (index) => {
    const timeline = result?.timeline;
    const player = video.current;
    if (!cuts[index] || !player) return;
    const around = secondsToFrames(timeline, TOUR_SECONDS);
    const start = editFrameToSource(timeline, Math.max(0, cuts[index].frame - around));
    listenEnd.current = null;
    tourEnd.current = Math.min(totalFrames(timeline) - 1, cuts[index].frame + around);
    setPreviewTimeline(null);
    setTourAt(index);
    setTourPlaying(true);
    setEditFrame(start.editFrame);
    setView('edit');
    const play = () => {
      player.currentTime = framesToSeconds(timeline, start.sourceFrame);
      player.play().catch(() => setTourPlaying(false));
    };
    // The finished video is another file, so the original has to load first.
    if (view === 'clip') player.addEventListener('loadedmetadata', play, { once: true });
    else play();
  };

  const followEdit = useCallback((frame) => {
    setEditFrame(frame);
    if (tourEnd.current === null || frame < tourEnd.current) return;
    tourEnd.current = null;
    setTourPlaying(false);
    video.current?.pause();
  }, []);

  const listenRange = (startSec, endSec) => {
    tourEnd.current = null;
    setTourPlaying(false);
    listenEnd.current = endSec;
    setView('source');
    setTime(startSec);
    if (video.current) {
      video.current.currentTime = startSec;
      video.current.play().catch(() => {});
    }
  };

  const previewProposal = async () => {
    if (!result?.id) return;
    listenEnd.current = null;
    setClip((old) => ({ ...old, error: '' }));
    try {
      const data = await getJson(`/api/projects/${encodeURIComponent(result.id)}/proposal/preview`);
      setPreviewTimeline(data.timeline);
      setView('edit');
      setEditFrame(0);
      if (video.current && data.timeline?.clips?.length) {
        video.current.play().catch(() => {});
      }
    } catch (problem) {
      setClip((old) => ({ ...old, error: problem.message }));
    }
  };

  const applyProposal = async () => {
    if (!result?.id || !result?.proposal) return;
    setClip((old) => ({ ...old, busy: true, error: '' }));
    try {
      const response = await fetch(`/api/projects/${encodeURIComponent(result.id)}/proposal/apply`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ id: result.proposal.id }),
      });
      const data = await response.json().catch(() => null);
      if (!response.ok || !data || data.error) {
        throw new Error(data?.error || 'Could not apply suggestion.');
      }
      setPreviewTimeline(null);
      setProposalSeconds(null);
      setAppliedBanner(true);
      applyTimelineState(data);
      if (result.proposal.changes.some((change) => change.accepted && /^(zoom_|color)/.test(change.op?.type))) setView('edit');
      setResult((prev) => (prev ? { ...prev, proposal: null } : prev));
      setClip((old) => ({ ...old, busy: false, error: '' }));
    } catch (problem) {
      setClip((old) => ({ ...old, busy: false, error: problem.message }));
    }
  };

  const discardProposal = async () => {
    if (!result?.id) return;
    try {
      await deleteJson(`/api/projects/${encodeURIComponent(result.id)}/proposal`);
      setPreviewTimeline(null);
      setProposalSeconds(null);
      setResult((prev) => (prev ? { ...prev, proposal: null } : prev));
    } catch (problem) {
      setClip((old) => ({ ...old, error: problem.message }));
    }
  };

  const askAgain = async (promptText) => {
    if (!result?.id) return;
    setClip((old) => ({ ...old, busy: true, error: '' }));
    try {
      const data = await postJson(`/api/projects/${encodeURIComponent(result.id)}/reel`, {
        request: promptText,
        replace: true,
      });
      setPreviewTimeline(null);
      setProposalSeconds(null);
      setResult((prev) => (prev ? { ...prev, proposal: null } : prev));
      setClipJob({ id: data.job_id, kind: 'clip', status: 'waiting', stage: '', progress: 0 });
      pollJob(data.job_id, 'clip');
    } catch (problem) {
      setClip((old) => ({ ...old, busy: false, error: problem.message }));
    }
  };

  const suggestEdits = async (request) => {
    if (!result?.id) return;
    setErrorTab('edit');
    setClip((old) => ({ ...old, busy: true, error: '' }));
    setEditMessage('');
    try {
      const data = await postJson(`/api/projects/${encodeURIComponent(result.id)}/edit-request`, { request });
      if (!data.job_id) throw new Error('Could not start edit suggestion.');
      setClipJob({ id: data.job_id, kind: 'edit', status: 'waiting', stage: '', progress: 0 });
      pollJob(data.job_id, 'clip');
    } catch (problem) {
      setClip((old) => ({ ...old, busy: false, error: problem.message }));
    }
  };

  const checkMeaning = useCallback(async () => {
    const id = resultRef.current?.id;
    if (!id) return;
    const here = () => !unmounted.current && resultRef.current?.id === id;
    setMeaningNote('');
    setMeaningJob({ status: 'waiting' });
    // The server checks some places in each job, so a video or another edit can go in between.
    const runOnce = async () => {
      const { job_id: jobId } = await postJson(`/api/projects/${encodeURIComponent(id)}/meaning`, {});
      let job;
      do {
        await new Promise((resolve) => { setTimeout(resolve, 1000); });
        job = await getJson(`/api/jobs/${encodeURIComponent(jobId)}`);
        if (!here()) return 0;
        setMeaningJob(job);
      } while (ACTIVE_STATUSES.has(job.status));
      const data = await getJson(`/api/projects/${encodeURIComponent(id)}`);
      if (!here()) return 0;
      // Take only what the check changed. The user may have edited in the meantime.
      setResult((prev) => (prev ? {
        ...prev,
        segments: data.segments,
        meaning: data.revision === prev.revision ? data.meaning : prev.meaning,
        proposal: prev.proposal && data.proposal?.id === prev.proposal.id ? data.proposal : prev.proposal,
      } : prev));
      const note = job.error || job.result?.note || '';
      setMeaningNote(note);
      if (note || job.status !== 'done') return 0;
      return (data.proposal ? data.proposal.meaning : data.meaning)?.waiting ?? 0;
    };
    try {
      let waiting = Infinity;
      for (let left = await runOnce(); left > 0 && left < waiting; left = await runOnce()) waiting = left;
    } catch (problem) {
      if (here()) setMeaningNote(problem.message);
    } finally {
      if (!unmounted.current) setMeaningJob(null);
    }
  }, []);

  const meaningWaiting = result?.proposal ? result.proposal.meaning?.waiting ?? 0 : result?.meaning?.waiting ?? 0;
  const proposalId = result?.proposal?.id;
  useEffect(() => { setMeaningNote(''); }, [result?.id, result?.revision, proposalId]);
  useEffect(() => { setRenderBlocked(false); }, [result?.id, result?.revision]);
  // Check again by itself soon after a change. Many cuts take minutes, so then the user starts it.
  useEffect(() => {
    if (!meaningWaiting || meaningWaiting > AUTO_CHECKS || meaningJob || meaningNote || clip.busy) return undefined;
    const timer = setTimeout(checkMeaning, 2000);
    return () => clearTimeout(timer);
  }, [meaningWaiting, meaningJob, meaningNote, clip.busy, result?.revision, result?.proposal, checkMeaning]);

  const markFine = (key, fine) => enqueueEdit((current) =>
    fetch(`/api/projects/${encodeURIComponent(current.id)}/meaning/fine`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ key, fine }),
    }),
  );

  const saveAnswer = async (text) => {
    const id = resultRef.current?.id;
    const data = await postJson(`/api/projects/${encodeURIComponent(id)}/review-answer`, { text });
    setRenderBlocked(false);
    setResult((prev) => (prev?.id === id && prev.revision === data.revision ? { ...prev, meaning: data.meaning, proposal: data.proposal } : prev));
  };

  // Without a key: the repairs of all open places.
  const repair = async (key) => {
    setRenderBlocked(false);
    await enqueueEdit((current) => fetch(`/api/projects/${encodeURIComponent(current.id)}/review-repair`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(key ? { key } : {}),
    }));
    setProposalSeconds(null);
    setPreviewTimeline(null);
  };

  const findAnswer = async (request, text) => {
    const id = resultRef.current?.id;
    const data = await postJson(`/api/projects/${encodeURIComponent(id)}/find-answer`, { request, text });
    if (resultRef.current?.id !== id) return;
    setAppliedBanner(false);
    setErrorTab('clip');
    setClip((old) => ({ ...old, error: '' }));
    setProposalSeconds(null);
    setPreviewTimeline(null);
    applyTimelineState(data);
  };

  const chooseVersion = async (version) => {
    listenEnd.current = null;
    await enqueueEdit((current) => fetch(`/api/projects/${encodeURIComponent(current.id)}/proposal/version`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ id: current.proposal?.id, version }),
    }));
    setProposalSeconds(null);
    setPreviewTimeline(null);
  };

  const renderVideo = async (anyway = false) => {
    if (!result?.id) return;
    setRenderBlocked(false);
    setErrorTab('clip');
    setClip((old) => ({ ...old, busy: true, error: '' }));
    setAppliedBanner(false);
    try {
      const data = await postJson(`/api/projects/${encodeURIComponent(result.id)}/render`, { anyway: anyway === true });
      if (!data.job_id) throw new Error('Could not start render job.');
      setClipJob({ id: data.job_id, kind: 'render', status: 'waiting', stage: '', progress: 0 });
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
    listenEnd.current = null;
    tourEnd.current = null;
    setTourPlaying(false);
    if (view === 'clip') setView('source');
    setTime(seconds);
    if (video.current) video.current.currentTime = seconds;
  };

  const working = uploading || Boolean(processJob);
  const meaningProps = {
    state: result?.meaning,
    busy: clip.busy || editBusy,
    progress: meaningJob ? meaningJob.stage || 'Checking the meaning' : '',
    note: meaningNote,
    blocked: renderBlocked,
    onCheck: checkMeaning,
    onKeepLine: (line) => sendLineEdit({ action: 'add', first: line, last: line }),
    onCutLine: (line) => sendLineEdit({ action: 'remove', first: line, last: line }),
    onKeepLines: (first, last) => sendLineEdit({ action: 'add', first, last }),
    onCutLines: (first, last) => sendLineEdit({ action: 'remove', first, last }),
    onSheet: () => getJson(`/api/projects/${encodeURIComponent(result.id)}/review-sheet`),
    onAnswer: saveAnswer,
    onRepair: repair,
    onFine: markFine,
    onAnyway: () => renderVideo(true),
    tour: result?.proposal
      ? null
      : { cuts, at: tourAt, playing: tourPlaying, timeline: result?.timeline, onPlay: playCut, onStop: stopTour },
  };
  const captionPlan = useCaptionPlan(working ? null : result);
  const colorPlan = useColorPlan(working ? null : result);
  const heardSet = useMemo(() => new Set(result?.heard ?? []), [result?.heard]);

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
            <Transcript
              key={result.id}
              projectId={result.id}
              segments={result.segments ?? []}
              seen={result.seen ?? []}
              heardSet={result.timeline ? heardSet : null}
              onSeek={seek}
              onEditLines={sendLineEdit}
              onCorrect={correctWord}
              canEdit={Boolean(result.timeline)}
            />
            <Viewer
              video={video}
              videoUrl={result.video_url}
              clipUrl={clip.data?.reel_url}
              captionPlan={previewTimeline ? null : captionPlan}
              colorPlan={previewTimeline ? null : colorPlan}
              isTrial={Boolean(previewTimeline)}
              view={view}
              onView={setView}
              segments={result.segments ?? []}
              timeline={previewTimeline || result.timeline}
              proposal={result.proposal}
              time={time}
              onTime={(seconds) => {
                setTime(seconds);
                const end = listenEnd.current;
                if (end === null || seconds < end) return;
                listenEnd.current = null;
                // Stop only when "Listen" reached its end, not when the user jumped further.
                if (seconds < end + 1) video.current?.pause();
              }}
              seen={result.seen ?? []}
              versions={versions}
              onListVersions={listVersions}
              onRestoreVersion={restoreVersion}
              onSeek={seek}
              selectedClipId={selectedClipId}
              onSelectClip={setSelectedClipId}
              onEdit={async (op) => {
                const saved = await sendEdit(op);
                // Only "Your edit" shows the zooms.
                if (saved && op.type.startsWith('zoom_') && view === 'source') setView('edit');
                return saved;
              }}
              canUndo={Boolean(result.can_undo)}
              canRedo={Boolean(result.can_redo)}
              undoLabel={result.undo_label}
              onUndo={sendUndo}
              onRedo={sendRedo}
              onSaveVersion={saveVersion}
              editBusy={editBusy}
              editFrame={editFrame}
              onEditFrame={followEdit}
            />
            <SidePanel
              result={result}
              clip={{
                busy: clip.busy,
                error: result.proposal || errorTab === 'clip' ? clip.error : '',
                clip: clip.data,
                job: clipJob,
                revision: result.revision,
                hasTimeline: Boolean(result.timeline),
                proposal: result.proposal,
                meaning: meaningProps,
                timeline: result.timeline,
                segments: result.segments ?? [],
                proposalSeconds,
                appliedBanner,
                onUndo: () => { setAppliedBanner(false); sendUndo(); },
                onMake: makeClip,
                onRender: renderVideo,
                onCancel: cancelJob,
                onToggleProposal: toggleProposal,
                onMoveProposalEdge: moveProposalEdge,
                onToggleAllProposal: toggleAllProposal,
                onListen: listenRange,
                onPreviewProposal: previewProposal,
                onApplyProposal: applyProposal,
                onDiscardProposal: discardProposal,
                onAskAgain: askAgain,
                onChooseVersion: chooseVersion,
                onFindSheet: (request) => postJson(`/api/projects/${encodeURIComponent(result.id)}/find-sheet`, { request }),
                onFindAnswer: findAnswer,
              }}
              edit={{
                busy: clip.busy,
                error: result.proposal || errorTab === 'edit' ? clip.error : '',
                job: clipJob,
                message: editMessage,
                proposal: result.proposal,
                meaning: meaningProps,
                timeline: result.timeline,
                segments: result.segments ?? [],
                revision: result.revision,
                proposalSeconds,
                history: result.edit_requests ?? [],
                hasTimeline: Boolean(result.timeline),
                onSuggest: suggestEdits,
                projectId: result.id,
                editFrame,
                onSetCaptions: (settings) => sendEdit({ type: 'set', ...settings }),
                onSetZooms: async (zooms) => {
                  const saved = await sendEdit({ type: 'zoom_all', zooms });
                  if (saved && zooms.length) setView('edit');
                  return saved;
                },
                onSetColor: async (settings) => {
                  const saved = await sendEdit({ type: 'color', ...settings });
                  if (saved && settings.look) setView('edit');
                  return saved;
                },
                onUndo: sendUndo,
                onCancel: cancelJob,
                onToggleProposal: toggleProposal,
                onMoveProposalEdge: moveProposalEdge,
                onToggleAllProposal: toggleAllProposal,
                onListen: listenRange,
                onPreviewProposal: previewProposal,
                onApplyProposal: applyProposal,
                onDiscardProposal: discardProposal,
                onAskAgain: askAgain,
              }}
              ask={{ busy: chat.busy, error: chat.error, history: chat.history, onAsk: ask }}
              notes={{
                lookBusy: clipJob?.kind === 'look',
                lookJob: clipJob?.kind === 'look' ? clipJob : null,
                onSeek: seek,
                onLook: ({ describe, allow_online }) => {
                  if (!result?.id) return;
                  postJson(`/api/projects/${encodeURIComponent(result.id)}/look`, { describe, allow_online })
                    .then((res) => {
                      if (res.job_id) {
                        setClipJob({ id: res.job_id, kind: 'look', status: 'waiting', stage: '', progress: 0 });
                        pollJob(res.job_id, 'clip');
                      }
                    })
                    .catch((err) => setError(err.message));
                },
              }}
            />
          </div>
        )}
      </main>
    </div>
  );
}
