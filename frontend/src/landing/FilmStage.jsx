import { Component, Suspense, lazy, useEffect, useRef, useState } from 'react';

const FilmScene = lazy(() => import('./FilmScene'));

/** If the 3D scene fails, keep showing the drawn film strip behind it. */
class SceneBoundary extends Component {
  state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  render() {
    return this.state.failed ? null : this.props.children;
  }
}

function canRun3d() {
  if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return false;
  if (navigator.connection?.saveData) return false;
  const context = document.createElement('canvas').getContext('webgl2');
  context?.getExtension('WEBGL_lose_context')?.loseContext();
  return Boolean(context);
}

export default function FilmStage({ story }) {
  const progress = useRef(0);
  const [enabled, setEnabled] = useState(false);
  const [ready, setReady] = useState(false);

  useEffect(() => {
    const measure = () => {
      const box = story.current?.getBoundingClientRect();
      if (!box) return;
      const distance = box.height - window.innerHeight;
      progress.current = distance > 0 ? Math.min(1, Math.max(0, -box.top / distance)) : 0;
    };
    measure();
    window.addEventListener('scroll', measure, { passive: true });
    window.addEventListener('resize', measure);
    // Load 3D only after the headline is painted and the browser is idle.
    const start = () => setEnabled(canRun3d());
    const idle = window.requestIdleCallback
      ? window.requestIdleCallback(start, { timeout: 2000 })
      : window.setTimeout(start, 600);
    return () => {
      window.removeEventListener('scroll', measure);
      window.removeEventListener('resize', measure);
      if (window.cancelIdleCallback) window.cancelIdleCallback(idle);
      else window.clearTimeout(idle);
    };
  }, [story]);

  return (
    <div className="stage" aria-hidden="true">
      <div className={`stage-poster${ready ? ' is-hidden' : ''}`} />
      {enabled && (
        <SceneBoundary>
          <Suspense fallback={null}>
            <div className={`stage-canvas${ready ? ' is-ready' : ''}`}>
              <FilmScene progress={progress} onReady={() => setReady(true)} />
            </div>
          </Suspense>
        </SceneBoundary>
      )}
    </div>
  );
}
