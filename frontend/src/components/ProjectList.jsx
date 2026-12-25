import { useState } from 'react';

function formatDate(iso) {
  if (!iso) return '';
  const parsed = new Date(iso);
  if (Number.isNaN(parsed.getTime())) return '';
  return parsed.toLocaleDateString(undefined, { month: 'short', day: 'numeric', year: 'numeric' });
}

export default function ProjectList({ projects, onOpen, onRename, onDelete }) {
  const [renamingId, setRenamingId] = useState(null);
  const [draftName, setDraftName] = useState('');
  const [deletingId, setDeletingId] = useState(null);
  const [rowError, setRowError] = useState({});
  const [busyId, setBusyId] = useState(null);

  const startRename = (project) => {
    setDeletingId(null);
    setRenamingId(project.id);
    setDraftName(project.name);
    setRowError((prev) => ({ ...prev, [project.id]: '' }));
  };

  const submitRename = async (event, projectId) => {
    event.preventDefault();
    const clean = draftName.trim();
    if (!clean) {
      setRowError((prev) => ({ ...prev, [projectId]: 'Enter a name.' }));
      return;
    }
    setBusyId(projectId);
    setRowError((prev) => ({ ...prev, [projectId]: '' }));
    try {
      await onRename(projectId, clean);
      setRenamingId(null);
    } catch (err) {
      setRowError((prev) => ({ ...prev, [projectId]: err.message }));
    } finally {
      setBusyId(null);
    }
  };

  const confirmDelete = async (projectId) => {
    setBusyId(projectId);
    setRowError((prev) => ({ ...prev, [projectId]: '' }));
    try {
      await onDelete(projectId);
      setDeletingId(null);
    } catch (err) {
      setRowError((prev) => ({ ...prev, [projectId]: err.message }));
    } finally {
      setBusyId(null);
    }
  };

  return (
    <section className="projects" aria-labelledby="projects-heading">
      <h2 id="projects-heading">Your projects</h2>
      {!projects.length ? (
        <p className="hint">No saved projects yet. Read a video above and it will appear here.</p>
      ) : (
        <ul className="project-list">
          {projects.map((project) => {
            const isRenaming = renamingId === project.id;
            const isDeleting = deletingId === project.id;
            const isBusy = busyId === project.id;
            return (
              <li key={project.id} className="project-row">
                {isRenaming ? (
                  <form className="project-inline" onSubmit={(e) => submitRename(e, project.id)}>
                    <label className="hidden" htmlFor={`rename-${project.id}`}>Project name</label>
                    <input
                      id={`rename-${project.id}`}
                      value={draftName}
                      maxLength={120}
                      autoFocus
                      onChange={(e) => setDraftName(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === 'Escape') setRenamingId(null);
                      }}
                    />
                    <button type="submit" className="button" disabled={isBusy}>Save</button>
                    <button type="button" className="button quiet" disabled={isBusy} onClick={() => setRenamingId(null)}>Cancel</button>
                  </form>
                ) : (
                  <div className="project-main">
                    <button type="button" className="project-name" onClick={() => onOpen(project.id)}>
                      {project.name}
                    </button>
                    <time className="project-date" dateTime={project.updated_at}>
                      {formatDate(project.updated_at)}
                    </time>
                  </div>
                )}

                {!isRenaming && !isDeleting && (
                  <div className="project-actions">
                    <button type="button" className="button quiet" onClick={() => onOpen(project.id)}>Open</button>
                    <button type="button" className="button quiet" onClick={() => startRename(project)}>Rename</button>
                    <button
                      type="button"
                      className="button quiet"
                      onClick={() => {
                        setRenamingId(null);
                        setDeletingId(project.id);
                        setRowError((prev) => ({ ...prev, [project.id]: '' }));
                      }}
                    >
                      Delete
                    </button>
                  </div>
                )}

                {isDeleting && (
                  <div className="project-inline" role="group" aria-label={`Confirm delete ${project.name}`}>
                    <span className="hint">Delete this project?</span>
                    <button type="button" className="button" disabled={isBusy} onClick={() => confirmDelete(project.id)}>Delete</button>
                    <button type="button" className="button quiet" disabled={isBusy} onClick={() => setDeletingId(null)}>Cancel</button>
                  </div>
                )}

                {rowError[project.id] && <p className="problem" role="alert">{rowError[project.id]}</p>}
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}
