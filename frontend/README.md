# Relent Frontend

React 19 + Vite frontend for Relent.

## Commands

Run from `frontend/`:

```powershell
npm ci          # Install the exact tested dependencies
npm run dev     # Start the Vite dev server (proxies /api to http://127.0.0.1:8000)
npm run build   # Build the app, SSR bundle, and prerender dist/index.html
npm run lint    # Run Oxlint
```

## Entry points & prerendering

- **`index.html`** — Landing page (`/`). Prerendered into static HTML at build time so the headline and page content are visible without JavaScript.
- **`app.html`** — Video editor (`/app` and `/app.html`).
- **`scripts/prerender.mjs`** — Runs after the Vite client and SSR builds. It renders the landing page HTML into `dist/index.html`, writes `dist/robots.txt`, adds canonical/Open Graph tags and `dist/sitemap.xml` when `VITE_SITE_URL` is set, and removes the temporary `dist-ssr/` directory.
