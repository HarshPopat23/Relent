// Writes the landing page's real HTML into dist/index.html, so search engines need no JavaScript.
import { existsSync } from 'node:fs';
import { readFile, rm, writeFile } from 'node:fs/promises';
import { pathToFileURL } from 'node:url';
import path from 'node:path';

const root = path.resolve(import.meta.dirname, '..');
const dist = path.join(root, 'dist');
const ssr = path.join(root, 'dist-ssr');
const { render } = await import(pathToFileURL(path.join(ssr, 'entry-server.js')).href);

let page = await readFile(path.join(dist, 'index.html'), 'utf8');
if (!page.includes('<div id="root"></div>')) throw new Error('The empty root element was not found.');
page = page.replace('<div id="root"></div>', () => `<div id="root">${render()}</div>`);

// Absolute addresses are added only for a public build: VITE_SITE_URL=https://example.com
const site = process.env.VITE_SITE_URL?.trim().replace(/\/+$/, '');
let robots = 'User-agent: *\nAllow: /\n';
if (site) {
  if (!/^https:\/\/[a-z0-9.-]+(\/[\w.-]+)*$/i.test(site)) throw new Error('VITE_SITE_URL must be a plain https address.');
  const hasImage = existsSync(path.join(dist, 'og.png'));
  page = page.replace('</head>', () => `  <link rel="canonical" href="${site}/" />
    <meta property="og:url" content="${site}/" />${hasImage ? `
    <meta property="og:image" content="${site}/og.png" />` : ''}
  </head>`);
  robots += `Sitemap: ${site}/sitemap.xml\n`;
  await writeFile(path.join(dist, 'sitemap.xml'), `<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"><url><loc>${site}/</loc></url></urlset>
`);
}
await writeFile(path.join(dist, 'robots.txt'), robots);
await writeFile(path.join(dist, 'index.html'), page);
await rm(ssr, { recursive: true, force: true });
console.log(`Prerendered the landing page${site ? ` for ${site}` : ' (local build, no public address)'}.`);
