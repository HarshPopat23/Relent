import { StrictMode } from 'react';
import { createRoot, hydrateRoot } from 'react-dom/client';
import './landing.css';
import Landing from './Landing';

const root = document.getElementById('root');
const page = <StrictMode><Landing /></StrictMode>;

// The production page already contains the HTML. In development the page is empty.
if (root.firstElementChild) hydrateRoot(root, page);
else createRoot(root).render(page);
