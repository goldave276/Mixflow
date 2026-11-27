import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { App } from './App';
import './styles.css';

if ('serviceWorker' in navigator && import.meta.env.PROD) {
  window.addEventListener('load', () => {
    void navigator.serviceWorker.register('/sw.js').catch(() => {
      // Échec silencieux si l'environnement bloque le Service Worker
    });
  });
}

const rootElement = document.getElementById('root');
if (!rootElement) {
  throw new Error('Élément #root introuvable.');
}

createRoot(rootElement).render(
  <StrictMode>
    <App />
  </StrictMode>
);
