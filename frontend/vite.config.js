import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig(({ isSsrBuild }) => ({
  plugins: [react()],
  // Two pages: index.html is the public landing page, app.html is the editor.
  build: isSsrBuild ? {} : { rollupOptions: { input: ['index.html', 'app.html'] } },
  server: {
    proxy: {
      '/api': 'http://127.0.0.1:8000',
    },
  },
}))
