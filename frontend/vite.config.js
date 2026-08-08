import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// The API runs on 8000. Proxying /api in dev means the frontend never needs to
// know the backend's host, and there is no CORS story to explain during a demo.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: { '/api': { target: 'http://127.0.0.1:8000', changeOrigin: true } },
  },
})
