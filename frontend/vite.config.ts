// Vite config for the canvas. The dev server proxies /api to the Python backend, using ports from the root .env.

import react from '@vitejs/plugin-react'
import { defineConfig, loadEnv } from 'vite'

// https://vite.dev/config/
export default defineConfig(({ mode }) => {
  const env = { ...loadEnv(mode, '..', ''), ...process.env }
  const apiHost = env.API_HOST || '127.0.0.1'
  const apiPort = env.API_PORT || '8787'
  return {
    plugins: [react()],
    server: {
      host: env.FRONTEND_HOST || '127.0.0.1',
      port: Number(env.FRONTEND_PORT || 5173),
      strictPort: true,
      proxy: {
        "/api": `http://${apiHost}:${apiPort}`,
      },
    },
  }
})
