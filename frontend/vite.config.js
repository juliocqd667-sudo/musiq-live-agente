import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

export default defineConfig({
  plugins: [react()],
  // Puerto fijo: la API solo acepta pedidos de este origen (CORS_ORIGINS).
  server: { port: 5173, strictPort: true },
})
