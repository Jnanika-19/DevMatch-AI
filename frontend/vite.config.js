import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: { proxy: {
    '/api': 'http://127.0.0.1:8000',
    '/feedback': 'http://127.0.0.1:8000',
    '/login': {
      target: 'http://127.0.0.1:8000',
      bypass(req) {
        if (req.url && req.url.startsWith('/login.')) {
          return req.url
        }
      },
    },
    '/logout': 'http://127.0.0.1:8000',
    '/auth': 'http://127.0.0.1:8000',
  } },
})
