import { defineConfig } from 'vite'

export default defineConfig({
  server: {
    proxy: Object.fromEntries(
      ['/health', '/analyses', '/models', '/about', '/demo'].map(path => [path, 'http://127.0.0.1:8000']),
    ),
  },
})
