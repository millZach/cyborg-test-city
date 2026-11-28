import { defineConfig } from 'vite';

// three-avbd comes from npm (0.3.0). Nothing here needed the unpublished 0.4 API.
export default defineConfig({
  server: { host: '127.0.0.1', port: 5330, strictPort: true },
  build: { target: 'esnext' },
});
