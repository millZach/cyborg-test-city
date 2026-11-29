import { resolve } from 'node:path';
import { defineConfig } from 'vitest/config';

// Three pages: index.html (the play link; the game lands there in the next run), debug.html
// (the district on its own, with a free camera and keys that fire each damage call) and
// fly.html (the pilot flown through the district from a chase camera).
export default defineConfig({
  // Relative paths, so the built pages work from any folder: GitHub Pages serves them under /cyborg-test-city/.
  base: './',
  server: { host: '127.0.0.1', port: 5340, strictPort: true },
  build: {
    target: 'esnext',
    rollupOptions: {
      input: {
        index: resolve(import.meta.dirname, 'index.html'),
        debug: resolve(import.meta.dirname, 'debug.html'),
        fly: resolve(import.meta.dirname, 'fly.html'),
        sandbox: resolve(import.meta.dirname, 'sandbox.html'),
      },
    },
  },
  test: { include: ['tests/**/*.test.ts'], environment: 'node' },
});
