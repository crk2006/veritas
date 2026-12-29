import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  base: './',
  plugins: [react()],
  server: {
    host: true,
    port: 5173,
    watch: {
      ignored: [
        '**/audio/**',
        '**/video/**',
        '**/images/**',
        '**/media/**',
        '**/*.ogg',
        '**/*.mp3',
        '**/*.wav',
        '**/*.m4a',
        '**/*.mp4',
        '**/*.webm',
      ],
    },
  },
});
