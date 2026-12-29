import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  server: {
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
