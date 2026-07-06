import { defineConfig } from 'vite'
import react, { reactCompilerPreset } from '@vitejs/plugin-react'
import babel from '@rolldown/plugin-babel'
import { devLogger } from './src/vite-plugin-dev-logger.ts'

export default defineConfig({
  plugins: [
    react(),
    babel({ presets: [reactCompilerPreset()] }),
    devLogger(),
  ],
  build: {
    chunkSizeWarningLimit: 25000,
  },
  optimizeDeps: {
    exclude: ['@huggingface/transformers'],
  },
})
