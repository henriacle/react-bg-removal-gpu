import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { createLogger } from './logger'
import './index.css'
import App from './App.tsx'

const log = createLogger('Main')

log.info('Application starting', {
  env: import.meta.env.MODE,
  url: window.location.href,
  userAgent: navigator.userAgent,
})

const rootElement = document.getElementById('root')

if (!rootElement) {
  log.error('Root element not found - cannot mount React app')
  throw new Error('Root element #root not found')
}

log.info('Mounting React app')
const root = createRoot(rootElement)
root.render(
  <StrictMode>
    <App />
  </StrictMode>,
)
log.info('React app mounted successfully')
