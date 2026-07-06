import type { Plugin } from 'vite'

const LEVEL_COLORS: Record<string, string> = {
  DEBUG: '\x1b[90m',
  INFO: '\x1b[36m',
  WARN: '\x1b[33m',
  ERROR: '\x1b[31m',
}
const RESET = '\x1b[0m'
const BOLD = '\x1b[1m'

export function devLogger(): Plugin {
  return {
    name: 'dev-logger',
    apply: 'serve',
    configureServer(server) {
      server.middlewares.use('/__log', (req, res) => {
        if (req.method !== 'POST') {
          res.statusCode = 405
          res.end()
          return
        }

        let body = ''
        req.on('data', (chunk) => { body += chunk })
        req.on('end', () => {
          try {
            const { level, context, message, data } = JSON.parse(body)
            const color = LEVEL_COLORS[level] || ''
            const timestamp = new Date().toLocaleTimeString()
            const prefix = `${color}${BOLD}[${timestamp}] [${level}] [${context}]${RESET}`
            const dataStr = data !== undefined ? ` ${JSON.stringify(data)}` : ''
            console.log(`${prefix} ${message}${dataStr}`)
          } catch {
            console.log('[dev-logger] Failed to parse log payload')
          }
          res.statusCode = 204
          res.end()
        })
      })
    },
  }
}
