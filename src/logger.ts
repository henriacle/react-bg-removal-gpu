type LogLevel = 'debug' | 'info' | 'warn' | 'error'

const LEVEL_PRIORITY: Record<LogLevel, number> = {
  debug: 0,
  info: 1,
  warn: 2,
  error: 3,
}

const LEVEL_STYLES: Record<LogLevel, string> = {
  debug: 'color: #888',
  info: 'color: #4fc3f7',
  warn: 'color: #ffa726',
  error: 'color: #ef5350; font-weight: bold',
}

const MIN_LEVEL: LogLevel = 'debug'
const IS_DEV = import.meta.env.DEV

function shouldLog(level: LogLevel): boolean {
  return LEVEL_PRIORITY[level] >= LEVEL_PRIORITY[MIN_LEVEL]
}

function formatTimestamp(): string {
  return new Date().toISOString()
}

function sendToServer(level: LogLevel, context: string, message: string, data?: unknown): void {
  try {
    navigator.sendBeacon('/__log', JSON.stringify({
      level: level.toUpperCase(),
      context,
      message,
      data,
    }))
  } catch {
    // silently ignore - don't break the app if logging fails
  }
}

function log(level: LogLevel, context: string, message: string, data?: unknown): void {
  if (!shouldLog(level)) return

  const timestamp = formatTimestamp()
  const prefix = `[${timestamp}] [${level.toUpperCase()}] [${context}]`

  if (data !== undefined) {
    console.log(`%c${prefix} ${message}`, LEVEL_STYLES[level], data)
  } else {
    console.log(`%c${prefix} ${message}`, LEVEL_STYLES[level])
  }

  if (IS_DEV) {
    sendToServer(level, context, message, data)
  }
}

export function createLogger(context: string) {
  return {
    debug: (message: string, data?: unknown) => log('debug', context, message, data),
    info: (message: string, data?: unknown) => log('info', context, message, data),
    warn: (message: string, data?: unknown) => log('warn', context, message, data),
    error: (message: string, data?: unknown) => log('error', context, message, data),
  }
}
