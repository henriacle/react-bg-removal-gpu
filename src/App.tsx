import { useState, useRef, useCallback } from 'react'
import { createLogger } from './logger'
import './App.css'

const log = createLogger('App')

const MODEL = { id: 'onnx-community/BEN2-ONNX', dtype: 'fp16' }

type Status = 'idle' | 'loading-model' | 'processing' | 'done' | 'error'

interface ImageItem {
  id: string
  name: string
  inputUrl: string
  outputUrl: string | null
  status: 'pending' | 'processing' | 'done' | 'error'
  error?: string
}

function App() {
  log.debug('App component render')

  const [images, setImages] = useState<ImageItem[]>([])
  const [status, setStatus] = useState<Status>('idle')
  const [statusMessage, setStatusMessage] = useState('')
  const [progress, setProgress] = useState(0)
  const [modalImage, setModalImage] = useState<string | null>(null)

  const fileInputRef = useRef<HTMLInputElement>(null)
  const workerRef = useRef<Worker | null>(null)
  const processingRef = useRef(false)

  const getWorker = useCallback(() => {
    if (!workerRef.current) {
      log.info('Creating inference worker')
      workerRef.current = new Worker(
        new URL('./inference-worker.ts', import.meta.url),
        { type: 'module' }
      )
    }
    return workerRef.current
  }, [])

  const processNext = useCallback((items: ImageItem[], startIndex: number) => {
    const nextIndex = items.findIndex((img, i) => i >= startIndex && img.status === 'pending')
    if (nextIndex === -1) {
      log.info('All images processed')
      setStatus('done')
      setStatusMessage('Todas as imagens processadas!')
      processingRef.current = false
      return
    }

    const item = items[nextIndex]
    log.info('Processing image', { index: nextIndex, name: item.name, total: items.length })
    setStatusMessage(`Processando ${nextIndex + 1}/${items.length}: ${item.name}`)

    setImages((prev) => prev.map((img, i) => i === nextIndex ? { ...img, status: 'processing' } : img))

    const worker = getWorker()

    worker.onmessage = (e) => {
      const msg = e.data
      switch (msg.type) {
        case 'device-info':
          log.info('Inference device detected', { device: msg.device })
          break
        case 'status-message':
          setStatusMessage(msg.message)
          log.info('Worker status', { message: msg.message })
          break
        case 'progress':
          setProgress(msg.progress)
          setStatusMessage(`Baixando modelo... ${msg.progress}%`)
          log.debug('Model download progress', { progress: msg.progress })
          break
        case 'model-loaded':
          log.info('Model loaded in worker', { model: msg.model, loadTimeMs: msg.loadTimeMs, device: msg.device })
          setStatusMessage(`Modelo carregado! (${msg.device}) — Processando ${nextIndex + 1}/${items.length}`)
          break
        case 'inference-start':
          setStatus('processing')
          setStatusMessage(`Removendo fundo ${nextIndex + 1}/${items.length}: ${item.name}`)
          setProgress(0)
          log.info('Inference started in worker')
          break
        case 'heartbeat':
          log.info('Worker heartbeat', { elapsedSeconds: msg.elapsedSeconds })
          setStatusMessage(`Removendo fundo ${nextIndex + 1}/${items.length}: ${item.name} (${msg.elapsedSeconds}s)`)
          break
        case 'inference-complete': {
          const resultBlob = new Blob([msg.imageData], { type: 'image/png' })
          const url = URL.createObjectURL(resultBlob)
          log.info('Image processed', { index: nextIndex, name: item.name, inferenceTimeMs: msg.inferenceTimeMs })

          setImages((prev) => {
            const updated = prev.map((img, i) => i === nextIndex ? { ...img, outputUrl: url, status: 'done' as const } : img)
            setTimeout(() => processNext(updated, nextIndex + 1), 100)
            return updated
          })
          break
        }
        case 'error':
          log.error('Worker reported error', { message: msg.message, index: nextIndex })
          setImages((prev) => {
            const updated = prev.map((img, i) => i === nextIndex ? { ...img, status: 'error' as const, error: msg.message } : img)
            setTimeout(() => processNext(updated, nextIndex + 1), 100)
            return updated
          })
          break
      }
    }

    worker.onerror = (err) => {
      log.error('Worker crashed', { message: err.message })
      setStatus('error')
      setStatusMessage('Erro: Worker crashed')
      workerRef.current = null
      processingRef.current = false
    }

    fetch(item.inputUrl)
      .then((r) => r.blob())
      .then((blob) => blob.arrayBuffer().then((buf) => ({ buf, type: blob.type })))
      .then(({ buf, type }) => {
        worker.postMessage(
          { type: 'run', model: MODEL.id, dtype: MODEL.dtype, imageData: buf, mimeType: type },
          [buf]
        )
      })
      .catch((err) => {
        log.error('Failed to fetch image for worker', { error: err.message })
        setImages((prev) => {
          const updated = prev.map((img, i) => i === nextIndex ? { ...img, status: 'error' as const, error: err.message } : img)
          setTimeout(() => processNext(updated, nextIndex + 1), 100)
          return updated
        })
      })
  }, [getWorker])

  const handleFiles = useCallback((files: FileList | File[]) => {
    const imageFiles = Array.from(files).filter((f) => f.type.startsWith('image/'))
    if (imageFiles.length === 0) {
      log.warn('No valid image files selected')
      return
    }

    log.info('Files selected', { count: imageFiles.length, names: imageFiles.map((f) => f.name) })

    const newItems: ImageItem[] = imageFiles.map((file) => ({
      id: `${Date.now()}-${Math.random().toString(36).slice(2)}`,
      name: file.name,
      inputUrl: URL.createObjectURL(file),
      outputUrl: null,
      status: 'pending',
    }))

    setImages((prev) => [...prev, ...newItems])
    setStatus('idle')
  }, [])

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault()
    log.info('Files dropped via drag-and-drop')
    handleFiles(e.dataTransfer.files)
  }, [handleFiles])

  const handleInputChange = useCallback((e: React.ChangeEvent<HTMLInputElement>) => {
    log.info('Files selected via input dialog')
    if (e.target.files) handleFiles(e.target.files)
    e.target.value = ''
  }, [handleFiles])

  const startProcessing = useCallback(() => {
    const pending = images.filter((img) => img.status === 'pending')
    if (pending.length === 0) {
      log.warn('No pending images to process')
      return
    }

    log.info('Starting batch processing', { total: images.length, pending: pending.length })
    processingRef.current = true
    setStatus('loading-model')
    setStatusMessage('Preparando modelo...')
    setProgress(0)
    processNext(images, 0)
  }, [images, processNext])

  const downloadResult = useCallback((item: ImageItem) => {
    if (!item.outputUrl) return
    log.info('Downloading result image', { name: item.name })
    const a = document.createElement('a')
    a.href = item.outputUrl
    a.download = item.name.replace(/\.[^.]+$/, '') + '-sem-fundo.png'
    a.click()
  }, [])

  const downloadAll = useCallback(() => {
    const doneItems = images.filter((img) => img.outputUrl)
    log.info('Downloading all results', { count: doneItems.length })
    doneItems.forEach((item, i) => {
      setTimeout(() => downloadResult(item), i * 200)
    })
  }, [images, downloadResult])

  const removeImage = useCallback((id: string) => {
    log.info('Removing image from list', { id })
    setImages((prev) => prev.filter((img) => img.id !== id))
  }, [])

  const reset = useCallback(() => {
    log.info('Resetting all state')
    setImages([])
    setStatus('idle')
    setStatusMessage('')
    setProgress(0)
  }, [])

  const isProcessing = status === 'loading-model' || status === 'processing'
  const hasPending = images.some((img) => img.status === 'pending')
  const hasDone = images.some((img) => img.outputUrl)

  return (
    <div className="app">
      <h1>✂️ Remover Fundo</h1>
      <p className="subtitle">Remoção de fundo local com IA — roda 100% no seu navegador</p>

      <div
        className="upload-zone"
        onClick={() => { log.debug('Upload zone clicked'); fileInputRef.current?.click() }}
        onDrop={handleDrop}
        onDragOver={(e) => { e.preventDefault(); e.currentTarget.classList.add('dragover') }}
        onDragLeave={(e) => e.currentTarget.classList.remove('dragover')}
        role="button"
        tabIndex={0}
        aria-label="Selecionar imagens"
        onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { log.debug('Upload zone activated via keyboard'); fileInputRef.current?.click() } }}
      >
        <p>📁 Clique ou arraste imagens aqui</p>
        <p className="hint">Suporta múltiplas imagens — PNG, JPG, WebP</p>
      </div>

      <input
        ref={fileInputRef}
        type="file"
        accept="image/*"
        multiple
        hidden
        onChange={handleInputChange}
      />

      {images.length > 0 && (
        <>
          {isProcessing && (
            <div className="progress-bar">
              <p className="status">{statusMessage}</p>
              {status === 'loading-model' && (
                <div className="bar-bg">
                  <div className="bar-fill" style={{ width: `${progress}%` }} />
                </div>
              )}
            </div>
          )}

          {status === 'error' && (
            <div className="progress-bar">
              <p className="status" style={{ color: '#ff6b6b' }}>{statusMessage}</p>
            </div>
          )}

          {status === 'done' && (
            <div className="progress-bar">
              <p className="status" style={{ color: '#4fc3f7' }}>{statusMessage}</p>
            </div>
          )}

          <div className="actions">
            {hasPending && (
              <button
                className="btn btn-primary"
                onClick={startProcessing}
                disabled={isProcessing}
              >
                {isProcessing ? '⏳ Processando...' : `✂️ Remover Fundo (${images.filter((i) => i.status === 'pending').length})`}
              </button>
            )}

            {hasDone && (
              <button className="btn btn-secondary" onClick={downloadAll} disabled={isProcessing}>
                💾 Salvar Todos
              </button>
            )}

            <button
              className="btn btn-secondary"
              onClick={reset}
              disabled={isProcessing}
            >
              🔄 Limpar Tudo
            </button>
          </div>

          <div className="image-grid">
            {images.map((item) => (
              <div key={item.id} className={`image-card ${item.status}`}>
                <div className="image-card-header">
                  <span className="image-card-name" title={item.name}>{item.name}</span>
                  {!isProcessing && (
                    <button className="image-card-remove" onClick={() => removeImage(item.id)} aria-label="Remover">✕</button>
                  )}
                </div>
                <div className="image-card-preview">
                  {item.outputUrl ? (
                    <div className="checkerboard">
                      <img
                        src={item.outputUrl}
                        alt={`Resultado: ${item.name}`}
                        onClick={() => { log.info('Opening result in modal'); setModalImage(item.outputUrl) }}
                        style={{ cursor: 'pointer' }}
                        title="Clique para ver em tamanho real"
                      />
                    </div>
                  ) : (
                    <img src={item.inputUrl} alt={item.name} />
                  )}
                  {item.status === 'processing' && (
                    <div className="image-card-overlay">⏳</div>
                  )}
                  {item.status === 'error' && (
                    <div className="image-card-overlay error">❌</div>
                  )}
                </div>
                {item.outputUrl && (
                  <button className="btn btn-small" onClick={() => downloadResult(item)}>💾</button>
                )}
              </div>
            ))}
          </div>
        </>
      )}

      {modalImage && (
        <dialog
          className="image-modal"
          open
          onClick={() => { log.info('Closing modal'); setModalImage(null) }}
          onKeyDown={(e) => { if (e.key === 'Escape') setModalImage(null) }}
        >
          <div className="image-modal-content checkerboard" onClick={(e) => e.stopPropagation()}>
            <img src={modalImage} alt="Imagem em tamanho real" />
            <button
              className="image-modal-close"
              onClick={() => setModalImage(null)}
              aria-label="Fechar"
            >
              ✕
            </button>
          </div>
        </dialog>
      )}
    </div>
  )
}

export default App
