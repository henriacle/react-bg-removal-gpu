import { useState, useRef, useCallback } from 'react'
import { createLogger } from './logger'
import './App.css'

const log = createLogger('App')

const MODELS = [
  { id: 'onnx-community/BEN2-ONNX', label: 'BEN2 (MIT, melhor qualidade)', dtype: 'fp16' },
  { id: 'onnx-community/BiRefNet-ONNX', label: 'BiRefNet (MIT, boa qualidade)', dtype: 'fp16' },
  { id: 'onnx-community/BiRefNet_lite-ONNX', label: 'BiRefNet_lite (MIT, mais rápido)', dtype: 'fp16' },
  { id: 'Xenova/modnet', label: 'MODNet (Apache 2.0, retratos, rápido)', dtype: 'fp32' },
]

type Status = 'idle' | 'loading-model' | 'processing' | 'done' | 'error'

function App() {
  log.debug('App component render')

  const [selectedModel, setSelectedModel] = useState(MODELS[0].id)
  const [inputImage, setInputImage] = useState<string | null>(null)
  const [outputUrl, setOutputUrl] = useState<string | null>(null)
  const [status, setStatus] = useState<Status>('idle')
  const [statusMessage, setStatusMessage] = useState('')
  const [progress, setProgress] = useState(0)
  const [modalImage, setModalImage] = useState<string | null>(null)

  const fileInputRef = useRef<HTMLInputElement>(null)
  const workerRef = useRef<Worker | null>(null)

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

  const handleFileSelect = useCallback((file: File) => {
    log.info('File selected', { name: file.name, type: file.type, size: file.size })

    if (!file.type.startsWith('image/')) {
      log.warn('File rejected - not an image', { type: file.type })
      return
    }

    const url = URL.createObjectURL(file)
    log.debug('Object URL created for input image', { url })
    setInputImage(url)
    setOutputUrl(null)
    setStatus('idle')
  }, [])

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault()
    log.info('File dropped via drag-and-drop')
    const file = e.dataTransfer.files[0]
    if (file) handleFileSelect(file)
  }, [handleFileSelect])

  const handleInputChange = useCallback((e: React.ChangeEvent<HTMLInputElement>) => {
    log.info('File selected via input dialog')
    const file = e.target.files?.[0]
    if (file) handleFileSelect(file)
  }, [handleFileSelect])

  const removeBackground = useCallback(async () => {
    if (!inputImage) {
      log.warn('removeBackground called without input image')
      return
    }

    log.info('Starting background removal', { model: selectedModel })
    setStatus('loading-model')
    setStatusMessage('Preparando modelo...')
    setProgress(0)

    try {
      const response = await fetch(inputImage)
      const blob = await response.blob()
      const arrayBuffer = await blob.arrayBuffer()
      log.info('Image fetched for worker', { size: arrayBuffer.byteLength, mimeType: blob.type })

      const worker = getWorker()

      worker.onmessage = (e) => {
        const msg = e.data
        switch (msg.type) {
          case 'device-info':
            log.info('Inference device detected', { device: msg.device })
            break
          case 'progress':
            setProgress(msg.progress)
            setStatusMessage(`Baixando modelo... ${msg.progress}%`)
            log.debug('Model download progress', { progress: msg.progress })
            break
          case 'model-loaded':
            log.info('Model loaded in worker', { model: msg.model, loadTimeMs: msg.loadTimeMs })
            setStatusMessage('Modelo carregado!')
            break
          case 'inference-start':
            setStatus('processing')
            setStatusMessage('Removendo fundo...')
            setProgress(0)
            log.info('Inference started in worker')
            break
          case 'heartbeat':
            log.info('Worker heartbeat', { elapsedSeconds: msg.elapsedSeconds })
            setStatusMessage(`Removendo fundo... (${msg.elapsedSeconds}s)`)
            break
          case 'inference-complete': {
            const resultBlob = new Blob([msg.imageData], { type: 'image/png' })
            const url = URL.createObjectURL(resultBlob)
            setOutputUrl(url)
            setStatus('done')
            setStatusMessage('Pronto!')
            log.info('Background removal complete', { inferenceTimeMs: msg.inferenceTimeMs, totalTimeMs: msg.totalTimeMs })
            break
          }
          case 'error':
            setStatus('error')
            setStatusMessage(`Erro: ${msg.message}`)
            log.error('Worker reported error', { message: msg.message })
            break
        }
      }

      worker.onerror = (err) => {
        log.error('Worker crashed', { message: err.message })
        setStatus('error')
        setStatusMessage('Erro: Worker crashed')
        workerRef.current = null
      }

      const modelConfig = MODELS.find((m) => m.id === selectedModel)
      worker.postMessage(
        { type: 'run', model: selectedModel, dtype: modelConfig?.dtype, imageData: arrayBuffer, mimeType: blob.type },
        [arrayBuffer]
      )
      log.info('Image sent to inference worker')
    } catch (err: any) {
      log.error('Failed to send image to worker', { error: err.message })
      setStatus('error')
      setStatusMessage(`Erro: ${err.message || 'Falha ao processar'}`)
    }
  }, [inputImage, selectedModel, getWorker])

  const downloadResult = useCallback(() => {
    if (!outputUrl) {
      log.warn('downloadResult called without output')
      return
    }
    log.info('Downloading result image')
    const a = document.createElement('a')
    a.href = outputUrl
    a.download = 'sem-fundo.png'
    a.click()
  }, [outputUrl])

  const reset = useCallback(() => {
    log.info('Resetting state - new image')
    setInputImage(null)
    setOutputUrl(null)
    setStatus('idle')
    setStatusMessage('')
    setProgress(0)
  }, [])

  const handleModelChange = useCallback((e: React.ChangeEvent<HTMLSelectElement>) => {
    const newModel = e.target.value
    log.info('Model changed', { from: selectedModel, to: newModel })
    setSelectedModel(newModel)
  }, [selectedModel])

  const isProcessing = status === 'loading-model' || status === 'processing'

  return (
    <div className="app">
      <h1>✂️ Remover Fundo</h1>
      <p className="subtitle">Remoção de fundo local com IA — roda 100% no seu navegador</p>

      <div className="model-selector">
        <label htmlFor="model-select">Modelo:</label>
        <select
          id="model-select"
          value={selectedModel}
          onChange={handleModelChange}
          disabled={isProcessing}
        >
          {MODELS.map((m) => (
            <option key={m.id} value={m.id}>{m.label}</option>
          ))}
        </select>
      </div>

      {!inputImage && (
        <div
          className="upload-zone"
          onClick={() => { log.debug('Upload zone clicked'); fileInputRef.current?.click() }}
          onDrop={handleDrop}
          onDragOver={(e) => { e.preventDefault(); e.currentTarget.classList.add('dragover') }}
          onDragLeave={(e) => e.currentTarget.classList.remove('dragover')}
          role="button"
          tabIndex={0}
          aria-label="Selecionar imagem"
          onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { log.debug('Upload zone activated via keyboard'); fileInputRef.current?.click() } }}
        >
          <p>📁 Clique ou arraste uma imagem aqui</p>
          <p className="hint">Suporta PNG, JPG, WebP</p>
        </div>
      )}

      <input
        ref={fileInputRef}
        type="file"
        accept="image/*"
        hidden
        onChange={handleInputChange}
      />

      {inputImage && (
        <>
          <div className="images-container">
            <div className="image-panel">
              <h3>Original</h3>
              <img src={inputImage} alt="Imagem original" />
            </div>
            <div className="image-panel">
              <h3>Sem Fundo</h3>
              {outputUrl ? (
                <div className="checkerboard">
                  <img
                    src={outputUrl}
                    alt="Imagem sem fundo"
                    onClick={() => { log.info('Opening result in modal'); setModalImage(outputUrl) }}
                    style={{ cursor: 'pointer' }}
                    title="Clique para ver em tamanho real"
                  />
                </div>
              ) : (
                <p style={{ color: 'var(--text-muted)', fontSize: '0.9rem' }}>
                  Clique em "Remover Fundo" para processar
                </p>
              )}
            </div>
          </div>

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

          <div className="actions">
            <button
              className="btn btn-primary"
              onClick={removeBackground}
              disabled={isProcessing}
            >
              {isProcessing ? '⏳ Processando...' : '✂️ Remover Fundo'}
            </button>

            {outputUrl && (
              <button className="btn btn-secondary" onClick={downloadResult}>
                💾 Salvar PNG
              </button>
            )}

            <button
              className="btn btn-secondary"
              onClick={reset}
              disabled={isProcessing}
            >
              🔄 Nova Imagem
            </button>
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
