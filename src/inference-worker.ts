import { pipeline, env, type ImageSegmentationPipeline } from '@huggingface/transformers'

env.allowLocalModels = false

type Dtype = 'fp16' | 'q8' | 'auto' | 'fp32' | 'int8' | 'uint8' | 'q4' | 'bnb4' | 'q4f16'

type InferenceRequest = {
  type: 'run'
  model: string
  dtype?: Dtype
  imageData: ArrayBuffer
  mimeType: string
}

type WorkerMessage =
  | { type: 'progress'; progress: number; status?: string }
  | { type: 'model-loaded'; model: string; loadTimeMs: number; device: string }
  | { type: 'inference-start' }
  | { type: 'inference-complete'; imageData: ArrayBuffer; inferenceTimeMs: number; totalTimeMs: number }
  | { type: 'error'; message: string }
  | { type: 'heartbeat'; elapsedSeconds: number }
  | { type: 'device-info'; device: string }
  | { type: 'status-message'; message: string }

let currentPipeline: ImageSegmentationPipeline | null = null
let currentModel: string | null = null
let currentDevice: 'webgpu' | 'wasm' | null = null
let hasWebGPU = false

function sendLog(message: string, data?: unknown): void {
  try {
    fetch('/__log', {
      method: 'POST',
      body: JSON.stringify({ level: 'INFO', context: 'InferenceWorker', message, data }),
      keepalive: true,
    })
  } catch {
    // ignore
  }
}

async function detectDevice(): Promise<'webgpu' | 'wasm'> {
  try {
    const gpu = (navigator as any).gpu
    if (!gpu) {
      sendLog('WebGPU not available in this context, falling back to WASM')
      return 'wasm'
    }
    const adapter = await gpu.requestAdapter()
    if (!adapter) {
      sendLog('WebGPU adapter not found, falling back to WASM')
      return 'wasm'
    }
    sendLog('WebGPU available', { adapterInfo: adapter.info || 'unknown' })
    return 'webgpu'
  } catch (err: any) {
    sendLog('WebGPU detection failed, falling back to WASM', { error: err.message })
    return 'wasm'
  }
}

const deviceReady = detectDevice().then((d) => {
  hasWebGPU = d === 'webgpu'
  self.postMessage({ type: 'device-info', device: d } satisfies WorkerMessage)
  return d
})

async function loadPipeline(model: string, dtype: Dtype | undefined, device: 'webgpu' | 'wasm'): Promise<ImageSegmentationPipeline> {
  return await pipeline('background-removal', model, {
    dtype: dtype || undefined,
    device,
    progress_callback: (p: { progress?: number; status?: string }) => {
      if (p.progress != null) {
        self.postMessage({ type: 'progress', progress: Math.round(p.progress), status: p.status } satisfies WorkerMessage)
      }
      if (p.status === 'done') {
        sendLog('Model file download complete')
      }
    },
  }) as unknown as ImageSegmentationPipeline
}

async function runInference(pipe: ImageSegmentationPipeline, imageUrl: string): Promise<Blob> {
  const output = await (pipe as any)(imageUrl)
  const result = Array.isArray(output) ? output[0] : output
  return await result.toBlob()
}

self.onmessage = async (e: MessageEvent<InferenceRequest>) => {
  const { model, dtype, imageData, mimeType } = e.data

  if (e.data.type !== 'run') return

  await deviceReady

  const totalStart = performance.now()
  sendLog('Received inference request', { model, dtype, imageSize: imageData.byteLength })

  try {
    const needsReload = !currentPipeline || currentModel !== model
    let device: 'webgpu' | 'wasm' = hasWebGPU ? 'webgpu' : 'wasm'

    if (needsReload) {
      sendLog('Loading model pipeline', { model, device })
      const modelStart = performance.now()

      try {
        currentPipeline = await loadPipeline(model, dtype, device)
      } catch (loadErr: any) {
        if (device === 'webgpu') {
          sendLog('WebGPU pipeline failed, retrying with WASM', { error: loadErr.message })
          self.postMessage({ type: 'status-message', message: 'WebGPU incompatível com este modelo, usando CPU...' } satisfies WorkerMessage)
          device = 'wasm'
          currentPipeline = await loadPipeline(model, dtype, device)
        } else {
          throw loadErr
        }
      }

      currentModel = model
      currentDevice = device
      const loadTimeMs = Math.round(performance.now() - modelStart)
      sendLog('Model pipeline ready', { model, device, loadTimeMs })
      self.postMessage({ type: 'model-loaded', model, loadTimeMs, device } satisfies WorkerMessage)
    } else {
      device = currentDevice || 'wasm'
      sendLog('Reusing cached pipeline', { model, device })
    }

    self.postMessage({ type: 'inference-start' } satisfies WorkerMessage)
    sendLog('Starting inference', { device })

    const inferenceStart = performance.now()

    let heartbeatInterval: ReturnType<typeof setInterval> | null = setInterval(() => {
      const elapsed = Math.round((performance.now() - inferenceStart) / 1000)
      sendLog('Inference heartbeat - still processing', { elapsedSeconds: elapsed, device })
      self.postMessage({ type: 'heartbeat', elapsedSeconds: elapsed } satisfies WorkerMessage)
    }, 3000)

    const blob = new Blob([imageData], { type: mimeType })
    const imageUrl = URL.createObjectURL(blob)

    let resultBlob: Blob
    try {
      resultBlob = await runInference(currentPipeline!, imageUrl)
    } catch (inferErr: any) {
      if (device === 'webgpu') {
        sendLog('WebGPU inference failed, retrying with WASM', { error: inferErr.message })
        self.postMessage({ type: 'status-message', message: 'WebGPU falhou na inferência, recarregando com CPU...' } satisfies WorkerMessage)
        currentPipeline = await loadPipeline(model, dtype, 'wasm')
        currentDevice = 'wasm'
        resultBlob = await runInference(currentPipeline, imageUrl)
      } else {
        throw inferErr
      }
    } finally {
      URL.revokeObjectURL(imageUrl)
      if (heartbeatInterval) {
        clearInterval(heartbeatInterval)
        heartbeatInterval = null
      }
    }

    const resultBuffer = await resultBlob.arrayBuffer()

    const inferenceTimeMs = Math.round(performance.now() - inferenceStart)
    const totalTimeMs = Math.round(performance.now() - totalStart)
    sendLog('Inference complete', { inferenceTimeMs, totalTimeMs, device: currentDevice, resultSize: resultBuffer.byteLength })

    self.postMessage(
      { type: 'inference-complete', imageData: resultBuffer, inferenceTimeMs, totalTimeMs } satisfies WorkerMessage,
      { transfer: [resultBuffer] }
    )
  } catch (err: any) {
    sendLog('Inference failed', { error: err.message })
    self.postMessage({ type: 'error', message: err.message || 'Inference failed' } satisfies WorkerMessage)
  }
}
