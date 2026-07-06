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
  | { type: 'model-loaded'; model: string; loadTimeMs: number }
  | { type: 'inference-start' }
  | { type: 'inference-complete'; imageData: ArrayBuffer; inferenceTimeMs: number; totalTimeMs: number }
  | { type: 'error'; message: string }
  | { type: 'heartbeat'; elapsedSeconds: number }
  | { type: 'device-info'; device: string }

let currentPipeline: ImageSegmentationPipeline | null = null
let currentModel: string | null = null
let detectedDevice: 'webgpu' | 'wasm' = 'wasm'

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
  detectedDevice = d
  self.postMessage({ type: 'device-info', device: d } satisfies WorkerMessage)
  return d
})

self.onmessage = async (e: MessageEvent<InferenceRequest>) => {
  const { model, dtype, imageData, mimeType } = e.data

  if (e.data.type !== 'run') return

  await deviceReady

  const totalStart = performance.now()
  sendLog('Received inference request', { model, dtype, device: detectedDevice, imageSize: imageData.byteLength })

  try {
    if (!currentPipeline || currentModel !== model) {
      sendLog('Loading model pipeline', { model, device: detectedDevice })
      const modelStart = performance.now()

      currentPipeline = await pipeline('background-removal', model, {
        dtype: dtype || undefined,
        device: detectedDevice,
        progress_callback: (p: { progress?: number; status?: string }) => {
          if (p.progress != null) {
            self.postMessage({ type: 'progress', progress: Math.round(p.progress), status: p.status } satisfies WorkerMessage)
          }
          if (p.status === 'done') {
            sendLog('Model file download complete')
          }
        },
      }) as unknown as ImageSegmentationPipeline
      currentModel = model

      const loadTimeMs = Math.round(performance.now() - modelStart)
      sendLog('Model pipeline ready', { model, device: detectedDevice, loadTimeMs })
      self.postMessage({ type: 'model-loaded', model, loadTimeMs } satisfies WorkerMessage)
    } else {
      sendLog('Reusing cached pipeline', { model })
    }

    self.postMessage({ type: 'inference-start' } satisfies WorkerMessage)
    sendLog('Starting inference', { device: detectedDevice })

    const inferenceStart = performance.now()

    let heartbeatInterval: ReturnType<typeof setInterval> | null = setInterval(() => {
      const elapsed = Math.round((performance.now() - inferenceStart) / 1000)
      sendLog('Inference heartbeat - still processing', { elapsedSeconds: elapsed, device: detectedDevice })
      self.postMessage({ type: 'heartbeat', elapsedSeconds: elapsed } satisfies WorkerMessage)
    }, 3000)

    const blob = new Blob([imageData], { type: mimeType })
    const imageUrl = URL.createObjectURL(blob)

    let output: any
    try {
      output = await (currentPipeline as any)(imageUrl)
    } finally {
      URL.revokeObjectURL(imageUrl)
      if (heartbeatInterval) {
        clearInterval(heartbeatInterval)
        heartbeatInterval = null
      }
    }

    const result = Array.isArray(output) ? output[0] : output
    const resultBlob: Blob = await result.toBlob()
    const resultBuffer = await resultBlob.arrayBuffer()

    const inferenceTimeMs = Math.round(performance.now() - inferenceStart)
    const totalTimeMs = Math.round(performance.now() - totalStart)
    sendLog('Inference complete', { inferenceTimeMs, totalTimeMs, device: detectedDevice, resultSize: resultBuffer.byteLength })

    self.postMessage(
      { type: 'inference-complete', imageData: resultBuffer, inferenceTimeMs, totalTimeMs } satisfies WorkerMessage,
      { transfer: [resultBuffer] }
    )
  } catch (err: any) {
    sendLog('Inference failed', { error: err.message, device: detectedDevice })
    self.postMessage({ type: 'error', message: err.message || 'Inference failed' } satisfies WorkerMessage)
  }
}
