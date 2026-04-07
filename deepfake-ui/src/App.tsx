import { ChangeEvent, DragEvent, useEffect, useMemo, useState } from 'react'
import './App.css'

type PredictionResponse = {
  prediction: 'Real' | 'Fake'
  confidence: number
  real_prob: number
  fake_prob: number
  note?: string
}

type HistoryItem = {
  id: string
  fileName: string
  fileType: string
  previewUrl: string
  timestamp: string
  result: PredictionResponse
}

const API_BASE = 'http://127.0.0.1:8000'
const MAX_HISTORY = 10

function App() {
  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string>('')
  const [dragActive, setDragActive] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState<PredictionResponse | null>(null)
  const [history, setHistory] = useState<HistoryItem[]>([])
  const [animatedConfidence, setAnimatedConfidence] = useState(0)

  const isImage = useMemo(() => selectedFile?.type.startsWith('image/'), [selectedFile])
  const isVideo = useMemo(() => selectedFile?.type.startsWith('video/'), [selectedFile])

  useEffect(() => {
    if (!result) {
      setAnimatedConfidence(0)
      return
    }

    let frameId = 0
    const startTime = performance.now()
    const targetValue = result.confidence

    const animate = (time: number) => {
      const progress = Math.min((time - startTime) / 800, 1)
      const eased = 1 - Math.pow(1 - progress, 3)
      setAnimatedConfidence(targetValue * eased)

      if (progress < 1) {
        frameId = window.requestAnimationFrame(animate)
      }
    }

    frameId = window.requestAnimationFrame(animate)

    return () => window.cancelAnimationFrame(frameId)
  }, [result])

  const validateFile = (file: File): string | null => {
    const allowedImage = ['image/jpeg', 'image/png']
    const allowedVideo = ['video/mp4', 'video/quicktime']

    if (![...allowedImage, ...allowedVideo].includes(file.type)) {
      return 'Please upload JPG, PNG, MP4, or MOV files only.'
    }

    return null
  }

  const handleFileSelection = (file: File) => {
    const validationError = validateFile(file)
    if (validationError) {
      setError(validationError)
      return
    }

    setError('')
    setResult(null)
    setSelectedFile(file)

    if (previewUrl) {
      URL.revokeObjectURL(previewUrl)
    }

    const url = URL.createObjectURL(file)
    setPreviewUrl(url)
  }

  const onFileInputChange = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0]
    if (!file) return
    handleFileSelection(file)
  }

  const onDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault()
    setDragActive(false)
    const file = event.dataTransfer.files?.[0]
    if (!file) return
    handleFileSelection(file)
  }

  const onDragOver = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault()
    setDragActive(true)
  }

  const onDragLeave = () => setDragActive(false)

  const clearSelectedFile = () => {
    setSelectedFile(null)
    setError('')
    setResult(null)

    if (previewUrl) {
      URL.revokeObjectURL(previewUrl)
      setPreviewUrl('')
    }

    const input = document.getElementById('fileInput') as HTMLInputElement | null
    if (input) {
      input.value = ''
    }
  }

  const handlePredict = async () => {
    if (!selectedFile) {
      setError('Please upload a file first.')
      return
    }

    setLoading(true)
    setError('')
    setResult(null)

    try {
      const formData = new FormData()
      formData.append('file', selectedFile)

      const endpoint = selectedFile.type.startsWith('video/') ? '/predict-video' : '/predict'
      const response = await fetch(`${API_BASE}${endpoint}`, {
        method: 'POST',
        body: formData,
      })

      if (!response.ok) {
        const payload = await response.json().catch(() => ({}))
        throw new Error(payload.detail || 'Prediction request failed.')
      }

      const data: PredictionResponse = await response.json()
      setResult(data)

      const historyItem: HistoryItem = {
        id: `${Date.now()}-${Math.random()}`,
        fileName: selectedFile.name,
        fileType: selectedFile.type,
        previewUrl,
        timestamp: new Date().toLocaleString(),
        result: data,
      }

      setHistory((prev) => [historyItem, ...prev].slice(0, MAX_HISTORY))
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Unknown error occurred.'
      if (message.toLowerCase().includes('failed to fetch')) {
        setError('Cannot connect to backend. Please start FastAPI server on http://127.0.0.1:8000')
      } else {
        setError(message)
      }
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="deepguard-shell">
      <header className="deepguard-header">
        <div className="deepguard-brand">
          <div className="deepguard-logo" aria-hidden="true">
            <svg viewBox="0 0 100 100" fill="none" role="img" aria-label="DeepGuard logo">
              <path d="M50 6 86 25v42L50 94 14 67V25L50 6Z" stroke="currentColor" strokeWidth="6" />
              <path d="M50 21 73 33v28L50 79 27 61V33L50 21Z" stroke="currentColor" strokeWidth="4" opacity="0.65" />
            </svg>
          </div>
          <div>
            <h1 className="deepguard-title">DeepGuard</h1>
            <p className="deepguard-subtitle">Powered by EfficientNet-B0</p>
          </div>
        </div>
      </header>

      <main className="deepguard-layout">
        <section className={`panel upload-panel ${dragActive ? 'drag-active' : ''}`} onDrop={onDrop} onDragOver={onDragOver} onDragLeave={onDragLeave} onClick={() => document.getElementById('fileInput')?.click()}>
          <input id="fileInput" type="file" accept="image/jpeg,image/png,video/mp4,video/quicktime" className="hidden" onChange={onFileInputChange} />

          <div className="upload-zone">
            {!selectedFile ? (
              <>
                <div className="upload-icon" aria-hidden="true">
                  <svg viewBox="0 0 64 64" fill="none">
                    <path d="M32 10v26" stroke="currentColor" strokeWidth="4" strokeLinecap="round" />
                    <path d="M22 26 32 36l10-10" stroke="currentColor" strokeWidth="4" strokeLinecap="round" strokeLinejoin="round" />
                    <path d="M16 46h32" stroke="currentColor" strokeWidth="4" strokeLinecap="round" />
                  </svg>
                </div>
                <h2 className="upload-title">Drop file to analyze</h2>
                <p className="upload-subtitle">JPG · PNG · MP4 · MOV</p>

                <div className="file-pill-row" aria-hidden="true">
                  <span className="file-pill">.jpg</span>
                  <span className="file-pill">.png</span>
                  <span className="file-pill">.mp4</span>
                  <span className="file-pill">.mov</span>
                </div>
              </>
            ) : (
              <div className="selected-preview">
                <div className="panel-label">Preview</div>
                {isImage && previewUrl && <img src={previewUrl} alt="preview" className="preview-media preview-media-active" />}
                {isVideo && previewUrl && (
                  <video controls className="preview-media preview-media-active">
                    <source src={previewUrl} type={selectedFile?.type} />
                  </video>
                )}
                <p className="preview-filename">{selectedFile.name}</p>
                <button
                  type="button"
                  className="remove-button"
                  onClick={(event) => {
                    event.stopPropagation()
                    clearSelectedFile()
                  }}
                >
                  Remove file
                </button>
              </div>
            )}
          </div>

          <div className="upload-actions">
            <button
              type="button"
              onClick={(event) => {
                event.stopPropagation()
                handlePredict()
              }}
              disabled={loading || !selectedFile}
              className="analyze-button"
            >
              {loading && <span className="spinner" />}
              <span>{loading ? 'Analyzing...' : 'Analyze'}</span>
            </button>

            {error && <p className="error-banner">{error}</p>}
          </div>
        </section>

        <section className="right-column">
          <div className={`panel result-panel ${result ? 'result-ready' : ''}`}>
            <div className="panel-label">Result</div>

            {!result ? (
              <div className="empty-result">Awaiting input...</div>
            ) : (
              <>
                <div className={`result-wordmark ${result.prediction === 'Fake' ? 'fake' : 'real'}`}>
                  {result.prediction.split('').map((letter, index) => (
                    <span key={`${letter}-${index}`} style={{ animationDelay: `${index * 80}ms` }}>
                      {letter}
                    </span>
                  ))}
                </div>

                <div className="confidence-line">Confidence {animatedConfidence.toFixed(2)}%</div>

                <div className="probability-block">
                  <div className="probability-row">
                    <span>Real probability</span>
                    <span>{result.real_prob.toFixed(2)}%</span>
                  </div>
                  <div className="progress-track">
                    <div className="progress-fill real-fill" style={{ width: `${result.real_prob}%` }} />
                  </div>
                </div>

                <div className="probability-block">
                  <div className="probability-row">
                    <span>Fake probability</span>
                    <span>{result.fake_prob.toFixed(2)}%</span>
                  </div>
                  <div className="progress-track">
                    <div className="progress-fill fake-fill" style={{ width: `${result.fake_prob}%` }} />
                  </div>
                </div>

                {result.note && <p className="result-note">{result.note}</p>}

                <div className={`result-badge ${result.prediction === 'Fake' ? 'fake' : 'real'}`}>{result.prediction.toUpperCase()}</div>
              </>
            )}
          </div>

          <div className="panel recent-panel">
            <div className="panel-label">Recent</div>
            <div className="history-list">
              {history.length === 0 && <p className="history-empty">No predictions yet.</p>}

              {history.map((item, index) => (
                <div key={item.id} className="history-item" style={{ animationDelay: `${index * 70}ms` }}>
                  {item.fileType.startsWith('image/') ? (
                    <img src={item.previewUrl} alt={item.fileName} className="history-thumb" />
                  ) : (
                    <video className="history-thumb">
                      <source src={item.previewUrl} type={item.fileType} />
                    </video>
                  )}

                  <div className="history-copy">
                    <p className="history-name">{item.fileName}</p>
                    <p className="history-time">{item.timestamp}</p>
                  </div>

                  <span className={`history-badge ${item.result.prediction === 'Fake' ? 'fake' : 'real'}`}>
                    {item.result.prediction.toUpperCase()}
                  </span>
                </div>
              ))}
            </div>
          </div>

          <div className="panel model-panel">
            <div className="panel-label">Model Info</div>
            <div className="model-grid">
              <div className="stat-item">
                <span>Architecture</span>
                <strong>EfficientNet-B0</strong>
              </div>
              <div className="stat-item">
                <span>Input Size</span>
                <strong>224 x 224</strong>
              </div>
              <div className="stat-item">
                <span>Classes</span>
                <strong>Real / Fake</strong>
              </div>
              <div className="stat-item">
                <span>Framework</span>
                <strong>PyTorch + FastAPI</strong>
              </div>
            </div>
          </div>
        </section>
      </main>
    </div>
  )
}

export default App
