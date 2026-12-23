export const labels = ['Yok', 'Hafif', 'Orta', 'Ağır', 'İleri']
export const modelNames = { efficientnet: 'EfficientNet-B3', densenet: 'DenseNet121', ensemble: 'Ensemble 50/50' }
export const modelKeys = ['efficientnet', 'densenet', 'ensemble'] as const
export type ModelKey = typeof modelKeys[number]
export type SingleModel = Exclude<ModelKey, 'ensemble'>

export type Scores = { scores: number[]; class_id: number; max_score: number; margin: number }
export type Cam = { fold: number; target_class: number; has_signal: boolean; tta: boolean }
type ModelScores = Scores & { cam: Cam; versions: Record<string, string>; seconds: number; fold_scores?: number[][] }
type Comparison = { class_distance: number; distribution_distance: number; disagrees: boolean; large_disagreement: boolean }
type Quality = { width: number; height: number; low_resolution: boolean; dark: boolean; insufficient: boolean }
export type AnalysisResult = {
  models: Record<SingleModel, ModelScores>; ensemble: Scores; comparison: Comparison
  seconds: number; fold_count: number; device: string; tta: boolean
  low_score_threshold: number; low_score: boolean
}
export type AgentReport = {
  mode: 'agent' | 'fallback'; reason: string | null; text: string[]; disclaimer: string
  ensemble_class: string; ensemble_score: number; insufficient_evidence: boolean
  tool_calls: { name: string; seconds: number; arguments: unknown; output: unknown }[]
}
export type AssistantTurn = Pick<AgentReport, 'mode' | 'reason' | 'text' | 'tool_calls'> & { question: string }
export type AgentProgress = { stage: string; completed: number; total: number }
export type Analysis = {
  id: string; status: 'queued' | 'running' | 'done' | 'failed' | 'cancelled'
  progress: number; stage: string; error: string | null; quality: Quality
  result: AnalysisResult | null; report: AgentReport | null; agent_busy: boolean; created: number
  agent_progress?: AgentProgress | null; chat?: AssistantTurn[]; saved?: boolean
}
export type AnalysisSession = { id: string; token: string }
export type Session = AnalysisSession & { title: string; saved?: boolean }
export type DemoSample = { id: string; class_id: number; label: string }
export type Health = {
  status: 'ready' | 'setup_required'; missing_models: string[]; device: string
  limits: { bytes: number; side: number }; class_names: string[]; disclaimer: string; ollama_model: string
}
export type Metric = {
  qwk: number; accuracy: number; macro_precision: number; macro_recall: number; macro_f1: number; weighted_f1: number
  confusion: number[][]; classes: { label: string; precision: number; recall: number; f1: number; support: number }[]
}
export type HistoryEntry = { epoch: number; qwk: number; macro_f1: number; accuracy: number; train_loss: number }
export type MetricsMode = Record<ModelKey, Metric> & {
  disagreements: number; ensemble_fold_qwk: { mean: number; std: number }
}
export type Metrics = {
  sample_count: number; class_names: string[]; excluded_count: number
  modes: Record<'single' | 'tta', MetricsMode>
  splits: Record<string, { train: number; val: number; test: number }>
  training: Record<SingleModel, Record<string, HistoryEntry[]>>
}

export const percent = (value: number, digits = 1) => value.toLocaleString('tr-TR', {
  style: 'percent', minimumFractionDigits: digits, maximumFractionDigits: digits,
})
export const fixed = (value: number, digits = 2) =>
  value.toLocaleString('tr-TR', { minimumFractionDigits: digits, maximumFractionDigits: digits })

export async function request<T>(path: string, options: RequestInit = {}, session?: AnalysisSession): Promise<T> {
  const headers = new Headers(options.headers)
  if (session) headers.set('X-Analysis-Token', session.token)
  const response = await fetch(path, { ...options, headers })
  if (!response.ok) {
    const error = await response.json().catch(() => ({}))
    throw new Error(typeof error.detail === 'string' ? error.detail : 'İstek tamamlanamadı.')
  }
  if (response.status === 204) return undefined as T
  return response.json() as Promise<T>
}

export async function requestBlob(path: string, session: AnalysisSession, signal?: AbortSignal) {
  const response = await fetch(path, { headers: { 'X-Analysis-Token': session.token }, signal })
  if (!response.ok) throw new Error('Dosya alınamadı.')
  return response.blob()
}
