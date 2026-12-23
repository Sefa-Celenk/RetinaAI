import { useEffect, useRef, useState } from 'react'
import type { ChangeEvent, DragEvent } from 'react'
import { createRoot } from 'react-dom/client'
import {
  Activity, ArrowDownToLine, ArrowRight, AudioLines, ChartNoAxesCombined, ChevronRight,
  CircleHelp, ClipboardList, Eye, FileImage, Focus, Layers3, LockKeyhole, Menu,
  ScanLine, ShieldCheck, Sparkles, Trash2, UploadCloud, X,
} from 'lucide-react'
import {
  fixed, labels, modelKeys, modelNames, percent, request, requestBlob,
} from './models'
import type {
  AgentReport, Analysis, AnalysisResult, AnalysisSession, AssistantTurn, DemoSample, Health, Metrics, Scores, Session, SingleModel,
} from './models'
import { Performance } from './Performance'
import { ChatPanel, DemoPage, HistoryPage, ToolTrace } from './Phase2'

import './style.css'

const menu = [
  { key: 'upload', label: 'Yeni analiz', icon: ScanLine },
  { key: 'results', label: 'Sonuçlar', icon: ClipboardList },
  { key: 'models', label: 'Model merkezi', icon: ChartNoAxesCombined },
  { key: 'agent', label: 'Asistan', icon: Sparkles },
  { key: 'demo', label: 'Demo merkezi', icon: FileImage },
  { key: 'history', label: 'Analiz geçmişi', icon: Layers3 },
  { key: 'about', label: 'Hakkında', icon: CircleHelp },
] as const
type Page = typeof menu[number]['key']
const libraryKey = 'retina-local-analyses'
const archiveKey = 'retina-saved-analyses'
const notice = 'Akademik araştırma prototipi. Klinik tanı veya tedavi kararlarında kullanılmaz.'
const colors = ['#2d8e71', '#61a68c', '#d0a24e', '#d47e5e', '#b86575']

function savedSessions(): Session[] {
  try {
    const read = (storage: Storage, key: string): Session[] => {
      const parsed: unknown = JSON.parse(storage.getItem(key) ?? '[]')
      return Array.isArray(parsed) ? parsed.filter(row => row && typeof row.id === 'string' && typeof row.token === 'string') : []
    }
    return [...new Map([...read(sessionStorage, libraryKey), ...read(localStorage, archiveKey)].map(row => [row.id, row])).values()]
  } catch { return [] }
}

function emptyState(title: string, text: string, go?: () => void) {
  return <div className="empty-state card"><span className="section-icon"><ClipboardList size={23} /></span>
    <h2>{title}</h2><p>{text}</p>{go && <button className="button secondary" onClick={go}>Yeni analiz <ArrowRight size={15} /></button>}
  </div>
}

function UploadPage({ file, fileUrl, choose, clear, submit, pending, error, current, health, metrics, openModels, cancel }: {
  file: File | null; fileUrl: string; choose: (file?: File) => void; clear: () => void; submit: () => void
  pending: boolean; error: string; current: Analysis | null; health: Health | null; metrics: Metrics | null
  openModels: () => void; cancel: () => void
}) {
  const field = useRef<HTMLInputElement>(null)
  const [drag, setDrag] = useState(false)
  const active = current?.status === 'queued' || current?.status === 'running'
  const onDrop = (event: DragEvent) => {
    event.preventDefault()
    setDrag(false)
    if (!active && !pending) choose(event.dataTransfer.files[0])
  }
  return <div className="page-stack">
    <section className="hero">
      <div className="hero-copy">
        <div className="hero-label"><Activity size={16} /> Fundus görüntüleme</div>
        <h1>Retina analizi</h1>
        <p>Fundus fotoğrafını iki eğitilmiş modelle inceleyin. Sınıf skorlarını karşılaştırın ve modelin dayandığı bölgeleri Grad-CAM ile keşfedin.</p>
      </div>
      <div className="hero-visual" aria-hidden="true"><div className="orbit outer" /><div className="orbit inner" />
        <div className="retina-disc"><Eye size={90} strokeWidth={1} /></div><span className="dot one" /><span className="dot two" />
      </div>
    </section>
    <div className="upload-layout">
      <section className="card upload-card">
        <div className="card-heading"><span className="section-icon"><UploadCloud size={21} /></span>
          <div><h2>Görüntü yükle</h2><p>Analiz etmek istediğiniz fundus fotoğrafını seçin.</p></div>
        </div>
        <input ref={field} type="file" accept="image/jpeg,image/png" onChange={(event: ChangeEvent<HTMLInputElement>) => {
          choose(event.target.files?.[0]); event.target.value = ''
        }} className="sr-only" aria-label="Fundus fotoğrafı" tabIndex={-1} />
        <div className={`dropzone ${drag ? 'dragging' : ''}`} onDragOver={event => { event.preventDefault(); setDrag(true) }}
          onDragLeave={() => setDrag(false)} onDrop={onDrop}>
          {file ? <>
            {fileUrl ? <img src={fileUrl} className="upload-preview" alt="Yüklenen fundus önizlemesi" /> : <FileImage size={30} />}
            <div className="selected-name"><strong>{file.name}</strong><small>{fixed(file.size / 1_000_000, 2)} MB</small></div>
            <button className="icon-button" aria-label="Seçili görüntüyü kaldır" disabled={active || pending} onClick={clear}><X size={19} /></button>
          </> : <>
            <span className="upload-icon"><FileImage size={28} /></span>
            <strong>Görüntüyü buraya sürükleyin</strong>
            <span>veya bilgisayarınızdan bir dosya seçin</span>
            <button className="button secondary" onClick={() => field.current?.click()} disabled={active || pending}>Dosya seç</button>
          </>}
        </div>
        <div className="upload-spec"><span>PNG veya JPEG</span><span>En çok {(health?.limits.bytes ?? 10_000_000) / 1_000_000} MB</span><span>{health?.limits.side ?? 4096} × {health?.limits.side ?? 4096} piksel</span></div>
        {active && current && <div className="processing" role="status">
          <div><strong>{current.stage}</strong><span>{current.progress}%</span></div>
          <progress value={current.progress} max={100} />
        </div>}
        {current?.status === 'cancelled' && <div className="note" role="status">Analiz iptal edildi.</div>}
        {(error || current?.error) && <p className="error" role="alert">{error || current?.error}</p>}
        <div className="upload-actions">
          <span><LockKeyhole size={15} /> Görüntü bu cihazda işlenir.</span>
          {active ? <button className="button secondary" onClick={cancel}>İptal et</button> :
            <button className="button primary" onClick={submit} disabled={!file || pending || health?.status !== 'ready'}>
              {pending ? 'Yükleniyor…' : 'Analizi başlat'} <ArrowRight size={17} />
            </button>}
        </div>
      </section>
      <section className="card workflow">
        <div className="card-heading"><span className="section-icon"><Layers3 size={21} /></span>
          <div><h2>Analiz akışı</h2><p>Tek fotoğraftan karşılaştırmalı çıktı.</p></div>
        </div>
        <div className="steps">
          <div><span><ScanLine size={19} /></span><div><h3>İki model, beş seviye</h3><p>EfficientNet-B3 ve DenseNet121, beşer fold ile sınıf dağılımlarını hesaplar.</p></div></div>
          <div><span><Layers3 size={19} /></span><div><h3>Eşit ağırlıklı ensemble</h3><p>İki dağılım birleştirilir ve model uyuşmazlığı gösterilir.</p></div></div>
          <div><span><Focus size={19} /></span><div><h3>Grad-CAM ve rapor</h3><p>Isı haritalarını karşılaştırın, yerel agent değerlendirmesini ve PDF’yi alın.</p></div></div>
        </div>
        <div className="workflow-foot"><ShieldCheck size={17} /> Softmax skorları klinik güven ölçüsü değildir.</div>
      </section>
    </div>
    <section className="card snapshot">
      <div className="card-heading">
        <span className="section-icon"><ChartNoAxesCombined size={20} /></span>
        <div><h2>Arşiv performansı</h2><p>APTOS 2019 · Dış test fold’ları · Yatay TTA ensemble</p></div>
        <button className="text-button" onClick={openModels}>Model merkezi <ArrowRight size={16} /></button>
      </div>
      {metrics && <div className="snapshot-values">
        <div><span>QWK</span><strong>{fixed(metrics.modes.tta.ensemble.qwk, 4)}</strong></div>
        <div><span>Doğruluk</span><strong>{percent(metrics.modes.tta.ensemble.accuracy, 2)}</strong></div>
        <div><span>Makro F1</span><strong>{fixed(metrics.modes.tta.ensemble.macro_f1, 4)}</strong></div>
        <div><span>Dış test görüntüsü</span><strong>{metrics.sample_count.toLocaleString('tr-TR')}</strong></div>
      </div>}
    </section>
  </div>
}

function Distribution({ title, value, featured }: { title: string; value: Scores; featured: boolean }) {
  const alternative = value.scores.map((score, index) => ({ score, index }))
    .filter(item => item.index !== value.class_id).sort((a, b) => b.score - a.score)[0]
  return <section className={`card distribution ${featured ? 'featured' : ''}`}>
    <h3>{title}</h3><div className="model-score"><strong>{labels[value.class_id]}</strong><span>{percent(value.max_score)}</span></div>
    <p className="score-alternative">Alternatif <strong>{labels[alternative.index]} {percent(alternative.score)}</strong> · Fark {fixed(value.margin * 100, 2)} yüzde puan</p>
    <div className="score-lines">{value.scores.map((score, index) => <div key={labels[index]}>
      <span>{labels[index]}</span><div className="bar-bg"><i style={{ width: `${score * 100}%`, background: colors[index] }} /></div>
      <span>{percent(score)}</span>
    </div>)}</div>
  </section>
}

function useAnalysisImage(session: AnalysisSession, variant: string) {
  const [image, setImage] = useState({ path: '', url: '', error: '' })
  const path = `/analyses/${session.id}/images/${variant}`
  useEffect(() => {
    const controller = new AbortController()
    let url = ''
    requestBlob(path, session, controller.signal).then(blob => {
      if (controller.signal.aborted) return
      url = URL.createObjectURL(blob)
      setImage({ path, url, error: '' })
    }).catch(error => { if (!controller.signal.aborted) setImage({ path, url: '', error: error.message }) })
    return () => { controller.abort(); if (url) URL.revokeObjectURL(url) }
  }, [path, session.id, session.token])
  return image.path === path ? image : { url: '', error: '' }
}

function Gradcam({ session, result }: { session: AnalysisSession; result: AnalysisResult }) {
  const [model, setModel] = useState<SingleModel>('efficientnet')
  const [both, setBoth] = useState(false)
  const [blend, setBlend] = useState(100)
  const [zoom, setZoom] = useState(100)
  const [anchor, setAnchor] = useState({ x: 50, y: 50 })
  const source = useAnalysisImage(session, 'original')
  const left = useAnalysisImage(session, 'efficientnet')
  const right = useAnalysisImage(session, 'densenet')
  const metadata = result.models[model].cam
  const layerStyle = { transform: `scale(${zoom / 100})`, transformOrigin: `${anchor.x}% ${anchor.y}%` }
  const panels: (SingleModel | 'original')[] = both ? ['efficientnet', 'densenet'] : ['original', model]
  return <section className="card">
    <div className="card-heading"><span className="section-icon"><Focus size={21} /></span>
      <div><h2>Görüntü karşılaştırması</h2><p>Birinci fold · Normal giriş</p></div>
      <div className="segments" aria-label="Grad-CAM modeli">
        <button aria-pressed={!both && model === 'efficientnet'} onClick={() => { setModel('efficientnet'); setBoth(false) }}>EfficientNet-B3</button>
        <button aria-pressed={!both && model === 'densenet'} onClick={() => { setModel('densenet'); setBoth(false) }}>DenseNet121</button>
        <button aria-pressed={both} onClick={() => setBoth(true)}>Yan yana</button>
      </div>
    </div>
    <div className="fundus-grid">{panels.map(key => {
      const cam = key === 'efficientnet' ? left : right
      const item = key === 'original' ? null : result.models[key].cam
      return <figure key={key}><div className="fundus-image" onClick={event => {
        const bounds = event.currentTarget.getBoundingClientRect()
        setAnchor({ x: (event.clientX - bounds.left) / bounds.width * 100, y: (event.clientY - bounds.top) / bounds.height * 100 })
      }}>{source.url && <img src={source.url} alt={key === 'original' ? 'Orijinal fundus' : ''} style={layerStyle} />}
        {key !== 'original' && cam.url && <img className="cam-layer" src={cam.url}
          style={{ ...layerStyle, opacity: blend / 100 }} alt={`${modelNames[key]} Grad-CAM`} />}
        {source.error || (key === 'original' ? '' : cam.error)}
      </div><figcaption>{item && key !== 'original' ? `${modelNames[key]} · Hedef ${labels[item.target_class]}${item.has_signal ? '' : ' · Sinyal yok'}` : 'Orijinal fotoğraf'}</figcaption></figure>
    })}</div>
    <div className="image-controls">
      <label className="opacity">Harita görünürlüğü <input type="range" value={blend} onChange={event => setBlend(Number(event.target.value))} /> %{blend}</label>
      <label className="opacity">Yakınlaştırma <input type="range" min={100} max={250} step={10} value={zoom}
        onChange={event => setZoom(Number(event.target.value))} /> %{zoom}</label>
      <button className="button secondary" onClick={() => { setZoom(100); setAnchor({ x: 50, y: 50 }); setBlend(100) }}>Görünümü sıfırla</button>
    </div>
    <p className="note">{both || metadata.has_signal ? 'Renkler, seçilen sınıfı destekleyen model aktivasyonunu gösterir. Harita lezyon sınırını doğrulamaz.' : 'Bu giriş için pozitif Grad-CAM sinyali oluşmadı.'}</p>
  </section>
}

function ResultsPage({ current, session, download, remove, openAgent, save }: {
  current: Analysis; session: Session; download: () => void; remove: () => void; openAgent: () => void; save: () => void
}) {
  const result = current.result
  return <div className="page-stack">
    <header className="page-heading"><span className="section-icon"><ClipboardList size={21} /></span>
      <div><h1>Analiz sonuçları</h1><p>{session.title}{result && ` · ${result.device} · ${fixed(result.seconds, 1)} sn`}</p></div>
      {result && <button className="button secondary" disabled={current.saved} onClick={save}>{current.saved ? 'Kaydedildi' : 'Geçmişe kaydet'}</button>}
      <button className="button secondary" onClick={remove}><Trash2 size={16} /> Analizi sil</button>
      <button className="button primary" onClick={download} disabled={!result}><ArrowDownToLine size={17} /> PDF indir</button>
    </header>
    {!result ? <div className="card"><h2>{current.stage}</h2><p>{current.error ?? `%${current.progress}`}</p><progress aria-label="Analiz ilerlemesi" max={100} value={current.progress} /></div> : <>
      <div className="score-grid">{modelKeys.map(key => <Distribution key={key} title={modelNames[key]}
        value={key === 'ensemble' ? result.ensemble : result.models[key]} featured={key === 'ensemble'} />)}</div>
      <section className={`card comparison ${result.comparison.disagrees || result.low_score ? 'flagged' : ''}`}>
        <div><h2>{result.comparison.disagrees ? 'Modeller farklı sınıf seçti' : 'Modeller aynı sınıfı seçti'}</h2>
          <p>Sınıf farkı {result.comparison.class_distance} · Dağılım farkı {percent(result.comparison.distribution_distance)}
            {result.comparison.large_disagreement && ' · Belirgin uyuşmazlık'}
            {result.low_score && ` · Ensemble skoru ${percent(result.low_score_threshold, 0)} araştırma eşiğinin altında`}</p>
          {(current.quality.dark || current.quality.low_resolution) && <p>Görüntü kalitesi sınırlı olabilir. Çözünürlük {current.quality.width} × {current.quality.height}.</p>}
        </div>
        <button className="button secondary" onClick={openAgent}><Sparkles size={17} /> Agent incelemesi</button>
      </section>
      <Gradcam session={session} result={result} />
    </>}
  </div>
}

function AgentPage({ current, busy, run, ask }: { current: Analysis; busy: boolean; run: () => void; ask: (question: string) => Promise<boolean> }) {
  const report = current.report
  const progress = current.agent_progress
  return <div className="page-stack">
    <header className="page-heading"><span className="section-icon"><Sparkles size={21} /></span>
      <div><h1>Retina AI Asistanı</h1><p>Yerel model, doğrulanmış analiz verilerine salt okunur araçlarla erişir.</p></div>
      <button className="button primary" onClick={run} disabled={busy || !current.result}>
        <Sparkles size={16} /> {busy ? 'Rapor hazırlanıyor…' : report ? 'Raporu yeniden oluştur' : 'Raporu oluştur'}
      </button>
    </header>
    {busy && <section className="card" role="status">
      <p>{progress?.stage === 'compose' ? 'Araç verileri doğrulandı. Türkçe yanıt hazırlanıyor.' :
        progress?.total ? `Araç çağrısı: ${progress.stage} · ${progress.completed}/${progress.total} tamamlandı` : 'Yerel asistan hazırlanıyor.'}</p>
      {progress?.total ? <progress aria-label="Tamamlanan araç çağrıları" max={progress.total} value={progress.completed} /> : <progress aria-label="Asistan hazırlanıyor" />}
    </section>}
    <ChatPanel key={current.id} turns={current.chat ?? []} busy={busy} ask={ask} />
    {report ? <>
      <section className="card">
        <div className="card-heading"><div><h2>{report.mode === 'agent' ? 'Yerel agent raporu' : 'Kural tabanlı yedek mod'}</h2>
          <p>Ensemble · {report.ensemble_class} · {percent(report.ensemble_score)}</p></div>
        </div>
        {report.reason && <p className="note">{report.reason}</p>}
        {report.insufficient_evidence && <p className="error">Bu girdiyle kesin yorum için yeterli kanıt yok.</p>}
        <ul className="findings">{report.text.map(text => <li key={text}>{text}</li>)}</ul>
        <p className="note">{report.disclaimer}</p>
      </section>
      <section className="card"><div className="card-heading"><div><h2>Araç çağrıları</h2><p>Başarılı gerçek çağrılar ve döndürülen kayıtlar.</p></div></div>
        <ToolTrace calls={report.tool_calls} />
      </section>
    </> : null}
  </div>
}

function App() {
  const [page, setPage] = useState<Page>('upload')
  const [drawer, setDrawer] = useState(false)
  const [health, setHealth] = useState<Health | null>(null)
  const [metrics, setMetrics] = useState<Metrics | null>(null)
  const [metricsError, setMetricsError] = useState('')
  const [sessions, setSessions] = useState(savedSessions)
  const [session, setSession] = useState<Session | null>(() => savedSessions()[0] ?? null)
  const [current, setCurrent] = useState<Analysis | null>(null)
  const [file, setFile] = useState<File | null>(null)
  const [fileUrl, setFileUrl] = useState('')
  const [error, setError] = useState('')
  const [pending, setPending] = useState(false)
  const [agentId, setAgentId] = useState('')
  const active = useRef<string | undefined>(session?.id)
  const autoOpen = useRef('')

  useEffect(() => {
    const refresh = () => request<Health>('/health').then(setHealth).catch(() => setHealth(null))
    void refresh()
    const timer = window.setInterval(refresh, 9000)
    request<Metrics>('/models/metrics').then(setMetrics).catch(err => setMetricsError(err.message))
    return () => window.clearInterval(timer)
  }, [])
  useEffect(() => {
    try {
      sessionStorage.setItem(libraryKey, JSON.stringify(sessions))
      localStorage.setItem(archiveKey, JSON.stringify(sessions.filter(item => item.saved)))
    } catch { /* Private mode */ }
  }, [sessions])
  useEffect(() => {
    if (!file) { setFileUrl(''); return }
    const url = URL.createObjectURL(file)
    setFileUrl(url)
    return () => URL.revokeObjectURL(url)
  }, [file])
  useEffect(() => {
    if (!session) return
    const controller = new AbortController()
    let timer: number | undefined
    const refresh = async () => {
      try {
        const next = await request<Analysis>(`/analyses/${session.id}`, { signal: controller.signal }, session)
        if (controller.signal.aborted || active.current !== session.id) return
        setCurrent(next)
        if (next.status === 'queued' || next.status === 'running' || next.agent_busy || agentId === session.id)
          timer = window.setTimeout(refresh, 850)
        if (next.status === 'done' && autoOpen.current === session.id) {
          autoOpen.current = ''
          setPage(value => value === 'upload' ? 'results' : value)
          setFile(null)
        }
      } catch (err) {
        if (!controller.signal.aborted) setError((err as Error).message)
      }
    }
    void refresh()
    return () => { controller.abort(); window.clearTimeout(timer) }
  }, [session, agentId])

  const go = (next: Page) => { setError(''); setPage(next); setDrawer(false) }
  const choose = (next?: File) => {
    if (!next) return
    setError('')
    if (!['image/jpeg', 'image/png'].includes(next.type)) { setError('PNG veya JPEG görüntüsü seçin.'); return }
    if (next.size === 0 || next.size > (health?.limits.bytes ?? 10_000_000)) {
      setError('Dosya boyutu yükleme sınırının dışında.'); return
    }
    setFile(next)
  }
  const selectSession = (next: Session | null) => {
    if (active.current === next?.id) return
    active.current = next?.id
    setCurrent(null)
    setSession(next)
  }
  const submit = async () => {
    if (!file || pending) return
    setError(''); setPending(true)
    try {
      const body = new FormData()
      body.append('image', file)
      const value = await request<Analysis & { access_token: string }>('/analyses', { method: 'POST', body })
      const next = { id: value.id, token: value.access_token, title: file.name }
      setSessions(previous => [next, ...previous])
      autoOpen.current = next.id
      selectSession(next)
      setCurrent(value)
    } catch (err) { setError((err as Error).message) }
    finally { setPending(false) }
  }
  const cancel = async () => {
    if (!session) return
    try {
      const next = await request<Analysis>(`/analyses/${session.id}/cancel`, { method: 'POST' }, session)
      if (active.current === session.id) setCurrent(next)
    } catch (err) { setError((err as Error).message) }
  }
  const remove = async () => {
    if (!session) return
    try {
      await request<void>(`/analyses/${session.id}`, { method: 'DELETE' }, session)
      const remaining = sessions.filter(row => row.id !== session.id)
      setSessions(remaining)
      if (active.current === session.id) selectSession(remaining[0] ?? null)
    } catch (err) { setError((err as Error).message) }
  }
  const runAgent = async (question?: string) => {
    if (!session || agentId) return false
    setAgentId(session.id); setError('')
    try {
      if (question) {
        const turn = await request<AssistantTurn>(`/analyses/${session.id}/assistant`, {
          method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ question }),
        }, session)
        setCurrent(value => value?.id === session.id ? { ...value, chat: [...(value.chat ?? []).slice(-19), turn] } : value)
      } else {
        const report = await request<AgentReport>(`/analyses/${session.id}/agent`, { method: 'POST' }, session)
        setCurrent(value => value?.id === session.id ? { ...value, report } : value)
      }
      return true
    } catch (err) { setError((err as Error).message); return false }
    finally { setAgentId(value => value === session.id ? '' : value) }
  }
  const save = async () => {
    if (!session) return
    try {
      const saved = await request<Analysis>(`/analyses/${session.id}/save`, { method: 'POST' }, session)
      setSessions(value => value.map(item => item.id === session.id ? { ...item, saved: true } : item))
      if (active.current === session.id) setCurrent(saved)
    } catch (err) { setError((err as Error).message) }
  }
  const chooseDemo = async (sample: DemoSample) => {
    const response = await fetch(`/demo/${sample.id}`)
    if (!response.ok) throw new Error('Demo görüntüsü açılamadı.')
    const content = await response.blob()
    choose(new File([content], `${sample.id}.png`, { type: 'image/png' }))
    go('upload')
  }
  const download = async () => {
    if (!session) return
    try {
      const pdf = await requestBlob(`/analyses/${session.id}/report.pdf`, session)
      const url = URL.createObjectURL(pdf)
      const link = document.createElement('a')
      link.href = url; link.download = 'retina-ai-rapor.pdf'; link.click()
      window.setTimeout(() => URL.revokeObjectURL(url), 1000)
    } catch (err) { setError((err as Error).message) }
  }

  return <div className="shell">
    <a className="skip" href="#main">İçeriğe geç</a>
    {drawer && <button className="backdrop" onClick={() => setDrawer(false)} aria-label="Menüyü kapat" />}
    <aside className={`sidebar ${drawer ? 'open' : ''}`}>
      <button className="brand" onClick={() => go('upload')}><span className="brand-mark"><Eye size={24} /></span>
        <span><strong>Retina AI</strong><small>Araştırma paneli</small></span></button>
      <nav aria-label="Ana menü">{menu.map(({ key, icon: Icon, label }) => <button key={key}
        className={page === key ? 'active' : ''} aria-current={page === key ? 'page' : undefined} onClick={() => go(key)}>
        <Icon size={19} /><span>{label}</span>{page === key && <ChevronRight className="nav-arrow" size={15} />}
      </button>)}</nav>
      <div className="sidebar-foot"><span className="privacy-icon"><ShieldCheck size={18} /></span>
        <div><strong>Yerel çalışma</strong><small>Görüntüler cihazınızda kalır.</small></div>
      </div>
    </aside>
    <div className="work-area">
      <header className="topbar">
        <button className="icon-button mobile-menu" aria-label="Menüyü aç" onClick={() => setDrawer(true)}><Menu size={23} /></button>
        <div className="breadcrumb"><span>Retina AI</span><ChevronRight size={15} /><strong>{menu.find(item => item.key === page)?.label}</strong></div>
        <div className={`status ${health?.status === 'ready' ? 'ready' : ''}`}><i />{health?.status === 'ready' ? 'Yerel servis hazır' : health ? 'Kurulum gerekli' : 'Servis bekleniyor'}</div>
      </header>
      <main id="main" className="content">
        {error && page !== 'upload' && <p className="error" role="alert">{error}</p>}
        {(page === 'results' || page === 'agent') && sessions.length > 1 &&
          <label className="session-select">Analiz <select value={session?.id ?? ''} onChange={event =>
            selectSession(sessions.find(candidate => candidate.id === event.target.value) ?? null)}>
            {sessions.map(item => <option key={item.id} value={item.id}>{item.title}</option>)}</select></label>}
        {page === 'upload' && <UploadPage file={file} fileUrl={fileUrl} choose={choose}
          clear={() => { setFile(null); setError('') }} submit={submit} pending={pending} error={error} current={current}
          health={health} metrics={metrics} openModels={() => go('models')} cancel={cancel} />}
        {page === 'results' && (current && session ?
          <ResultsPage current={current} session={session} download={download} remove={remove} openAgent={() => go('agent')} save={save} /> :
          emptyState(session ? 'Analiz yükleniyor' : 'Henüz analiz yok', session ? 'Yerel analiz bilgileri alınıyor.' : 'Bir fundus fotoğrafı yükleyerek başlayın.', session ? undefined : () => go('upload')))}
        {page === 'models' && (metrics ? <Performance data={metrics} /> :
          emptyState('Model merkezi', metricsError || 'Arşivdeki deney verileri alınıyor.'))}
        {page === 'agent' && (current?.result ? <AgentPage current={current}
          busy={!!agentId || current.agent_busy} run={() => { void runAgent() }} ask={runAgent} /> :
          emptyState('Agent için analiz gerekli', 'Türkçe rapor için önce görüntü analizini tamamlayın.', () => go('upload')))}
        {page === 'demo' && <DemoPage choose={chooseDemo} />}
        {page === 'history' && <HistoryPage sessions={sessions} open={item => { selectSession(item); go('results') }} />}
        {page === 'about' && <div className="page-stack">
          <header className="page-heading"><span className="section-icon"><CircleHelp size={21} /></span><div><h1>Retina AI hakkında</h1>
            <p>APTOS 2019 verisiyle eğitilmiş diyabetik retinopati araştırma prototipi.</p></div></header>
          <section className="card"><h2>Analiz yöntemi</h2><p>EfficientNet-B3 ve DenseNet121, beş sınıf için olasılık dağılımı üretir. Normal ve yatay çevrilmiş girişin softmax skorları her fold’da ortalanır. Her mimarinin beş fold skoru ve iki mimarinin çıktısı eşit ağırlıkla birleştirilir.</p></section>
          <section className="card"><h2>Kullanım sınırları</h2><p>{notice} Retina dışı fotoğraf tespiti ve eşiklerin klinik kalibrasyonu doğrulanmamıştır. Arşivdeki OOF sonuçları harici klinik doğrulama içermez.</p></section>
          <section className="card"><h2>Yerel veri işleme</h2><p>Geçmişe kaydedilen analizler bu cihazda kalır ve Sil işlemiyle kaldırılır. Yerel Ollama, soruları ve analizden türetilen skorları, kalite bayraklarını ve harita bilgilerini işler. Ollama modeli {health?.ollama_model ?? 'qwen2.5:1.5b'}.</p></section>
        </div>}
        <footer className="footer"><AudioLines size={16} /><span>{notice}</span></footer>
      </main>
    </div>
  </div>
}

createRoot(document.getElementById('root')!).render(<App />)

