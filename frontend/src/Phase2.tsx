import { useEffect, useState } from 'react'
import { ArrowRight, Check, ClipboardList, FileImage, Sparkles } from 'lucide-react'
import { fixed, labels, modelNames, percent, request } from './models'
import type { AgentReport, Analysis, AssistantTurn, DemoSample, Session } from './models'

export function ToolTrace({ calls }: { calls: AgentReport['tool_calls'] }) {
  return calls.length ? <div className="tool-trace">{calls.map((call, index) => <details key={call.name}>
    <summary><Check size={16} /><code>{call.name}</code><span>{fixed(call.seconds, 2)} sn</span></summary>
    <pre>{JSON.stringify({ sıra: index + 1, istek: call.arguments, yanıt: call.output }, null, 2)}</pre>
  </details>)}</div> : <p className="note">Bu yanıt için araç çağrısı tamamlanmadı.</p>
}

export function ChatPanel({ turns, busy, ask }: { turns: AssistantTurn[]; busy: boolean; ask: (question: string) => Promise<boolean> }) {
  const [question, setQuestion] = useState('')
  const examples = ['En yakın alternatif sınıf nedir?', 'Fold modelleri ne kadar uyuşuyor?', 'Arşivde bu sınıfın duyarlılığı nedir?']
  return <section className="card assistant-panel">
    <div className="card-heading"><span className="section-icon"><Sparkles size={21} /></span>
      <div><h2>Analiz hakkında soru sorun</h2><p>Sohbet, seçili fotoğrafın doğrulanmış analiz verileriyle sınırlıdır.</p></div>
    </div>
    {turns.map((turn, index) => <article key={index} className="assistant-turn">
      <h3>{turn.question}</h3>
      <p className="assistant-mode">{turn.mode === 'agent' ? 'Yerel LLM' : 'Kural tabanlı yedek mod'}</p>
      {turn.reason && <p className="note">{turn.reason}</p>}
      {turn.text.map((item, line) => <p key={line}>{item}</p>)}
      <ToolTrace calls={turn.tool_calls} />
    </article>)}
    <div className="question-examples">{examples.map(example => <button key={example} type="button"
      className="button secondary" disabled={busy} onClick={() => setQuestion(example)}>{example}</button>)}</div>
    <form className="question-form" onSubmit={async event => {
      event.preventDefault()
      if (question.trim() && await ask(question.trim())) setQuestion('')
    }}>
      <label className="sr-only" htmlFor="assistant-question">Analiz sorusu</label>
      <textarea id="assistant-question" placeholder="Bu analize ilişkin sorunuzu yazın" value={question}
        onChange={event => setQuestion(event.target.value)} maxLength={500} rows={2} required disabled={busy} />
      <button className="button primary" disabled={busy || !question.trim()}>Soruyu gönder <ArrowRight size={16} /></button>
    </form>
  </section>
}

export function DemoPage({ choose }: { choose: (sample: DemoSample) => Promise<void> }) {
  const [samples, setSamples] = useState<DemoSample[] | null>(null)
  const [error, setError] = useState('')
  const [loadingId, setLoadingId] = useState('')
  useEffect(() => {
    const controller = new AbortController()
    request<DemoSample[]>('/demo', { signal: controller.signal }).then(setSamples)
      .catch(err => { if (!controller.signal.aborted) setError(err.message) })
    return () => controller.abort()
  }, [])
  return <div className="page-stack">
    <header className="page-heading"><span className="section-icon"><FileImage size={21} /></span>
      <div><h1>Demo merkezi</h1><p>İzinli APTOS görüntüleri ve veri setindeki gerçek etiketleri.</p></div>
    </header>
    {error && <p className="error" role="alert">{error}</p>}
    {samples?.length === 0 && <p className="card">Doğrulanmış yerel demo arşivi bulunamadı.</p>}
    {samples === null && !error && <p role="status">Demo örnekleri doğrulanıyor…</p>}
    <div className="demo-grid">{samples?.map(sample => <article className="card demo-card" key={sample.id}>
      <img loading="lazy" src={`/demo/${sample.id}`} alt={`APTOS fundus örneği ${sample.id}`} />
      <div><h2>{sample.label}</h2><p>{sample.id} · APTOS etiketi</p></div>
      <button className="button secondary" disabled={!!loadingId} onClick={async () => {
        setLoadingId(sample.id); setError('')
        try { await choose(sample) } catch (err) { setError((err as Error).message) } finally { setLoadingId('') }
      }}>{loadingId === sample.id ? 'Hazırlanıyor…' : 'Analiz için seç'} <ArrowRight size={15} /></button>
    </article>)}</div>
  </div>
}

export function HistoryPage({ sessions, open }: { sessions: Session[]; open: (session: Session) => void }) {
  const [entries, setEntries] = useState<Record<string, Analysis>>({})
  const [selected, setSelected] = useState<string[]>([])
  const [loading, setLoading] = useState(true)
  useEffect(() => {
    const controller = new AbortController()
    setLoading(true)
    Promise.allSettled(sessions.map(item => request<Analysis>(`/analyses/${item.id}`, { signal: controller.signal }, item)))
      .then(results => {
        if (!controller.signal.aborted) {
          setEntries(Object.fromEntries(results.flatMap(entry => entry.status === 'fulfilled' ? [[entry.value.id, entry.value]] : [])))
          setLoading(false)
        }
      })
    return () => controller.abort()
  }, [sessions])
  const pair = selected.flatMap(id => {
    const entry = entries[id]
    const session = sessions.find(item => item.id === id)
    return entry?.result && session ? [{ result: entry.result, session }] : []
  })
  return <div className="page-stack">
    <header className="page-heading"><span className="section-icon"><ClipboardList size={21} /></span>
      <div><h1>Analiz geçmişi</h1><p>Sonuçları açın veya iki tamamlanmış analizi karşılaştırın.</p></div>
    </header>
    <section className="card">
      {loading ? <p role="status">Analizler okunuyor…</p> : sessions.length ? <div className="table-wrap"><table>
        <thead><tr><th>Karşılaştır</th><th>Görüntü</th><th>Ensemble</th><th>Tarih</th><th>Kayıt</th><th>Sonuç</th></tr></thead>
        <tbody>{sessions.map(item => {
          const entry = entries[item.id]
          return <tr key={item.id}>
            <td><input type="checkbox" aria-label={`${item.title} karşılaştır`} checked={selected.includes(item.id)}
              disabled={!entry?.result || (!selected.includes(item.id) && selected.length === 2)}
              onChange={event => setSelected(value => event.target.checked ? [...value, item.id] : value.filter(id => id !== item.id))} /></td>
            <th scope="row">{item.title}</th><td>{entry?.result ? labels[entry.result.ensemble.class_id] : '—'}</td>
            <td>{entry && new Date(entry.created * 1000).toLocaleString('tr-TR')}</td>
            <td>{entry ? entry.saved ? 'Kaydedildi' : 'Oturum' : 'Erişilemiyor'}</td>
            <td><button className="button secondary" disabled={!entry} onClick={() => open(item)}>Aç</button></td>
          </tr>
        })}</tbody>
      </table></div> : <p>Henüz analiz yok.</p>}
    </section>
    {pair.length === 2 && <section className="card">
      <div className="card-heading"><div><h2>İki analiz karşılaştırması</h2><p>Model farkları, ensemble dağılımları ve çalıştırma süreleri.</p></div></div>
      <div className="table-wrap"><table><thead><tr><th>Gösterge</th>{pair.map(row => <th key={row.session.id}>{row.session.title}</th>)}</tr></thead>
        <tbody>
          <tr><th scope="row">Ensemble lideri</th>{pair.map(row => <td key={row.session.id}>{labels[row.result.ensemble.class_id]}</td>)}</tr>
          {labels.map((label, i) => <tr key={label}><th scope="row">{label}</th>{pair.map(row => <td key={row.session.id}>{percent(row.result.ensemble.scores[i])}</td>)}</tr>)}
          {(['efficientnet', 'densenet'] as const).map(model => <tr key={model}><th scope="row">{modelNames[model]}</th>{pair.map(row =>
            <td key={row.session.id}>{labels[row.result.models[model].class_id]} · {percent(row.result.models[model].max_score)}</td>)}</tr>)}
          <tr><th scope="row">Mimariler arası dağılım farkı</th>{pair.map(row => <td key={row.session.id}>{percent(row.result.comparison.distribution_distance)}</td>)}</tr>
          <tr><th scope="row">Süre</th>{pair.map(row => <td key={row.session.id}>{fixed(row.result.seconds, 1)} sn</td>)}</tr>
        </tbody></table></div>
    </section>}
  </div>
}
