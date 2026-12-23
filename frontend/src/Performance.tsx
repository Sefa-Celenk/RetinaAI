import { useEffect, useState } from 'react'
import { ArrowDownUp, ChartNoAxesCombined, Grid3X3, Layers3 } from 'lucide-react'
import { fixed, modelKeys, modelNames, percent, request } from './models'
import type { HistoryEntry, Metrics, ModelKey, SingleModel } from './models'

const metricsList = [
  ['qwk', 'QWK'], ['accuracy', 'Doğruluk'], ['macro_precision', 'Makro precision'],
  ['macro_recall', 'Makro recall'], ['macro_f1', 'Makro F1'], ['weighted_f1', 'Ağırlıklı F1'],
] as const
const plotColors = ['#0b776b', '#b56d25', '#345a9f', '#8d4e98', '#62823b']
const definitions = [
  ['OOF', 'Her örneğin, kendisini eğitimde görmeyen dış test fold’undaki tahminidir.'],
  ['TTA', 'Normal ve yatay çevrilmiş görüntünün skor ortalamasıdır.'],
  ['QWK', 'Sıralı sınıflarda gerçek etiket ile tahmin arasındaki uyumu ölçer. Uzak sınıf farkları daha çok ağırlık alır.'],
  ['Doğruluk', 'Sınıfı doğru tahmin edilen tüm dış test örneklerinin oranıdır.'],
  ['Kesinlik / Precision', 'Bir sınıf olarak tahmin edilen örneklerin ne kadarının o sınıfa ait olduğudur.'],
  ['Duyarlılık / Recall', 'Gerçekte o sınıfa ait örneklerin ne kadarının yakalandığıdır.'],
  ['F1', 'Kesinlik ve duyarlılığın harmonik ortalamasıdır. Makro ortalama sınıfları eşit tartar. Ağırlıklı ortalama sınıf desteğini kullanır.'],
  ['Confusion matrix', 'Gerçek sınıflar ile tahmin edilen sınıfların birlikte sayımını gösterir. Köşegen doğru eşleşmelerdir.'],
]

type EvaluationColumn = {
  correct: number; evidence: number; uncertainty: number; tools: number;
  numeric_errors: number; live_answers: number; rejected_answers: number; rejected_numeric?: number
}
type Evaluation = {
  question_count: number; evidence_questions: number; uncertainty_questions: number
  model: string; legacy: EvaluationColumn; assistant: EvaluationColumn
  questions: { question: string; legacy: { correct: boolean }; assistant: { correct: boolean; mode: string } }[]
}

function AgentEvaluation() {
  const [data, setData] = useState<Evaluation | null>(null)
  useEffect(() => {
    const controller = new AbortController()
    request<Evaluation | null>('/models/agent-evaluation', { signal: controller.signal }).then(setData).catch(() => {})
    return () => controller.abort()
  }, [])
  return <section className="card">
    <div className="card-heading"><div><h2>Asistan değerlendirmesi</h2>
      <p>{data ? `${data.question_count} soru · ${data.model} · Yerel çalışma kaydı` : 'Bu kurulumda ölçüm kaydı bulunamadı.'}</p></div></div>
    {data && <>
      <div className="table-wrap"><table>
        <thead><tr><th>Ölçüt</th><th>Hazır cümleli rapor</th><th>Etkileşimli asistan</th></tr></thead>
        <tbody>{([
          ['correct', 'Soruya uygun doğrulanmış yanıt', data.question_count],
          ['evidence', 'Gerekli veriyi yanıtında kullandı', data.evidence_questions],
          ['uncertainty', 'Gerekli belirsizlik / sınır açıklaması', data.uncertainty_questions],
          ['tools', 'Gerekli gerçek araç çağrısı', data.evidence_questions],
          ['numeric_errors', 'Gösterilen sayısal hata', data.question_count],
          ['live_answers', 'Serbest yerel LLM yorumu', data.question_count],
        ] as const).map(([key, name, total]) => <tr key={key}><th scope="row">{name}</th>
          <td>{data.legacy[key]}/{total}</td><td>{data.assistant[key]}/{total}</td></tr>)}</tbody>
      </table></div>
      <p className="note">Ölçüm üç kontrollü analiz senaryosunda gerçek Ollama çalıştırmalarıyla yapıldı. Önceki sistemde LLM hazır cümleleri seçiyordu. Asistan için doğruluk, gerekli kanıtın aktarılması ve kapsam kurallarının karşılanması olarak ölçüldü.</p>
      <details><summary>Test soruları ve sonuçları</summary>
        <ol className="evaluation-questions">{data.questions.map(item => <li key={item.question}>{item.question}
          <small>Önceki {item.legacy.correct ? 'uygun' : 'eksik'} · Asistan {item.assistant.correct ? 'uygun' : 'eksik'} · {item.assistant.mode === 'agent' ? 'Yerel LLM' : 'Kural tabanlı'}</small>
        </li>)}</ol>
      </details>
    </>}
  </section>
}

function HistoryPlot({ series }: { series: Record<string, HistoryEntry[]> }) {
  const [metric, setMetric] = useState<'qwk' | 'macro_f1' | 'accuracy' | 'train_loss'>('qwk')
  const [active, setActive] = useState('all')
  const data = Object.entries(series)
  const maximumEpoch = Math.max(...data.flatMap(([, rows]) => rows.map(row => row.epoch)))
  const values = data.flatMap(([, rows]) => rows.map(row => row[metric]))
  const min = Math.min(0, ...values)
  const max = Math.max(1, ...values)
  const x = (epoch: number) => 55 + (epoch - 1) / Math.max(1, maximumEpoch - 1) * 660
  const y = (value: number) => 204 - (value - min) / (max - min) * 176
  return <>
    <div className="plot-control">
      <label>Gösterge <select value={metric} onChange={event => setMetric(event.target.value as typeof metric)}>
        <option value="qwk">Validasyon QWK</option><option value="macro_f1">Validasyon makro F1</option>
        <option value="accuracy">Validasyon doğruluğu</option><option value="train_loss">Eğitim kaybı</option>
      </select></label>
      <label>Fold <select value={active} onChange={event => setActive(event.target.value)}>
        <option value="all">Tümü</option>{data.map(([fold]) => <option key={fold} value={fold}>{fold}</option>)}
      </select></label>
    </div>
    <svg className="training-plot" viewBox="0 0 750 245" role="img" aria-label="Epoch bazında gerçek eğitim geçmişi">
      {[0, 1, 2, 3, 4].map(tick => {
        const value = min + (max - min) * tick / 4
        return <g key={tick}>
          <line x1="55" x2="715" y1={y(value)} y2={y(value)} />
          <text x="45" y={y(value) + 4} textAnchor="end">{fixed(value)}</text>
        </g>
      })}
      {[...new Set([1, Math.round(maximumEpoch / 3), Math.round(maximumEpoch * 2 / 3), maximumEpoch])].map(epoch =>
        <text key={epoch} x={x(epoch)} y="222" textAnchor="middle">{epoch}</text>,
      )}
      <text x="385" y="241" textAnchor="middle">Epoch</text>
      {data.map(([fold, rows], index) => (active === 'all' || active === fold) && <g key={fold}>
        <polyline points={rows.map(row => `${x(row.epoch)},${y(row[metric])}`).join(' ')}
          fill="none" stroke={plotColors[index]} strokeWidth="2.4" />
        {rows.map(row => <circle key={row.epoch} cx={x(row.epoch)} cy={y(row[metric])} r="3.2" fill={plotColors[index]}>
          <title>Fold {fold} · Epoch {row.epoch} · {fixed(row[metric], 4)}</title>
        </circle>)}
      </g>)}
    </svg>
    <div className="legend">{data.map(([fold], index) =>
      <button key={fold} onClick={() => setActive(active === fold ? 'all' : fold)} aria-pressed={active === fold}>
        <i style={{ background: plotColors[index] }} />Fold {fold}
      </button>,
    )}</div>
  </>
}

export function Performance({ data }: { data: Metrics }) {
  const [mode, setMode] = useState<'single' | 'tta'>('tta')
  const [matrixModel, setMatrixModel] = useState<ModelKey>('ensemble')
  const [trainingModel, setTrainingModel] = useState<SingleModel>('efficientnet')
  const active = data.modes[mode]
  const matrix = active[matrixModel].confusion
  const matrixMax = Math.max(...matrix.flat())
  return <div className="page-stack">
    <header className="page-heading">
      <span className="section-icon"><ChartNoAxesCombined size={21} /></span>
      <div><h1>Model merkezi</h1><p>Arşivdeki 3.600 dış test tahmini ve beş eşleşen fold.</p></div>
    </header>
    <section className="card">
      <div className="card-heading">
        <div><h2>OOF performans karşılaştırması</h2><p>Her örnek kendi dış test fold’undaki iki model ile değerlendirildi.</p></div>
        <div className="segments" aria-label="OOF yöntemi">
          <button aria-pressed={mode === 'single'} onClick={() => setMode('single')}>Tek geçiş</button>
          <button aria-pressed={mode === 'tta'} onClick={() => setMode('tta')}>Yatay TTA</button>
        </div>
      </div>
      <div className="table-wrap"><table>
        <thead><tr><th>Gösterge</th>{modelKeys.map(key => <th key={key}>{modelNames[key]}</th>)}</tr></thead>
        <tbody>{metricsList.map(([key, title]) => <tr key={key}><th scope="row">{title}</th>
          {modelKeys.map(model => <td key={model}>{key === 'accuracy' ? percent(active[model][key], 2) : fixed(active[model][key], 4)}</td>)}
        </tr>)}</tbody>
      </table></div>
      <p className="note"><ArrowDownUp size={16} /> {active.disagreements.toLocaleString('tr-TR')} örnekte mimariler farklı sınıf seçti. Ensemble fold QWK {fixed(active.ensemble_fold_qwk.mean, 4)} ± {fixed(active.ensemble_fold_qwk.std, 4)}.</p>
    </section>
    <div className="metrics-grid">
      <section className="card">
        <div className="card-heading"><div><h2><Grid3X3 size={19} /> Confusion matrix</h2><p>Satırlar gerçek etiket, sütunlar tahmin.</p></div></div>
        <label className="select-line">Model <select value={matrixModel} onChange={event => setMatrixModel(event.target.value as ModelKey)}>
          {modelKeys.map(key => <option value={key} key={key}>{modelNames[key]}</option>)}
        </select></label>
        <div className="table-wrap"><table className="matrix">
          <thead><tr><th>Gerçek</th>{data.class_names.map(label => <th key={label}>{label}</th>)}</tr></thead>
          <tbody>{matrix.map((row, index) => <tr key={data.class_names[index]}>
            <th scope="row">{data.class_names[index]}</th>
            {row.map((count, col) => <td key={col} style={{
              background: `rgba(12, 117, 103, ${0.05 + 0.9 * Math.sqrt(count / matrixMax)})`,
              color: count / matrixMax > 0.30 ? 'white' : '#173b38',
            }}>{count.toLocaleString('tr-TR')}</td>)}</tr>)}</tbody>
        </table></div>
      </section>
      <section className="card">
        <div className="card-heading"><div><h2>Sınıf bazında recall</h2><p>Her seviyenin dış test yakalama oranı.</p></div></div>
        <div className="table-wrap"><table>
          <thead><tr><th>Seviye</th><th>B3</th><th>DenseNet</th><th>Ensemble</th></tr></thead>
          <tbody>{data.class_names.map((label, index) => <tr key={label}><th scope="row">
            {label} <small className="support">n={active.ensemble.classes[index].support}</small>
          </th>{modelKeys.map(model => <td key={model}>{percent(active[model].classes[index].recall)}</td>)}</tr>)}</tbody>
        </table></div>
      </section>
    </div>
    <section className="card">
      <div className="card-heading">
        <div><h2><ChartNoAxesCombined size={19} /> Eğitim eğrileri</h2><p>Notebook arşivlerinden epoch ve fold geçmişi.</p></div>
        <select aria-label="Eğitim modeli" value={trainingModel} onChange={event => setTrainingModel(event.target.value as SingleModel)}>
          <option value="efficientnet">EfficientNet-B3</option><option value="densenet">DenseNet121</option>
        </select>
      </div>
      <HistoryPlot series={data.training[trainingModel]} />
    </section>
    <section className="card"><div className="card-heading"><div><h2><Layers3 size={19} /> Veri bölmeleri</h2>
      <p>{data.excluded_count} çelişkili dosya çıkarıldı. Aynı dosya grubu bir fold içinde eğitim, validasyon ve test arasında paylaşılmadı.</p>
    </div></div>
      <div className="table-wrap"><table><thead><tr><th>Fold</th><th>Eğitim</th><th>Validasyon</th><th>Dış test</th></tr></thead>
        <tbody>{Object.entries(data.splits).map(([fold, count]) => <tr key={fold}><th scope="row">{fold}</th>
          <td>{count.train}</td><td>{count.val}</td><td>{count.test}</td></tr>)}</tbody></table></div>
      <p className="note">Hasta düzeyindeki ayrım ve yakın kopyalar doğrulanmadı. Canlı analiz, mimari başına beş fold’un skorunu ortalar. OOF sonuçları bu canlı düzenin ölçümü değildir.</p>
    </section>
    <AgentEvaluation />
    <section className="card"><div className="card-heading"><div><h2>Metrik sözlüğü</h2></div></div>
      <dl className="metric-glossary">{definitions.map(([term, definition]) => <div key={term}><dt>{term}</dt><dd>{definition}</dd></div>)}</dl>
    </section>
  </div>
}
