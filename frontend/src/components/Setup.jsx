import { useEffect, useRef, useState } from 'react'
import { getModel } from '../api.js'

const MODEL_RE = /^(mock|[\w.-]+\/[\w.-]+)$/
const PRESETS = [
  ['sshleifer/tiny-gpt2', 'Hugging Face, tiny & fast'],
  ['Qwen/Qwen2.5-7B-Instruct', 'Hugging Face, local'],
  ['mock', 'no download, deterministic test backend'],
]

export default function Setup({ onReady }) {
  const [pick, setPick] = useState(PRESETS[0][0])
  const [custom, setCustom] = useState('')
  const [running, setRunning] = useState(false)
  const [log, setLog] = useState([])
  const [state, setState] = useState('idle')
  const [err, setErr] = useState('')
  const term = useRef(null)
  const model = pick === 'custom' ? custom.trim() : pick
  const valid = MODEL_RE.test(model)

  const start = async () => {
    setErr(''); setLog([])
    try {
      const r = await fetch('/launcher/start', { method: 'POST', headers: { 'x-tune-em': '1', 'content-type': 'application/json' }, body: JSON.stringify({ model }) })
      if (!r.ok) throw new Error()
      setRunning(true)
    } catch { setErr('Launcher not reachable. Run the app with `npm run dev` (the launcher is part of the dev server).') }
  }
  const stop = async () => {
    await fetch('/launcher/stop', { method: 'POST', headers: { 'x-tune-em': '1' } }).catch(() => {})
    setRunning(false); setState('stopped')
  }

  useEffect(() => {
    if (!running) return
    let from = 0, alive = true
    const tick = async () => {
      try {
        const j = await (await fetch(`/launcher/logs?from=${from}`, { headers: { 'x-tune-em': '1' } })).json()
        from = j.next; setState(j.state)
        setLog((l) => [...l, ...j.lines].slice(-300))
        try { const m = await getModel(); if (alive) onReady(m); return } catch {}
      } catch {}
      if (alive) setTimeout(tick, 800)
    }
    tick()
    return () => { alive = false }
  }, [running, onReady])

  useEffect(() => { term.current?.scrollTo(0, term.current.scrollHeight) }, [log])

  return (
    <div className="setup up">
      <div>
        <h1>Run decisions on this PC</h1>
        <p className="mut">Pick a model. The launcher installs the repo, downloads the model, and starts the local server. Logits are read locally.</p>
      </div>
      <div className="col" role="radiogroup" aria-label="Model" style={{ gap: 8 }}>
        {PRESETS.map(([id, sub]) => (
          <button key={id} role="radio" aria-checked={pick === id} className={'md m' + (pick === id ? ' on' : '')} onClick={() => setPick(id)}><span>{id}</span><span className="mut">{sub}</span></button>
        ))}
        <button role="radio" aria-checked={pick === 'custom'} className={'md m' + (pick === 'custom' ? ' on' : '')} onClick={() => setPick('custom')}><span>other Hugging Face id</span><span className="mut">org/name</span></button>
        {pick === 'custom' && <input className="m" aria-label="Hugging Face model id" placeholder="org/name" value={custom} onChange={(e) => setCustom(e.target.value)} />}
      </div>
      <div className="row">
        <button className="cta m grow" onClick={start} disabled={!valid || running}>{running ? state : 'Download and start'}</button>
        {running && <button className="pill m" onClick={stop}>stop</button>}
      </div>
      {err && <div className="note sm">{err}</div>}
      <div className="term m sm" ref={term} aria-live="polite">
        {log.length === 0 && <div className="mut">$ waiting</div>}
        {log.map((l, i) => (<div key={i} className={l.startsWith('$') ? 'mut' : l.startsWith('error') ? 'bold' : ''}>{l}</div>))}
      </div>
    </div>
  )
}
