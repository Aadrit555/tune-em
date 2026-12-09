import { useCallback, useEffect, useState } from 'react'
import { decide, DEMO } from '../api.js'
import CountUp from './CountUp.jsx'
import Scramble from './Scramble.jsx'

const LEVELS = ['L0', 'L1', 'L2']

export default function Console({ backend }) {
  const [text, setText] = useState('What is the primary vulnerability in this code snippet?')
  const [opts, setOpts] = useState('SQL Injection, Server-Side Request Forgery, Cross-Site Scripting, Buffer Overflow')
  const [level, setLevel] = useState('L1')
  const [minC, setMinC] = useState(0.25)
  const [res, setRes] = useState(DEMO)
  const [note, setNote] = useState('')
  const [busy, setBusy] = useState(false)

  const run = useCallback(async () => {
    setBusy(true)
    try {
      const options = opts.split(',').map((s) => s.trim()).filter(Boolean)
      setRes(await decide({ text, options, level, minConfidence: Number(minC) }))
      setNote('')
    } catch {
      setRes(DEMO)
      setNote('Backend unreachable or still loading. Showing sample output.')
    }
    setBusy(false)
  }, [text, opts, level, minC])

  useEffect(() => {
    if (backend) void run()
  }, [backend]) // auto-run live model on open

  const tiles = [
    ['choice_probability', res.pc],
    ['model_token_probability', res.mt, true],
    ['choice_margin', res.margin],
    ['entropy (nats)', res.entropy],
  ]

  return (
    <div className="grid2 up">
      <section className="card col">
        <div className="between">
          <span className="mut sm">Question</span>
          <span className="mut m xs">
            {backend ? `${backend.model_name} (${backend.backend})` : 'offline'}
          </span>
        </div>
        <textarea id="q" value={text} onChange={(e) => setText(e.target.value)} />
        <label htmlFor="o" className="mut sm">Candidates, comma separated</label>
        <input id="o" className="m" value={opts} onChange={(e) => setOpts(e.target.value)} />
        <div className="mut sm">Level</div>
        <div className="row">
          {LEVELS.map((l) => (
            <button
              key={l}
              type="button"
              className={'pill m' + (level === l ? ' on' : '')}
              aria-pressed={level === l}
              onClick={() => setLevel(l)}
            >
              {l}
            </button>
          ))}
        </div>
        <label htmlFor="mc" className="mut sm">min_confidence</label>
        <input
          id="mc"
          className="m"
          type="number"
          min="0"
          max="1"
          step="0.05"
          value={minC}
          onChange={(e) => setMinC(e.target.value)}
        />
        <button type="button" className="cta m" onClick={run} disabled={busy}>
          {busy ? 'running...' : 'decide()'}
        </button>
      </section>

      <section className="card col big">
        {note && <div className="note sm">{note}</div>}
        <div className="between">
          <div>
            <div className="mut sm">{res.abstained ? 'abstained' : 'answer'}</div>
            <div className="m ans">
              {res.abstained ? (res.reason || 'risk_exceeds_target_error') : <Scramble text={res.answer || ''} />}
            </div>
          </div>
          <div className="row m sm">
            <span className={'chip' + (res.abstained ? '' : ' on')}>abstained: {String(res.abstained)}</span>
            {res.guarantee && <span className="chip">{res.guarantee}</span>}
          </div>
        </div>
        <div className="col m sm">
          {res.dist.map((d, i) => (
            <div key={d.label} className="bar-row" style={{ color: i ? '#888' : '#fff' }}>
              <span>{d.label}</span>
              <div className="track">
                <i style={{ width: `${Math.max(0, Math.min(1, d.p)) * 100}%`, background: i ? '#888' : '#fff' }} />
              </div>
              <span className="r">{d.p < 0.001 ? '<0.001' : d.p.toFixed(4)}</span>
            </div>
          ))}
        </div>
        <div className="tiles">
          {tiles.map(([k, v, dashed]) => (
            <div key={k} className={'tile' + (dashed ? ' dashed' : '')}>
              <div className="mut xs">{k}</div>
              <div className="m val">{typeof v === 'number' ? <CountUp to={v} /> : 'n/a'}</div>
            </div>
          ))}
        </div>
      </section>
    </div>
  )
}
