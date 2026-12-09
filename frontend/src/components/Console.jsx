import { useCallback, useEffect, useRef, useState } from 'react'
import { ApiError, decide, ILLUSTRATIVE_SAMPLE } from '../api.js'
import CountUp from './CountUp.jsx'
import Scramble from './Scramble.jsx'

const LEVELS = ['L0', 'L1', 'L2']

export default function Console({ backend }) {
  const [text, setText] = useState('What is the primary vulnerability in this code snippet?')
  const [opts, setOpts] = useState(
    'SQL Injection, Server-Side Request Forgery, Cross-Site Scripting, Buffer Overflow'
  )
  const [level, setLevel] = useState('L1')
  const [minC, setMinC] = useState('0.25')
  const [status, setStatus] = useState('idle') // idle | loading | success | error | sample
  const [res, setRes] = useState(null)
  const [errorMsg, setErrorMsg] = useState('')
  const [busy, setBusy] = useState(false)
  const didAutoRun = useRef(false)

  const validate = () => {
    if (!text.trim()) return 'Question text cannot be empty.'
    const options = opts
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean)
    if (options.length < 2) return 'Provide at least 2 comma-separated candidate options.'
    if (options.length > 20) return 'Maximum 20 candidate options allowed.'
    if (new Set(options).size !== options.length) return 'Candidate options must be distinct.'
    const mc = Number(minC)
    if (!Number.isFinite(mc) || mc < 0 || mc > 1) {
      return 'min_confidence must be a finite number between 0 and 1.'
    }
    return null
  }

  const run = useCallback(async () => {
    const validationErr = validate()
    if (validationErr) {
      setStatus('error')
      setRes(null)
      setErrorMsg(validationErr)
      return
    }
    setBusy(true)
    setStatus('loading')
    setErrorMsg('')
    try {
      const options = opts
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean)
      const data = await decide({
        text: text.trim(),
        options,
        level,
        minConfidence: Number(minC),
      })
      setRes(data)
      setStatus('success')
    } catch (e) {
      setRes(null)
      setStatus('error')
      if (e instanceof ApiError) {
        if (e.status === 422) {
          setErrorMsg(`Validation error (422): ${e.message}`)
        } else if (e.status >= 500) {
          setErrorMsg(`Service error (${e.status}): ${e.message}`)
        } else if (e.status === 0) {
          setErrorMsg(`Network error: inference service unreachable (${e.message}).`)
        } else {
          setErrorMsg(`Request failed (${e.status}): ${e.message}`)
        }
      } else {
        setErrorMsg('Unexpected client error while querying /decide.')
      }
    } finally {
      setBusy(false)
    }
  }, [text, opts, level, minC])

  // Auto-run once on initial backend availability only; never re-run on 4s health polls
  useEffect(() => {
    if (backend && !didAutoRun.current) {
      didAutoRun.current = true
      void run()
    }
  }, [backend, run])

  const loadSample = () => {
    setRes(ILLUSTRATIVE_SAMPLE)
    setStatus('sample')
    setErrorMsg('')
  }

  const tiles = res
    ? [
        ['choice_probability', res.pc],
        ['model_token_probability', res.mt, true],
        ['choice_margin', res.margin],
        ['entropy (nats)', res.entropy],
      ]
    : []

  return (
    <div className="grid2 up">
      <section className="card col">
        <div className="between">
          <label htmlFor="q" className="mut sm">
            Question
          </label>
          <span className="mut m xs">
            {backend ? `${backend.model_name} (${backend.backend})` : 'offline'}
          </span>
        </div>
        <textarea id="q" value={text} onChange={(e) => setText(e.target.value)} />
        <label htmlFor="o" className="mut sm">
          Candidates, comma separated (2–20)
        </label>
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
        <label htmlFor="mc" className="mut sm">
          min_confidence (0–1)
        </label>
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
        <div className="row">
          <button type="button" className="cta m grow" onClick={run} disabled={busy}>
            {busy ? 'running...' : 'decide()'}
          </button>
          <button type="button" className="pill m" onClick={loadSample}>
            load example
          </button>
        </div>
      </section>

      <section className="card col big">
        {status === 'idle' && (
          <div className="note sm">
            Press <code>decide()</code> to query the configured inference backend, or{' '}
            <code>load example</code> to inspect an illustrative sample.
          </div>
        )}

        {status === 'loading' && <div className="note sm m">Querying /decide...</div>}

        {status === 'error' && (
          <div className="note sm" role="alert">
            {errorMsg}
          </div>
        )}

        {status === 'sample' && (
          <div className="note sm m">
            ILLUSTRATIVE SAMPLE — NOT MODEL OUTPUT (no live backend request).
          </div>
        )}

        {status === 'success' && res?.isMock && (
          <div className="note sm m">
            MOCK BACKEND OUTPUT — DETERMINISTIC TEST FIXTURE (not genuine model inference).
          </div>
        )}

        {res && (status === 'success' || status === 'sample') && (
          <>
            <div className="between">
              <div>
                <div className="mut sm">{res.abstained ? 'abstained' : 'answer'}</div>
                <div className="m ans">
                  {res.abstained ? (
                    res.reason || 'risk_exceeds_target_error'
                  ) : (
                    <Scramble text={res.answer || ''} />
                  )}
                </div>
              </div>
              <div className="row m sm">
                <span className={'chip' + (res.abstained ? '' : ' on')}>
                  abstained: {String(res.abstained)}
                </span>
                {res.guarantee && <span className="chip">{res.guarantee}</span>}
                {status === 'success' && level === 'L2' && (
                  <span className="chip">
                    {res.calibrated ? `calibrated (${res.method})` : 'L2 uncalibrated (no fitted calibrator)'}
                  </span>
                )}
              </div>
            </div>

            {status === 'success' && (res.scoringMethod || res.approximatedCandidates?.length > 0) && (
              <div className="mut m xs">
                scoring: {res.scoringMethod || 'next_token'}
                {res.approximatedCandidates?.length > 0 &&
                  ` · approximated: ${res.approximatedCandidates.join(', ')}`}
              </div>
            )}

            <div className="col m sm">
              {res.dist.map((d, i) => (
                <div key={d.label} className="bar-row" style={{ color: i ? '#888' : '#fff' }}>
                  <span>{d.label}</span>
                  <div className="track">
                    <i
                      style={{
                        width: `${Math.max(0, Math.min(1, d.p)) * 100}%`,
                        background: i ? '#888' : '#fff',
                      }}
                    />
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
          </>
        )}
      </section>
    </div>
  )
}
