import { useEffect, useRef, useState } from 'react'
import { getModel } from '../api.js'

const MODEL_RE = /^(mock|[\w.-]+\/[\w.-]+)$/

const RECOMMENDED = [
  {
    id: 'Qwen/Qwen2.5-0.5B-Instruct',
    badge: 'RECOMMENDED · 0.5B',
  },
  {
    id: 'sshleifer/tiny-gpt2',
    badge: 'INSTANT · 2MB',
  },
  {
    id: 'Qwen/Qwen2.5-7B-Instruct',
    badge: 'BEST QUALITY · 7B',
  },
]

const LINKS = [
  ['GitHub Repo', 'https://github.com/Aadrit555/tune-em'],
  ['Fitted Artifacts', 'https://github.com/Aadrit555/tune-em/tree/main/artifacts'],
  ['Docs', 'https://github.com/Aadrit555/tune-em/blob/main/docs/architecture.md'],
  ['tune.aadrit.space', 'https://tune.aadrit.space'],
]

function buildRunnerScript(model, isWin) {
  if (isWin) {
    return [
      '@echo off',
      'setlocal',
      'set HF_HUB_DISABLE_XET=1',
      'set PYTHONUNBUFFERED=1',
      'where git >nul 2>&1',
      'if %errorlevel%==0 (',
      '  if not exist tune-em git clone https://github.com/Aadrit555/tune-em.git',
      '  cd tune-em',
      '  git pull --ff-only || rem ignore dirty tree',
      '  python -m pip install -e ".[server,hf]"',
      ') else (',
      '  python -m pip install "git+https://github.com/Aadrit555/tune-em.git#egg=anydecision[server,hf]"',
      ')',
      `python -c "from huggingface_hub import snapshot_download; print('Downloading ${model}...'); snapshot_download('${model}')"`,
      `echo Starting Tune-EM on http://127.0.0.1:8000 (${model})...`,
      `python -m anydecision serve --port 8000 --model ${model}`,
      'pause',
    ].join('\r\n')
  }
  return [
    '#!/usr/bin/env bash',
    'set -e',
    'export HF_HUB_DISABLE_XET=1',
    'export PYTHONUNBUFFERED=1',
    'if command -v git >/dev/null 2>&1; then',
    '  [ -d tune-em ] || git clone https://github.com/Aadrit555/tune-em.git',
    '  cd tune-em',
    '  git pull --ff-only || true',
    '  python3 -m pip install -e ".[server,hf]"',
    'else',
    '  python3 -m pip install "git+https://github.com/Aadrit555/tune-em.git#egg=anydecision[server,hf]"',
    'fi',
    `python3 -c "from huggingface_hub import snapshot_download; print('Downloading ${model}...'); snapshot_download('${model}')"`,
    `echo "Starting Tune-EM on http://127.0.0.1:8000 (${model})..."`,
    `python3 -m anydecision serve --port 8000 --model ${model}`,
  ].join('\n')
}

function downloadFile(filename, content) {
  const blob = new Blob([content], { type: 'text/plain;charset=utf-8' })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  document.body.appendChild(a)
  a.click()
  a.remove()
  URL.revokeObjectURL(url)
}

export default function Dashboard({ backend, onReady, onOpenConsole }) {
  const [selected, setSelected] = useState('sshleifer/tiny-gpt2')
  const [custom, setCustom] = useState('')
  const [running, setRunning] = useState(false)
  const [state, setState] = useState('idle')
  const [log, setLog] = useState([])
  const [err, setErr] = useState('')
  const [copied, setCopied] = useState('')
  const [clipSrc, setClipSrc] = useState('/demo-clip.mp4')
  const [clipMissing, setClipMissing] = useState(false)
  const clipBlobRef = useRef(null)
  const term = useRef(null)

  const model = selected === 'custom' ? custom.trim() : selected
  const valid = MODEL_RE.test(model)
  const activeModel = valid ? model : 'Qwen/Qwen2.5-0.5B-Instruct'

  const ghCommand =
    `pip install "git+https://github.com/Aadrit555/tune-em.git#egg=anydecision[server,hf]" && ` +
    `python -m anydecision serve --port 8000 --model ${activeModel}`

  const downloadPCScript = (os) => {
    const isWin = os ? os === 'win' : navigator.userAgent.toLowerCase().includes('win')
    downloadFile(
      isWin ? 'run-tune-em.bat' : 'run-tune-em.sh',
      buildRunnerScript(activeModel, isWin)
    )
  }

  const isLocalDev = typeof window !== 'undefined' && ['localhost', '127.0.0.1'].includes(window.location.hostname)

  const runInTerminal = async () => {
    if (!valid) return
    setErr('')
    setLog([])
    if (!isLocalDev) {
      downloadPCScript()
      setErr(
        'Downloaded runner script to your Downloads folder. Inspect the file, then run it in a terminal with Python 3.10+ and Git installed to start http://127.0.0.1:8000.'
      )
      return
    }
    try {
      const r = await fetch('/launcher/start', {
        method: 'POST',
        headers: { 'x-tune-em': '1', 'content-type': 'application/json' },
        body: JSON.stringify({ model, fromGithub: true }),
      })
      if (!r.ok) throw new Error('HTTP ' + r.status)
      setRunning(true)
    } catch {
      downloadPCScript()
      setErr(
        'Local dev launcher unavailable; downloaded runner script to your Downloads folder. Inspect it and run it in a terminal with Python 3.10+ and Git.'
      )
    }
  }

  const copyCmd = async () => {
    try {
      if (!navigator.clipboard?.writeText) throw new Error('Clipboard unavailable')
      await navigator.clipboard.writeText(ghCommand)
      setCopied('copied')
    } catch {
      setCopied('copy failed')
    }
    setTimeout(() => setCopied(''), 1800)
  }

  const onClipFile = (e) => {
    const f = e.target.files?.[0]
    if (!f) return
    if (clipBlobRef.current) {
      URL.revokeObjectURL(clipBlobRef.current)
    }
    const nextUrl = URL.createObjectURL(f)
    clipBlobRef.current = nextUrl
    setClipMissing(false)
    setClipSrc(nextUrl)
  }

  useEffect(() => {
    return () => {
      if (clipBlobRef.current) {
        URL.revokeObjectURL(clipBlobRef.current)
        clipBlobRef.current = null
      }
    }
  }, [])

  useEffect(() => {
    if (!running) return
    let from = 0
    let alive = true
    const tick = async () => {
      try {
        const j = await (
          await fetch(`/launcher/logs?from=${from}`, { headers: { 'x-tune-em': '1' } })
        ).json()
        from = j.next
        setState(j.state)
        setLog((l) => [...l, ...j.lines].slice(-300))
        if (j.state === 'error') {
          setRunning(false)
          return
        }
        try {
          const m = await getModel()
          if (alive && m?.model_name === model) {
            onReady(m)
            setRunning(false)
            return
          }
        } catch {}
      } catch {}
      if (alive) setTimeout(tick, 900)
    }
    tick()
    return () => {
      alive = false
    }
  }, [running, model, onReady])

  useEffect(() => {
    term.current?.scrollTo(0, term.current.scrollHeight)
  }, [log])

  return (
    <div className="col big up">
      {/* About + Links */}
      <section className="card col">
        <div className="between">
          <div>
            <div className="mut m xs">PROBABILISTIC DECISION RUNTIME</div>
            <h1 style={{ margin: '6px 0 8px', font: '700 28px Inter, sans-serif' }}>
              From logits → calibrated probabilities → decisions.
            </h1>
            <p className="mut sm" style={{ maxWidth: 760, lineHeight: 1.6 }}>
              Tune-EM (<code>anydecision</code>) evaluates discrete candidate choices directly in an LLM&apos;s
              vocabulary and log-probability space — measuring and reducing option-order sensitivity (L1,
              model/prompt dependent), calibrating posteriors when a fitted calibrator is loaded (L2), and
              supporting selective abstention.
            </p>
          </div>
          {backend && (
            <button type="button" className="cta m" onClick={onOpenConsole}>
              open live console →
            </button>
          )}
        </div>

        <div className="row" style={{ marginTop: 4 }}>
          {LINKS.map(([label, href]) => (
            <a
              key={label}
              href={href}
              target="_blank"
              rel="noreferrer"
              className="pill m"
              style={{ display: 'inline-flex', alignItems: 'center', textDecoration: 'none' }}
            >
              {label} ↗
            </a>
          ))}
        </div>
      </section>

      {/* Testing Clip + GitHub Model Runner */}
      <div className="grid2">
        <section className="card col">
          <div className="between">
            <h3>Demo Clip</h3>
            <label className="pill m xs" style={{ display: 'inline-flex', alignItems: 'center', minHeight: 32, padding: '0 12px' }}>
              load clip
              <input type="file" accept="video/*" onChange={onClipFile} className="sr" />
            </label>
          </div>

          {!clipMissing ? (
            <video
              key={clipSrc}
              src={clipSrc}
              controls
              playsInline
              onError={() => setClipMissing(true)}
              style={{ width: '100%', borderRadius: 12, border: '1px solid #222', background: '#000', maxHeight: 320 }}
            />
          ) : (
            <div className="note col m xs" style={{ minHeight: 210, justifyContent: 'center', alignItems: 'center', textAlign: 'center' }}>
              <span>Drop <code>demo-clip.mp4</code> into <code>frontend/public/</code></span>
              <span className="mut">or click &ldquo;load clip&rdquo; above.</span>
            </div>
          )}
        </section>

        <section className="card col">
          <div className="between">
            <h3>Download &amp; Run on PC</h3>
            <span className="mut m xs">
              active: {backend ? backend.model_name : 'none'}
            </span>
          </div>

          <div className="col" style={{ gap: 8 }}>
            {RECOMMENDED.map((item) => (
              <button
                key={item.id}
                type="button"
                className={'md m' + (selected === item.id ? ' on' : '')}
                onClick={() => setSelected(item.id)}
              >
                <span style={{ fontWeight: 600 }}>{item.id}</span>
                <span className="xs mut">{item.badge}</span>
              </button>
            ))}

            <button
              type="button"
              className={'md m' + (selected === 'custom' ? ' on' : '')}
              onClick={() => setSelected('custom')}
            >
              <span>Custom model (Hugging Face / GitHub)</span>
              <span className="xs mut">org/model</span>
            </button>
          </div>

          {selected === 'custom' && (
            <input
              className="m"
              value={custom}
              onChange={(e) => setCustom(e.target.value)}
              placeholder="e.g. meta-llama/Llama-3.2-1B-Instruct"
              aria-label="Custom model id"
            />
          )}

          <div className="row">
            <button
              type="button"
              className="cta m grow"
              disabled={!valid || running}
              onClick={runInTerminal}
            >
              {running
                ? `running (${state})...`
                : isLocalDev
                  ? 'Start Local Dev Runner'
                  : 'Download Local Runner'}
            </button>
            <button type="button" className="pill m" onClick={() => downloadPCScript('win')}>
              .bat
            </button>
            <button type="button" className="pill m" onClick={() => downloadPCScript('unix')}>
              .sh
            </button>
            <button type="button" className="pill m" onClick={copyCmd}>
              {copied || 'copy'}
            </button>
          </div>

          <div className="note m xs" style={{ overflowX: 'auto', whiteSpace: 'nowrap' }}>
            $ {ghCommand}
          </div>

          {err && <div className="note xs">{err}</div>}
        </section>
      </div>

      {log.length > 0 && (
        <section className="term m xs" ref={term} aria-label="Terminal output">
          <div className="mut">terminal · {state}</div>
          {log.map((l, i) => (
            <div key={i}>{l}</div>
          ))}
        </section>
      )}
    </div>
  )
}
