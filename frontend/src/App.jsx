import { useEffect, useState } from 'react'
import AsciiField from './components/AsciiField.jsx'
import Console from './components/Console.jsx'
import Dashboard from './components/Dashboard.jsx'
import Pipeline from './components/Pipeline.jsx'
import { getModel } from './api.js'

const TABS = ['dashboard', 'console', 'pipeline']

export default function App() {
  const [tab, setTab] = useState('dashboard')
  const [backend, setBackend] = useState(null) // null checking, false down, object up

  useEffect(() => {
    let alive = true
    const poll = async () => {
      try {
        const m = await getModel()
        if (alive) setBackend(m)
      } catch {
        if (alive) setBackend(false)
      }
    }
    void poll()
    const id = setInterval(poll, 4000)
    return () => {
      alive = false
      clearInterval(id)
    }
  }, [])

  const ready = (m) => {
    setBackend(m)
    setTab('console')
  }

  return (
    <>
      <AsciiField />
      <div className="app">
        <header className="bar">
          <div>
            <span className="m brand">tune-em</span>
            <span className="mut">probabilistic decision runtime</span>
          </div>
          <nav className="row">
            {TABS.map((t) => (
              <button
                key={t}
                type="button"
                className={'pill' + (tab === t ? ' on' : '')}
                aria-pressed={tab === t}
                onClick={() => setTab(t)}
              >
                {t}
              </button>
            ))}
            <span className="pill tag m" title="Result of GET /model">
              {backend
                ? backend.is_mock
                  ? 'mock'
                  : backend.model_name || 'model live'
                : backend === false
                  ? 'offline'
                  : 'checking'}
            </span>
          </nav>
        </header>

        {tab === 'dashboard' && (
          <Dashboard
            backend={backend}
            onReady={ready}
            onOpenConsole={() => setTab('console')}
          />
        )}
        {tab === 'console' && <Console backend={backend} />}
        {tab === 'pipeline' && <Pipeline />}
      </div>
    </>
  )
}
