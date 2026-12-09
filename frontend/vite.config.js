import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import { spawn } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'

import net from 'node:net'

const cfg = JSON.parse(fs.readFileSync(new URL('./launcher.config.json', import.meta.url), 'utf8'))
const MODEL_RE = /^(mock|[\w.-]+\/[\w.-]+)$/

function isPortOpen(port, host = '127.0.0.1') {
  return new Promise((resolve) => {
    const s = net.connect({ port, host })
    s.once('connect', () => { s.destroy(); resolve(true) })
    s.once('error', () => { s.destroy(); resolve(false) })
  })
}

// Dev-only local launcher. Fixed command list, localhost only, custom header required (blocks cross-site POSTs).
function launcher() {
  let lines = [], state = 'idle', procs = []
  const push = (s) => String(s).split(/\r?\n/).filter(Boolean).forEach((l) => lines.push(l))
  const run = (cmd, args, env = {}) =>
    new Promise((resolve, reject) => {
      push('$ ' + [cmd, ...args].join(' '))
      const p = spawn(cmd, args, { cwd: path.resolve(cfg.repoPath), env: { ...process.env, ...env }, shell: false })
      procs.push(p)
      p.stdout.on('data', push)
      p.stderr.on('data', push)
      p.on('error', reject)
      p.on('close', (c) => (c === 0 || state === 'stopped' ? resolve() : reject(new Error('exit code ' + c))))
    })
  async function start(model, fromGithub = false) {
    stop()
    lines = []; state = 'installing'
    try {
      if (fromGithub && fs.existsSync(path.resolve(cfg.repoPath, '.git'))) {
        try { await run('git', ['pull', '--ff-only']) } catch {}
      }
      const venv = path.resolve(cfg.repoPath, '.venv')
      const venvPy = process.platform === 'win32' ? path.join(venv, 'Scripts', 'python.exe') : path.join(venv, 'bin', 'python')
      const checkMods = model === 'mock'
        ? 'import anydecision, fastapi, uvicorn'
        : 'import anydecision, fastapi, uvicorn, huggingface_hub, transformers'
      let py = ''
      for (const candidate of [cfg.python, ...(fs.existsSync(venvPy) ? [venvPy] : [])]) {
        try {
          await run(candidate, ['-c', checkMods])
          py = candidate
          break
        } catch {}
      }
      if (!py) {
        if (!fs.existsSync(venvPy)) await run(cfg.python, ['-m', 'venv', venv])
        py = venvPy
        await run(py, ['-m', 'pip', 'install', '-e', model === 'mock' ? '.[server]' : '.[server,hf]'])
      }
      if (model !== 'mock') {
        state = 'downloading'
        await run(py, ['-u', '-c', 'from huggingface_hub import snapshot_download as d; print("downloading", ' + JSON.stringify(model) + ', flush=True); d(' + JSON.stringify(model) + '); print("downloaded", flush=True)'], { HF_HUB_DISABLE_XET: '1', PYTHONUNBUFFERED: '1' })
      }
      state = 'serving'
      await run(py, ['-u', '-m', 'anydecision', 'serve', '--port', String(cfg.port), '--model', model], { HF_HUB_DISABLE_XET: '1', PYTHONUNBUFFERED: '1' })
    } catch (e) {
      push('error: ' + e.message); state = 'error'
    }
  }
  const stop = () => { state = 'stopped'; procs.forEach((p) => p.kill()); procs = [] }
  process.on('exit', stop)
  return {
    name: 'tune-em-launcher',
    configureServer(server) {
      // Auto-start backend if not already listening so user doesn't need to run it manually
      isPortOpen(cfg.port).then((up) => {
        if (!up && state === 'idle') {
          start(cfg.defaultModel || 'mock')
        }
      })
      server.middlewares.use('/launcher', (req, res) => {
        const peer = req.socket?.remoteAddress || ''
        if (!['127.0.0.1', '::1', '::ffff:127.0.0.1'].includes(peer)) {
          res.statusCode = 403
          return res.end('{}')
        }
        const origin = req.headers.origin
        if (origin && !/^https?:\/\/(localhost|127\.0\.0\.1)(:\d+)?$/.test(origin)) {
          res.statusCode = 403
          return res.end('{}')
        }
        if (req.headers['x-tune-em'] !== '1') { res.statusCode = 403; return res.end('{}') }
        const url = new URL(req.url, 'http://local')
        res.setHeader('content-type', 'application/json')
        if (url.pathname === '/logs') {
          const from = Number(url.searchParams.get('from') || 0)
          return res.end(JSON.stringify({ lines: lines.slice(from), next: lines.length, state }))
        }
        if (req.method !== 'POST') { res.statusCode = 405; return res.end('{}') }
        if (url.pathname === '/stop') { stop(); return res.end('{"ok":true}') }
        if (url.pathname === '/start') {
          let body = ''
          req.on('data', (c) => (body += c))
          req.on('end', () => {
            let model = '', fromGithub = false
            try { const j = JSON.parse(body); model = j.model; fromGithub = !!j.fromGithub } catch {}
            if (!MODEL_RE.test(model)) { res.statusCode = 400; return res.end('{"error":"bad model id"}') }
            start(model, fromGithub)
            res.end('{"ok":true}')
          })
          return
        }
        res.statusCode = 404; res.end('{}')
      })
    },
  }
}

export default defineConfig({
  plugins: [react(), launcher()],
  server: {
    host: '127.0.0.1',
    proxy: { '/api': { target: `http://127.0.0.1:${cfg.port}`, changeOrigin: true, rewrite: (p) => p.replace(/^\/api/, '') } },
  },
})
