// Backend = `anydecision serve` (FastAPI). Vite proxies /api -> http://localhost:8000
export async function getModel() {
  const r = await fetch('/api/model')
  if (!r.ok) throw new Error('backend down')
  return r.json()
}

export async function decide({ text, options, level, minConfidence }) {
  const r = await fetch('/api/decide', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      question: { text, options: options.map((o) => ({ key: o, label: o })) },
      level,
      min_confidence: minConfidence,
    }),
  })
  if (!r.ok) throw new Error('decide failed: ' + r.status)
  return norm(await r.json(), options)
}

// Response field names for per-candidate probabilities are not confirmed from the repo README.
// This accepts a map, an array of numbers, or an array of {label|key, probability|p}.
function dist(d, options) {
  const p = d.probabilities ?? d.probs ?? d.choice_probabilities
  if (Array.isArray(p)) return p.map((x, i) => (typeof x === 'number' ? { label: options[i], p: x } : { label: x.label ?? x.key, p: x.probability ?? x.p }))
  if (p && typeof p === 'object') return Object.entries(p).map(([label, v]) => ({ label, p: v }))
  return d.answer ? [{ label: d.answer, p: d.choice_probability ?? 0 }] : []
}

export const norm = (d, options) => ({
  answer: d.answer,
  abstained: !!d.abstained,
  reason: d.reason,
  pc: d.choice_probability,
  mt: d.model_token_probability,
  margin: d.choice_margin,
  entropy: d.predictive_entropy,
  guarantee: d.guarantee_type,
  dist: dist(d, options).sort((a, b) => b.p - a.p),
})

// Sample values from the repo README quickstart. Shown only when the backend is unreachable.
export const DEMO = {
  answer: 'SQL Injection', abstained: false, pc: 0.9412, mt: 0.0381, margin: 0.8824, entropy: 0.2811, guarantee: 'formal_conformal',
  dist: [
    { label: 'SQL Injection', p: 0.9412 },
    { label: 'Server-Side Request Forgery', p: 0.0588 },
    { label: 'Cross-Site Scripting', p: 0 },
    { label: 'Buffer Overflow', p: 0 },
  ],
}
