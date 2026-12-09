const API_BASE = (import.meta.env?.VITE_API_BASE_URL || '/api').replace(/\/$/, '')

export class ApiError extends Error {
  constructor(status, code, message) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.code = code
  }
}

export async function getModel() {
  const r = await fetch(`${API_BASE}/model`)
  if (!r.ok) throw new ApiError(r.status, 'model_unavailable', `HTTP ${r.status}`)
  return r.json()
}

export async function decide({ text, options, level, minConfidence }) {
  let r
  try {
    r = await fetch(`${API_BASE}/decide`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        question: { text, options: options.map((o) => ({ key: o, label: o })) },
        level,
        min_confidence: minConfidence,
      }),
    })
  } catch (err) {
    throw new ApiError(0, 'network_error', err instanceof Error ? err.message : 'Network error')
  }

  let body = null
  try {
    body = await r.json()
  } catch {
    if (!r.ok) throw new ApiError(r.status, 'http_error', `HTTP ${r.status}`)
    throw new ApiError(r.status, 'invalid_json', 'Malformed JSON response from server')
  }

  if (!r.ok) {
    const errObj = body?.error || {}
    throw new ApiError(
      r.status,
      errObj.code || 'request_failed',
      errObj.message || `Request failed with HTTP ${r.status}`
    )
  }

  const isMockHeader = r.headers?.get?.('X-Backend-Mock') === 'true'
  return norm(body, options, isMockHeader)
}

function dist(d, options) {
  const p = d.probabilities ?? d.probs ?? d.choice_probabilities
  if (Array.isArray(p)) {
    return p.map((x, i) =>
      typeof x === 'number'
        ? { label: options[i], p: x }
        : { label: x.label ?? x.key, p: x.probability ?? x.p }
    )
  }
  if (p && typeof p === 'object') {
    return Object.entries(p).map(([label, v]) => ({ label, p: v }))
  }
  return d.answer ? [{ label: d.answer, p: d.choice_probability ?? 0 }] : []
}

export const norm = (d, options, isMockHeader = false) => ({
  isSample: false,
  isMock: isMockHeader || d.execution_kind === 'mock',
  executionKind: isMockHeader || d.execution_kind === 'mock' ? 'mock' : 'live',
  answer: d.answer,
  abstained: !!d.abstained,
  reason: d.reason,
  pc: d.choice_probability,
  mt: d.model_token_probability,
  margin: d.choice_margin,
  entropy: d.predictive_entropy,
  guarantee: d.guarantee_type && d.guarantee_type !== 'unavailable' ? d.guarantee_type : null,
  calibrated: !!d.calibrated,
  calibrationStatus: d.calibration_status || (d.calibrated ? 'applied' : 'not_requested'),
  method: d.method || 'raw',
  scoringMethod: d.diagnostics?.scoring_method || null,
  approximatedCandidates: d.diagnostics?.approximated_candidates || [],
  dist: dist(d, options).sort((a, b) => b.p - a.p),
})

// Explicit illustrative sample only; never returned automatically on API failure.
export const ILLUSTRATIVE_SAMPLE = {
  isSample: true,
  answer: 'SQL Injection',
  abstained: false,
  pc: 0.9412,
  mt: 0.0381,
  margin: 0.8824,
  entropy: 0.2811,
  guarantee: null,
  calibrated: false,
  calibrationStatus: 'illustrative_sample',
  method: 'illustrative',
  scoringMethod: null,
  approximatedCandidates: [],
  dist: [
    { label: 'SQL Injection', p: 0.9412 },
    { label: 'Server-Side Request Forgery', p: 0.0588 },
    { label: 'Cross-Site Scripting', p: 0 },
    { label: 'Buffer Overflow', p: 0 },
  ],
}
