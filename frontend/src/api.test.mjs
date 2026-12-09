import assert from 'node:assert/strict'
import test from 'node:test'
import { ILLUSTRATIVE_SAMPLE, norm } from './api.js'

test('ILLUSTRATIVE_SAMPLE never carries formal_conformal guarantee', () => {
  assert.equal(ILLUSTRATIVE_SAMPLE.isSample, true)
  assert.equal(ILLUSTRATIVE_SAMPLE.guarantee, null)
})

test('norm surfaces L2 uncalibrated status and diagnostics metadata', () => {
  const out = norm(
    {
      answer: 'a',
      abstained: false,
      choice_probability: 0.72,
      model_token_probability: 0.11,
      choice_margin: 0.44,
      predictive_entropy: 0.59,
      guarantee_type: 'unavailable',
      calibrated: false,
      calibration_status: 'not_fitted',
      method: 'raw_uncalibrated',
      probabilities: { a: 0.72, b: 0.28 },
      diagnostics: { scoring_method: 'sum', approximated_candidates: ['b'] },
    },
    ['a', 'b']
  )
  assert.equal(out.isSample, false)
  assert.equal(out.guarantee, null)
  assert.equal(out.calibrated, false)
  assert.equal(out.calibrationStatus, 'not_fitted')
  assert.equal(out.scoringMethod, 'sum')
  assert.deepEqual(out.approximatedCandidates, ['b'])
  assert.equal(out.isMock, false)
  assert.equal(out.executionKind, 'live')

  const mockOut = norm({ answer: 'a', execution_kind: 'mock', probabilities: { a: 0.6, b: 0.4 } }, ['a', 'b'], true)
  assert.equal(mockOut.isMock, true)
  assert.equal(mockOut.executionKind, 'mock')
})
