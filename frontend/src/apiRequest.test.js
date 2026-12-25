import assert from 'node:assert/strict'
import test from 'node:test'
import { apiFetchOptions } from './apiRequest.js'
import { jdtRecommendationRequest } from './documentUpload.js'

test('JSON requests retain application/json when adding the JDT idempotency header', () => {
  const request = jdtRecommendationRequest({
    component: 'Core',
    title: 'Compiler diagnostic failure',
    description: 'A diagnostic is incorrect.',
    severity: 'major',
    priority: 'P1',
  }, 5)
  const options = apiFetchOptions({
    method: 'POST',
    headers: { 'Idempotency-Key': 'test-key' },
    body: JSON.stringify(request.body),
  })

  assert.equal(request.path, '/jdt/bugs?top_k=5')
  assert.equal(options.headers['Content-Type'], 'application/json')
  assert.equal(options.headers['Idempotency-Key'], 'test-key')
  assert.deepEqual(JSON.parse(options.body), request.body)
  assert.equal(typeof JSON.parse(options.body), 'object')
  assert.equal(Array.isArray(JSON.parse(options.body)), false)
})

test('upload requests can override the default JSON content type without losing other headers', () => {
  const options = apiFetchOptions({
    method: 'POST',
    headers: { 'Content-Type': 'application/vnd.test-document', 'X-Upload-Filename': 'report.txt' },
    body: new Blob(['report']),
  })
  assert.equal(options.headers['Content-Type'], 'application/vnd.test-document')
  assert.equal(options.headers['X-Upload-Filename'], 'report.txt')
})

test('header names are merged without adding a duplicate lower-case content type', () => {
  const options = apiFetchOptions({ headers: { 'content-type': 'application/json', 'Idempotency-Key': 'key' } })
  assert.deepEqual(options.headers, { 'content-type': 'application/json', 'Idempotency-Key': 'key' })
})
