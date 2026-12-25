import assert from 'node:assert/strict'
import test from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import {
  componentRecencyPresentation,
  githubWorkloadLimitation,
  jdtWorkloadNotice,
  loadJdtRelatedReports,
  recentActivityPresentation,
  RelatedHistoricalJdtReports,
} from './jdtEvidence.js'

test('old verified component activity displays elapsed time, not a rounded score', () => {
  const presentation = componentRecencyPresentation({
    days_since_last_component: 6092.757,
    component_recency_score: 0.000000056,
  })

  assert.equal(presentation.value, '6092.8 days ago')
  assert.match(presentation.note, /Old verified historical activity/)
  assert.doesNotMatch(presentation.value, /^0\.000$/)
})

test('recent activity remains unavailable unless a verified timestamp is returned', () => {
  const unavailable = recentActivityPresentation({
    last_verified_activity_at: null,
    recent_activity_status: 'unavailable',
    recent_activity_explanation: 'Current activity timestamp is not supplied.',
  })
  assert.equal(unavailable.value, 'Unavailable')
  assert.match(unavailable.note, /not supplied/)

  const verified = recentActivityPresentation({
    last_verified_activity_at: '2026-12-09T12:00:00Z',
    recent_activity_status: 'verified',
    activity_source: 'verified tracker',
  })
  assert.notEqual(verified.value, 'Unavailable')
  assert.match(verified.note, /verified tracker/)
  assert.match(verified.note, /not personal activity/)
})

test('workload notice surfaces the upstream response cause and safe retry action', () => {
  const notice = jdtWorkloadNotice({
    verification_status: 'unverified',
    items: [{ explanation: 'Eclipse Bugzilla REST API returned HTTP 503 (text/html), not JSON.' }],
  })
  assert.match(notice, /HTTP 503 \(text\/html\), not JSON/)
  assert.doesNotMatch(notice, /temporarily unavailable/)
  assert.match(notice, /retry Refresh after the live REST API is restored/)
  assert.match(notice, /unavailable, not zero/)
})

test('HTTP 200 HTML response is explained as a temporary Bugzilla outage, not a workload result', () => {
  const notice = jdtWorkloadNotice({
    verification_status: 'unverified',
    items: [{ explanation: 'Eclipse Bugzilla REST API returned HTTP 200 with text/html, not JSON.' }],
  })
  assert.match(notice, /Eclipse Bugzilla is temporarily unavailable/)
  assert.match(notice, /HTML instead of the expected JSON \(HTTP 200, text\/html\)/)
  assert.match(notice, /Counts remain unavailable, not zero/)
  assert.match(notice, /retry Refresh after the live REST API is restored/)
})

test('GitHub workload limitation keeps unmapped roster entries unavailable', () => {
  const notice = githubWorkloadLimitation(79)
  assert.match(notice, /no verified Bugzilla-to-GitHub username mapping/)
  assert.match(notice, /All 79 unmapped developers remain Unavailable, not zero/)
})

test('missing component history is distinct from old verified activity', () => {
  const presentation = componentRecencyPresentation({
    days_since_last_component: null,
    component_recency_score: 0,
  })

  assert.equal(presentation.value, 'No verified component history')
  assert.match(presentation.note, /No verified assignment in this component/)
})

test('missing recency evidence is not presented as missing assignment history', () => {
  const presentation = componentRecencyPresentation({})

  assert.equal(presentation.value, 'Unavailable')
  assert.match(presentation.note, /timing was not returned/)
})

test('related retrieval sends only the submitted report fields', async () => {
  let request
  const result = await loadJdtRelatedReports(async (path, options) => {
    request = { path, options }
    return { related_bugs: [{ bug_id: '123', title: 'Related report', raw_cosine_similarity: 0.82 }] }
  }, {
    bug_id: 987,
    title: 'Compiler diagnostic',
    description: 'Incorrect diagnostic text',
    component: 'Core',
  })

  assert.equal(request.path, '/jdt/related-bugs')
  assert.equal(request.options.method, 'POST')
  assert.deepEqual(JSON.parse(request.options.body), {
    title: 'Compiler diagnostic',
    description: 'Incorrect diagnostic text',
    component: 'Core',
  })
  assert.deepEqual(result.items.map(item => item.bug_id), ['123'])
  assert.equal(result.error, '')
})

test('related reports render in their own section with contextual-similarity disclaimer', () => {
  const markup = renderToStaticMarkup(React.createElement(RelatedHistoricalJdtReports, {
    items: [{ bug_id: '123', title: 'Related compiler report', raw_cosine_similarity: 0.82 }],
  }))

  assert.match(markup, /Related Historical JDT Reports/)
  assert.match(markup, /#123/)
  assert.match(markup, /Related compiler report/)
  assert.match(markup, /SBERT cosine similarity/)
  assert.match(markup, /not duplicate probability or developer suitability/)
  assert.doesNotMatch(markup, /Recommended developers|LinearSVC decision margin/)
})

test('related retrieval failure is non-blocking and clearly leaves recommendations unchanged', async () => {
  const recommendation = { developer_id: 'dev-a', rank: 1, ml_score: 0.42 }
  const before = structuredClone(recommendation)
  const result = await loadJdtRelatedReports(async () => {
    throw new Error('HTTP 503: retrieval unavailable')
  }, { title: 'Compiler diagnostic', description: '', component: 'Core' })
  const markup = renderToStaticMarkup(React.createElement(RelatedHistoricalJdtReports, {
    items: result.items,
    error: result.error,
  }))

  assert.deepEqual(recommendation, before)
  assert.deepEqual(result.items, [])
  assert.match(markup, /HTTP 503/)
  assert.match(markup, /Developer recommendations are unchanged/)
})
