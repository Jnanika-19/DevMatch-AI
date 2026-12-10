import test from 'node:test'
import assert from 'node:assert/strict'
import {
  bugWorkflowForProduct, documentContentType, generalDocumentReviewReady,
  jdtComponentCanSubmit, MAX_BUG_DOCUMENT_BYTES,
} from './documentUpload.js'

test('supported upload names map to their expected content types', () => {
  assert.equal(documentContentType({ name: 'report.pdf', size: 20 }), 'application/pdf')
  assert.equal(documentContentType({ name: 'report.DOCX', size: 20 }), 'application/vnd.openxmlformats-officedocument.wordprocessingml.document')
  assert.equal(documentContentType({ name: 'report.txt', size: 20 }), 'text/plain')
})

test('unsupported, empty, and oversized files are rejected before upload', () => {
  assert.throws(() => documentContentType({ name: 'report.docm', size: 20 }), /PDF, DOCX, or TXT/)
  assert.throws(() => documentContentType({ name: 'report.txt', size: 0 }), /empty/)
  assert.throws(() => documentContentType({ name: 'report.pdf', size: MAX_BUG_DOCUMENT_BYTES + 1 }), /5 MB/)
})

test('JDT product is routed to the separate JDT workflow', () => {
  assert.equal(bugWorkflowForProduct('JDT'), 'jdt')
  assert.equal(bugWorkflowForProduct(' eclipse '), 'general')
  assert.equal(bugWorkflowForProduct('unknown'), 'general')
})

test('uncertain general metadata and title must be reviewed before recommendations', () => {
  const preview = {
    title_metadata: { requires_confirmation: true },
    fields: {
      product: { requires_confirmation: true },
      component: { requires_confirmation: true },
    },
  }
  assert.equal(generalDocumentReviewReady(preview, {}, {}), false)
  assert.equal(generalDocumentReviewReady(preview, {}, { title: true, product: true, component: true }), true)
  assert.equal(generalDocumentReviewReady(preview, { product: 'provided_by_user' }, { title: true, component: true }), true)
  assert.equal(generalDocumentReviewReady(null, {}, {}), false)
})

test('JDT recommendation requires a detected component and does not expose a manual confirmation path', () => {
  const suggestion = { requires_confirmation: true }
  assert.equal(jdtComponentCanSubmit('', suggestion, true), false)
  assert.equal(jdtComponentCanSubmit('Core', suggestion, false), true)
  assert.equal(jdtComponentCanSubmit('Core', suggestion, true), true)
  assert.equal(jdtComponentCanSubmit('Core', { requires_confirmation: false }, false), true)
})
