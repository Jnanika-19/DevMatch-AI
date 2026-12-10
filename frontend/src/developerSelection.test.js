import assert from 'node:assert/strict'
import test from 'node:test'
import { resolveSelection, selectionRequiresConfirmation, visibleShortlist } from './developerSelection.js'

const ranked = Array.from({ length: 10 }, (_, index) => ({ rank: index + 1, developer_id: `dev-${index + 1}` }))

test('Top 5 and Top 10 shortlist views preserve backend rank order', () => {
  assert.deepEqual(visibleShortlist(ranked, 5).map(item => item.rank), [1, 2, 3, 4, 5])
  assert.deepEqual(visibleShortlist(ranked, 10).map(item => item.rank), [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
})

test('a single selected developer does not require multi-selection confirmation', () => {
  assert.equal(selectionRequiresConfirmation(['dev-1']), false)
  assert.deepEqual(resolveSelection(['dev-1'], 'confirm'), ['dev-1'])
})

test('multiple selected developers require explicit confirmation and cancellation is inert', () => {
  assert.equal(selectionRequiresConfirmation(['dev-1', 'dev-2']), true)
  assert.equal(resolveSelection(['dev-1', 'dev-2'], 'cancel'), null)
  assert.deepEqual(resolveSelection(['dev-1', 'dev-2'], 'confirm'), ['dev-1', 'dev-2'])
})
