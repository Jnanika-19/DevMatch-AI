import assert from 'node:assert/strict'
import test from 'node:test'
import { generalRecencyUnavailableReason } from './generalEvidence.js'

test('explains missing product and component activity without borrowing synthetic history', () => {
  assert.equal(
    generalRecencyUnavailableReason({ component_resolved_count: 0, product_resolved_count: 0 }),
    'No verified activity history for this product/component.',
  )
})

test('keeps product history distinct when component history is missing', () => {
  assert.equal(
    generalRecencyUnavailableReason({ temporal_component_resolved_count: 0, temporal_product_resolved_count: 3 }),
    'No verified activity history for this component; product-level activity is not component-specific.',
  )
})

test('does not claim missing timestamps when matching component history exists', () => {
  assert.equal(
    generalRecencyUnavailableReason({ temporal_component_resolved_count: 2 }),
    'An activity timestamp was not returned for this recommendation.',
  )
})
