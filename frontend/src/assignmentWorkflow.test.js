import assert from 'node:assert/strict'
import test from 'node:test'
import { acceptButtonDisabled, assignmentIsClosed, assignmentPayload, canAcceptRecommendation, createAssignmentLock } from './assignmentWorkflow.js'

const candidates = [
  { developer_id: 'dev-a', rec_id: 41 },
  { developer_id: 'dev-b', rec_id: 42 },
]

test('Accept request contains the current bug, developer, and saved recommendation IDs', () => {
  assert.deepEqual(assignmentPayload(101, candidates, ['dev-b']), {
    bug_id: 101,
    developer_ids: ['dev-b'],
    recommendation_ids: [42],
    approve_multiple: false,
  })
})

test('multi-developer approval payload preserves matching recommendation IDs', () => {
  assert.deepEqual(assignmentPayload(101, candidates, ['dev-a', 'dev-b'], true), {
    bug_id: 101,
    developer_ids: ['dev-a', 'dev-b'],
    recommendation_ids: [41, 42],
    approve_multiple: true,
  })
})

test('Accept disables while an assignment is running, after assignment, or without a saved recommendation', () => {
  assert.equal(acceptButtonDisabled({ assigned: false, loading: true, hasRecommendationId: true }), true)
  assert.equal(acceptButtonDisabled({ assigned: true, loading: false, hasRecommendationId: true }), true)
  assert.equal(acceptButtonDisabled({ assigned: false, loading: false, hasRecommendationId: false }), true)
  assert.equal(acceptButtonDisabled({ assigned: false, loading: false, hasRecommendationId: true }), false)
})

test('Accept is disabled for every candidate after the bug is closed', () => {
  assert.equal(acceptButtonDisabled({ assigned: false, loading: false, hasRecommendationId: true, closed: true }), true)
  assert.equal(acceptButtonDisabled({ assigned: true, loading: false, hasRecommendationId: true, closed: true }), true)
})

test('only an administrator or the explicitly mapped candidate can accept', () => {
  assert.equal(canAcceptRecommendation({ user_id: 1, is_verified: true, is_admin: false, developer_id: 'dev-a' }, 'dev-a'), true)
  assert.equal(canAcceptRecommendation({ user_id: 1, is_verified: true, is_admin: false, developer_id: 'dev-a' }, 'dev-b'), false)
  assert.equal(canAcceptRecommendation({ user_id: 1, is_verified: false, is_admin: false, developer_id: 'dev-a' }, 'dev-a'), false)
  assert.equal(canAcceptRecommendation({ user_id: 2, is_admin: false, developer_id: null }, 'dev-a'), false)
  assert.equal(canAcceptRecommendation({ user_id: 3, is_admin: true, developer_id: null }, 'dev-b'), true)
})

test('persisted status, assignee, or assigned developer IDs lock the bug after refresh', () => {
  assert.equal(assignmentIsClosed({ status: 'CLOSED' }), true)
  assert.equal(assignmentIsClosed({ assignee: 'dev-a' }), true)
  assert.equal(assignmentIsClosed({ assignedDeveloperIds: ['dev-a'] }), true)
  assert.equal(assignmentIsClosed({ status: 'NEW' }), false)
})

test('Accept rejects a missing recommendation ID instead of sending an invalid request', () => {
  assert.throws(() => assignmentPayload(101, [{ developer_id: 'dev-a' }], ['dev-a']), /recommendation ID is missing/)
})

test('assignment lock suppresses duplicate Accept requests until the first request settles', () => {
  const lock = createAssignmentLock()
  assert.equal(lock.acquire(), true)
  assert.equal(lock.acquire(), false)
  lock.release()
  assert.equal(lock.acquire(), true)
})
