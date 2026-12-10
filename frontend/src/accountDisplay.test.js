import assert from 'node:assert/strict'
import test from 'node:test'
import { accountDisplayName, accountInitials } from './accountDisplay.js'

test('account display prefers the saved login name', () => {
  const user = { name: 'Nika Sharma', email: 'nika@example.test' }
  assert.equal(accountDisplayName(user), 'Nika Sharma')
  assert.equal(accountInitials(user), 'NS')
})

test('account display uses a username supplied by the session API', () => {
  const user = { username: 'nika.sharma' }
  assert.equal(accountDisplayName(user), 'Nika Sharma')
  assert.equal(accountInitials(user), 'NS')
})

test('account display derives a readable fallback from the session email', () => {
  const user = { name: '', email: 'nika.sharma@example.test' }
  assert.equal(accountDisplayName(user), 'Nika Sharma')
  assert.equal(accountInitials(user), 'NS')
})

test('account display avoids a generic name when identity is unavailable', () => {
  assert.equal(accountDisplayName(null), '')
  assert.equal(accountInitials(null), '')
})
