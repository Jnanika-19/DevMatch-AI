import assert from 'node:assert/strict'
import test from 'node:test'
import { breadcrumbItems } from './breadcrumbs.js'

test('bug detail breadcrumb keeps Bug history as a clickable parent', () => {
  const items = breadcrumbItems('bug-detail')
  assert.deepEqual(items.map(item => item.label), ['DevMatch AI', 'Bug history', 'Bug details'])
  assert.deepEqual(items.filter(item => !item.current).map(item => item.page), ['dashboard', 'bugs'])
  assert.equal(items.at(-1).current, true)
})

test('top-level pages show home and current page', () => {
  assert.deepEqual(breadcrumbItems('bugs').map(item => item.label), ['DevMatch AI', 'Bug history'])
  assert.equal(breadcrumbItems('dashboard').at(-1).current, true)
})
