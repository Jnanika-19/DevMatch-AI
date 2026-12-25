export function assignmentPayload(bugId, recommendations, developerIds, approveMultiple = false) {
  const uniqueIds = [...new Set(developerIds || [])]
  if (!Number.isInteger(Number(bugId)) || Number(bugId) <= 0 || uniqueIds.length === 0) {
    throw new Error('A bug and at least one developer are required for assignment.')
  }
  const byDeveloper = new Map((recommendations || []).map(item => [item.developer_id, item]))
  const items = uniqueIds.map(id => byDeveloper.get(id))
  if (items.some(item => !item || !Number.isInteger(Number(item.rec_id)) || Number(item.rec_id) <= 0)) {
    throw new Error('A saved recommendation ID is missing for a selected developer.')
  }
  return {
    bug_id: Number(bugId),
    developer_ids: items.map(item => item.developer_id),
    recommendation_ids: items.map(item => Number(item.rec_id)),
    approve_multiple: Boolean(approveMultiple),
  }
}

export function assignmentIsClosed({ status, assignee, assignedDeveloperIds = [], closed = false }) {
  return Boolean(closed || assignee || ['CLOSED', 'RESOLVED', 'VERIFIED'].includes(String(status || '').toUpperCase()) || assignedDeveloperIds.length)
}

export function acceptButtonDisabled({ assigned, loading, hasRecommendationId, closed = false }) {
  return Boolean(assigned || loading || closed || !hasRecommendationId)
}

export function canAcceptRecommendation(currentUser, developerId) {
  return Boolean(currentUser?.is_admin || (currentUser?.is_verified && currentUser?.developer_id && currentUser.developer_id === developerId))
}

export function createAssignmentLock() {
  let locked = false
  return {
    acquire() {
      if (locked) return false
      locked = true
      return true
    },
    release() {
      locked = false
    },
  }
}
