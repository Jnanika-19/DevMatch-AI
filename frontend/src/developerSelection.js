export function visibleShortlist(recommendations, limit) {
  if (!Array.isArray(recommendations)) return []
  return recommendations.slice(0, Math.max(0, Number(limit) || 0))
}

export function selectionRequiresConfirmation(developerIds) {
  return Array.isArray(developerIds) && developerIds.length > 1
}

export function resolveSelection(developerIds, action) {
  if (action === 'cancel') return null
  if (action !== 'confirm' || !Array.isArray(developerIds) || developerIds.length === 0) return []
  return [...developerIds]
}
