export const GENERAL_RECOMMENDATION_SOURCE = 'general_recommender'
export const JDT_RECOMMENDATION_SOURCE = 'member2_jdt_phase4'
export const UNKNOWN_RECOMMENDATION_SOURCE = 'unknown_legacy'

const isRecord = value => value !== null && typeof value === 'object' && !Array.isArray(value)

function hasJdtSignature(item) {
  const evidence = item?.member2_evidence || item?.evidence
  return Number.isFinite(item?.ml_score)
    && item?.ml_score_type === 'uncalibrated Phase 4 LinearSVC decision margin'
    && isRecord(evidence)
    && Object.hasOwn(evidence, 'verified_component_assignment_count')
    && Object.hasOwn(evidence, 'days_since_last_component')
}

function hasGeneralSignature(item) {
  const evidence = item?.feature_evidence
  return !Object.hasOwn(item || {}, 'ml_score')
    && isRecord(evidence)
    && isRecord(item?.components)
    && ['tfidf_sim', 'component_resolved_count', 'temporal_component_resolved_count']
      .some(key => Object.hasOwn(evidence, key))
}

export function recommendationRenderer(data) {
  const sources = [data?.recommendation_source]
  const recommendations = Array.isArray(data?.recommendations) ? data.recommendations : []
  for (const item of recommendations) sources.push(item?.recommendation_source)

  const declared = sources.filter(source => source != null)
  if (declared.length) {
    if (declared.every(source => source === JDT_RECOMMENDATION_SOURCE)) return 'jdt'
    if (declared.every(source => source === GENERAL_RECOMMENDATION_SOURCE)) return 'general'
    if (declared.some(source => source === UNKNOWN_RECOMMENDATION_SOURCE)) return 'unknown'
    return 'unknown'
  }

  if (!recommendations.length) return 'unknown'
  if (recommendations.every(hasJdtSignature)) return 'jdt'
  if (recommendations.every(hasGeneralSignature)) return 'general'
  return 'unknown'
}
