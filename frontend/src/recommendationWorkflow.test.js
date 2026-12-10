import assert from 'node:assert/strict'
import test from 'node:test'
import { recommendationRenderer } from './recommendationWorkflow.js'

const jdtRecommendation = {
  ml_score: -1.25,
  ml_score_type: 'uncalibrated Phase 4 LinearSVC decision margin',
  member2_evidence: {
    verified_component_assignment_count: 2,
    days_since_last_component: null,
  },
}

const generalRecommendation = {
  components: { expertise: 0.5 },
  feature_evidence: { tfidf_sim: 0.2, component_resolved_count: 4 },
}

test('explicit JDT source selects the JDT detail renderer', () => {
  assert.equal(recommendationRenderer({
    bug: { product: 'JDT' },
    recommendation_source: 'member2_jdt_phase4',
    recommendations: [jdtRecommendation],
  }), 'jdt')
})

test('JDT-labelled historical General recommendations stay in the General renderer', () => {
  assert.equal(recommendationRenderer({
    bug: { product: 'jdt' },
    recommendations: [generalRecommendation],
  }), 'general')
})

test('legacy JDT recommendations are identified by their stored margin and evidence shape', () => {
  assert.equal(recommendationRenderer({
    bug: { product: 'eclipse' },
    recommendations: [jdtRecommendation],
  }), 'jdt')
})

test('unclassifiable legacy recommendations remain explicitly unknown', () => {
  assert.equal(recommendationRenderer({
    bug: { product: 'JDT' },
    recommendation_source: 'unknown_legacy',
    recommendations: [{ developer_id: 'legacy-id', final_score: 0.4 }],
  }), 'unknown')
})

test('conflicting source markers remain unknown rather than guessing', () => {
  assert.equal(recommendationRenderer({
    recommendation_source: 'general_recommender',
    recommendations: [{ recommendation_source: 'member2_jdt_phase4' }],
  }), 'unknown')
})
