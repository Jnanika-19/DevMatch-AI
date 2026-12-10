export function generalRecencyUnavailableReason(evidence = {}) {
  const componentCount = Number(evidence.temporal_component_resolved_count
    ?? evidence.component_resolved_count ?? 0)
  const productCount = Number(evidence.temporal_product_resolved_count
    ?? evidence.product_resolved_count ?? 0)

  if (componentCount <= 0 && productCount <= 0) {
    return 'No verified activity history for this product/component.'
  }
  if (componentCount <= 0) {
    return 'No verified activity history for this component; product-level activity is not component-specific.'
  }
  return 'An activity timestamp was not returned for this recommendation.'
}
