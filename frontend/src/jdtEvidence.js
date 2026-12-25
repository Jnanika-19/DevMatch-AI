import React from 'react'

export function componentRecencyPresentation(evidence) {
  if (!Object.prototype.hasOwnProperty.call(evidence || {}, 'days_since_last_component')) {
    return {
      value: 'Unavailable',
      note: 'Verified component assignment timing was not returned.',
    }
  }

  const rawDays = evidence?.days_since_last_component
  if (rawDays === null || rawDays === undefined || rawDays === '') {
    return {
      value: 'No verified component history',
      note: 'No verified assignment in this component is available.',
    }
  }

  const days = Number(rawDays)
  if (!Number.isFinite(days) || days < 0) {
    return {
      value: 'Unavailable',
      note: 'Verified component assignment timing is unavailable.',
    }
  }

  return {
    value: `${days.toFixed(1)} days ago`,
    note: days > 365
      ? 'Old verified historical activity; this is not a current assignment.'
      : 'Verified historical activity; this is not live assignment data.',
  }
}

export function recentActivityPresentation(workloadItem) {
  const timestamp = workloadItem?.last_verified_activity_at
  const parsed = typeof timestamp === 'string' ? Date.parse(timestamp) : Number.NaN
  if (workloadItem?.recent_activity_status === 'verified' && Number.isFinite(parsed)) {
    return {
      value: new Date(parsed).toLocaleString(),
      note: workloadItem.recent_activity_explanation
        || `Latest assigned JDT bug update verified from ${workloadItem.activity_source || 'the reported source'}; not personal activity.`,
    }
  }
  return {
    value: 'Unavailable',
    note: workloadItem?.recent_activity_explanation
      || 'No verified per-developer activity timestamp is available from the current workload source.',
  }
}

export function jdtWorkloadNotice(snapshot, requestError = '') {
  if (requestError) {
    return `Live workload request failed: ${requestError} Check Eclipse service availability and retry Refresh after the live REST API is restored. Counts remain unavailable, not zero.`
  }
  if (snapshot?.verification_status === 'unverified') {
    const reason = snapshot.items?.find(item => item?.explanation)?.explanation
      || 'The live Eclipse Bugzilla response could not be verified.'
    const htmlResponse = reason.match(/HTTP (\d+)(?: with | \()text\/html, not JSON/i)
    const displayReason = htmlResponse?.[1] === '200'
      ? `Eclipse Bugzilla is temporarily unavailable: the workload endpoint returned HTML instead of the expected JSON (HTTP ${htmlResponse[1]}, text/html).`
      : reason
    return `${displayReason} Counts remain unavailable, not zero. Check Eclipse service availability and retry Refresh after the live REST API is restored.`
  }
  if (snapshot?.verification_status === 'partial') {
    return 'Some roster identities or assignments could not be verified; affected developers remain Unavailable.'
  }
  if (snapshot?.verification_status === 'verified') {
    return 'Live Eclipse Bugzilla data was verified for this snapshot.'
  }
  return 'Loading current Eclipse Bugzilla workload data.'
}

export function githubWorkloadLimitation(developerCount = 79) {
  return `GitHub Issues is not used for workload yet: no verified Bugzilla-to-GitHub username mapping is configured for this JDT roster. All ${developerCount} unmapped developers remain Unavailable, not zero.`
}

export async function loadJdtRelatedReports(api, bug) {
  try {
    const response = await api('/jdt/related-bugs', {
      method: 'POST',
      body: JSON.stringify({
        title: bug?.title || '',
        description: bug?.description || '',
        component: bug?.component || '',
      }),
    })
    if (!Array.isArray(response?.related_bugs)) {
      throw new Error('Related-report response did not contain a report list.')
    }
    return { items: response.related_bugs, error: '' }
  } catch (error) {
    return {
      items: [],
      error: typeof error?.message === 'string'
        ? error.message
        : 'Related-report retrieval failed.',
    }
  }
}

export function RelatedHistoricalJdtReports({ items = [], loading = false, error = '' }) {
  const element = React.createElement
  let content

  if (error) {
    content = element(
      'p',
      { className: 'jdt-related-message', role: 'status' },
      `Related-report retrieval is unavailable: ${error}. Developer recommendations are unchanged.`,
    )
  } else if (loading) {
    content = element(
      'p',
      { className: 'jdt-related-message', role: 'status' },
      'Searching verified JDT history for related reports…',
    )
  } else if (!items.length) {
    content = element(
      'p',
      { className: 'jdt-related-message', role: 'status' },
      'No related historical reports were returned.',
    )
  } else {
    content = element(
      'div',
      { className: 'table-wrap' },
      element(
        'table',
        { className: 'data-table' },
        element(
          'thead',
          null,
          element(
            'tr',
            null,
            element('th', null, 'Bug ID'),
            element('th', null, 'Historical report'),
            element('th', null, 'SBERT cosine similarity'),
          ),
        ),
        element(
          'tbody',
          null,
          ...items.map((item, index) => {
            const score = Number(item.raw_cosine_similarity)
            return element(
              'tr',
              { key: `${item.bug_id}-${index}` },
              element('td', { className: 'mono' }, `#${item.bug_id ?? 'Unavailable'}`),
              element('td', null, item.title || 'Title unavailable'),
              element(
                'td',
                null,
                Number.isFinite(score) ? score.toFixed(3) : 'Unavailable',
              ),
            )
          }),
        ),
      ),
    )
  }

  return element(
    'section',
    { className: 'surface-card table-card similar-card jdt-related-reports' },
    element(
      'div',
      { className: 'table-toolbar' },
      element(
        'div',
        null,
        element('h2', null, 'Related Historical JDT Reports'),
        element('p', null, 'Retrieved from verified JDT history using SBERT.'),
      ),
    ),
    element(
      'p',
      { className: 'jdt-related-disclaimer' },
      'Cosine similarity indicates contextual relevance, not duplicate probability or developer suitability.',
    ),
    content,
  )
}
