const TITLES = {
  dashboard: 'Overview',
  'new-bug': 'New bug report',
  bugs: 'Bug history',
  'bug-detail': 'Bug details',
  developers: 'Developers',
  'developer-detail': 'Developer profile',
  'jdt-new-bug': 'JDT assignment',
  'jdt-results': 'JDT recommendations',
  'jdt-developer-detail': 'JDT profile',
  evaluation: 'Evaluation',
  'scoring-settings': 'Scoring settings',
  'developer-mappings': 'Developer mappings',
}

export function breadcrumbItems(page) {
  const title = TITLES[page] || 'Workspace'
  return page === 'bug-detail'
    ? [
        { label: 'DevMatch AI', page: 'dashboard' },
        { label: 'Bug history', page: 'bugs' },
        { label: title, current: true },
      ]
    : [
        { label: 'DevMatch AI', page: 'dashboard' },
        { label: title, current: true },
      ]
}
