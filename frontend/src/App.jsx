import { Fragment, useEffect, useMemo, useRef, useState } from 'react'
import {
  componentRecencyPresentation,
  githubWorkloadLimitation,
  jdtWorkloadNotice,
  loadJdtRelatedReports,
  recentActivityPresentation,
  RelatedHistoricalJdtReports,
} from './jdtEvidence.js'
import { generalRecencyUnavailableReason } from './generalEvidence.js'
import { recommendationRenderer } from './recommendationWorkflow.js'
import { accountDisplayName, accountInitials } from './accountDisplay.js'
import { breadcrumbItems } from './breadcrumbs.js'
import { visibleShortlist } from './developerSelection.js'
import { apiFetchOptions } from './apiRequest.js'
import { acceptButtonDisabled, assignmentIsClosed, assignmentPayload, canAcceptRecommendation, createAssignmentLock } from './assignmentWorkflow.js'
import { bugWorkflowForProduct, documentContentType, generalDocumentReviewReady, jdtComponentCanSubmit, jdtRecommendationRequest } from './documentUpload.js'
import {
  Activity, AlertCircle, ArrowDown, ArrowUp, ArrowUpRight, BarChart3,
  Bug, Check, ChevronDown, ChevronLeft, ChevronRight, FileText, FileUp,
  Clock3, Code2, Database, FileClock, LogOut,
  GitBranch, Layers3, Loader2, Menu, Moon, Search, ShieldCheck,
  Sparkles, Sun, Target, Users, X,
} from 'lucide-react'

const api = async (path, options = {}) => {
  const requestPath = path === '/feedback' ? path : `/api${path}`
  const response = await fetch(requestPath, apiFetchOptions(options))
  let body = {}
  try { body = await response.json() } catch {
    if (!response.ok) body = { detail: `Request failed (${response.status})` }
  }
  if (!response.ok) {
    const detail = Array.isArray(body.detail)
      ? body.detail.map(item => item.msg || 'Invalid request').join(' ')
      : body.detail
    const method = options.method || 'GET'
    const error = new Error(`${method} ${requestPath} failed (${response.status}): ${detail || 'Request failed'}`)
    error.status = response.status
    throw error
  }
  return body
}

const uploadBugDocument = async (file, workflow) => {
  const contentType = documentContentType(file)
  return api(`/metadata/analyze-document?workflow=${workflow}`, {
    method: 'POST',
    headers: { 'Content-Type': contentType, 'X-Upload-Filename': encodeURIComponent(file.name) },
    body: file,
  })
}

const unavailableWorkloadSnapshot = async (error, existingItems = []) => {
  let developerIds = existingItems.map(item => item.developer_id)
  if (!developerIds.length) {
    try {
      const roster = await api('/jdt/developers')
      developerIds = (roster.items || []).map(item => item.developer_id)
    } catch {
      developerIds = []
    }
  }
  const explanation = `Live workload could not be verified: ${readableError(error)}`
  return {
    error: readableError(error),
    snapshot: {
      verification_status: 'unverified',
      last_checked_at: null,
      last_updated: null,
      items: developerIds.map(developer_id => ({
        developer_id,
        open_bug_count: null,
        status: 'Unavailable',
        explanation,
        last_updated: null,
      })),
    },
  }
}

function routeFromPath(pathname) {
  const bugMatch = pathname.match(/^\/bugs\/(\d+)\/?$/)
  if (bugMatch) return { page: 'bug-detail', id: Number(bugMatch[1]) }
  if (pathname === '/evaluation' || pathname === '/evaluation/') return { page: 'evaluation', id: null }
  if (pathname === '/settings/scoring' || pathname === '/settings/scoring/') return { page: 'scoring-settings', id: null }
  if (pathname === '/admin/developer-mappings' || pathname === '/admin/developer-mappings/') return { page: 'developer-mappings', id: null }
  if (pathname === '/login' || pathname === '/login/') return { page: 'login', id: null }
  return { page: 'dashboard', id: null }
}

const JDT_COMPONENTS = ['APT', 'Core', 'Debug', 'Doc', 'Text', 'UI']
const JDT_SEVERITIES = ['blocker', 'critical', 'enhancement', 'major', 'minor', 'normal', 'trivial']
const JDT_PRIORITIES = ['P1', 'P2', 'P3', 'P4', 'P5']

function App() {
  const initialRoute = routeFromPath(window.location.pathname)
  const [page, setPage] = useState(initialRoute.page)
  const [selectedId, setSelectedId] = useState(initialRoute.id)
  const [data, setData] = useState(null)
  const [recentBugs, setRecentBugs] = useState([])
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const [sort, setSort] = useState({ key: 'created_at', direction: 'desc' })
  const [searchText, setSearchText] = useState('')
  const [developerComponent, setDeveloperComponent] = useState('all')
  const [developerRoster, setDeveloperRoster] = useState('all')
  const [bugFilters, setBugFilters] = useState({ component: 'all', from: '', to: '' })
  const [bugPage, setBugPage] = useState(0)
  const [jdtResult, setJdtResult] = useState(null)
  const [jdtProfile, setJdtProfile] = useState(null)
  const [jdtLoading, setJdtLoading] = useState(false)
  const [jdtError, setJdtError] = useState('')
  const [jdtDraft, setJdtDraft] = useState(null)
  const jdtRequestLock = useRef(false)
  const jdtSubmissionKey = useRef(null)
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false)
  const [mobileNavOpen, setMobileNavOpen] = useState(false)
  const [apiStatus, setApiStatus] = useState('checking')
  const [currentUser, setCurrentUser] = useState(null)
  const [unresolvedBugCount, setUnresolvedBugCount] = useState(null)
  const [authRequired, setAuthRequired] = useState(false)
  const [theme, setTheme] = useState(() => {
    try {
      return localStorage.getItem('devmatch-theme') === 'light' ? 'light' : 'dark'
    } catch {
      return 'dark'
    }
  })

  useEffect(() => {
    document.documentElement.dataset.theme = theme
    try { localStorage.setItem('devmatch-theme', theme) } catch {}
  }, [theme])

  useEffect(() => {
    let active = true
    let timerId
    let checking = false
    const checkApi = async () => {
      if (checking) return
      checking = true
      try {
        const overview = await api('/overview')
        if (active) {
          setApiStatus('connected')
          setUnresolvedBugCount(Number.isInteger(overview.unresolved_bugs) ? overview.unresolved_bugs : null)
          setAuthRequired(false)
        }
      } catch (error) {
        if (active) {
          if (error?.status === 401) {
            setApiStatus('signin-required')
            setAuthRequired(true)
          } else {
            setApiStatus('unreachable')
            setUnresolvedBugCount(null)
          }
        }
      } finally {
        checking = false
      }
    }
    const stopTimer = () => {
      if (timerId !== undefined) {
        window.clearInterval(timerId)
        timerId = undefined
      }
    }
    const startTimer = () => {
      if (document.visibilityState === 'hidden' || timerId !== undefined) return
      void checkApi()
      timerId = window.setInterval(() => { void checkApi() }, 30_000)
    }
    const handleVisibilityChange = () => {
      if (document.visibilityState === 'hidden') stopTimer()
      else startTimer()
    }
    startTimer()
    document.addEventListener('visibilitychange', handleVisibilityChange)
    return () => {
      active = false
      stopTimer()
      document.removeEventListener('visibilitychange', handleVisibilityChange)
    }
  }, [])

  useEffect(() => {
    let active = true
    api('/auth/me').then(user => {
      if (active) setCurrentUser(user)
    }).catch(error => {
      if (!active) return
      if (error?.status === 401) {
        setApiStatus('signin-required')
        setAuthRequired(true)
      }
    })
    return () => { active = false }
  }, [])

  const loadPage = async (nextPage = page, id = selectedId) => {
    setLoading(true)
    setError('')
    setData(null)
    if (nextPage === 'dashboard') setRecentBugs([])
    try {
      if (nextPage === 'dashboard') {
        const overview = await api('/overview')
        setData(overview)
        setRecentBugs(overview.recent_reports || [])
        return
      }
      if (nextPage === 'bugs') {
        const pageOffset = Math.floor(bugPage / 50) * 50
        const firstPage = await api(`/bugs?limit=50&offset=${pageOffset}`)
        setData({ ...firstPage, pageOffset })
        return
      }
      if (nextPage === 'developers') {
        const [applicationResult, jdtResult] = await Promise.allSettled([
          api('/developers'),
          api('/jdt/developers'),
        ])
        const application = applicationResult.status === 'fulfilled' ? applicationResult.value : null
        const jdt = jdtResult.status === 'fulfilled' ? jdtResult.value : null
        const appItems = application?.items || []
        const profileResults = await Promise.allSettled(appItems.map(item => api('/developers/' + encodeURIComponent(item.developer_id))))
        const appProfiles = appItems.map((item, index) => ({
          ...item,
          component_stats: profileResults[index]?.status === 'fulfilled' ? profileResults[index].value.component_stats || [] : [],
          source: 'application',
        }))
        const rosterErrors = []
        if (!application) rosterErrors.push(`Application directory: ${readableError(applicationResult.reason)}`)
        if (!jdt) rosterErrors.push(`JDT directory: ${readableError(jdtResult.reason)}`)
        setData({ application: appProfiles, jdt: jdt?.items || [], jdtCount: jdt?.count ?? jdt?.items?.length ?? null, rosterErrors })
        return
      }
      if (nextPage === 'evaluation') {
        try {
          setData(await api('/evaluation/latest'))
        } catch (evaluationError) {
          if (evaluationError?.status === 404) setData({ no_results: true })
          else throw evaluationError
        }
        return
      }
      if (nextPage === 'scoring-settings') {
        setData(await api('/config/scoring'))
        return
      }
      if (nextPage === 'developer-mappings') {
        setData(await api('/admin/developer-mappings'))
        return
      }
      const path = nextPage === 'bug-detail' ? `/recommendations/${id}`
        : nextPage === 'developer-detail' ? `/developers/${encodeURIComponent(id)}` : null
      if (path) setData(await api(path))
    } catch (e) {
      if (e?.status === 401) {
        setApiStatus('signin-required')
        setAuthRequired(true)
      }
      const message = nextPage === 'dashboard' && !e?.status
        ? 'Could not connect to the Overview API. Check that the backend is running, then retry.'
        : e?.status ? `Request failed with status ${e.status}: ${readableError(e)}` : readableError(e)
      setError(message)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    if (page !== 'new-bug' && !page.startsWith('jdt-')) loadPage(page, selectedId)
  }, [page, selectedId, bugPage])

  useEffect(() => {
    const syncRoute = () => {
      const route = routeFromPath(window.location.pathname)
      setPage(route.page)
      setSelectedId(route.id)
      setError('')
    }
    window.addEventListener('popstate', syncRoute)
    return () => window.removeEventListener('popstate', syncRoute)
  }, [])

  useEffect(() => {
    let cancelled = false
    const loadJdtResource = async () => {
      if (page !== 'jdt-developer-detail') return
      setJdtLoading(true)
      setJdtError('')
      setJdtProfile(null)
      try {
        const result = await api('/jdt/developers/' + encodeURIComponent(selectedId || ''))
        if (!cancelled) setJdtProfile(result.developer)
      } catch (e) {
        if (!cancelled) {
          if (e?.status === 401) {
            setApiStatus('signin-required')
            setAuthRequired(true)
          }
          setJdtError(readableError(e))
        }
      } finally {
        if (!cancelled) setJdtLoading(false)
      }
    }
    loadJdtResource()
    return () => { cancelled = true }
  }, [page, selectedId])

  useEffect(() => {
    const closeOnEscape = event => {
      if (event.key === 'Escape') setMobileNavOpen(false)
    }
    window.addEventListener('keydown', closeOnEscape)
    return () => window.removeEventListener('keydown', closeOnEscape)
  }, [])

  const navigate = (next, id = null) => {
    if (next === 'bug-detail' && id != null) {
      window.history.pushState({ page: next, id }, '', `/bugs/${encodeURIComponent(id)}`)
    } else if (next === 'evaluation') {
      window.history.pushState({ page: next, id: null }, '', '/evaluation')
    } else if (next === 'scoring-settings') {
      window.history.pushState({ page: next, id: null }, '', '/settings/scoring')
    } else if (next === 'developer-mappings') {
      window.history.pushState({ page: next, id: null }, '', '/admin/developer-mappings')
    } else if (window.location.pathname.match(/^\/bugs\/\d+\/?$/)) {
      window.history.pushState({}, '', '/')
    }
    setSelectedId(id)
    setPage(next)
    setSearchText('')
    if (next === 'bugs') setBugPage(0)
    setMobileNavOpen(false)
    if (next !== 'jdt-developer-detail') setJdtLoading(false)
    if (next.startsWith('jdt-')) setJdtError('')
  }

  const saveDeveloperMapping = async mapping => {
    await api('/admin/developer-mappings', { method: 'POST', body: JSON.stringify(mapping) })
    setData(await api('/admin/developer-mappings'))
  }

  const grantAccountAdministrator = async userId => {
    await api(`/admin/accounts/${encodeURIComponent(userId)}/administrator`, { method: 'POST' })
    setData(await api('/admin/developer-mappings'))
  }

  const submit = async event => {
    event.preventDefault()
    setLoading(true)
    setError('')
    const form = new FormData(event.currentTarget)
    const bug = Object.fromEntries(form.entries())
    const topK = Number(bug.top_k || 5)
    delete bug.top_k
    for (const field of ['product', 'component', 'severity', 'priority']) {
      if (!String(bug[field] || '').trim()) bug[field] = 'unknown'
    }
    try {
      const result = await api(`/bugs?top_k=${encodeURIComponent(topK)}`, { method: 'POST', body: JSON.stringify(bug) })
      window.history.pushState({ page: 'bug-detail', id: result.bug.bug_id }, '', `/bugs/${encodeURIComponent(result.bug.bug_id)}`)
      setData(result)
      setSelectedId(result.bug.bug_id)
      setPage('bug-detail')
    } catch (e) {
      if (e?.status === 401) {
        setApiStatus('signin-required')
        setAuthRequired(true)
      }
      setError(readableError(e))
    } finally {
      setLoading(false)
    }
  }

  const recommendJdt = async (bug, topK = 5) => {
    if (jdtRequestLock.current) return
    jdtRequestLock.current = true
    setJdtLoading(true)
    setJdtError('')
    const request = jdtRecommendationRequest(bug, topK)
    const signature = `${request.path}\n${JSON.stringify(request.body)}`
    if (!jdtSubmissionKey.current || jdtSubmissionKey.current.signature !== signature) {
      const key = globalThis.crypto?.randomUUID?.() || `jdt-${Date.now()}-${Math.random().toString(36).slice(2)}`
      jdtSubmissionKey.current = { signature, key }
    }
    try {
      const result = await api(request.path, {
        method: 'POST',
        headers: { 'Idempotency-Key': jdtSubmissionKey.current.key },
        body: JSON.stringify(request.body),
      })
      const bugId = result?.bug?.bug_id
      if (!bugId) throw new Error('The JDT service did not return a saved bug report ID.')
      // Reload the persisted recommendation rows so assignment controls use their
      // server-issued recommendation IDs and the saved assignment state.
      const savedResult = await api(`/recommendations/${encodeURIComponent(bugId)}`)
      jdtSubmissionKey.current = null
      window.history.pushState({ page: 'bug-detail', id: bugId }, '', `/bugs/${encodeURIComponent(bugId)}`)
      setJdtResult({ ...result, ...savedResult })
      setData(savedResult)
      setSelectedId(bugId)
      setPage('bug-detail')
    } catch (e) {
      if (e?.status === 401) {
        setApiStatus('signin-required')
        setAuthRequired(true)
      }
      setJdtError(readableError(e))
    } finally {
      jdtRequestLock.current = false
      setJdtLoading(false)
    }
  }

  const submitJdt = event => {
    event.preventDefault()
    const form = new FormData(event.currentTarget)
    return recommendJdt({
      component: String(form.get('component') || ''),
      title: String(form.get('title') || '').trim(),
      description: String(form.get('description') || '').trim(),
      severity: String(form.get('severity') || ''),
      priority: String(form.get('priority') || ''),
    }, Number(form.get('top_k') || 5))
  }

  const currentTitle = pageTitle(page)
  const bugDetailRenderer = recommendationRenderer(data)
  const currentUserName = accountDisplayName(currentUser)
  const currentUserInitials = accountInitials(currentUser)
  const currentUserSecondary = currentUser?.email || ''
  const apiStatusText = apiStatus === 'connected' ? 'API connected'
    : apiStatus === 'unreachable' ? 'API unreachable'
      : apiStatus === 'signin-required' ? 'Sign in required' : 'Checking...'

  if (page === 'login' || authRequired) return <LoginPage/>

  return <div className={`app-shell theme-${theme}${sidebarCollapsed ? ' sidebar-collapsed' : ''}`}>
    <a className="skip-link" href="#main-content">Skip to content</a>
    {mobileNavOpen && <button className="mobile-scrim" aria-label="Close navigation" onClick={() => setMobileNavOpen(false)} />}
    <aside className={`sidebar${mobileNavOpen ? ' mobile-open' : ''}`} aria-label="Main navigation">
      <div className="brand-row">
        <a className="brand" href="#dashboard" onClick={event => { event.preventDefault(); navigate('dashboard') }} aria-label="DevMatch AI home">
          <img className="brand-mark" src="/devmatch-ai-mark.svg" alt=""/>
          <span className="brand-copy"><b>DevMatch AI</b><small>Right bug. Right developer.</small></span>
        </a>
        <button className="icon-button sidebar-collapse" onClick={() => setSidebarCollapsed(value => !value)} aria-label={sidebarCollapsed ? 'Expand sidebar' : 'Collapse sidebar'} aria-expanded={!sidebarCollapsed} title={sidebarCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}>
          {sidebarCollapsed ? <ChevronRight size={17}/> : <ChevronLeft size={17}/>}
        </button>
        <button className="icon-button mobile-close" onClick={() => setMobileNavOpen(value => !value)} aria-label={mobileNavOpen ? 'Collapse sidebar' : 'Expand sidebar'} aria-expanded={mobileNavOpen}>
          {mobileNavOpen ? <ChevronLeft size={17}/> : <Menu size={17}/>}
        </button>
      </div>

      <nav className="nav-groups">
        <NavGroup label="WORKSPACE">
          <NavItem active={page === 'dashboard'} icon={<BarChart3/>} label="Overview" onClick={() => navigate('dashboard')}/>
          <NavItem active={page === 'new-bug'} icon={<Bug/>} label="New bug report" onClick={() => navigate('new-bug')}/>
          <NavItem active={page === 'bugs' || page === 'bug-detail'} icon={<FileClock/>} label="Bug history" count={unresolvedBugCount} onClick={() => navigate('bugs')}/>
          <NavItem active={page === 'developers' || page === 'developer-detail' || page === 'jdt-developer-detail'} icon={<Users/>} label="Developers" onClick={() => { setDeveloperRoster('all'); navigate('developers') }}/>
          <NavItem active={page === 'evaluation'} icon={<Activity/>} label="Evaluation" onClick={() => navigate('evaluation')}/>
          <NavItem active={page === 'scoring-settings'} icon={<Layers3/>} label="Scoring settings" onClick={() => navigate('scoring-settings')}/>
          {currentUser?.is_admin && <NavItem active={page === 'developer-mappings'} icon={<Users/>} label="Developer mappings" onClick={() => navigate('developer-mappings')}/>}
        </NavGroup>
        <NavGroup label="JDT MODEL" caption="Eclipse JDT ranking">
          <NavItem active={page === 'jdt-new-bug' || page === 'jdt-results'} icon={<Code2/>} label="JDT assignment" onClick={() => navigate('jdt-new-bug')}/>
          <NavItem active={page === 'developers' && developerRoster === 'jdt' || page === 'jdt-developer-detail'} icon={<GitBranch/>} label="JDT developers" onClick={() => { setDeveloperRoster('jdt'); navigate('developers') }}/>
        </NavGroup>
      </nav>

      <div className="sidebar-bottom">
        <div className="workspace-status"><span className="status-dot"/><span className="sidebar-copy">Local workspace</span></div>
        <div className={`api-status api-status-${apiStatus}`} role="status" aria-live="polite" aria-label={apiStatusText} title={apiStatusText}>
          <span className="api-status-dot" aria-hidden="true"/>
          <span className="api-status-label">{apiStatusText}</span>
        </div>
        <form className="sidebar-signout" action="/logout" method="post">
          <button type="submit" className="nav-item signout-button" title="Sign out" aria-label="Sign out">
            <span className="nav-icon"><LogOut/></span><span className="nav-text">Sign out</span>
          </button>
        </form>
        <div className="profile-card">
          <span className="profile-avatar" aria-hidden="true">{currentUserInitials}</span>
          <span className="profile-copy"><b title={currentUserName}>{currentUserName}</b>{currentUserSecondary && <small title={currentUserSecondary}>{currentUserSecondary}</small>}</span>
        </div>
      </div>
    </aside>

    <main className="main-area" id="main-content">
      <header className="topbar">
        <div className="topbar-start">
          <button className="icon-button mobile-menu" onClick={() => setMobileNavOpen(value => !value)} aria-label={mobileNavOpen ? 'Collapse navigation' : 'Expand navigation'}>
            {mobileNavOpen ? <X size={19}/> : <Menu size={20}/>}
          </button>
          <nav className="breadcrumb" aria-label="Breadcrumb">
            {breadcrumbItems(page).map((item, index) => <Fragment key={`${item.page || item.label}-${index}`}>
              {index > 0 && <ChevronRight size={14} aria-hidden="true"/>}
              {item.current
                ? <b aria-current="page">{item.label}</b>
                : <button type="button" className="breadcrumb-link" onClick={() => navigate(item.page)}>{item.label}</button>}
            </Fragment>)}
          </nav>
        </div>
        <div className="topbar-actions">
          <button className="theme-toggle" type="button" onClick={() => setTheme(value => value === 'dark' ? 'light' : 'dark')} aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`} title={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}>
            {theme === 'dark' ? <Sun size={16}/> : <Moon size={16}/>}
          </button>
          <span className="environment-chip"><span className="status-dot"/>Local workspace</span>
          <span className="topbar-divider"/>
          <span className="topbar-user" aria-label={currentUserName ? `Signed in as ${currentUserName}` : 'Account profile'}>
            <span className="profile-avatar profile-avatar-small" aria-hidden="true">{currentUserInitials}</span>
            <span className="topbar-user-copy"><b title={currentUserName}>{currentUserName}</b>{currentUserSecondary && <small title={currentUserSecondary}>{currentUserSecondary}</small>}</span>
          </span>
        </div>
      </header>

      <div className="content">
        {!page.startsWith('jdt-') && error && <AlertMessage text={error} onRetry={() => loadPage(page, selectedId)}/>}
        {loading && <div className="loading-line" role="status"><span/>Loading workspace data...</div>}
        {page === 'dashboard' && <Dashboard data={data} recentBugs={recentBugs} navigate={navigate} loading={loading}/>}
        {page === 'new-bug' && <LegacyBugSubmission onSubmit={submit} loading={loading} jdtLoading={jdtLoading} jdtError={jdtError} onRecommendJdt={recommendJdt} onUseJdt={draft => { setJdtDraft(draft); navigate('jdt-new-bug') }}/>}
        {page === 'bugs' && <BugHistory data={data} sort={sort} setSort={setSort} searchText={searchText} setSearchText={setSearchText} filters={bugFilters} setFilters={setBugFilters} page={bugPage} setPage={setBugPage} navigate={navigate} loading={loading}/>}
        {page === 'evaluation' && <EvaluationPage data={data} loading={loading}/>}
        {page === 'scoring-settings' && <ScoringSettingsPage data={data} loading={loading}/>}
        {page === 'developer-mappings' && <DeveloperMappingsPage data={data} loading={loading} onSave={saveDeveloperMapping} onGrantAdministrator={grantAccountAdministrator}/>}
        {page === 'bug-detail' && loading && !data ? <DetailSkeleton/>
          : page === 'bug-detail' && bugDetailRenderer === 'jdt'
            ? <JdtResults currentUser={currentUser} data={{ ...data,
            candidate_count: data.recommendations?.[0]?.candidate_count || data.recommendations?.length || 0,
            prediction_timestamp: data.recommendations?.[0]?.prediction_timestamp || data.bug.created_at,
          }} onNew={() => navigate('jdt-new-bug')} onAssignmentStateChange={assignmentState => setData(current => current ? ({
            ...current,
            bug: { ...current.bug, status: 'CLOSED', assignee: assignmentState.assignee, assignee_name: assignmentState.assignee_name },
            assignment_state: assignmentState,
          }) : current)}/>
          : page === 'bug-detail' && bugDetailRenderer === 'general'
            ? <RecommendationDetail data={data} currentUser={currentUser}/>
            : page === 'bug-detail' && <UnknownLegacyRecommendationDetail data={data}/>}
        {page === 'developers' && <DevelopersDirectory data={data} searchText={searchText} setSearchText={setSearchText} component={developerComponent} setComponent={setDeveloperComponent} roster={developerRoster} setRoster={setDeveloperRoster} navigate={navigate} loading={loading}/>}
        {page === 'developer-detail' && (loading && !data ? <DetailSkeleton/> : <LegacyDeveloperProfile data={data}/>)}
        {page.startsWith('jdt-') && jdtError && <AlertMessage text={jdtError}/>}
        {page === 'jdt-new-bug' && <JdtBugSubmission onSubmit={submitJdt} loading={jdtLoading} initialDraft={jdtDraft}/>}
        {page === 'jdt-results' && <JdtResults data={jdtResult} onNew={() => navigate('jdt-new-bug')}/>}
        {page === 'jdt-developer-detail' && <JdtDeveloperProfile profile={jdtProfile} loading={jdtLoading}/>}
      </div>
      <footer className="app-footer"><span><b>DevMatch AI</b><span className="footer-separator"> / </span>Right Bug. Right Developer. Smarter Assignment.</span><span>Intelligent, Explainable and Recency-Aware Bug Assignment System</span></footer>
    </main>
  </div>
}

function LoginPage() {
  useEffect(() => {
    const pathname = window.location.pathname
    const isAuthRoute = pathname.startsWith('/login') || pathname.startsWith('/logout') || pathname.startsWith('/auth/')
    const next = isAuthRoute ? '/' : (pathname + window.location.search || '/')
    window.location.replace(`/login?next=${encodeURIComponent(next)}`)
  }, [])
  return <main className="login-page"><p role="status">Opening secure sign-in… <a href="/login">Continue</a></p></main>
}

function DeveloperMappingsPage({ data, loading, onSave, onGrantAdministrator }) {
  const [selectedDevelopers, setSelectedDevelopers] = useState({})
  const [savingUser, setSavingUser] = useState(null)
  const [grantingUser, setGrantingUser] = useState(null)
  const [notice, setNotice] = useState('')
  const [error, setError] = useState('')
  useEffect(() => setSelectedDevelopers({}), [data])
  if (loading && !data) return <DetailSkeleton/>
  if (!data) return <EmptyState icon={<Users/>} title="Developer mappings unavailable" text="The administrator mapping API did not return account data."/>
  const mappingByUser = new Map((data.items || []).map(item => [Number(item.user_id), item]))
  const developerById = new Map((data.developers || []).map(item => [item.developer_id, item]))
  const mappedByDeveloper = new Map((data.items || []).map(item => [item.developer_id, Number(item.user_id)]))
  const saveMapping = async (event, account) => {
    event.preventDefault()
    const developerId = selectedDevelopers[account.user_id] || ''
    if (!developerId) return
    const current = mappingByUser.get(Number(account.user_id))
    if (current?.developer_id === developerId) return
    if (current && !window.confirm(`Change ${account.email}'s mapping from ${current.developer_id} to ${developerId}?`)) return
    setSavingUser(account.user_id)
    setError('')
    setNotice('')
    try {
      await onSave({ user_id: Number(account.user_id), developer_id: developerId })
      setNotice(`Mapping saved for ${account.name} (${account.email}).`)
    } catch (requestError) {
      setError(readableError(requestError))
    } finally {
      setSavingUser(null)
    }
  }
  const grantAdministrator = async account => {
    if (!account.is_verified || account.is_admin) return
    if (!window.confirm(`Grant administrator privileges to ${account.name} (${account.email})?`)) return
    setGrantingUser(account.user_id)
    setError('')
    setNotice('')
    try {
      await onGrantAdministrator(Number(account.user_id))
      setNotice(`Administrator privileges granted to ${account.name} (${account.email}).`)
    } catch (requestError) {
      setError(readableError(requestError))
    } finally {
      setGrantingUser(null)
    }
  }
  return <>
    <PageHeader eyebrow="ADMINISTRATION" title="Developer account mappings" text="Explicitly link authenticated accounts to existing General or verified JDT developer IDs. Names and email addresses are never used to infer a mapping." icon={Users}/>
    <section className="surface-card admin-mapping-card">
      <div className="admin-mapping-intro"><b>Mapping status</b><span>Each account and developer ID can appear in only one mapping. A mapping cannot be changed while its developer has an active task.</span></div>
      {notice && <p className="selection-confirmed" role="status">{notice}</p>}
      {error && <p className="feedback-error" role="alert">Mapping could not be saved: {error}</p>}
      {(data.accounts || []).length === 0
        ? <EmptyState icon={<Users/>} title="No authenticated accounts" text="There are no accounts available to map."/>
        : <div className="admin-mapping-list">{data.accounts.map(account => {
          const current = mappingByUser.get(Number(account.user_id))
          const selected = selectedDevelopers[account.user_id] ?? current?.developer_id ?? ''
          return <form className="admin-mapping-row" key={account.user_id} onSubmit={event => saveMapping(event, account)}>
            <div className="admin-account-identity"><b>{account.name}</b><span>{account.email}</span><small>{account.is_admin ? 'Administrator account' : 'Developer account'} · {account.is_verified ? 'Verified' : 'Unverified'}</small>
              {!account.is_admin && <button className="button button-secondary admin-grant-button" type="button" disabled={!account.is_verified || grantingUser === account.user_id} onClick={() => grantAdministrator(account)}>{grantingUser === account.user_id ? 'Granting…' : account.is_verified ? 'Grant administrator' : 'Verify account first'}</button>}
            </div>
            <div className="admin-current-mapping"><span>Current mapping</span><b>{current ? `${current.name} (${current.developer_id})` : 'Not mapped'}</b><small>{current ? 'Explicitly assigned by an administrator' : 'This account cannot accept a recommendation yet'}</small></div>
            <label className="admin-developer-select"><span>{current ? 'Choose replacement developer' : 'Choose developer'}</span><select value={selected} onChange={event => { setSelectedDevelopers(values => ({ ...values, [account.user_id]: event.target.value })); setNotice(''); setError('') }}>
              <option value="">Select a developer ID</option>
              {(data.developers || []).map(developer => {
                const ownerUserId = mappedByDeveloper.get(developer.developer_id)
                const unavailable = ownerUserId != null && ownerUserId !== Number(account.user_id)
                return <option key={`${developer.source}-${developer.developer_id}`} value={developer.developer_id} disabled={unavailable}>
                  {developer.name || developer.developer_id} · {developer.developer_id}{developer.source === 'verified_jdt' ? ' · Verified JDT' : ''}{unavailable ? ' · Already mapped' : ''}
                </option>
              })}
            </select></label>
            <button className="button button-primary" type="submit" disabled={!selected || selected === current?.developer_id || savingUser === account.user_id}>
              {savingUser === account.user_id ? 'Saving…' : current ? 'Change mapping' : 'Create mapping'}
            </button>
          </form>
        })}</div>}
      <small className="field-help">This page displays account names, emails, verification and administrator status only. Passwords, hashes, tokens, and session data are never returned.</small>
    </section>
  </>
}

function EvaluationPage({ data, loading }) {
  if (loading && !data) return <DetailSkeleton/>
  if (data?.no_results) return <>
    <PageHeader eyebrow="OFFLINE EVALUATION" title="Evaluation" text="Chronological 80/20 ranking comparison." icon={Activity}/>
    <EmptyState icon={<Activity/>} title="No evaluation has been saved yet" text="No evaluation has been saved yet. Run scripts/evaluate.py with --json-output to create one."/>
  </>
  if (!data) return <EmptyState icon={<Activity/>} title="Evaluation unavailable" text="The evaluation API did not return a result."/>

  const rows = [
    ['Top-1', 'top1'],
    ['Top-3', 'top3'],
    ['Top-5', 'top5'],
    ['MRR', 'mrr'],
    ['Precision@1', 'precision@1'],
    ['Precision@3', 'precision@3'],
    ['Precision@5', 'precision@5'],
    ['Recall@1', 'recall@1'],
    ['Recall@3', 'recall@3'],
    ['Recall@5', 'recall@5'],
    ['NDCG@1', 'ndcg@1'],
    ['NDCG@3', 'ndcg@3'],
    ['NDCG@5', 'ndcg@5'],
  ]
  const formatMetric = ([, key]) => key === 'mrr'
    ? (value => Number(value).toFixed(4))
    : (value => Number(value).toFixed(2))
  return <>
    <PageHeader eyebrow="OFFLINE EVALUATION" title="Evaluation" text="Chronological 80/20 split · Test set: 20% of timestamped resolved bugs." icon={Activity}/>
    <div className="evaluation-summary">
      <span><b>Split</b> Chronological 80/20</span>
      <span><b>Test set size</b> {formatNumber(data.test_bugs)}</span>
      <span><b>Training history</b> {formatNumber(data.train_bugs)}</span>
      <span><b>Last updated</b> {formatDateTime(data.last_updated)}</span>
    </div>
    <section className="surface-card table-card">
      <div className="table-toolbar"><div><h2>Ranking comparison</h2><p>Saved metrics from the latest evaluation JSON</p></div></div>
      <div className="table-wrap"><table className="data-table evaluation-table">
        <thead><tr><th>Metric</th><th>Configured scoring</th><th>Frequency baseline</th></tr></thead>
        <tbody>{rows.map(([label, key]) => {
          const configured = data.configured_scoring?.[key]
          const baseline = data.frequency_baseline?.[key]
          const formatter = formatMetric([null, key])
          return <tr key={key}><td><b>{label}</b></td><td>{configured == null ? 'Unavailable' : formatter(configured)}</td><td>{baseline == null ? 'Unavailable' : formatter(baseline)}</td></tr>
        })}</tbody>
      </table></div>
    </section>
    <div className="info-banner"><Activity size={18}/><span>Historical workload is unknown in the offline evaluation, so the workload term is not measured here.</span></div>
  </>
}

function ScoringSettingsPage({ data, loading }) {
  if (loading && !data) return <DetailSkeleton/>
  if (!data) return <EmptyState icon={<Layers3/>} title="Scoring settings unavailable" text="The scoring configuration API did not return values."/>
  const weightRows = [
    ['Weights', data.weights, 'Weights used by the general ranking profile.'],
    ['Hybrid weights', data.hybrid_weights, 'Weights used for hybrid semantic ranking.'],
  ]
  const rows = [
    ['Recency half-life', data.recency_half_life_days, 'A contribution loses half its weight after this many days.'],
    ['Cold-start threshold', data.cold_start_history_threshold, 'Resolved-history count at or below which the developer is considered cold-start.'],
    ['Duplicate cosine threshold', data.duplicate_cosine_threshold, 'Minimum cosine similarity used for duplicate-bug detection.'],
  ]
  return <>
    <PageHeader eyebrow="CONFIGURATION" title="Scoring settings" text="Current read-only values loaded from config.yaml." icon={Layers3}/>
    <div className="info-banner"><ShieldCheck size={18}/><span><b>Read-only.</b> Change values in config.yaml and restart the service.</span></div>
    <section className="surface-card settings-card">
      {weightRows.map(([label, values, explanation]) => <div className="settings-row" key={label}>
        <div><h2>{label}</h2><p>{explanation}</p></div>
        <div className="settings-values">{Object.entries(values || {}).map(([name, value]) => <span key={name}><b>{humanize(name)}</b>{Number(value).toFixed(2)}</span>)}</div>
      </div>)}
      {rows.map(([label, value, explanation]) => <div className="settings-row" key={label}>
        <div><h2>{label}</h2><p>{explanation}</p></div>
        <strong>{typeof value === 'number' ? value : 'Unavailable'}</strong>
      </div>)}
    </section>
  </>
}

function NavGroup({ label, caption, children }) {
  return <div className="nav-group"><div className="nav-label">{label}</div>{caption && <div className="nav-caption">{caption}</div>}{children}</div>
}

function NavItem({ active, icon, label, count, onClick }) {
  const accessibleLabel = count == null ? label : `${label} (${formatNumber(count)})`
  return <button className={`nav-item${active ? ' active' : ''}`} onClick={onClick} title={accessibleLabel} aria-label={accessibleLabel} aria-current={active ? 'page' : undefined}>
    <span className="nav-icon">{icon}</span><span className="nav-text">{label}{count != null && <span className="nav-count"> ({formatNumber(count)})</span>}</span>{active && <span className="nav-active-mark"/>}
  </button>
}

function PageHeader({ eyebrow, title, text, action, icon: Icon }) {
  return <div className="page-header">
    <div className="page-heading">
      {eyebrow && <div className="eyebrow">{eyebrow}</div>}
      <h1>{Icon && <span className="page-title-icon"><Icon size={22}/></span>}{title}</h1>
      {text && <p>{text}</p>}
    </div>
    {action && <div className="page-actions">{action}</div>}
  </div>
}

function Dashboard({ data, recentBugs, navigate, loading }) {
  const statuses = data?.status_breakdown || {}
  const totalStatus = Object.values(statuses).reduce((sum, value) => sum + Number(value || 0), 0)
  const recentGroups = useMemo(() => {
    const groups = new Map()
    for (const bug of recentBugs) {
      const key = `${String(bug.title || '').trim().replace(/\s+/g, ' ').toLocaleLowerCase()}\u0000${String(bug.component || '').trim().toLocaleLowerCase()}`
      if (!groups.has(key)) groups.set(key, [])
      groups.get(key).push(bug)
    }
    return [...groups.values()]
  }, [recentBugs])
  const statusColors = { recommended: 'var(--green)', low_confidence: 'var(--amber)', manual_review: 'var(--red)' }
  return <>
    <section className="dashboard-hero">
      <div className="dashboard-hero-copy">
        <span className="hero-kicker"><Sparkles size={14}/> Developer intelligence command center</span>
        <h1>Your Developer Intelligence Hub</h1>
        <p>Discover the right expertise for every bug with intelligent, explainable recommendations.</p>
        <div className="hero-actions">
          <button className="button button-primary" onClick={() => navigate('new-bug')}><Bug size={16}/> Analyze New Bug</button>
          <button className="button button-secondary" onClick={() => navigate('developers')}><Users size={16}/> Explore Developers</button>
        </div>
      </div>
      <div className="hero-network" aria-hidden="true">
        <svg viewBox="0 0 360 220" fill="none">
          <path d="M38 152C92 92 132 168 178 112C224 56 278 86 322 34" stroke="currentColor" strokeWidth="1.5" strokeDasharray="5 7"/>
          <path d="M46 48C112 96 156 56 210 128C264 200 304 154 332 178" stroke="currentColor" strokeWidth="1" opacity=".5"/>
          <g fill="var(--surface)" stroke="currentColor" strokeWidth="2">
            <circle cx="38" cy="152" r="9"/><circle cx="178" cy="112" r="11"/><circle cx="322" cy="34" r="8"/>
            <circle cx="46" cy="48" r="7"/><circle cx="210" cy="128" r="8"/><circle cx="332" cy="178" r="6"/>
          </g>
        </svg>
      </div>
    </section>
    {data && <div className="metric-grid dashboard-metric-grid">
      <MetricCard label="Bug reports" value={data?.total_bugs} hint={`${formatNumber(data?.resolved_bugs)} resolved`} icon={<Bug/>} tone="indigo" loading={loading}/>
      <MetricCard label="Unresolved reports" value={data?.unresolved_bugs} hint="Awaiting resolution" icon={<Activity/>} tone="amber" loading={loading}/>
      <MetricCard label="Recommendations" value={data?.recommendation_count} hint="Stored across both workflows" icon={<Target/>} tone="teal" loading={loading}/>
      <MetricCard label="Developers" value={data?.developer_count} hint="In directory" icon={<Users/>} tone="blue" loading={loading}/>
    </div>}
    <div className="dashboard-grid">
      <section className="surface-card recent-card">
        <CardHeading icon={<Clock3/>} title="Recent bug reports" subtitle="Latest reports returned by the API" action={<button className="text-button" onClick={() => navigate('bugs')}>View history <ArrowUpRight size={15}/></button>}/>
        {loading && !recentBugs.length ? <SkeletonList rows={4}/> : recentGroups.length ? <div className="recent-list">{recentGroups.map(group => {
          const primary = group[0]
          if (group.length === 1) return <button className="recent-row" key={primary.bug_id} onClick={() => navigate('bug-detail', primary.bug_id)}>
            <span className="recent-bug-icon"><Bug size={16}/></span><span className="recent-bug-main"><b>{primary.title}</b><small>{primary.product} <span>/</span> {primary.component} <span>/</span> {formatDate(primary.created_at)}</small></span><span className="recent-count">{formatNumber(primary.recommendation_count)} <small>recs</small></span><ChevronRight size={16}/>
          </button>
          return <details className="recent-group" key={`${primary.title}-${primary.component}`}>
            <summary className="recent-row">
              <span className="recent-bug-icon"><Bug size={16}/></span>
              <span className="recent-bug-main"><b>{primary.title}</b><small>{primary.product} <span>/</span> {primary.component} <span>/</span> {group.length} matching report{group.length === 1 ? '' : 's'}</small></span>
              <span className="recent-count">{group.length} <small>{group.length === 1 ? 'report' : 'reports'}</small></span><ChevronDown size={16}/>
            </summary>
            <div className="recent-members">{group.map(bug => <button className="recent-member" key={bug.bug_id} onClick={() => navigate('bug-detail', bug.bug_id)}>
              <span><b>#{bug.bug_id}</b><small>{formatDate(bug.created_at)} · {formatNumber(bug.recommendation_count)} recommendations</small></span><ChevronRight size={15}/>
            </button>)}</div>
          </details>
        })}</div> : <EmptyState icon={<FileClock/>} title="No reports to show" text="Recent reports will appear here after they are submitted."/>}
      </section>
      <section className="surface-card status-card">
        <CardHeading icon={<Activity/>} title="Recommendation status" subtitle="Counts from saved recommendations"/>
        {totalStatus > 0 ? <div className="status-chart" role="group" aria-label="Recommendation status distribution">
          {Object.entries(statuses).map(([name, count]) => {
            const percentage = Number(count) / totalStatus * 100
            return <div className="status-distribution-row" key={name}>
              <div className="status-distribution-label"><span className="legend-dot" style={{ background: statusColors[name] || 'var(--blue)' }}/><b>{humanize(name)}</b><span>{formatNumber(count)} · {percentage.toFixed(1)}%</span></div>
              <div className="distribution-track" role="img" aria-label={`${humanize(name)}: ${formatNumber(count)}, ${percentage.toFixed(1)} percent`}><span style={{ width: `${percentage}%`, background: statusColors[name] || 'var(--blue)' }}/></div>
            </div>
          })}
        </div> : loading ? <SkeletonList rows={3}/> : <EmptyState icon={<BarChart3/>} title="No recommendation activity yet" text="Submit a report to see status counts here." action={<button className="button button-quiet" onClick={() => navigate('new-bug')}>Create a report <ArrowUpRight size={15}/></button>}/>}
      </section>
    </div>
  </>
}

function MetricCard({ label, value, hint, icon, tone, loading }) {
  return <article className={`metric-card tone-${tone}`}>
    <div className="metric-card-top"><span>{label}</span><span className="metric-icon">{icon}</span></div>
    <strong>{loading && value == null ? <span className="skeleton-value"/> : formatNumber(value)}</strong>
    <small>{hint}</small>
  </article>
}

function CardHeading({ icon, title, subtitle, action }) {
  return <div className="card-heading"><div className="card-heading-main"><span className="card-heading-icon">{icon}</span><div><h2>{title}</h2><p>{subtitle}</p></div></div>{action}</div>
}

function LegacyBugSubmission({ onSubmit, loading, jdtLoading, jdtError, onRecommendJdt, onUseJdt }) {
  const [metadataValues, setMetadataValues] = useState({ product: '', component: '', severity: 'unknown', priority: 'unknown' })
  const [metadataSources, setMetadataSources] = useState({})
  const [metadataOptions, setMetadataOptions] = useState({ products: [], components: [] })
  const [metadataPreview, setMetadataPreview] = useState(null)
  const [metadataLoading, setMetadataLoading] = useState(false)
  const [metadataError, setMetadataError] = useState('')
  const [titleValue, setTitleValue] = useState('')
  const [descriptionValue, setDescriptionValue] = useState('')
  const [reviewConfirmations, setReviewConfirmations] = useState({ title: false, product: false, component: false })
  const [documentName, setDocumentName] = useState('')
  const analyze = async file => {
    if (!file) { setMetadataError('Choose a bug report document first.'); return }
    setMetadataLoading(true)
    setMetadataError('')
    try {
      const result = await uploadBugDocument(file, 'general')
      setMetadataPreview(result)
      setDocumentName(result.filename)
      setMetadataOptions(result.options || { products: [], components: [] })
      const fields = result.fields || {}
      setTitleValue(result.extracted_title || '')
      setDescriptionValue(result.extracted_description || '')
      setReviewConfirmations({
        title: !result.title_metadata?.requires_confirmation,
        product: !fields.product?.requires_confirmation,
        component: !fields.component?.requires_confirmation,
      })
      setMetadataValues(current => {
        const next = { ...current }
        for (const field of ['product', 'component', 'severity', 'priority']) {
          if (metadataSources[field] === 'provided_by_user' && current[field]) continue
          const value = fields[field]?.value
          next[field] = value && value !== 'unknown' ? String(value) : (field === 'severity' || field === 'priority' ? 'unknown' : '')
        }
        return next
      })
      setMetadataSources(current => {
        const next = { ...current }
        for (const field of ['product', 'component', 'severity', 'priority']) {
          if (current[field] === 'provided_by_user' && metadataValues[field]) continue
          next[field] = fields[field]?.source || 'not_available'
        }
        return next
      })
    } catch (error) {
      setMetadataError(readableError(error))
    } finally {
      setMetadataLoading(false)
    }
  }
  const updateMetadata = (field, value) => {
    setMetadataValues(current => ({ ...current, [field]: value }))
    setMetadataSources(current => ({ ...current, [field]: value ? 'provided_by_user' : 'not_available' }))
    if (field === 'product' || field === 'component') setReviewConfirmations(current => ({ ...current, [field]: true }))
  }
  const sourceLabel = field => metadataSourceLabel(metadataSources[field])
  const isJdt = bugWorkflowForProduct(metadataValues.product) === 'jdt'
  const useJdtWorkflow = () => onUseJdt?.({
    title: titleValue,
    description: descriptionValue,
    component: metadataValues.component,
    severity: metadataValues.severity,
    priority: metadataValues.priority,
    fields: metadataPreview?.fields || {},
    titleMetadata: metadataPreview?.title_metadata,
    descriptionMetadata: metadataPreview?.description_metadata,
    metadataSources,
    componentConfirmed: reviewConfirmations.component || metadataSources.component === 'provided_by_user' || !metadataPreview?.fields?.component?.requires_confirmation,
  })
  const needsMetadataConfirmation = field => Boolean(metadataPreview?.fields?.[field]?.requires_confirmation && metadataSources[field] !== 'provided_by_user')
  const generalReviewReady = Boolean(metadataPreview && titleValue.length >= 3 && descriptionValue.length >= 5)
  const jdtReviewReady = generalReviewReady && jdtComponentCanSubmit(metadataValues.component, metadataPreview?.fields?.component, reviewConfirmations.component)
  const submitReviewedReport = event => {
    if (!isJdt) return onSubmit(event)
    event.preventDefault()
    if (!jdtReviewReady || jdtLoading) return
    const topK = Number(event.currentTarget.elements.top_k.value || 5)
    onRecommendJdt?.({
      component: metadataValues.component,
      title: titleValue.trim(),
      description: descriptionValue.trim(),
      severity: metadataValues.severity,
      priority: metadataValues.priority,
    }, topK)
  }
  return <>
    <PageHeader eyebrow="UPLOAD AND ANALYZE" title="New bug report" text="Upload a report document. DevMatch extracts a draft for you to review before ranking developers." icon={Bug}/>
    <div className="info-banner"><Layers3 size={18}/><span>Upload a report, review extracted metadata, then rank developers. JDT reports use the verified JDT LinearSVC workflow.</span></div>
    <form className="surface-card form-card" onSubmit={submitReviewedReport}>
      <div className="form-section-title"><span className="step-number">01</span><div><h2>Upload report</h2><p>Supported: searchable PDF, DOCX, or UTF-8 TXT. Maximum 5 MB.</p></div></div>
      <BugDocumentUpload workflow="general" onAnalyze={analyze} onSelected={() => { setMetadataPreview(null); setDocumentName(''); setMetadataError(''); setMetadataSources({}); setReviewConfirmations({ title: false, product: false, component: false }) }} loading={metadataLoading} error={metadataError}/>
      {metadataPreview && <>
      <div className="document-analysis-summary"><FileText size={17}/><span><b>{documentName}</b><small>{metadataPreview.document_character_count?.toLocaleString()} characters extracted. Uploaded file is processed in memory and not saved.</small></span></div>
      <div className="form-section-title"><span className="step-number">02</span><div><h2>Review extracted report</h2><p>System-extracted values are read-only.</p></div></div>
      <div className="form-grid">
        <div className="span-two"><label className="field"><span className="field-label">Bug title <MetadataSource source="automatically_detected"/></span><input name="title" value={titleValue} readOnly required/></label><MetadataFieldEvidence metadata={metadataPreview.title_metadata}/></div>
        <div className="span-two"><label className="field"><span className="field-label">Description <MetadataSource source="automatically_detected"/></span><textarea name="description" value={descriptionValue} readOnly required/></label><MetadataFieldEvidence metadata={metadataPreview.description_metadata}/></div>
      </div>
      <section className="metadata-review" aria-labelledby="metadata-review-title">
        <div className="metadata-review-heading"><div><h2 id="metadata-review-title">Extracted metadata</h2><p>Values are supplied by document analysis and cannot be edited here.</p></div></div>
        <div className="form-grid metadata-fields">
          {['product', 'component', 'severity', 'priority'].map(field => {
            const value = metadataValues[field]
            const available = Boolean(value && value !== 'unknown')
            return <div className="metadata-readonly-field" key={field}><span className="field-label">{humanize(field)} <MetadataSource source={sourceLabel(field)}/></span><b className={available ? 'metadata-readonly-value' : 'metadata-empty'}>{available ? (field === 'priority' ? value.toUpperCase() : value) : 'Not available'}</b><MetadataFieldEvidence metadata={metadataPreview.fields?.[field]}/></div>
          })}
        </div>
        {metadataPreview && <div className="metadata-technical">
          <div><b>Bug category</b> <span>{metadataPreview.fields?.category?.value === 'unknown' ? 'Not available' : metadataPreview.fields?.category?.value}</span><MetadataFieldEvidence metadata={metadataPreview.fields?.category}/></div>
          <div><b>Technical keywords</b>{metadataPreview.technical_terms?.length ? <div className="metadata-term-list">{metadataPreview.technical_terms.map(term => <code key={term}>{term}</code>)}</div> : <span className="metadata-empty">None detected</span>}<MetadataFieldEvidence metadata={metadataPreview.technical_terms_metadata}/></div>
          <div><b>Error messages</b>{metadataPreview.error_messages?.length ? <ul>{metadataPreview.error_messages.map((line, index) => <li key={index}><code>{line}</code></li>)}</ul> : <span className="metadata-empty">None detected</span>}<MetadataFieldEvidence metadata={metadataPreview.error_messages_metadata}/></div>
          <div><b>Stack trace lines:</b>{metadataPreview.stack_trace_lines?.length ? <ul>{metadataPreview.stack_trace_lines.slice(0, 8).map((line, index) => <li key={index}><code>{line}</code></li>)}</ul> : <span className="metadata-empty">None detected</span>}<MetadataFieldEvidence metadata={metadataPreview.stack_trace_metadata}/></div>
          <div><b>Technologies mentioned</b><span className={metadataPreview.technologies?.length ? '' : 'metadata-empty'}>{metadataPreview.technologies?.length ? metadataPreview.technologies.join(', ') : 'None detected'}</span><MetadataFieldEvidence metadata={metadataPreview.technologies_metadata}/></div>
        </div>}
        <p className="metadata-footnote">Reporting time is generated by the server on submission. Assignee, resolution time, and resolution are not created for a new report.</p>
      </section>
      {isJdt && <div className="info-banner jdt-info"><Code2 size={17}/><span>JDT will be ranked with the verified LinearSVC model and JDT feature pipeline.</span><button type="button" className="button button-secondary" onClick={useJdtWorkflow}>Open JDT report editor</button></div>}
      {isJdt && jdtError && <AlertMessage text={jdtError}/>}
      <div className="form-footer"><label className="shortlist-size-select"><span>Developer shortlist</span><select name="top_k" defaultValue="5"><option value="5">Top 5</option><option value="10">Top 10</option></select></label><button className="button button-primary" disabled={isJdt ? (jdtLoading || !jdtReviewReady) : (loading || !generalReviewReady)}>{(isJdt ? jdtLoading : loading) ? <><Loader2 className="spin" size={16}/> Generating recommendations...</> : <>Recommend developers <ArrowUpRight size={16}/></>}</button></div>
      </>}
    </form>
  </>
}

function BugDocumentUpload({ workflow, onAnalyze, onSelected, loading, error }) {
  const [file, setFile] = useState(null)
  const inputId = `bug-report-upload-${workflow}`
  const chooseFile = event => {
    const selected = event.target.files?.[0] || null
    setFile(selected)
    onSelected?.(selected)
  }
  return <section className="bug-document-upload" aria-labelledby={`${inputId}-label`}>
    <div className="bug-document-upload-copy"><FileUp size={22}/><div><b id={`${inputId}-label`}>Upload a bug report</b><span>PDF, DOCX, or TXT · up to 5 MB · stored only in browser memory while analyzing</span></div></div>
    <div className="bug-document-upload-controls"><label className="button button-secondary" htmlFor={inputId}>Choose document</label><input id={inputId} type="file" accept=".pdf,.docx,.txt,application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document,text/plain" onChange={chooseFile}/><span className="bug-document-name">{file?.name || 'No document selected'}</span><button type="button" className="button button-primary" disabled={!file || loading} onClick={() => onAnalyze(file)}>{loading ? <><Loader2 className="spin" size={15}/> Analyzing...</> : <>Analyze report <Sparkles size={15}/></>}</button></div>
    {error && <p className="feedback-error" role="alert">{error}</p>}
  </section>
}

function MetadataFieldEvidence({ metadata }) {
  if (!metadata) return null
  const confidence = Number.isFinite(Number(metadata.confidence)) ? `${Math.round(Number(metadata.confidence) * 100)}% confidence` : 'Confidence unavailable'
  return <small className="metadata-evidence-line">{metadata.evidence || metadata.basis || 'No extraction evidence'} · {confidence}{metadata.requires_confirmation ? ' · confirm or correct' : ''}</small>
}

function MetadataSource({ source }) {
  return <small className={`metadata-source metadata-source-${source.replaceAll(' ', '-')}`}>{source}</small>
}

function metadataSourceLabel(source) {
  if (source === 'automatically_detected') return 'Automatically detected'
  if (source === 'provided_by_user') return 'Provided by you'
  return 'Not available'
}

function Field({ label, name, required, placeholder, select, options, textarea, minLength, maxLength, value, onChange }) {
  const id = `field-${name}`
  return <label className="field" htmlFor={id}>
    <span className="field-label">{label}{required && <i aria-hidden="true">*</i>}</span>
    {select
      ? <select id={id} name={name} defaultValue={options[0]} required={required} value={value} onChange={onChange}>{options.map(value => <option key={value} value={value}>{value}</option>)}</select>
      : textarea
        ? <textarea id={id} name={name} required={required} minLength={minLength} placeholder={placeholder} rows="6" maxLength={maxLength} value={value} onChange={onChange}/>
        : <input id={id} name={name} required={required} minLength={minLength} maxLength={maxLength} placeholder={placeholder} autoComplete="off" value={value} onChange={onChange}/>}
  </label>
}

function BugHistory({ data, sort, setSort, searchText, setSearchText, filters, setFilters, page, setPage, navigate, loading }) {
  const pageSize = 10
  const components = useMemo(() => [...new Set((data?.items || []).map(item => item.component).filter(Boolean))].sort(), [data])
  const items = useMemo(() => {
    const needle = searchText.trim().toLowerCase()
    return [...(data?.items || [])]
      .filter(item => !needle || [item.title, item.product, item.component, item.bug_id].some(value => String(value ?? '').toLowerCase().includes(needle)))
      .filter(item => filters.component === 'all' || item.component === filters.component)
      .filter(item => !filters.from || String(item.created_at || '').slice(0, 10) >= filters.from)
      .filter(item => !filters.to || String(item.created_at || '').slice(0, 10) <= filters.to)
      .sort((a, b) => {
        const direction = sort.direction === 'asc' ? 1 : -1
        const left = a[sort.key] ?? ''
        const right = b[sort.key] ?? ''
        return (typeof left === 'number' && typeof right === 'number' ? left - right : String(left).localeCompare(String(right))) * direction
      })
  }, [data, searchText, sort, filters])
  const groupedItems = useMemo(() => {
    const groups = new Map()
    for (const item of items) {
      const key = `${String(item.title || '').trim().toLocaleLowerCase()}\u0000${String(item.component || '').trim().toLocaleLowerCase()}`
      if (!groups.has(key)) groups.set(key, [])
      groups.get(key).push(item)
    }
    return [...groups.values()].map(group => {
      const primary = [...group].sort((left, right) => String(right.created_at || '').localeCompare(String(left.created_at || '')))[0]
      return { primary, members: group }
    })
  }, [items])
  const pageOffset = data?.pageOffset || 0
  const pageCount = Math.max(1, Math.ceil(Number(data?.total || 0) / pageSize))
  const visibleItems = groupedItems.slice(Math.max(0, page - pageOffset / pageSize) * pageSize, (Math.max(0, page - pageOffset / pageSize) + 1) * pageSize)
  const sortHeader = (key, label) => <th key={key}><button className="sort-button" onClick={() => setSort({ key, direction: sort.key === key && sort.direction === 'asc' ? 'desc' : 'asc' })}>{label}{sort.key === key && (sort.direction === 'asc' ? <ArrowUp size={13}/> : <ArrowDown size={13}/>)}</button></th>
  return <>
    <PageHeader eyebrow="WORKSPACE" title="Bug history" text="Search, sort, and open stored reports and their recommendation results." action={<button className="button button-primary" onClick={() => navigate('new-bug')}><Bug size={16}/> New report</button>}/>
    <section className="surface-card table-card">
      <div className="history-toolbar">
        <label className="search-box"><Search size={16}/><input value={searchText} onChange={event => { setSearchText(event.target.value); setPage(0) }} placeholder="Search reports..." aria-label="Search bug reports"/>{searchText && <button type="button" onClick={() => setSearchText('')} aria-label="Clear search"><X size={14}/></button>}</label>
        <label className="filter-field"><span>Component</span><select value={filters.component} onChange={event => { setFilters(current => ({ ...current, component: event.target.value })); setPage(0) }}><option value="all">All components</option>{components.map(component => <option key={component} value={component}>{component}</option>)}</select></label>
        <label className="filter-field"><span>From</span><input type="date" max={filters.to || undefined} value={filters.from} onChange={event => { setFilters(current => ({ ...current, from: event.target.value })); setPage(0) }}/></label>
        <label className="filter-field"><span>To</span><input type="date" min={filters.from || undefined} value={filters.to} onChange={event => { setFilters(current => ({ ...current, to: event.target.value })); setPage(0) }}/></label>
      </div>
      <p className="filter-api-note">Search, component, and date filters apply to reports returned by the API. Status is shown when the server provides it.</p>
      {loading && !data ? <SkeletonList rows={6}/> : visibleItems.length ? <>
        <div className="table-wrap"><table className="data-table"><thead><tr>{[sortHeader('bug_id', 'ID'), sortHeader('title', 'Title'), sortHeader('product', 'Product'), sortHeader('component', 'Component'), sortHeader('created_at', 'Submitted'), sortHeader('recommendation_count', 'Recommendations'), <th key="status">Status</th>]}</tr></thead><tbody>{visibleItems.map(group => {
          const row = group.primary
          return <tr className="clickable-row" key={`${row.bug_id}-${group.members.length}`} aria-label={`Open bug report ${row.bug_id}: ${row.title}${group.members.length > 1 ? `, ${group.members.length} matching reports` : ''}`} onClick={() => navigate('bug-detail', row.bug_id)} tabIndex={0} onKeyDown={event => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); navigate('bug-detail', row.bug_id) } }}>
          <td><span className="id-pill">#{row.bug_id}</span></td><td className="bug-title-cell"><b>{row.title}</b>{group.members.length > 1 && <details className="duplicate-members"><summary>{group.members.length} matching reports</summary>{group.members.map(member => <button type="button" key={member.bug_id} onClick={event => { event.stopPropagation(); navigate('bug-detail', member.bug_id) }}>#{member.bug_id} · {formatDate(member.created_at)}</button>)}</details>}</td><td><ProductTag product={row.product}/></td><td>{row.component}</td><td>{formatDate(row.created_at)}</td><td><span className="table-count">{formatNumber(row.recommendation_count)}</span></td><td>{row.status ? <StatusTag tone="neutral">{humanize(row.status)}</StatusTag> : <StatusTag tone="neutral">Unavailable</StatusTag>}</td>
        </tr>
        })}</tbody></table></div>
        <div className="pagination-bar"><span>Page {page + 1} of {pageCount} · {formatNumber(data?.total)} total reports</span><div><button className="button button-secondary" disabled={page === 0} onClick={() => setPage(value => Math.max(0, value - 1))}>Previous</button><button className="button button-secondary" disabled={page + 1 >= pageCount} onClick={() => setPage(value => Math.min(pageCount - 1, value + 1))}>Next</button></div></div>
      </> : <EmptyState icon={<Search/>} title="No matching reports" text="Try changing or clearing your search and filters." action={<button className="button button-quiet" onClick={() => { setSearchText(''); setFilters({ component: 'all', from: '', to: '' }); setPage(0) }}>Clear filters</button>}/>}
    </section>
  </>
}

function LegacyBugDetail({ data }) {
  if (!data?.bug) return <EmptyState icon={<Bug/>} title="Report not found" text="Return to bug history and select a report."/>
  const recs = data.recommendations || []
  const assignmentState = data.assignment_state || {}
  const assignedName = assignmentState.assignee_name || assignmentState.assignee || ''
  return <>
    <PageHeader eyebrow={`BUG REPORT / #${data.bug.bug_id}`} title={data.bug.title} text={`${data.bug.product} / ${data.bug.component} / ${data.bug.severity} / ${data.bug.priority}`} action={<ProductTag product={data.bug.product}/>}/>
    {assignmentState.closed && <p className="selection-confirmed" role="status"><b>Status: CLOSED</b>{assignedName ? ` · Assigned to ${assignedName}` : ' · No longer open for acceptance.'}</p>}
    {recs.some(item => item.status === 'manual_review') && <AlertMessage tone="warning" text="One or more candidates have limited evidence. Review the recommendation details before assigning."/>}
    <section className="surface-card detail-description"><div className="detail-label"><FileClock size={16}/> Bug description</div><p>{data.bug.description || 'No description provided.'}</p><small>Submitted {formatDate(data.bug.created_at)}</small></section>
    <SectionHeading title="Recommended developers" text="Composite ranking and supporting evidence from the saved response."/>
    {recs.length ? <div className="recommendation-grid">{recs.map(item => <LegacyRecommendation key={item.rec_id || item.developer_id} item={item} bugId={data.bug.bug_id} scoreRatio={relativeScore(item.final_score, recs.map(rec => rec.final_score))}/>)}</div> : <EmptyState icon={<Users/>} title="No recommendations saved" text="This report has no recommendation rows."/>}
    <section className="surface-card table-card similar-card"><CardHeading icon={<GitBranch/>} title="Similar resolved bugs" subtitle="Retrieved historical reports, when available"/>
      {data.similar_bugs?.length ? <div className="table-wrap"><table className="data-table"><thead><tr><th>ID</th><th>Component</th><th>Resolution</th><th>Assignee</th><th>Similarity</th></tr></thead><tbody>{data.similar_bugs.map(item => <tr key={item.bug_id}><td>#{item.bug_id}</td><td>{item.component}</td><td>{item.resolution}</td><td>{item.assignee}</td><td>{Number(item.similarity).toFixed(3)}</td></tr>)}</tbody></table></div> : <EmptyState icon={<GitBranch/>} title="No similar reports returned" text="The retrieval service did not return matching resolved bugs."/>}
    </section>
  </>
}

function RecommendationDetail({ data, currentUser }) {
  const bug = data?.bug || {}
  const persistedAssignedIds = data?.assignment_state?.assigned_developer_ids || []
  const persistedAssignee = data?.assignment_state?.assignee || bug.assignee || ''
  const persistedAssigneeName = data?.assignment_state?.assignee_name || bug.assignee_name || persistedAssignee
  const persistedClosed = assignmentIsClosed({ status: bug.status, assignee: persistedAssignee, assignedDeveloperIds: persistedAssignedIds, closed: data?.assignment_state?.closed })
  const [assignmentClosed, setAssignmentClosed] = useState(persistedClosed)
  const [assignmentAssignee, setAssignmentAssignee] = useState(persistedAssigneeName)
  useEffect(() => {
    setAssignmentClosed(persistedClosed)
    setAssignmentAssignee(persistedAssigneeName)
  }, [bug.bug_id, persistedClosed, persistedAssignee, persistedAssigneeName])
  if (!data?.bug) return <section className="surface-card"><EmptyState icon={<Bug/>} title="Report not found" text="Return to bug history and select a report."/></section>
  const recommendations = Array.isArray(data.recommendations) ? data.recommendations : []
  const scores = recommendations.map(item => item.final_score)
  return <>
    <PageHeader eyebrow={`BUG REPORT / #${bug.bug_id}`} title={bug.title || 'Bug report'}
      text={`${bug.product || 'Product unavailable'} / ${bug.component || 'Component unavailable'}`}
      action={<button type="button" className="button button-secondary" onClick={() => window.history.back()}><ChevronLeft size={15}/> Back</button>}/>
    <section className="surface-card detail-summary">
      <span className="detail-summary-item"><b>Bug ID</b><span>#{bug.bug_id}</span></span>
      <span className="detail-summary-item"><b>Component</b><span>{bug.component || 'Unavailable'}</span></span>
      <span className="detail-summary-item"><b>Submitted</b><span>{formatDateTime(bug.created_at)}</span></span>
      <span className="detail-summary-item"><b>Status</b><span>{assignmentClosed ? `CLOSED${assignmentAssignee ? ` · Assigned to ${assignmentAssignee}` : ''}` : humanize(bug.status || 'open')}</span></span>
    </section>
    <SectionHeading title="Recommended developers" text="Ranked candidates and evidence from the saved recommendation response."/>
    {recommendations.length === 0
      ? <section className="surface-card"><EmptyState icon={<Users/>} title="No recommendations returned" text="The recommendation API returned an empty list for this bug."/></section>
      : <RecommendationShortlist recommendations={recommendations} resetKey={bug.bug_id} bugId={bug.bug_id} assignmentState={data.assignment_state} currentUser={currentUser} onAssignmentClosed={state => { setAssignmentClosed(true); setAssignmentAssignee(state?.assignee_name || state?.assignee || '') }}>
        {(item, index, _selected, _onToggle, assigned, onAccept, accepting, closed, assignmentError, canAccept, acceptanceBlockReason) => <RecommendationDetailRow
          key={item.rec_id || item.developer_id || index} item={item} bugId={bug.bug_id}
          scoreRatio={relativeScore(item.final_score, scores)} assigned={assigned} onAccept={onAccept} accepting={accepting} closed={closed} assignmentError={assignmentError} canAccept={canAccept} acceptanceBlockReason={acceptanceBlockReason}/>}
      </RecommendationShortlist>}
    <section className="surface-card table-card similar-card">
      <CardHeading icon={<GitBranch/>} title="Similar bugs" subtitle="Retrieved bug reports above the configured cosine threshold"/>
      {data.similar_bugs?.length ? <div className="similar-bug-list">{data.similar_bugs.map((item, index) => {
        const cosine = Number(item.cosine_similarity)
        return <article className="similar-bug-row" key={`${item.bug_id}-${index}`}>
          <span className="id-pill">#{item.bug_id}</span>
          <span className="similar-bug-title">{item.title || 'Title unavailable'}</span>
          <span className="similar-cosine">Cosine {Number.isFinite(cosine) ? cosine.toFixed(2) : 'Unavailable'}</span>
        </article>
      })}</div> : <EmptyState icon={<GitBranch/>} title="No similar bugs returned" text="The response did not include similar bug records."/>}
    </section>
  </>
}

function UnknownLegacyRecommendationDetail({ data }) {
  const bug = data?.bug || {}
  const recommendations = Array.isArray(data?.recommendations) ? data.recommendations : []
  return <>
    <PageHeader eyebrow={`LEGACY REPORT / #${bug.bug_id || 'UNKNOWN'}`} title={bug.title || 'Saved report'}
      text={`${bug.product || 'Product unavailable'} / ${bug.component || 'Component unavailable'}`}/>
    <div className="info-banner" role="status">
      <AlertCircle size={18}/>
      <span><b>Recommendation source unknown.</b> This legacy record could not be classified as General or JDT from its saved data. Workflow-specific scores and evidence are not interpreted.</span>
    </div>
    <section className="surface-card detail-description">
      <div className="detail-label"><FileClock size={16}/> Bug description</div>
      <p>{bug.description || 'No description provided.'}</p>
      <small>Submitted {formatDate(bug.created_at)}</small>
    </section>
    <SectionHeading title="Saved recommendations" text="Original candidate order is preserved; the score type and evidence source are unknown."/>
    {recommendations.length ? <div className="detail-recommendation-list">
      {recommendations.map((item, index) => <article className="surface-card detail-recommendation-card" key={item.rec_id || item.developer_id || index}>
        <div className="detail-rec-heading">
          <RankBadge rank={item.rank ?? index + 1}/>
          <div className="detail-rec-name"><h3>{item.name || item.developer_name || item.developer_id || 'Developer unavailable'}</h3>
            <small className="mono">{item.developer_id || 'Developer ID unavailable'}</small></div>
          <StatusBadge status={item.status}/>
        </div>
        <div className="detail-rec-metrics"><div><span>Saved score (type unknown)</span><b>{displayNumber(item.final_score, 4)}</b></div></div>
        <p className="muted-copy">Workflow-specific activity and evidence are unavailable for this legacy record.</p>
      </article>)}
    </div> : <EmptyState icon={<Users/>} title="No saved recommendations" text="This report has no recommendation rows."/>}
  </>
}

function RecommendationDetailRow({ item, bugId, scoreRatio, assigned = false, onAccept = () => {}, accepting = false, closed = false, assignmentError = '', canAccept = true, acceptanceBlockReason = '' }) {
  const evidence = item.feature_evidence || {}
  const componentCount = evidence.component_resolved_count ?? evidence.temporal_component_resolved_count
  const expertiseValue = item.expertise_score ?? item.components?.expertise
  const days = evidence.days_since_last_activity ?? evidence.days_since_last
  const activityUnavailable = days == null || !Number.isFinite(Number(days)) || Number(days) >= 9999
  const workload = evidence.open_bug_count
  const historicalActivity = item.synthetic_historical_activity || {}
  const historicalDays = Number(historicalActivity.days_since_activity)
  const hasHistoricalRecency = Boolean(historicalActivity.last_activity_at && Number.isFinite(historicalDays))
  const activityHistory = item.recent_activity_history || {}
  const recentBugs = Array.isArray(activityHistory.recent_resolved_bugs) ? activityHistory.recent_resolved_bugs.slice(0, 5) : []
  const marginIsIdentified = String(item.confidence_type || '').toLowerCase().includes('margin')
    && item.confidence !== null && item.confidence !== undefined && Number.isFinite(Number(item.confidence))
  const explanations = Array.isArray(item.explanations) ? item.explanations : []
  return <article className="surface-card detail-recommendation-card">
    <div className="detail-rec-heading"><RankBadge rank={item.rank ?? (item.final_rank ?? '—')}/>
      <div className="detail-rec-name"><h3>{item.name || item.developer_name || item.developer_id || 'Developer unavailable'}</h3>
        <small className="mono">{item.developer_id || 'Developer ID unavailable'}</small></div>
      <StatusBadge status={item.status}/>
    </div>
    {item.cold_start === true && <span className="cold-start-badge">Limited history: ranked by component history</span>}
    <ScoreBar label="Recommendation score" value={item.final_score} ratio={scoreRatio}/>
    <div className="detail-rec-metrics">
      <div><span>Score margin vs. #2</span>
        <b>{marginIsIdentified ? formatScore(item.confidence) : 'Unavailable for this saved record'}</b><small className="metric-caption">Uncalibrated score margin, not a probability.</small></div>
      <div><span>Expertise match</span><b>{expertiseValue == null ? 'Unavailable' : `${formatScore(expertiseValue)} match`}</b><small className="metric-caption">{componentCount == null ? 'Component history unavailable' : `${formatNumber(componentCount)} resolved bugs in this component`}</small></div>
      <div><span>Ranking recency</span><b>{activityUnavailable ? (hasHistoricalRecency ? `${formatNumber(Math.round(historicalDays))} days ago (Dataset)` : 'No dated history') : `${formatNumber(days)} days ago${Number(evidence.component_resolved_count || 0) > 0 ? ' · Component' : Number(evidence.product_resolved_count || 0) > 0 ? ' · Product' : ''}`}</b>
        {activityUnavailable && <small className="metric-caption">{hasHistoricalRecency ? 'Most recent resolved issue across all components.' : `${generalRecencyUnavailableReason(evidence)} Dataset history checked.`}</small>}</div>
      <div><span>Open workload</span><b>{workload == null ? 'Unknown' : `${formatNumber(workload)} open bugs`}</b></div>
    </div>
    <details className="recent-activity-panel">
      <summary><Clock3 size={15}/><span>Recent activity</span><small>Dataset history</small></summary>
      {hasHistoricalRecency
        ? <div className="recent-activity-content">
          <p><b>Last dataset resolution:</b> {formatDate(historicalActivity.last_activity_at)} ({formatNumber(Math.round(historicalDays))} days before this report).</p>
          <p><b>Across all components:</b> {formatNumber(activityHistory.total_resolved_bugs || 0)} dated resolved bugs · {formatNumber(activityHistory.resolved_last_30_days || 0)} in 30 days · {formatNumber(activityHistory.resolved_last_90_days || 0)} in 90 days.</p>
          {recentBugs.length > 0 && <ul className="recent-bug-list">{recentBugs.map((bug, bugIndex) => <li key={`${bug.bug_id}-${bugIndex}`}>
            <span className="id-pill">#{bug.bug_id}</span><b>{bug.title || 'Untitled resolved bug'}</b>
            <small>{[bug.product, bug.component].filter(Boolean).join(' · ') || 'Component unavailable'} · {formatDate(bug.resolved_at)}</small>
          </li>)}</ul>}
        </div>
        : <p className="recent-activity-empty">No resolved bug timestamp is available in the dataset before this report.</p>}
    </details>
    <details className="disclosure detail-reasons" open>
      <summary>Reasons returned by the API</summary>
      {explanations.length ? <ul className="explanation-list">{explanations.map((reason, reasonIndex) => <li key={`${reason.feature || 'reason'}-${reasonIndex}`}>
        {reason.text || String(reason.value ?? 'Evidence returned')}
        {reason.feature && <small>{reason.feature}{reason.value != null ? `: ${formatEvidenceValue(reason.value)}` : ''}</small>}
      </li>)}</ul> : <p className="muted-copy">No explanation details were returned for this recommendation.</p>}
    </details>
    <SavedRecommendationFeedback recommendation={item} bugId={bugId} assigned={assigned} accepting={accepting} closed={closed} assignmentError={assignmentError} canAccept={canAccept} acceptanceBlockReason={acceptanceBlockReason} onAccept={onAccept}/>
  </article>
}

function RecommendationShortlist({ recommendations, resetKey, allowAll = false, children, bugId, assignmentState = {}, currentUser, onAssignmentClosed = () => {} }) {
  const [visibleCount, setVisibleCount] = useState(5)
  const [assignedIds, setAssignedIds] = useState(assignmentState.assigned_developer_ids || [])
  const [bugClosed, setBugClosed] = useState(Boolean(assignmentState.closed))
  const [bugAssignee, setBugAssignee] = useState(assignmentState.assignee_name || assignmentState.assignee || '')
  const [acceptedByAdmin, setAcceptedByAdmin] = useState(assignmentState.accepted_by_admin === true)
  const [permissionState, setPermissionState] = useState(assignmentState.permission_state || 'not_requested')
  const [assignmentError, setAssignmentError] = useState('')
  const [failedDeveloperId, setFailedDeveloperId] = useState('')
  const [assignmentSuccess, setAssignmentSuccess] = useState(false)
  const [assignmentLoading, setAssignmentLoading] = useState(false)
  const assignmentRequestLock = useRef(null)
  if (!assignmentRequestLock.current) assignmentRequestLock.current = createAssignmentLock()
  const visible = visibleShortlist(recommendations, visibleCount)

  useEffect(() => {
    setVisibleCount(5)
    setAssignedIds(assignmentState.assigned_developer_ids || [])
    setBugClosed(Boolean(assignmentState.closed))
    setBugAssignee(assignmentState.assignee_name || assignmentState.assignee || '')
    setAcceptedByAdmin(assignmentState.accepted_by_admin === true)
    setPermissionState(assignmentState.permission_state || 'not_requested')
    setAssignmentError('')
    setFailedDeveloperId('')
    setAssignmentSuccess(false)
  }, [resetKey])

  const submitAssignment = async developerId => {
    const developerIds = [developerId]
    if (bugClosed) return
    let payload
    try {
      payload = assignmentPayload(bugId, recommendations, developerIds, false)
    } catch (error) {
      setAssignmentError(error.message)
      return
    }
    if (!assignmentRequestLock.current.acquire()) return
    setAssignmentLoading(true)
    setAssignmentError('')
    setFailedDeveloperId('')
    setAssignmentSuccess(false)
    try {
      const response = await api('/assignments/accept', {
        method: 'POST',
        body: JSON.stringify(payload),
      })
      if (response.assigned !== true || !Array.isArray(response.developer_ids)
          || response.developer_ids.length !== payload.developer_ids.length
          || payload.developer_ids.some(id => !response.developer_ids.includes(id))) {
        throw new Error('The server response did not confirm the requested assignment.')
      }
      setPermissionState(response.permission_state || 'not_requested')
      setAssignedIds(response.developer_ids)
      setBugClosed(Boolean(response.closed ?? response.bug_status === 'CLOSED'))
      const nextAssignmentState = {
        assigned_developer_ids: response.developer_ids,
        permission_state: response.permission_state || 'single_assignment',
        bug_status: response.bug_status || 'CLOSED',
        assignee: response.assignee || response.developer_ids[0] || '',
        assignee_name: response.assignee_name || response.assignee || response.developer_ids[0] || '',
        accepted_by_admin: response.accepted_by_admin === true,
        accepted_by_user_id: response.accepted_by_user_id ?? null,
        closed: true,
      }
      setBugAssignee(nextAssignmentState.assignee_name)
      setAcceptedByAdmin(nextAssignmentState.accepted_by_admin)
      setAssignmentSuccess(true)
      onAssignmentClosed(nextAssignmentState)
    } catch (error) {
      if (error?.status === 409) {
        setAssignmentSuccess(false)
        try {
          const latest = await api(`/recommendations/${encodeURIComponent(bugId)}`)
          const latestState = latest.assignment_state || {}
          setAssignedIds(latestState.assigned_developer_ids || [])
          setBugClosed(Boolean(latestState.closed))
          setBugAssignee(latestState.assignee_name || latestState.assignee || '')
          setAcceptedByAdmin(latestState.accepted_by_admin === true)
          setPermissionState(latestState.permission_state || 'not_requested')
          onAssignmentClosed(latestState)
        } catch {
          setBugClosed(true)
          onAssignmentClosed({ closed: true, bug_status: 'CLOSED' })
        }
      }
      setAssignmentError(readableError(error))
      setFailedDeveloperId(developerId)
    } finally {
      assignmentRequestLock.current.release()
      setAssignmentLoading(false)
    }
  }
  const acceptDeveloper = developerId => submitAssignment(developerId)
  return <>
    <section className="surface-card shortlist-tools" aria-label="Developer selection">
      <div className="shortlist-tools-main">
        <div><h3>Ranked developer shortlist</h3><p>Accept one developer to assign and close this bug. Other candidates can no longer accept it.</p></div>
        <div className="shortlist-size-buttons" role="group" aria-label="Number of recommendations to display">
          {[5, 10].map(size => <button type="button" key={size} className={`button button-quiet${visibleCount === size ? ' selected' : ''}`} aria-pressed={visibleCount === size} disabled={recommendations.length < size} onClick={() => setVisibleCount(size)}>Top {size}</button>)}
          {allowAll && recommendations.length > 10 && <button type="button" className={`button button-quiet${visibleCount >= recommendations.length ? ' selected' : ''}`} aria-pressed={visibleCount >= recommendations.length} onClick={() => setVisibleCount(recommendations.length)}>All {recommendations.length}</button>}
        </div>
      </div>
      {recommendations.length < visibleCount && <small className="muted-copy">Showing all {recommendations.length} candidates returned. Choose a larger shortlist before submission to receive more.</small>}
      {bugClosed && <p className="selection-confirmed" role="status"><b>{assignmentSuccess ? 'Bug successfully assigned' : 'Status: CLOSED'}</b>{bugAssignee ? ` · Assigned to: ${bugAssignee}` : ' · This bug report is no longer open for acceptance.'}{assignmentSuccess && ' · Status: CLOSED'}</p>}
      {bugClosed && acceptedByAdmin && <p className="mapping-required-notice" role="status">Accepted by an administrator on behalf of the selected developer. The developer remains the assignee.</p>}
      {!bugClosed && permissionState !== 'not_requested' && <p className="selection-confirmed" role="status">Assignment permission: {humanize(permissionState)}{assignedIds.length ? ` · Assigned: ${assignedIds.join(', ')}` : ''}</p>}
      {!bugClosed && !currentUser?.is_admin && !currentUser?.developer_id && <p className="mapping-required-notice" role="status">Your account is not mapped to a developer. An administrator must create an explicit account mapping before you can accept a recommendation. Reject feedback remains available.</p>}
      {!bugClosed && currentUser?.developer_id && <p className="mapping-required-notice" role="status">This account is mapped to {currentUser.developer_id} and can accept only that developer’s recommendation.</p>}
      {!bugClosed && currentUser?.is_admin && <p className="mapping-required-notice" role="status">Administrator action: accept any recommended developer on their behalf. The selected developer remains the assignee.</p>}
    </section>
    <div className={allowAll ? 'jdt-recommendation-list' : 'detail-recommendation-list'}>
      {visible.map((item, index) => {
        const canAccept = canAcceptRecommendation(currentUser, item.developer_id)
        const acceptanceBlockReason = canAccept ? '' : currentUser?.developer_id
          ? `Your account is mapped to ${currentUser.developer_id}.`
          : currentUser ? 'An administrator must explicitly map your account before you can accept.' : 'Checking your account mapping…'
        return children(item, index, false, () => {}, assignedIds.includes(item.developer_id), () => acceptDeveloper(item.developer_id), assignmentLoading, bugClosed, failedDeveloperId === item.developer_id ? assignmentError : '', canAccept, acceptanceBlockReason)
      })}
    </div>
  </>
}

function SavedRecommendationFeedback({ recommendation, bugId, assigned = false, accepting = false, closed = false, assignmentError = '', canAccept = true, acceptanceBlockReason = '', isAdminActor = false, onAccept = () => {} }) {
  // The GET recommendation response currently contains no prior feedback, so this selection is session-only.
  const [feedback, setFeedback] = useState(recommendation.feedback?.action || recommendation.feedback_action || '')
  const [error, setError] = useState('')
  const [sending, setSending] = useState(false)
  const recommendationId = recommendation.rec_id
  const submitFeedback = async action => {
    if (!recommendationId) {
      setError('This recommendation has no saved recommendation ID, so feedback cannot be linked safely.')
      return
    }
    setSending(true)
    setError('')
    try {
      const result = await api('/feedback', {
        method: 'POST',
        body: JSON.stringify({
          recommendation_id: recommendationId,
          developer_id: recommendation.developer_id,
          action,
        }),
      })
      setFeedback(result.action || action)
    } catch (requestError) {
      const message = readableError(requestError)
      setError(requestError?.status ? `Request failed (${requestError.status}): ${message}` : message)
    } finally {
      setSending(false)
    }
  }
  return <div className="feedback-control detail-feedback">
    <span>Was this recommendation useful?</span>
    <div>
      {(!closed || assigned) && <button type="button" className={`button button-secondary${assigned || feedback === 'accepted' ? ' selected' : ''}`}
        aria-pressed={assigned || feedback === 'accepted'} aria-busy={accepting}
        disabled={sending || !canAccept || acceptButtonDisabled({ assigned, loading: accepting, hasRecommendationId: Boolean(recommendationId), closed })}
        onClick={event => { event.preventDefault(); event.stopPropagation(); onAccept() }}>
        {assigned ? 'Assigned' : accepting ? 'Assigning…' : feedback === 'accepted' ? 'Accepted' : 'Accept'}
      </button>}
      <button type="button" className={`button button-secondary${feedback === 'rejected' ? ' selected' : ''}`}
        aria-pressed={feedback === 'rejected'} disabled={sending || !recommendationId}
        onClick={() => submitFeedback('rejected')}>{feedback === 'rejected' ? 'Rejected' : 'Reject'}</button>
    </div>
    {!closed && !assigned && !canAccept && <small className="field-help">{acceptanceBlockReason}</small>}
    {!closed && isAdminActor && canAccept && <small className="field-help">Administrator action: accepting assigns this recommendation to the selected developer on their behalf.</small>}
    {sending && <small role="status">Sending feedback…</small>}
    {assigned && <small className="feedback-session-note">Assignment is recorded for this bug.</small>}
    {!assigned && feedback === 'accepted' && <small className="feedback-session-note">Accepted for this session.</small>}
    {error && <small className="feedback-error" role="alert">Feedback could not be saved: {error}</small>}
    {assignmentError && <small className="feedback-error" role="alert">Assignment could not be saved: {assignmentError}</small>}
  </div>
}

function LegacyRecommendation({ item, bugId, scoreRatio }) {
  const evidence = item.feature_evidence || {}
  const expertise = evidence.component_resolved_count ?? evidence.temporal_component_resolved_count
  const daysSinceActivity = evidence.days_since_last_activity ?? evidence.days_since_last
  const activityUnavailable = daysSinceActivity == null || !Number.isFinite(Number(daysSinceActivity)) || Number(daysSinceActivity) >= 9999
  const openWorkload = evidence.open_bug_count
  return <article className="surface-card legacy-rec-card">
    <div className="rec-card-top"><RankBadge rank={item.rank}/><StatusBadge status={item.status}/></div>
    <div className="developer-heading"><span className="developer-avatar"><Users size={18}/></span><div><h3>{item.name || item.developer_id}</h3><small className="mono">{item.developer_id}</small></div></div>
    <ScoreBar label="Score within this shortlist" value={item.final_score} ratio={scoreRatio}/>
    <div className="legacy-score-pair"><div><span>Final score</span><b>{formatScore(item.final_score)}</b></div><div><span>Confidence field</span><b>{formatScore(item.confidence_score ?? item.confidence)}</b></div></div>
    <div className="recommendation-evidence">
      <div><span>Expertise match</span><b>{expertise == null ? 'Unavailable' : `${formatNumber(expertise)} component resolutions`}</b></div>
      <div><span>Recent activity</span><b>{activityUnavailable ? 'Unavailable' : `${formatNumber(daysSinceActivity)} days ago`}</b>
        {activityUnavailable && <small>{generalRecencyUnavailableReason(evidence)}</small>}</div>
      <div><span>Open workload</span><b>{openWorkload == null ? 'Unknown' : formatNumber(openWorkload)}</b></div>
      <div><span>Cold-start</span><b>{evidence.cold_start_flag == null ? 'Unavailable' : Number(evidence.cold_start_flag) > 0 ? 'Yes' : 'No'}</b></div>
    </div>
    <div className="component-pills">{Object.entries(item.components || {}).map(([name, value]) => <span key={name}>{humanize(name)} <b>{Number(value).toFixed(2)}</b></span>)}</div>
    <details className="disclosure"><summary>Why this developer?</summary>{item.explanations?.length ? <ul className="explanation-list">{item.explanations.map((explanation, index) => <li key={index}>{explanation.text || String(explanation.value ?? '')}<small>{explanation.feature}{explanation.value != null ? `: ${formatEvidenceValue(explanation.value)}` : ''}</small></li>)}</ul> : <p className="muted-copy">No explanation detail was returned.</p>}</details>
    <RecommendationFeedback recommendation={item} bugId={bugId}/>
  </article>
}

function ScoreBar({ label, value, ratio }) {
  return <div className="score-meter"><div><span>{label}</span><b>{formatScore(value)}</b></div><div className="score-meter-track" aria-hidden="true"><span style={{ width: `${Math.max(0, Math.min(100, ratio || 0))}%` }}/></div></div>
}

function RecommendationFeedback({ recommendation, bugId }) {
  const [feedback, setFeedback] = useState('')
  const [error, setError] = useState('')
  const [sending, setSending] = useState(false)
  const submitFeedback = async decision => {
    setSending(true)
    setError('')
    try {
      await api('/feedback', {
        method: 'POST',
        body: JSON.stringify({ bug_id: bugId, recommendation_id: recommendation.rec_id ?? null, developer_id: recommendation.developer_id, decision }),
      })
      setFeedback(decision)
    } catch (requestError) {
      setError(readableError(requestError))
    } finally {
      setSending(false)
    }
  }
  return <div className="feedback-control"><span>Was this recommendation useful?</span><div><button type="button" className={`button button-secondary${feedback === 'accept' ? ' selected' : ''}`} disabled={sending} onClick={() => submitFeedback('accept')}>{feedback === 'accept' ? 'Accepted' : 'Accept'}</button><button type="button" className={`button button-secondary${feedback === 'reject' ? ' selected' : ''}`} disabled={sending} onClick={() => submitFeedback('reject')}>{feedback === 'reject' ? 'Rejected' : 'Reject'}</button></div>{sending && <small role="status">Sending feedback…</small>}{error && <small className="feedback-error" role="alert">Feedback could not be saved: {error}</small>}</div>
}

function relativeScore(value, values) {
  const numbers = values.map(Number).filter(Number.isFinite)
  const number = Number(value)
  if (!Number.isFinite(number) || !numbers.length) return 0
  const min = Math.min(...numbers)
  const max = Math.max(...numbers)
  return max === min ? 100 : ((number - min) / (max - min)) * 100
}

function DevelopersDirectory({ data, searchText, setSearchText, component, setComponent, roster, setRoster, navigate, loading }) {
  const applicationItems = (data?.application || []).map(item => ({
    ...item,
    source: 'general',
    name: item.name || item.developer_id,
    last_activity: (item.component_stats || []).map(stat => stat.last_activity_at).filter(Boolean).sort().at(-1) || null,
    components: (item.component_stats || []).map(stat => ({ component: stat.component, count: stat.resolved_count })),
  }))
  const jdtItems = (data?.jdt || []).map(item => ({
    ...item,
    source: 'jdt',
    name: item.developer_id,
    email: null,
    total_resolved: item.verified_assignment_count,
    open_bug_count: null,
    last_activity: item.last_assignment_time || null,
    components: Object.entries(item.component_assignment_counts || {}).map(([name, count]) => ({ component: name, count })),
  }))
  const allItems = [...applicationItems, ...jdtItems]
  const componentOptions = [...new Set(allItems.flatMap(item => item.components.map(entry => entry.component).filter(Boolean)))].sort()
  const developers = useMemo(() => {
    const needle = searchText.trim().toLowerCase()
    return allItems.filter(item => {
      const sourceMatches = roster === 'all' || item.source === roster
      const componentMatches = component === 'all' || item.components.some(entry => entry.component === component)
      const searchMatches = !needle || [item.name, item.email, item.developer_id, ...item.components.map(entry => entry.component)].some(value => String(value ?? '').toLowerCase().includes(needle))
      return sourceMatches && componentMatches && searchMatches
    })
  }, [data, searchText, component, roster])
  const visibleErrors = data?.rosterErrors || []
  return <>
    <PageHeader eyebrow="DEVELOPER DIRECTORY" title="Developers" text="Search General and JDT developer directories in one roster. The 335 historical CSV profiles are not automatically added here." icon={Users}/>
    {visibleErrors.map((message, index) => <AlertMessage key={index} text={message}/>)}
    <section className="surface-card table-card">
      <div className="table-toolbar"><div><h2>Developer roster</h2><p>{loading && !data ? 'Loading profiles...' : `${formatNumber(developers.length)} profiles match your filters`}</p></div><SearchField value={searchText} onChange={setSearchText} placeholder="Search developer or component..."/></div>
      <div className="directory-filters">
        <label className="filter-field"><span>Model</span><select value={roster} onChange={event => setRoster(event.target.value)}><option value="all">All</option><option value="general">General</option><option value="jdt">JDT</option></select></label>
        <label className="filter-field"><span>Component</span><select value={component} onChange={event => setComponent(event.target.value)}><option value="all">All components</option>{componentOptions.map(name => <option key={name} value={name}>{name}</option>)}</select></label>
      </div>
      {loading && !data ? <SkeletonList rows={7}/> : developers.length ? <div className="table-wrap"><table className="data-table"><thead><tr><th>Name</th><th>Components</th><th>Last activity</th><th>Open bugs</th><th>Model</th></tr></thead><tbody>{developers.map(item => <tr className="clickable-row" key={`${item.source}-${item.developer_id}`} aria-label={`Open ${item.source} developer profile ${item.developer_id}`} onClick={() => navigate(item.source === 'jdt' ? 'jdt-developer-detail' : 'developer-detail', item.developer_id)} tabIndex={0} onKeyDown={event => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); navigate(item.source === 'jdt' ? 'jdt-developer-detail' : 'developer-detail', item.developer_id) } }}>
        <td><span className="table-developer"><span className="developer-avatar small"><Users size={15}/></span><span><b>{item.name || item.developer_id}</b><small className="mono">{item.developer_id}</small></span></span></td>
        <td>{item.components.length ? <div className="component-tags">{item.components.map((entry, componentIndex) => <span key={`${entry.component}-${componentIndex}`}>{entry.component}<b>{formatNumber(entry.count)}</b></span>)}</div> : <StatusTag tone="neutral">No component history</StatusTag>}</td>
        <td>{formatDate(item.last_activity)}</td>
        <td>{item.open_bug_count == null ? <StatusTag tone="neutral">Unknown</StatusTag> : formatNumber(item.open_bug_count)}</td>
        <td><StatusTag tone={item.source === 'jdt' ? 'jdt' : 'neutral'}>{item.source === 'jdt' ? 'JDT' : 'General'}</StatusTag></td>
      </tr>)}</tbody></table></div> : <EmptyState icon={<Users/>} title="No matching developers" text={searchText || component !== 'all' || roster !== 'all' ? 'Adjust or clear the directory filters.' : 'Neither directory returned profiles.'} action={(searchText || component !== 'all' || roster !== 'all') && <button className="button button-quiet" onClick={() => { setSearchText(''); setComponent('all'); setRoster('all') }}>Clear filters</button>}/>}
    </section>
  </>
}

function LegacyDeveloperProfile({ data }) {
  const developer = data?.developer
  if (!developer) return <EmptyState icon={<Users/>} title="Developer profile unavailable" text="Return to the directory and select a developer."/>
  const components = data.component_stats || []
  const resolvedCount = components.reduce((total, item) => total + Number(item.resolved_count || 0), 0)
  const latestActivity = components.map(item => item.last_activity_at).filter(Boolean)
    .sort((left, right) => new Date(right).getTime() - new Date(left).getTime())[0]
  const maxComponentCount = Math.max(0, ...components.map(item => Number(item.resolved_count || 0)))
  return <>
    <PageHeader eyebrow="DEVELOPER PROFILE" title={developer.name || 'Developer'} text={developer.email || developer.developer_id}/>
    <div className="profile-summary surface-card"><span className="developer-avatar profile-avatar-large"><Users size={23}/></span><div><span className="eyebrow">APPLICATION PROFILE</span><h2>{developer.name || developer.developer_id}</h2><p className="mono">{developer.email || developer.developer_id}</p></div></div>
    <div className="metric-grid profile-metrics">
      <MetricCard label="Open workload" value={data.open_bug_count == null ? 'Unknown' : data.open_bug_count} hint="Unknown is not zero" icon={<Activity/>} tone="amber"/>
      <MetricCard label="Resolved bugs" value={resolvedCount} hint="Sum of returned component history" icon={<Check/>} tone="teal"/>
      <MetricCard label="Product / component rows" value={components.length} hint="Profile rows returned by API" icon={<Layers3/>} tone="indigo"/>
      <MetricCard label="Latest activity" value={formatDate(latestActivity)} hint="Most recent profile activity" icon={<Clock3/>} tone="blue"/>
    </div>
    <section className="surface-card table-card"><CardHeading icon={<Layers3/>} title="Component expertise" subtitle="Resolved bug counts by component"/>
      {components.length ? <div className="expertise-list">{components.map((item, index) => {
        const count = Number(item.resolved_count || 0)
        const width = maxComponentCount > 0 ? count / maxComponentCount * 100 : 0
        return <div className="expertise-row" key={`${item.product}-${item.component}-${index}`}>
          <div className="expertise-label"><span>{item.component}</span><b>{formatNumber(count)}</b></div>
          <div className="expertise-track" role="img" aria-label={`${item.component}: ${formatNumber(count)} resolved bugs`}><span style={{ width: `${width}%` }}/></div>
        </div>
      })}</div> : <EmptyState icon={<Layers3/>} title="No component history" text="This profile has no component summary rows."/>}
    </section>
  </>
}

function JdtBugSubmission({ onSubmit, loading, initialDraft }) {
  const [metadataValues, setMetadataValues] = useState({ component: '', severity: 'unknown', priority: 'unknown' })
  const [metadataSources, setMetadataSources] = useState({})
  const [metadataPreview, setMetadataPreview] = useState(null)
  const [metadataLoading, setMetadataLoading] = useState(false)
  const [metadataError, setMetadataError] = useState('')
  const [titleValue, setTitleValue] = useState('')
  const [descriptionValue, setDescriptionValue] = useState('')
  const [documentName, setDocumentName] = useState('')
  const [componentConfirmed, setComponentConfirmed] = useState(false)
  useEffect(() => {
    if (!initialDraft) return
    const canonicalComponent = JDT_COMPONENTS.find(value => value.toLowerCase() === String(initialDraft.component || '').trim().toLowerCase()) || ''
    const draftFields = { ...(initialDraft.fields || {}) }
    if (!canonicalComponent) {
      draftFields.component = {
        value: 'unknown', source: 'not_available', basis: 'outside_jdt_component_roster', confidence: 0,
        evidence: 'The detected component is not in the verified JDT component roster; select the correct JDT component.',
        requires_confirmation: true,
      }
    }
    setTitleValue(initialDraft.title || '')
    setDescriptionValue(initialDraft.description || '')
    setMetadataValues({
      component: canonicalComponent,
      severity: initialDraft.severity || 'unknown',
      priority: initialDraft.priority || 'unknown',
    })
    setMetadataSources(initialDraft.metadataSources || {})
    setMetadataPreview({
      filename: 'Transferred from General upload review',
      extracted_title: initialDraft.title || '', extracted_description: initialDraft.description || '',
      title_metadata: initialDraft.titleMetadata, description_metadata: initialDraft.descriptionMetadata,
      fields: draftFields, technical_terms: [], error_messages: [], stack_trace_lines: [], technologies: [],
      document_character_count: (initialDraft.description || '').length,
    })
    setDocumentName('Transferred from General upload review')
    setComponentConfirmed(Boolean(canonicalComponent && initialDraft.componentConfirmed))
  }, [initialDraft])
  const analyze = async file => {
    if (!file) { setMetadataError('Choose a bug report document first.'); return }
    setMetadataLoading(true)
    setMetadataError('')
    try {
      const result = await uploadBugDocument(file, 'jdt')
      setMetadataPreview(result)
      setDocumentName(result.filename)
      setTitleValue(result.extracted_title || '')
      setDescriptionValue(result.extracted_description || '')
      const fields = result.fields || {}
      setComponentConfirmed(!fields.component?.requires_confirmation && Boolean(fields.component?.value && fields.component.value !== 'unknown'))
      setMetadataValues(current => {
        const next = { ...current }
        for (const field of ['component', 'severity', 'priority']) {
          if (metadataSources[field] === 'provided_by_user' && current[field]) continue
          const value = fields[field]?.value
          next[field] = value && value !== 'unknown' ? String(value) : (field === 'component' ? '' : 'unknown')
        }
        return next
      })
      setMetadataSources(current => {
        const next = { ...current }
        for (const field of ['component', 'severity', 'priority']) {
          if (current[field] === 'provided_by_user' && metadataValues[field]) continue
          next[field] = fields[field]?.source || 'not_available'
        }
        return next
      })
    } catch (error) {
      setMetadataError(readableError(error))
    } finally {
      setMetadataLoading(false)
    }
  }
  const updateMetadata = (field, value) => {
    setMetadataValues(current => ({ ...current, [field]: value }))
    setMetadataSources(current => ({ ...current, [field]: value && value !== 'unknown' ? 'provided_by_user' : 'not_available' }))
    if (field === 'component' && value) setComponentConfirmed(true)
  }
  return <>
    <PageHeader eyebrow="VERIFIED JDT WORKFLOW" title="JDT bug assignment" text="Submit a Java tooling report to the verified JDT roster and review the evidence-backed ranking." icon={Code2}/>
    <div className="info-banner jdt-info"><ShieldCheck size={18}/><span><b>JDT-specific model</b> Uses Member 2's saved Phase 4 model and verified JDT training history. The prediction timestamp is generated by the server.</span></div>
    <form className="surface-card form-card jdt-form" onSubmit={onSubmit}>
      <div className="form-section-title"><span className="step-number">01</span><div><h2>Upload JDT report</h2><p>Searchable PDF, DOCX, or UTF-8 TXT · maximum 5 MB.</p></div><span className="form-source"><Database size={14}/> 79 verified candidates</span></div>
      <BugDocumentUpload workflow="jdt" onAnalyze={analyze} onSelected={() => { setMetadataPreview(null); setDocumentName(''); setTitleValue(''); setDescriptionValue(''); setMetadataError(''); setComponentConfirmed(false); setMetadataSources({}); setMetadataValues({ component: '', severity: 'unknown', priority: 'unknown' }) }} loading={metadataLoading} error={metadataError}/>
      {metadataPreview && <>
      <div className="document-analysis-summary"><FileText size={17}/><span><b>{documentName}</b><small>{metadataPreview.document_character_count?.toLocaleString()} characters extracted. Upload is processed in memory and not saved.</small></span></div>
      <div className="form-section-title"><span className="step-number">02</span><div><h2>Review extracted report</h2><p>Confirm the JDT component before scoring candidates.</p></div><span className="form-source"><Database size={14}/> Phase 4 LinearSVC</span></div>
      <div className="form-grid">
        <label className="field"><span className="field-label">Product</span><input value="JDT" readOnly aria-readonly="true"/></label>
        <div><label className="field"><span className="field-label">Component <MetadataSource source={metadataSourceLabel(metadataSources.component)}/></span><input name="component" value={metadataValues.component || 'Not available'} readOnly aria-readonly="true"/></label><MetadataFieldEvidence metadata={metadataPreview.fields?.component}/><small className="field-help">Component is supplied by document analysis. A missing component prevents JDT ranking.</small></div>
        <div><label className="field"><span className="field-label">Severity <MetadataSource source={metadataSourceLabel(metadataSources.severity)}/></span><input name="severity" value={metadataValues.severity === 'unknown' ? 'Not available' : metadataValues.severity} readOnly aria-readonly="true"/></label><MetadataFieldEvidence metadata={metadataPreview.fields?.severity}/></div>
        <div><label className="field"><span className="field-label">Priority <MetadataSource source={metadataSourceLabel(metadataSources.priority)}/></span><input name="priority" value={metadataValues.priority === 'unknown' ? 'Not available' : metadataValues.priority.toUpperCase()} readOnly aria-readonly="true"/></label><MetadataFieldEvidence metadata={metadataPreview.fields?.priority}/></div>
        <div className="span-two"><label className="field"><span className="field-label">Bug title</span><input name="title" value={titleValue} readOnly required/></label><MetadataFieldEvidence metadata={metadataPreview.title_metadata}/></div>
        <div className="span-two"><label className="field"><span className="field-label">Description</span><textarea name="description" value={descriptionValue} readOnly required/></label><MetadataFieldEvidence metadata={metadataPreview.description_metadata}/><small className="field-help">The server supplies submission time. No assignee or resolution is created.</small></div>
        {metadataPreview && <div className="span-two metadata-technical">
          <div><b>Bug category</b> <span>{metadataPreview.fields?.category?.value === 'unknown' ? 'Not available' : metadataPreview.fields?.category?.value}</span><MetadataFieldEvidence metadata={metadataPreview.fields?.category}/></div>
          <div><b>Technical keywords</b>{metadataPreview.technical_terms?.length ? <div className="metadata-term-list">{metadataPreview.technical_terms.map(term => <code key={term}>{term}</code>)}</div> : <span>None detected</span>}<MetadataFieldEvidence metadata={metadataPreview.technical_terms_metadata}/></div>
          <div><b>Error messages</b>{metadataPreview.error_messages?.length ? <ul>{metadataPreview.error_messages.map((line, index) => <li key={index}><code>{line}</code></li>)}</ul> : <span>None detected</span>}<MetadataFieldEvidence metadata={metadataPreview.error_messages_metadata}/></div>
          <div><b>Stack trace lines</b>{metadataPreview.stack_trace_lines?.length ? <ul>{metadataPreview.stack_trace_lines.slice(0, 8).map((line, index) => <li key={index}><code>{line}</code></li>)}</ul> : <span>None detected</span>}<MetadataFieldEvidence metadata={metadataPreview.stack_trace_metadata}/></div>
          <div><b>Technologies mentioned</b><span>{metadataPreview.technologies?.length ? metadataPreview.technologies.join(', ') : 'None detected'}</span><MetadataFieldEvidence metadata={metadataPreview.technologies_metadata}/></div>
        </div>}
        <label className="field topk-field"><span className="field-label">Recommendations to show</span><select name="top_k" defaultValue="5">{[3, 5, 10, 79].map(value => <option key={value} value={value}>{value === 79 ? 'All 79 candidates' : `Top ${value}`}</option>)}</select><small className="field-help">The model scores all 79 candidates before returning this many.</small></label>
      </div>
      <div className="form-footer"><span><ShieldCheck size={15}/> Your request uses verified JDT profiles, never legacy synthetic history.</span><button className="button button-primary" disabled={loading || !jdtComponentCanSubmit(metadataValues.component, metadataPreview.fields?.component, componentConfirmed)}>{loading ? <><Loader2 className="spin" size={16}/> Ranking candidates...</> : <>Generate recommendations <ArrowUpRight size={16}/></>}</button></div>
      </>}
    </form>
  </>
}

function JdtResults({ data, onNew, currentUser, onAssignmentStateChange = () => {} }) {
  const [workload, setWorkload] = useState(null)
  const [workloadLoading, setWorkloadLoading] = useState(false)
  const [workloadError, setWorkloadError] = useState('')
  const [relatedReports, setRelatedReports] = useState([])
  const [relatedReportsLoading, setRelatedReportsLoading] = useState(false)
  const [relatedReportsError, setRelatedReportsError] = useState('')

  useEffect(() => {
    let active = true
    const loadWorkload = async () => {
      setWorkloadLoading(true)
      setWorkloadError('')
      try {
        const result = await api('/jdt/workload')
        if (active) setWorkload(result)
      } catch (error) {
        const unavailable = await unavailableWorkloadSnapshot(error)
        if (active) {
          setWorkload(unavailable.snapshot)
          setWorkloadError(unavailable.error)
        }
      } finally {
        if (active) setWorkloadLoading(false)
      }
    }
    void loadWorkload()
    return () => { active = false }
  }, [data?.bug?.bug_id])

  useEffect(() => {
    let active = true
    const bug = data?.bug
    setRelatedReports([])
    setRelatedReportsError('')
    if (!bug?.title || !bug?.component) {
      setRelatedReportsLoading(false)
      return () => { active = false }
    }

    setRelatedReportsLoading(true)
    void loadJdtRelatedReports(api, bug).then(result => {
      if (!active) return
      setRelatedReports(result.items)
      setRelatedReportsError(result.error)
    }).finally(() => {
      if (active) setRelatedReportsLoading(false)
    })
    return () => { active = false }
  }, [data?.bug?.bug_id, data?.bug?.title, data?.bug?.description, data?.bug?.component])

  const refreshWorkload = async () => {
    setWorkloadLoading(true)
    setWorkloadError('')
    try {
      setWorkload(await api('/jdt/workload/refresh', { method: 'POST' }))
    } catch (error) {
      const unavailable = await unavailableWorkloadSnapshot(error, workload?.items || [])
      setWorkload(unavailable.snapshot)
      setWorkloadError(unavailable.error)
    } finally {
      setWorkloadLoading(false)
    }
  }

  if (!data) return <><PageHeader eyebrow="JDT RESULTS" title="JDT recommendations" text="Submit a JDT report to view the ranked candidates."/><section className="surface-card"><EmptyState icon={<Target/>} title="No JDT result selected" text="Start with a JDT bug report to generate recommendations." action={<button className="button button-primary" onClick={onNew}>Submit JDT report</button>}/></section></>
  const recommendations = data.recommendations || []
  const workloadByDeveloper = new Map((workload?.items || []).map(item => [item.developer_id, item]))
  const workloadNotice = jdtWorkloadNotice(workload, workloadError)
  const bugClosed = Boolean(data.assignment_state?.closed || ['CLOSED', 'RESOLVED', 'VERIFIED'].includes(String(data.bug?.status || '').toUpperCase()))
  return <>
    <PageHeader eyebrow="JDT RECOMMENDATION" title="Recommended developers" text={data.bug?.title || 'Member 2 ranking with Member 3 ordinal utility and evidence support.'} icon={Target} action={<button className="button button-primary" onClick={onNew}><Bug size={16}/> New JDT report</button>}/>
    <div className="result-context"><span className="context-product"><Code2 size={16}/>{data.bug?.product} / {data.bug?.component}</span><span><Clock3 size={15}/> Server time {formatDateTime(data.prediction_timestamp || data.created_at)}</span><span><Users size={15}/>{formatNumber(data.candidate_count)} candidates scored</span>{bugClosed && <span className="selection-confirmed" role="status"><b>CLOSED</b>{(data.assignment_state?.assignee_name || data.assignment_state?.assigned_developer?.name || data.assignment_state?.assignee) ? ` · Assigned to ${data.assignment_state?.assignee_name || data.assignment_state?.assigned_developer?.name || data.assignment_state?.assignee}` : ''}</span>}</div>
    <div className="score-legend" aria-label="Score definitions"><span><i className="legend-square rank"/>Ordinal rank utility (not probability)</span><span><i className="legend-square margin"/>LinearSVC decision margin (uncalibrated)</span><span><i className="legend-square evidence"/>Heuristic evidence support (uncalibrated)</span></div>
    {recommendations.length === 0 ? <section className="surface-card"><EmptyState icon={<Users/>} title="No recommendations returned" text="The API returned an empty recommendation list."/></section>
      : <RecommendationShortlist recommendations={recommendations} resetKey={data.bug?.bug_id} bugId={data.bug?.bug_id} assignmentState={data.assignment_state} currentUser={currentUser} onAssignmentClosed={onAssignmentStateChange} allowAll>
        {(item, index, _selected, _onToggle, assigned, onAccept, accepting, closed, assignmentError, canAccept, acceptanceBlockReason) => <JdtRecommendation
          key={item.developer_id} item={item} workload={workloadByDeveloper.get(item.developer_id)} index={index}
          bugId={data.bug?.bug_id} assigned={assigned} onAccept={onAccept} accepting={accepting}
          closed={closed} assignmentError={assignmentError} canAccept={canAccept} acceptanceBlockReason={acceptanceBlockReason}
          isAdminActor={currentUser?.is_admin === true}
          scoreRatio={relativeScore(item.ml_score, recommendations.map(rec => rec.ml_score))}/>}
      </RecommendationShortlist>}
    <RelatedHistoricalJdtReports
      items={relatedReports}
      loading={relatedReportsLoading}
      error={relatedReportsError}
    />
    <section className="surface-card table-card jdt-workload-panel">
      <div className="table-toolbar">
        <div><h2>Current workload for the verified JDT roster</h2><p>Informational only; workload does not affect candidate ranking or scores.</p></div>
        <button className="button button-secondary" type="button" onClick={refreshWorkload} disabled={workloadLoading}>
          {workloadLoading ? <Loader2 size={15} className="spin"/> : <Activity size={15}/>}
          {workloadLoading ? 'Refreshing…' : 'Refresh workload'}
        </button>
      </div>
      <div className={`jdt-workload-notice${workload?.verification_status === 'unverified' || workloadError ? ' is-unverified' : ''}`} role="status">
        <span>{workloadNotice}</span>
        <span>Source: {workload?.source || 'Eclipse Bugzilla REST API (legacy)'} · Last checked: {formatDateTime(workload?.last_checked_at)}</span>
        <span>{githubWorkloadLimitation(workload?.items?.length || 79)}</span>
        <span>Display thresholds: Low 0–4 · Medium 5–9 · High 10+ open bugs.</span>
      </div>
      <div className="table-wrap jdt-workload-table-wrap">
        <table className="data-table">
          <thead><tr><th>Developer email</th><th>Open JDT bugs</th><th>Workload status</th><th>Last updated</th></tr></thead>
          <tbody>
            {(workload?.items || []).map(item => <tr key={item.developer_id}>
              <td className="mono">{item.developer_id}</td>
              <td>{item.open_bug_count == null ? 'Unavailable' : formatNumber(item.open_bug_count)}</td>
              <td><span className={`jdt-workload-pill ${item.status.toLowerCase()}`}>{item.status}</span>{item.explanation && <small className="jdt-workload-explanation">{item.explanation}</small>}</td>
              <td>{formatDateTime(item.last_updated || workload?.last_checked_at)}</td>
            </tr>)}
            {workloadLoading && !workload?.items?.length && <tr><td colSpan="4">Loading workload for the 79 verified JDT developers…</td></tr>}
            {!workloadLoading && !workload?.items?.length && <tr><td colSpan="4">Unavailable — live Bugzilla data has not yet been verified for the JDT roster.</td></tr>}
          </tbody>
        </table>
      </div>
    </section>
  </>
}

function JdtRecommendation({ item, workload, index, bugId, scoreRatio, assigned = false, onAccept = () => {}, accepting = false, closed = false, assignmentError = '', canAccept = true, acceptanceBlockReason = '', isAdminActor = false }) {
  const evidence = item.member2_evidence || item.evidence || {}
  const recency = componentRecencyPresentation(evidence)
  const recentActivity = recentActivityPresentation(workload)
  const contributions = item.model_contribution?.feature_group_contributions || {}
  const explanations = Array.isArray(item.explanations) ? item.explanations : []
  const rank = item.final_rank ?? item.rank
  const rankUtility = item.rank_utility ?? item.final_score
  const profileHistory = item.candidate_history_status === 'cold_start'
    ? 'No verified historical assignments'
    : item.candidate_history_status === 'no_component_history'
      ? 'Known developer · no history in this component'
      : 'Verified component history'
  const workloadCount = workload?.open_bug_count
  const workloadValue = workloadCount == null ? 'Unavailable' : `${formatNumber(workloadCount)} open`
  const workloadNote = workload?.explanation
    || (workload ? `Last updated ${formatDateTime(workload.last_updated)}; informational only.` : 'Live workload is unavailable; not used for ranking.')
  return <article className={`surface-card jdt-result-card${index === 0 ? ' is-top-ranked' : ''}`}>
    <div className="result-card-heading">
      <div className="result-developer"><RankBadge rank={rank}/><div><h2>{item.developer_id}</h2><p>{profileHistory}</p></div></div>
      <StatusBadge status={item.status}/>
    </div>
    <div className="jdt-score-grid">
      <JdtScore label="Ordinal rank utility (not probability)" value={displayNumber(rankUtility)} type={item.rank_utility_type || item.final_score_type} tone="indigo"/>
      <JdtScore label="LinearSVC decision margin (uncalibrated)" value={displayNumber(item.ml_score, 5)} type={item.ml_score_type} tone="blue"/>
      <JdtScore label="Heuristic evidence support (uncalibrated)" value={displayNumber(item.confidence, 2)} type={item.confidence_type} tone="teal"/>
    </div>
    <ScoreBar label="Relative LinearSVC margin scale (uncalibrated)" value={item.ml_score} ratio={scoreRatio}/>
    <div className="jdt-diagnostics">
      <Diagnostic icon={<Layers3/>} label="Verified historical component expertise" value={displayNumber(item.expertise_score ?? item.components?.expertise)} note="Based on verified JDT training assignments."/>
      <Diagnostic icon={<Clock3/>} label="Historical component assignment timing" value={recency.value} note={recency.note}/>
      <Diagnostic icon={<Activity/>} label="Current open JDT workload" value={workload?.status || 'Unavailable'} note={workloadValue}/>
      <Diagnostic icon={<Clock3/>} label="Latest assigned JDT bug update" value={recentActivity.value} note={recentActivity.note}/>
    </div>
    <details className="disclosure result-evidence-disclosure">
      <summary><span><Layers3 size={16}/> Inspect model contributions and verified evidence</span><ChevronDown size={16}/></summary>
      <div className="result-detail-grid">
        <section className="result-detail-section">
          <div className="subsection-heading"><div><h3>Model contributions</h3><p>Grouped feature contributions to the decision margin</p></div></div>
          {Object.keys(contributions).length ? <ContributionChart values={contributions} intercept={item.model_contribution?.intercept} reconstructed={item.model_contribution?.reconstructed_margin}/> : <p className="muted-copy">No contribution breakdown was returned.</p>}
        </section>
        <section className="result-detail-section">
          <div className="subsection-heading"><div><h3>Verified expertise and recent activity</h3><p>Signals returned from Member 2's JDT history</p></div></div>
          {Object.keys(evidence).length ? <EvidenceGrid evidence={evidence}/> : <p className="muted-copy">No verified evidence fields were returned.</p>}
        </section>
      </div>
    </details>
    <details className="disclosure explanation-disclosure">
      <summary><span><Sparkles size={16}/> Why this developer appears here</span><ChevronDown size={16}/></summary>
      {explanations.length ? <ul className="plain-explanations">{explanations.map((explanation, explanationIndex) => <li key={explanationIndex}><Check size={15}/><span>{typeof explanation === 'string' ? explanation : explanation?.text || JSON.stringify(explanation)}</span></li>)}</ul> : <p className="muted-copy">No explanation text was returned.</p>}
    </details>
    <SavedRecommendationFeedback recommendation={item} bugId={bugId} assigned={assigned} accepting={accepting} closed={closed} assignmentError={assignmentError} canAccept={canAccept} acceptanceBlockReason={acceptanceBlockReason} isAdminActor={isAdminActor} onAccept={onAccept}/>
    <div className="workload-note"><Activity size={15}/><span><b>Current workload: {workload?.status || 'Unavailable'} ({workloadValue}).</b> {workloadNote} Workload is informational and does not affect ranking.</span></div>
  </article>
}

function JdtScore({ label, value, type, tone }) {
  return <div className={`jdt-score tone-${tone}`}><span>{label}</span><strong>{value}</strong><small>{type}</small></div>
}

function Diagnostic({ icon, label, value, note }) {
  return <div className="diagnostic"><span className="diagnostic-icon">{icon}</span><span className="diagnostic-label">{label}</span><b>{value}</b>{note && <small>{note}</small>}</div>
}

function ContributionChart({ values, intercept, reconstructed }) {
  const rows = [...Object.entries(values), ...(intercept == null ? [] : [['intercept', intercept]])]
  const maxMagnitude = Math.max(1, ...rows.map(([, value]) => Math.abs(Number(value) || 0)))
  return <div className="contribution-list">{rows.map(([name, value]) => {
    const numeric = Number(value)
    const width = Math.max(2, Math.abs(numeric) / maxMagnitude * 100)
    return <div className="contribution-row" key={name}>
      <div className="contribution-label"><span>{humanize(name)}</span><b className={numeric < 0 ? 'negative' : 'positive'}>{formatSigned(numeric, 4)}</b></div>
      <div className="contribution-track"><span className={numeric < 0 ? 'negative' : 'positive'} style={{ width: `${width}%` }}/></div>
    </div>
  })}
    {reconstructed != null && <div className="reconstructed-margin"><span>Reconstructed margin</span><b>{formatSigned(reconstructed, 5)}</b></div>}
    <small className="chart-caption">Contribution signs show direction within the LinearSVC margin. They are not probabilities.</small>
  </div>
}

function EvidenceGrid({ evidence }) {
  const readableKeys = [
    ['historical_verified_bug_count', 'Verified assignments'],
    ['verified_component_assignment_count', 'Assignments in component'],
    ['component_experience_share', 'Component experience share'],
    ['days_since_last_component', 'Days since component activity'],
    ['recent_component_count_30d', 'Component assignments in last 30 days'],
    ['recent_component_count_90d', 'Component assignments in last 90 days'],
    ['historical_active_days', 'Historically active days'],
    ['similar_bug_count', 'Similar bug count'],
    ['max_similar_bug_cosine_similarity', 'Closest text similarity'],
  ]
  const known = readableKeys.filter(([key]) => Object.hasOwn(evidence, key))
  const displayed = known.length ? known : Object.entries(evidence).filter(([key, value]) => !key.endsWith('_method') && value != null).slice(0, 8).map(([key]) => [key, humanize(key)])
  return <dl className="evidence-grid">{displayed.map(([key, label]) => <div className="evidence-item" key={key}><dt>{label}</dt><dd>{formatEvidenceValue(evidence[key])}</dd></div>)}</dl>
}

function JdtDeveloperProfile({ profile, loading }) {
  if (loading) return <DetailSkeleton/>
  if (!profile) return <EmptyState icon={<Users/>} title="JDT profile unavailable" text="No verified profile was returned for this developer."/>
  const components = Object.entries(profile.component_assignment_counts || {})
  const maxComponentCount = Math.max(0, ...components.map(([, count]) => Number(count || 0)))
  return <>
    <PageHeader eyebrow="VERIFIED JDT PROFILE" title={profile.developer_id} text="Profile fields are derived from verified JDT training history." icon={Users}/>
    <div className="metric-grid profile-metrics jdt-profile-metrics">
      <MetricCard label="Verified assignments" value={profile.verified_assignment_count} hint="JDT training history" icon={<Check/>} tone="teal"/>
      <MetricCard label="Components with history" value={components.length} hint="Verified component records" icon={<Layers3/>} tone="indigo"/>
      <MetricCard label="First assignment" value={formatDate(profile.first_assignment_time)} hint="From verified history" icon={<Clock3/>} tone="blue"/>
      <MetricCard label="Last assignment" value={formatDate(profile.last_assignment_time)} hint="From verified history" icon={<Activity/>} tone="violet"/>
    </div>
    <section className="surface-card table-card"><CardHeading icon={<Layers3/>} title="Component expertise" subtitle="Verified JDT assignment counts by component"/>
      {components.length ? <div className="expertise-list">{components.map(([component, count]) => {
        const numericCount = Number(count || 0)
        const width = maxComponentCount > 0 ? numericCount / maxComponentCount * 100 : 0
        return <div className="expertise-row" key={component}>
          <div className="expertise-label"><span><Code2 size={15}/>{component}</span><b>{formatNumber(numericCount)}</b></div>
          <div className="expertise-track" role="img" aria-label={`${component}: ${formatNumber(numericCount)} verified assignments`}><span style={{ width: `${width}%` }}/></div>
        </div>
      })}</div> : <EmptyState icon={<Layers3/>} title="No component history" text="No verified component assignments were returned."/>}
    </section>
  </>
}

function SearchField({ value, onChange, placeholder }) {
  return <label className="search-box"><Search size={16}/><input value={value} onChange={event => onChange(event.target.value)} placeholder={placeholder}/>{value && <button type="button" onClick={() => onChange('')} aria-label="Clear search"><X size={14}/></button>}</label>
}

function ProductTag({ product }) {
  return <span className={`product-tag${String(product || '').toUpperCase() === 'JDT' ? ' product-jdt' : ''}`}>{product || 'Unknown'}</span>
}

function RankBadge({ rank }) {
  return <span className="rank-badge"><span>RANK</span><b>#{rank}</b></span>
}

function StatusBadge({ status }) {
  return <span className={`status-badge status-${String(status || 'unknown').toLowerCase().replaceAll('_', '-')}`}><span/>{humanize(status || 'status unavailable')}</span>
}

function StatusTag({ tone, children }) {
  return <span className={`status-tag status-tag-${tone}`}>{children}</span>
}

function EmptyState({ icon, title, text, action }) {
  return <div className="empty-state"><span className="empty-icon">{icon || <Database size={21}/>}</span><h3>{title}</h3><p>{text}</p>{action && <div className="empty-action">{action}</div>}</div>
}

function SkeletonList({ rows = 5 }) {
  return <div className="skeleton-list" role="status" aria-label="Loading data" aria-busy="true">{Array.from({ length: rows }, (_, index) => <div className="skeleton-row" key={index}><span className="skeleton-circle"/><span className="skeleton-copy"><i/><i/></span><span className="skeleton-pill"/></div>)}</div>
}

function DetailSkeleton() {
  return <section className="surface-card detail-skeleton" role="status" aria-label="Loading report details" aria-busy="true"><span className="skeleton-line wide"/><span className="skeleton-line medium"/><div className="skeleton-detail-grid">{Array.from({ length: 4 }, (_, index) => <span className="skeleton-panel" key={index}/>)}</div><SkeletonList rows={3}/></section>
}

function AlertMessage({ text, tone = 'error', onRetry }) {
  return <div className={`alert-message alert-${tone}`} role="alert"><AlertCircle size={18}/><div><b>{tone === 'warning' ? 'Review recommended' : 'Could not complete request'}</b><p>{text}</p></div>{onRetry && tone === 'error' && <button className="button button-quiet" onClick={onRetry}>Retry</button>}</div>
}

function SectionHeading({ title, text, action }) {
  return <div className="section-heading"><div><h2>{title}</h2>{text && <p>{text}</p>}</div>{action}</div>
}

function readableError(error) {
  const message = error?.message || 'Please try again.'
  try {
    const parsed = JSON.parse(message)
    if (Array.isArray(parsed)) return parsed.map(item => item.msg || 'Invalid request').join(' ')
  } catch {}
  return message
}

function formatNumber(value) {
  if (value === null || value === undefined || value === '') return '—'
  const number = Number(value)
  return Number.isFinite(number) ? number.toLocaleString() : String(value)
}

function formatScore(value) {
  if (value === null || value === undefined || value === '') return 'Unavailable'
  const number = Number(value)
  return Number.isFinite(number) ? number.toFixed(3) : String(value)
}

function displayNumber(value, digits = 3) {
  if (value === null || value === undefined || value === '') return 'Unavailable'
  const number = Number(value)
  return Number.isFinite(number) ? number.toFixed(digits) : String(value)
}

function formatSigned(value, digits = 3) {
  const number = Number(value)
  if (!Number.isFinite(number)) return 'Unavailable'
  return `${number > 0 ? '+' : ''}${number.toFixed(digits)}`
}

function formatEvidenceValue(value) {
  if (value == null) return 'Unavailable'
  if (typeof value === 'number') return Number.isInteger(value) ? value.toLocaleString() : value.toFixed(3)
  return String(value)
}

function formatDate(value) {
  if (!value) return 'Unavailable'
  const date = new Date(value)
  return Number.isNaN(date.getTime()) ? String(value) : new Intl.DateTimeFormat(undefined, { dateStyle: 'medium' }).format(date)
}

function formatDateTime(value) {
  if (!value) return 'Unavailable'
  const date = new Date(value)
  return Number.isNaN(date.getTime()) ? String(value) : new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeStyle: 'short' }).format(date)
}

function humanize(value) {
  return String(value || 'Unknown').replaceAll('_', ' ').replace(/\b\w/g, character => character.toUpperCase())
}


function pageTitle(page) {
  const titles = {
    dashboard: 'Overview', 'new-bug': 'New bug report', bugs: 'Bug history', 'bug-detail': 'Bug details',
    developers: 'Developers', 'developer-detail': 'Developer profile', 'jdt-new-bug': 'JDT assignment',
    'jdt-results': 'JDT recommendations', 'jdt-developer-detail': 'JDT profile',
    evaluation: 'Evaluation', 'scoring-settings': 'Scoring settings', 'developer-mappings': 'Developer mappings',
  }
  return titles[page] || 'Workspace'
}


export default App
