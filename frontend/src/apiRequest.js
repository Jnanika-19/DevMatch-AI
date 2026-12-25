export function apiFetchOptions(options = {}) {
  const { headers = {}, ...fetchOptions } = options
  const requestHeaders = { ...headers }
  const hasContentType = Object.keys(requestHeaders).some(name => name.toLowerCase() === 'content-type')
  if (!hasContentType) requestHeaders['Content-Type'] = 'application/json'
  return {
    credentials: 'same-origin',
    ...fetchOptions,
    headers: requestHeaders,
  }
}
