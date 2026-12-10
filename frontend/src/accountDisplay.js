export function accountDisplayName(user) {
  const name = [user?.name, user?.display_name, user?.full_name]
    .find(value => typeof value === 'string' && value.trim())
    ?.trim() || ''
  if (name) return name
  const username = typeof user?.username === 'string' ? user.username.trim() : ''
  const usernameLabel = username.replace(/[._-]+/g, ' ').trim()
  if (usernameLabel) return usernameLabel.replace(/\b\w/g, character => character.toUpperCase())
  const email = typeof user?.email === 'string' ? user.email.trim() : ''
  const localPart = email.split('@', 1)[0]
  const readable = localPart.replace(/[._-]+/g, ' ').trim()
  return readable ? readable.replace(/\b\w/g, character => character.toUpperCase()) : ''
}

export function accountInitials(user) {
  const words = accountDisplayName(user).split(/\s+/).filter(Boolean)
  if (!words.length) return ''
  return words.slice(0, 2).map(word => word[0]).join('').toUpperCase()
}
