export const MAX_BUG_DOCUMENT_BYTES = 5 * 1024 * 1024

const CONTENT_TYPE_BY_EXTENSION = Object.freeze({
  pdf: 'application/pdf',
  docx: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
  txt: 'text/plain',
})

export function documentContentType(file) {
  if (!file?.name) throw new Error('Choose a bug report document first.')
  const extension = file.name.split('.').pop()?.toLowerCase()
  const contentType = CONTENT_TYPE_BY_EXTENSION[extension]
  if (!contentType) throw new Error('Upload a PDF, DOCX, or TXT report.')
  if (!file.size) throw new Error('The selected document is empty.')
  if (file.size > MAX_BUG_DOCUMENT_BYTES) throw new Error('The document exceeds the 5 MB upload limit.')
  return contentType
}

export function bugWorkflowForProduct(product) {
  return String(product || '').trim().toLowerCase() === 'jdt' ? 'jdt' : 'general'
}

export function generalDocumentReviewReady(preview, metadataSources, confirmations) {
  if (!preview) return false
  if (preview.title_metadata?.requires_confirmation && !confirmations?.title) return false
  for (const field of ['product', 'component']) {
    const needsConfirmation = preview.fields?.[field]?.requires_confirmation
      && metadataSources?.[field] !== 'provided_by_user'
    if (needsConfirmation && !confirmations?.[field]) return false
  }
  return true
}

export function jdtComponentCanSubmit(component, componentMetadata, confirmed) {
  return Boolean(component)
}
