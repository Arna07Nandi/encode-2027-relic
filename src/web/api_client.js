async function parseResponse(response) {
  let data = null;
  try {
    data = await response.json();
  } catch (error) {
    data = null;
  }
  if (!response.ok) {
    const detail = data && data.detail !== undefined ? data.detail : 'Request failed';
    const message = typeof detail === 'string' ? detail : JSON.stringify(detail);
    throw new Error(message);
  }
  return data;
}

export function getHealth() {
  return fetch('/health').then(parseResponse);
}

export function postPlan(payload) {
  return fetch('/api/plan', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  }).then(parseResponse);
}

export function postTrends(payload) {
  return fetch('/api/trends', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  }).then(parseResponse);
}

export function postAudit(payload) {
  return fetch('/api/audit', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  }).then(parseResponse);
}

export function postPredict(channelId, payload) {
  return fetch(`/api/creator/${encodeURIComponent(channelId)}/predict`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  }).then(parseResponse);
}
