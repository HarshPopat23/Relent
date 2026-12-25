/** Send a request to the Relent server and return its JSON answer, or throw a readable error. */
async function requestJson(url, options = {}) {
  let response;
  try {
    response = await fetch(url, options);
  } catch {
    throw new Error('Relent is not answering. Check that the server is still running.');
  }
  const data = await response.json().catch(() => null);
  if (!response.ok || !data || data.error) {
    throw new Error(data?.error || 'Something went wrong. Check the server window for details.');
  }
  return data;
}

export function getJson(url) {
  return requestJson(url, { method: 'GET' });
}

export function postJson(url, body) {
  return requestJson(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
}

export function patchJson(url, body) {
  return requestJson(url, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
}

export function deleteJson(url) {
  return requestJson(url, { method: 'DELETE' });
}
