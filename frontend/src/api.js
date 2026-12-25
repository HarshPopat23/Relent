/** Send JSON to the Relent server and return its answer, or throw a readable error. */
export async function postJson(url, body) {
  let response;
  try {
    response = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
  } catch {
    throw new Error('Relent is not answering. Check that the server is still running.');
  }
  const data = await response.json().catch(() => null);
  if (!response.ok || !data || data.error) {
    throw new Error(data?.error || 'Something went wrong. Check the server window for details.');
  }
  return data;
}
