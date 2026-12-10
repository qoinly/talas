// Pre-request: refresh the token when it is about to expire.
const expiresAt = Number(pm.environment.get('tokenExpiresAt') || 0);
const skew = 30 * 1000;
if (!pm.environment.get('accessToken') || Date.now() + skew > expiresAt) {
  pm.sendRequest({
    url: pm.environment.get('baseUrl') + '/oauth/token',
    method: 'POST',
    header: { 'Content-Type': 'application/x-www-form-urlencoded' },
    body: { mode: 'urlencoded', urlencoded: [{ key: 'grant_type', value: 'refresh_token' }, { key: 'refresh_token', value: pm.environment.get('refreshToken') || '' }] }
  }, (err, res) => {
    if (err) { console.log('refresh failed', err); return; }
    const j = res.json();
    pm.environment.set('accessToken', j.access_token);
    pm.environment.set('tokenExpiresAt', Date.now() + j.expires_in * 1000);
  });
}
pm.request.headers.upsert({ key: 'Authorization', value: 'Bearer ' + pm.environment.get('accessToken') });
