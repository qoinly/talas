// Pull a token out of a login response and keep it for later requests.
const body = pm.response.json();
pm.test('login succeeded', () => {
  pm.response.to.have.status(200);
  pm.expect(body).to.have.property('access_token');
});
const token = body.access_token || body.token || (body.data && body.data.token);
if (!token) throw new Error('no token in response');
pm.environment.set('accessToken', token);
pm.environment.set('tokenExpiresAt', Date.now() + (body.expires_in || 3600) * 1000);
pm.collectionVariables.set('authHeader', `Bearer ${token}`);
