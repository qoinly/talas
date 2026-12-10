// Inspect response headers and cookies.
pm.test('json content type', () => pm.expect(pm.response.headers.get('Content-Type')).to.include('application/json'));
const requestId = pm.response.headers.get('X-Request-Id');
pm.test('has a request id', () => pm.expect(requestId).to.be.a('string').that.is.not.empty);
pm.environment.set('lastRequestId', requestId);
const cookies = pm.cookies.toObject();
pm.test('session cookie set', () => pm.expect(cookies).to.have.property('sid'));
const all = {};
pm.response.headers.each((h) => { all[h.key.toLowerCase()] = h.value; });
console.log(Object.keys(all).sort().join(','));
