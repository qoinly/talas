// Read and adjust the request URL's query.
const url = pm.request.url.toString();
const [path, qs = ''] = url.split('?');
const params = Object.fromEntries(qs.split('&').filter(Boolean).map((kv) => kv.split('=').map(decodeURIComponent)));
params.page = String(Number(params.page || 1) + 1);
params.limit = params.limit || '50';
const next = path + '?' + Object.entries(params).map(([k, v]) => `${encodeURIComponent(k)}=${encodeURIComponent(v)}`).join('&');
pm.environment.set('nextUrl', next);
pm.test('page advanced', () => pm.expect(next).to.include('page=2'));
