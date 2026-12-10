// Pre-request: build a canonical string to sign (the HMAC itself needs CryptoJS).
const method = pm.request.method;
const path = pm.request.url.getPath();
const ts = Math.floor(Date.now() / 1000).toString();
const nonce = Math.random().toString(36).slice(2, 12);
const query = pm.request.url.query.all().map((q) => `${encodeURIComponent(q.key)}=${encodeURIComponent(q.value)}`).sort().join('&');
const body = pm.request.body && pm.request.body.raw ? pm.request.body.raw : '';
const canonical = [method, path, query, ts, nonce, body].join('\n');
pm.request.headers.upsert({ key: 'X-Timestamp', value: ts });
pm.request.headers.upsert({ key: 'X-Nonce', value: nonce });
pm.variables.set('canonical', canonical);
console.log(canonical.split('\n').length, 'parts');
