// Parse defensively and report what went wrong.
let body;
try {
  body = pm.response.json();
} catch (e) {
  pm.test('response is JSON', () => { throw e; });
}
function must(cond, msg) { if (!cond) throw new TypeError(msg); }
try {
  must(body && typeof body === 'object', 'body is not an object');
  must(Array.isArray(body.items), 'items missing');
  must(body.items.every((i) => i.price >= 0), 'negative price');
  pm.environment.set('valid', true);
} catch (e) {
  pm.environment.set('valid', false);
  pm.environment.set('invalidReason', `${e.name}: ${e.message}`);
} finally {
  pm.environment.set('checkedAt', Date.now());
}
