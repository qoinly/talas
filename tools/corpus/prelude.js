// The corpus runner's stand-in for a Postman-style host: enough of pm.*, the legacy postman.*
// globals and a chai-like expect for a request script to run start to end. Responses are one
// fixed JSON body, so an assertion may fail; the runner counts those apart from engine errors.
var __corpus = { tests: 0, passed: 0, failed: [], missing: [] };
function __missing(name) {
  var e = new Error('corpus: library not available: ' + name);
  e.corpusMissing = name;
  throw e;
}
function __store(init) {
  var data = {};
  for (var k in init) data[k] = init[k];
  return {
    get: function (k) { return data[k]; },
    set: function (k, v) { data[k] = v; },
    unset: function (k) { delete data[k]; },
    has: function (k) { return Object.prototype.hasOwnProperty.call(data, k); },
    clear: function () { for (var k in data) delete data[k]; },
    toObject: function () { var o = {}; for (var k in data) o[k] = data[k]; return o; },
    replaceIn: function (s) { return String(s).replace(/\{\{([^}]+)\}\}/g, function (m, k) { return k in data ? String(data[k]) : m; }); },
    values: { each: function (f) { for (var k in data) f({ key: k, value: data[k] }); } }
  };
}
var __body = {
  id: 1, token: 'tok-123', access_token: 'acc-123', refresh_token: 'ref-123', expires_in: 3600,
  status: 'success', success: true, message: 'ok', code: 200, total: 2, page: 1,
  data: { id: 7, name: 'Ada', email: 'ada@example.com', token: 'tok-123', items: [{ id: 1, name: 'a' }, { id: 2, name: 'b' }] },
  items: [{ id: 1, name: 'a', price: 9.5 }, { id: 2, name: 'b', price: 3 }],
  results: [{ id: 1 }], user: { id: 7, name: 'Ada', email: 'ada@example.com', roles: ['admin'] },
  name: 'Ada', email: 'ada@example.com', created_at: '2024-01-02T03:04:05Z'
};
var __bodyText = JSON.stringify(__body);
function __headers(init) {
  var list = [];
  for (var k in init) list.push({ key: k, value: init[k] });
  function find(n) { n = String(n).toLowerCase(); for (var i = 0; i < list.length; i++) if (list[i].key.toLowerCase() === n) return list[i]; return null; }
  return {
    get: function (n) { var h = find(n); return h ? h.value : undefined; },
    has: function (n, v) { var h = find(n); return !!h && (v === undefined || h.value === v); },
    add: function (h) { list.push({ key: h.key, value: h.value }); },
    upsert: function (h) { var f = find(h.key); if (f) f.value = h.value; else list.push({ key: h.key, value: h.value }); },
    remove: function (n) { var f = find(n); if (f) list.splice(list.indexOf(f), 1); },
    toObject: function () { var o = {}; list.forEach(function (h) { o[h.key] = h.value; }); return o; },
    each: function (f) { list.forEach(f); },
    all: function () { return list.slice(); },
    count: function () { return list.length; }
  };
}
function __fail(msg) { throw new Error('AssertionError: ' + msg); }
function __type(v) { if (v === null) return 'null'; if (Array.isArray(v)) return 'array'; return typeof v; }
function __deepEq(a, b) {
  if (a === b) return true;
  if (typeof a !== 'object' || typeof b !== 'object' || a === null || b === null) return a !== a && b !== b;
  if (Array.isArray(a) !== Array.isArray(b)) return false;
  var ka = Object.keys(a), kb = Object.keys(b);
  if (ka.length !== kb.length) return false;
  for (var i = 0; i < ka.length; i++) if (!__deepEq(a[ka[i]], b[ka[i]])) return false;
  return true;
}
function expect(value, label) {
  var neg = false, deep = false, any = false, own = false;
  var a = {};
  function ok(cond, msg) { if (cond === neg) __fail((label ? label + ': ' : '') + (neg ? 'not ' : '') + msg); return a; }
  function word(n, f) { Object.defineProperty(a, n, { get: function () { if (f) f(); return a; } }); }
  ['to', 'be', 'been', 'is', 'that', 'which', 'and', 'has', 'have', 'with', 'at', 'of', 'same', 'but', 'does', 'still', 'also', 'itself'].forEach(function (n) { word(n); });
  word('not', function () { neg = !neg; });
  word('deep', function () { deep = true; });
  word('nested', function () { deep = true; });
  word('any', function () { any = true; });
  word('all', function () { any = false; });
  word('own', function () { own = true; });
  function has(x) {
    if (typeof value === 'string') return value.indexOf(x) !== -1;
    if (Array.isArray(value)) { for (var i = 0; i < value.length; i++) if (deep ? __deepEq(value[i], x) : value[i] === x) return true; return false; }
    if (value && typeof x === 'object') { for (var k in x) if (!__deepEq(value[k], x[k])) return false; return true; }
    return false;
  }
  function eq(x) { return deep ? __deepEq(value, x) : value === x; }
  a.equal = a.equals = a.eq = function (x) { return ok(eq(x), 'expected ' + JSON.stringify(value) + ' to equal ' + JSON.stringify(x)); };
  a.eql = a.eqls = function (x) { return ok(__deepEq(value, x), 'expected deep equality'); };
  a.above = a.gt = a.greaterThan = function (n) { return ok(value > n, value + ' above ' + n); };
  a.below = a.lt = a.lessThan = function (n) { return ok(value < n, value + ' below ' + n); };
  a.least = a.gte = a.greaterThanOrEqual = function (n) { return ok(value >= n, value + ' at least ' + n); };
  a.most = a.lte = a.lessThanOrEqual = function (n) { return ok(value <= n, value + ' at most ' + n); };
  a.within = function (lo, hi) { return ok(value >= lo && value <= hi, value + ' within'); };
  a.closeTo = a.approximately = function (x, d) { return ok(Math.abs(value - x) <= d, value + ' close to ' + x); };
  a.a = a.an = function (t) { t = String(t).toLowerCase(); return ok(__type(value) === t || (t === 'object' && __type(value) === 'object'), __type(value) + ' is a ' + t); };
  a.instanceof = a.instanceOf = function (C) { return ok(value instanceof C, 'instanceof'); };
  a.include = a.includes = a.contain = a.contains = function (x) { return ok(has(x), JSON.stringify(value) + ' includes ' + JSON.stringify(x)); };
  a.oneOf = function (list) { return ok(list.indexOf(value) !== -1, 'one of'); };
  a.match = a.matches = function (re) { return ok(re.test(String(value)), 'matches ' + re); };
  a.string = function (s) { return ok(String(value).indexOf(s) !== -1, 'has string ' + s); };
  a.property = function (name, v) {
    var path = deep ? String(name).split('.') : [name], cur = value, found = true;
    for (var i = 0; i < path.length; i++) { if (cur == null || !(own ? Object.prototype.hasOwnProperty.call(Object(cur), path[i]) : path[i] in Object(cur))) { found = false; break; } cur = cur[path[i]]; }
    ok(found && (arguments.length < 2 || __deepEq(cur, v)), 'has property ' + name);
    if (found && !neg) value = cur;
    return a;
  };
  a.ownProperty = a.haveOwnProperty = function (n) { return ok(value != null && Object.prototype.hasOwnProperty.call(value, n), 'own property ' + n); };
  a.keys = a.key = function () {
    var ks = Array.isArray(arguments[0]) ? arguments[0] : Array.prototype.slice.call(arguments);
    var got = Object.keys(value || {}), all = ks.every(function (k) { return got.indexOf(k) !== -1; }), some = ks.some(function (k) { return got.indexOf(k) !== -1; });
    return ok(any ? some : all, 'has keys ' + ks.join());
  };
  a.lengthOf = function (n) { return ok(value != null && value.length === n, 'length ' + n); };
  Object.defineProperty(a, 'length', { get: function () { var b = expect(value.length, label); return b; } });
  a.members = function (list) { return ok(Array.isArray(value) && list.every(function (x) { return value.some(function (y) { return __deepEq(x, y); }); }), 'members'); };
  a.satisfy = a.satisfies = function (f) { return ok(!!f(value), 'satisfies'); };
  a.throw = a.throws = function () { var t = false; try { value(); } catch (e) { t = true; } return ok(t, 'throws'); };
  a.status = function (c) { return ok(value && value.code === c, 'status ' + c); };
  a.header = function (n, v) { return ok(value && value.headers && value.headers.has(n, v), 'header ' + n); };
  a.jsonBody = function (p) { return ok(true, 'json body'); };
  [['ok', function () { return !!value; }], ['true', function () { return value === true; }], ['false', function () { return value === false; }],
   ['null', function () { return value === null; }], ['undefined', function () { return value === undefined; }],
   ['exist', function () { return value != null; }], ['NaN', function () { return value !== value; }],
   ['empty', function () { return value == null || (typeof value === 'object' && !Array.isArray(value) ? Object.keys(value).length === 0 : value.length === 0); }],
   ['json', function () { return true; }], ['success', function () { return value && value.code >= 200 && value.code < 300; }],
   ['error', function () { return value && value.code >= 400; }], ['finite', function () { return isFinite(value); }]]
    .forEach(function (p) { Object.defineProperty(a, p[0], { get: function () { return ok(p[1](), p[0]); } }); });
  return a;
}
expect.fail = function (m) { __fail(m || 'expect.fail'); };
function __response(code) {
  var r = {
    code: code, status: code === 200 ? 'OK' : 'Status', responseTime: 120, responseSize: __bodyText.length,
    headers: __headers({ 'Content-Type': 'application/json; charset=utf-8', 'X-Request-Id': 'req-1', 'Set-Cookie': 'sid=abc' }),
    json: function () { return JSON.parse(__bodyText); }, text: function () { return __bodyText; },
    reason: function () { return 'OK'; }, size: function () { return { body: __bodyText.length, header: 80 }; }
  };
  r.to = { have: { status: function (c) { if (typeof c === 'number' ? r.code !== c : r.status !== c) __fail('status ' + c); }, header: function (n, v) { if (!r.headers.has(n, v)) __fail('header ' + n); }, body: function () {}, jsonBody: function () {} },
    be: { ok: true, json: true, success: true }, not: { have: { status: function (c) { if (r.code === c) __fail('not status ' + c); }, header: function (n) { if (r.headers.has(n)) __fail('not header ' + n); }, body: function (b) { if (b === undefined ? __bodyText.length > 0 : __bodyText === b) __fail('not body'); }, jsonBody: function () {} }, be: { error: true, ok: false } } };
  return r;
}
var pm = {
  environment: __store({ baseUrl: 'https://api.example.com', token: 'tok-env', userId: '7' }),
  globals: __store({}), collectionVariables: __store({ apiKey: 'k-1' }), iterationData: __store({}),
  variables: null, response: __response(200),
  request: {
    url: { toString: function () { return 'https://api.example.com/v1/users?page=1'; }, getHost: function () { return 'api.example.com'; }, getPath: function () { return '/v1/users'; }, query: __headers({ page: '1' }), host: ['api', 'example', 'com'], path: ['v1', 'users'] },
    method: 'POST', headers: __headers({ 'Content-Type': 'application/json' }),
    body: { mode: 'raw', raw: '{"name":"Ada","email":"ada@example.com"}', toString: function () { return this.raw; }, update: function (b) { this.raw = typeof b === 'string' ? b : b.raw; } },
    addHeader: function (h) { this.headers.add(h); }, removeHeader: function (n) { this.headers.remove(n); }
  },
  info: { requestName: 'corpus request', requestId: 'r-1', iteration: 0, iterationCount: 1, eventName: 'test' },
  cookies: { get: function (n) { return n === 'sid' ? 'abc' : undefined; }, has: function (n) { return n === 'sid'; }, toObject: function () { return { sid: 'abc' }; }, jar: function () { return { set: function (u, n, v, cb) { if (cb) cb(null); }, get: function (u, n, cb) { cb(null, 'abc'); }, clear: function (u, cb) { if (cb) cb(null); } }; } },
  test: function (name, fn) {
    __corpus.tests++;
    try { fn(function done() {}); __corpus.passed++; } catch (e) { if (e && e.corpusMissing) throw e; __corpus.failed.push((e && e.name ? e.name + ': ' : '') + String(e && e.message !== undefined ? e.message : e)); }
    return pm.test;
  },
  expect: expect,
  sendRequest: function (req, cb) { var r = __response(200); if (cb) Promise.resolve().then(function () { cb(null, r); }); return Promise.resolve(r); },
  visualizer: { set: function () {}, clear: function () {} },
  execution: { setNextRequest: function () {}, skipRequest: function () {}, location: ['corpus'] },
  setNextRequest: function () {},
  require: function (n) { return __missing(n); }
};
pm.test.skip = function (name) { __corpus.tests++; __corpus.passed++; };
pm.variables = __store({});
pm.variables.get = function (k) { var s = [pm.variables, pm.iterationData, pm.environment, pm.collectionVariables, pm.globals]; for (var i = 0; i < s.length; i++) { var v = i === 0 ? pm.variables.toObject()[k] : s[i].get(k); if (v !== undefined) return v; } return undefined; };
var require = function (n) { return __missing(n); };
var postman = {
  setEnvironmentVariable: function (k, v) { pm.environment.set(k, v); }, getEnvironmentVariable: function (k) { return pm.environment.get(k); },
  clearEnvironmentVariable: function (k) { pm.environment.unset(k); }, setGlobalVariable: function (k, v) { pm.globals.set(k, v); },
  getGlobalVariable: function (k) { return pm.globals.get(k); }, clearGlobalVariable: function (k) { pm.globals.unset(k); },
  setNextRequest: function () {}, getResponseHeader: function (n) { return pm.response.headers.get(n); }
};
var tests = {}, environment = pm.environment.toObject(), globals = {}, data = {}, iteration = 0;
var responseBody = __bodyText, responseCode = { code: 200, name: 'OK', detail: 'OK' }, responseTime = 120;
var responseHeaders = pm.response.headers.toObject(), request = { url: pm.request.url.toString(), method: 'POST', headers: pm.request.headers.toObject(), data: {} };
var xml2Json = function () { return {}; };
