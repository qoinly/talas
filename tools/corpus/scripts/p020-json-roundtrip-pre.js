// Pre-request: rewrite the JSON body (add fields, drop nulls, sort keys).
const body = JSON.parse(pm.request.body.raw || '{}');
body.requestedAt = new Date().toISOString();
body.clientId = pm.collectionVariables.get('apiKey');
body.tags = (body.tags || []).concat(['corpus']);
const clean = (o) => Object.keys(o).sort().reduce((acc, k) => { if (o[k] !== null && o[k] !== undefined) acc[k] = o[k]; return acc; }, {});
pm.request.body.update(JSON.stringify(clean(body)));
pm.test('body rewritten', () => pm.expect(JSON.parse(pm.request.body.raw)).to.have.all.keys('clientId', 'email', 'name', 'requestedAt', 'tags'));
