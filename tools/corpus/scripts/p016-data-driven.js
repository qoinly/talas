// Data-driven run: compare the response with the iteration's expected values.
const expected = { status: pm.iterationData.get('expectedStatus') || 200, name: pm.iterationData.get('expectedName') || 'Ada' };
pm.test(`status is ${expected.status}`, () => pm.response.to.have.status(expected.status));
pm.test(`name is ${expected.name}`, () => pm.expect(pm.response.json().name).to.eql(expected.name));
const results = JSON.parse(pm.globals.get('results') || '[]');
results.push({ iteration: pm.info.iteration, ok: pm.response.code === expected.status });
pm.globals.set('results', JSON.stringify(results));
