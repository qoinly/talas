// Walk a paginated listing: collect ids and decide whether to request the next page.
const j = pm.response.json();
const page = Number(j.page || 1);
const items = Array.isArray(j.items) ? j.items : (j.data && j.data.items) || [];
const seen = JSON.parse(pm.environment.get('seenIds') || '[]');
for (const it of items) if (!seen.includes(it.id)) seen.push(it.id);
pm.environment.set('seenIds', JSON.stringify(seen));
pm.test('page has items', () => pm.expect(items.length).to.be.above(0));
if (items.length > 0 && page < 5) {
  pm.environment.set('page', page + 1);
  pm.execution.setNextRequest(pm.info.requestName);
} else {
  pm.environment.unset('page');
}
