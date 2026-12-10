// Track ids across runs with Map and Set.
const items = pm.response.json().items;
const byId = new Map(items.map((it) => [it.id, it]));
const ids = new Set(JSON.parse(pm.globals.get('allIds') || '[]'));
items.forEach((it) => ids.add(it.id));
pm.globals.set('allIds', JSON.stringify([...ids]));
pm.test('ids unique', () => pm.expect(byId.size).to.equal(items.length));
for (const [id, it] of byId) if (typeof it.price !== 'number') throw new Error(`item ${id} has no price`);
