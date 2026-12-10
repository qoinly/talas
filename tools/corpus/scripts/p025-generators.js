// A generator to page through items in chunks.
function* chunks(list, size) {
  for (let i = 0; i < list.length; i += size) yield list.slice(i, i + size);
}
const ids = Array.from({ length: 23 }, (_, i) => i + 1);
const batches = [];
for (const c of chunks(ids, 5)) batches.push(c.join('|'));
pm.test('five batches', () => pm.expect(batches).to.have.lengthOf(5));
pm.environment.set('batches', JSON.stringify(batches));
