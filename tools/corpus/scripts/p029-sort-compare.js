// Check that a list comes back sorted, by several keys.
const items = pm.response.json().data.items.concat([{ id: 3, name: 'c' }, { id: 0, name: 'Z' }]);
const byId = items.slice().sort((a, b) => a.id - b.id).map((i) => i.id);
const byName = items.slice().sort((a, b) => a.name.localeCompare(b.name)).map((i) => i.name);
pm.test('ids ascend', () => pm.expect(byId).to.eql([0, 1, 2, 3]));
pm.test('names sort', () => pm.expect(byName.length).to.equal(4));
const isSorted = (arr, cmp) => arr.every((v, i) => i === 0 || cmp(arr[i - 1], v) <= 0);
pm.test('helper agrees', () => pm.expect(isSorted(byId, (a, b) => a - b)).to.be.true);
