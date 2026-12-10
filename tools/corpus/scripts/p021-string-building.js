// Build a CSV export of the items, the kind of string work a report script does.
const items = pm.response.json().items;
let csv = 'id,name,price\n';
for (let r = 0; r < 200; r++) {
  for (const it of items) csv += `${it.id + r * 10},"${String(it.name).replace(/"/g, '""')}",${it.price.toFixed(2)}\n`;
}
pm.test('csv has every row', () => pm.expect(csv.trim().split('\n').length).to.equal(1 + 200 * items.length));
pm.environment.set('csvBytes', csv.length);
