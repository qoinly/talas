// Money and number checks.
const items = pm.response.json().items;
const total = items.reduce((s, i) => s + i.price, 0);
const fmt = (n) => n.toFixed(2).replace(/\B(?=(\d{3})+(?!\d))/g, ',');
pm.test('formatted total', () => pm.expect(fmt(total)).to.equal('12.50'));
pm.test('big numbers group', () => pm.expect(fmt(1234567.891)).to.equal('1,234,567.89'));
pm.test('integers', () => pm.expect(Number.isInteger(parseInt('42px', 10))).to.be.true);
pm.test('float parse', () => pm.expect(parseFloat('3.5e2')).to.equal(350));
