// Summarise a list response: totals, groups and the cheapest item.
const { items = [] } = pm.response.json();
const total = items.reduce((sum, it) => sum + (it.price || 0), 0);
const byName = items.reduce((acc, it) => { (acc[it.name] = acc[it.name] || []).push(it); return acc; }, {});
const cheapest = [...items].sort((a, b) => a.price - b.price)[0];
const report = { count: items.length, total: Math.round(total * 100) / 100, groups: Object.keys(byName).length, cheapest: cheapest && cheapest.name };
console.log(JSON.stringify(report, null, 2));
pm.test('totals add up', () => pm.expect(report.total).to.be.closeTo(12.5, 0.001));
pm.environment.set('report', JSON.stringify(report));
