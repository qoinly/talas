// A visualizer-style HTML report built with template literals.
const items = pm.response.json().items;
const rows = items.map((it) => `<tr><td>${it.id}</td><td>${it.name}</td><td>${it.price}</td></tr>`).join('');
const html = `<table><thead><tr><th>id</th><th>name</th><th>price</th></tr></thead><tbody>${rows}</tbody></table>`;
pm.visualizer.set(html, { items });
pm.test('report has rows', () => pm.expect((html.match(/<tr>/g) || []).length).to.equal(items.length + 1));
