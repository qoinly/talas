// Closures and memoisation in a helper library kept in a collection variable.
const lib = (() => {
  const cache = {};
  const memo = (f) => (x) => (x in cache ? cache[x] : (cache[x] = f(x)));
  const slug = memo((s) => String(s).toLowerCase().trim().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, ''));
  let calls = 0;
  return { slug, count: () => ++calls };
})();
const names = pm.response.json().items.map((i) => lib.slug(i.name + ' Item!'));
lib.count(); lib.count();
pm.test('slugs', () => pm.expect(names).to.eql(['a-item', 'b-item']));
pm.test('counter', () => pm.expect(lib.count()).to.equal(3));
