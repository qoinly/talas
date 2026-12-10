// Defensive reads with optional chaining and nullish defaults.
const j = pm.response.json();
const firstItem = j?.data?.items?.[0]?.name ?? 'none';
const missing = j?.meta?.cursor?.next ?? null;
const count = j.data?.items?.length ?? 0;
pm.test('first item named', () => pm.expect(firstItem).to.equal('a'));
pm.test('no cursor', () => pm.expect(missing).to.be.null);
pm.environment.set('itemCount', count);
