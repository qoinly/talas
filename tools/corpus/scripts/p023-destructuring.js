// Destructuring, rest and spread over the response.
const { data: { id, name, ...rest }, items: [first, ...others], total = 0 } = pm.response.json();
pm.test('destructured', () => {
  pm.expect(id).to.equal(7);
  pm.expect(name).to.equal('Ada');
  pm.expect(rest).to.have.property('email');
  pm.expect(first.id).to.equal(1);
  pm.expect(others).to.have.lengthOf(1);
});
const merged = { ...rest, id, total, extra: [...others.map((o) => o.id)] };
pm.environment.set('merged', JSON.stringify(merged));
