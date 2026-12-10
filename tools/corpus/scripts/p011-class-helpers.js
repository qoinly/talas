// A small helper class kept in the script.
class Check {
  constructor(body) { this.body = body; this.errors = []; }
  has(path) {
    const v = path.split('.').reduce((o, k) => (o == null ? undefined : o[k]), this.body);
    if (v === undefined) this.errors.push(`missing ${path}`);
    return this;
  }
  is(path, pred, what) {
    const v = path.split('.').reduce((o, k) => (o == null ? undefined : o[k]), this.body);
    if (!pred(v)) this.errors.push(`${path} is not ${what}`);
    return this;
  }
  get ok() { return this.errors.length === 0; }
}
const c = new Check(pm.response.json()).has('data.id').has('data.email').is('data.items', Array.isArray, 'an array').is('total', Number.isInteger, 'an integer');
pm.test('body passes checks', () => pm.expect(c.ok, c.errors.join(', ')).to.be.true);
