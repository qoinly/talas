// Validate a response shape without a schema library.
const user = pm.response.json().user;
const shape = { id: 'number', name: 'string', email: 'string', roles: 'array' };
const problems = [];
for (const [key, type] of Object.entries(shape)) {
  const v = user[key];
  const actual = Array.isArray(v) ? 'array' : v === null ? 'null' : typeof v;
  if (actual !== type) problems.push(`${key}: expected ${type}, got ${actual}`);
}
pm.test('user has the expected shape', () => pm.expect(problems, problems.join('; ')).to.be.empty);
pm.test('email looks valid', () => pm.expect(user.email).to.match(/^[^@\s]+@[^@\s]+\.[a-z]{2,}$/i));
