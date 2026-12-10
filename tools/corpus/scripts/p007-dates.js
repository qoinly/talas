// Check timestamps: parse, compare, format.
const created = new Date(pm.response.json().created_at);
pm.test('created_at parses', () => pm.expect(isNaN(created.getTime())).to.be.false);
const ageDays = (Date.now() - created.getTime()) / 864e5;
pm.test('not in the future', () => pm.expect(ageDays).to.be.at.least(0));
const pad = (x) => String(x).padStart(2, '0');
const stamp = `${created.getUTCFullYear()}-${pad(created.getUTCMonth() + 1)}-${pad(created.getUTCDate())}`;
pm.expect(stamp).to.equal('2024-01-02');
pm.environment.set('lastCreated', created.toISOString());
