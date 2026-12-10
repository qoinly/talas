// Pull values out of text with regular expressions.
const text = pm.response.text();
const token = (text.match(/"token"\s*:\s*"([^"]+)"/) || [])[1];
const emails = [...text.matchAll(/[\w.+-]+@[\w-]+\.[\w.]+/g)].map((m) => m[0]);
pm.test('token found', () => pm.expect(token).to.equal('tok-123'));
pm.test('emails found', () => pm.expect(emails.length).to.be.at.least(1));
const csrf = /name="csrf" value="([^"]*)"/.exec('<input name="csrf" value="xyz">');
pm.environment.set('csrf', csrf ? csrf[1] : '');
