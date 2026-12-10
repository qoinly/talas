// Pre-request: generate test data for a signup request.
const pick = (list) => list[Math.floor(Math.random() * list.length)];
const first = pick(['ada', 'grace', 'alan', 'edsger', 'barbara']);
const n = Math.floor(Math.random() * 1e6).toString().padStart(6, '0');
const email = `${first}.${n}@example.test`;
const password = Array.from({ length: 16 }, () => String.fromCharCode(33 + Math.floor(Math.random() * 94))).join('');
const birth = new Date(Date.UTC(1970 + Math.floor(Math.random() * 30), Math.floor(Math.random() * 12), 1 + Math.floor(Math.random() * 28)));
pm.variables.set('email', email);
pm.variables.set('password', password);
pm.variables.set('birthDate', birth.toISOString().slice(0, 10));
pm.request.body.update(JSON.stringify({ email, password, birthDate: birth.toISOString().slice(0, 10) }));
