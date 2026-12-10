// Chain two follow-up requests with async/await on pm.sendRequest's promise.
async function run() {
  const base = pm.environment.get('baseUrl');
  const first = await pm.sendRequest(`${base}/v1/users/${pm.environment.get('userId')}`);
  const user = first.json().user;
  const second = await pm.sendRequest({ url: `${base}/v1/users/${user.id}/orders`, method: 'GET' });
  const orders = second.json().items || [];
  pm.environment.set('orderCount', orders.length);
  return orders.length;
}
run().then((n) => console.log('orders', n)).catch((e) => console.log('chain failed', e.message));
