// Fan out with Promise.all and wrap the callback API in a promise.
const send = (url) => new Promise((resolve, reject) => pm.sendRequest(url, (err, res) => (err ? reject(err) : resolve(res))));
const base = pm.environment.get('baseUrl');
Promise.all([1, 2, 3].map((id) => send(`${base}/v1/items/${id}`)))
  .then((responses) => {
    const codes = responses.map((r) => r.code);
    pm.environment.set('fanoutCodes', codes.join(','));
  })
  .catch((e) => pm.environment.set('fanoutError', String(e)));
