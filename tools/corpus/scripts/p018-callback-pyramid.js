// Nested sendRequest callbacks, the pattern older collections use.
const base = pm.environment.get('baseUrl');
pm.sendRequest(base + '/v1/session', function (err, res) {
  if (err) return console.log(err);
  var sid = res.json().token;
  pm.sendRequest({ url: base + '/v1/me', header: { Authorization: 'Bearer ' + sid } }, function (err2, res2) {
    if (err2) return console.log(err2);
    var me = res2.json().user;
    pm.sendRequest(base + '/v1/users/' + me.id + '/settings', function (err3, res3) {
      pm.environment.set('settingsLoaded', !err3 && res3.code === 200);
    });
  });
});
