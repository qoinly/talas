// Pre-request: choose hosts and flags by environment.
const env = (pm.environment.get('envName') || 'staging').toLowerCase();
const hosts = { local: 'http://localhost:3000', staging: 'https://staging.example.com', production: 'https://api.example.com' };
const host = hosts[env] || hosts.staging;
pm.variables.set('host', host);
switch (env) {
  case 'production': pm.variables.set('timeout', 5000); break;
  case 'local': pm.variables.set('timeout', 60000); break;
  default: pm.variables.set('timeout', 15000);
}
const url = pm.variables.replaceIn('{{host}}/v1/users');
console.log(url);
