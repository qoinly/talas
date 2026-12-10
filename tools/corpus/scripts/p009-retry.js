// Retry a flaky request a few times before giving up.
const attempts = Number(pm.environment.get('attempts') || 0);
const code = pm.response.code;
if (code >= 500 && attempts < 3) {
  pm.environment.set('attempts', attempts + 1);
  console.log(`retry ${attempts + 1} after ${code}`);
  pm.execution.setNextRequest(pm.info.requestName);
} else {
  pm.environment.unset('attempts');
  pm.test('eventually succeeds', () => pm.expect(code).to.be.below(500));
}
