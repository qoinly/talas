for (var __k in tests) { __corpus.tests++; if (tests[__k]) __corpus.passed++; else __corpus.failed.push('legacy tests[] false'); }
__corpus.failed.forEach(function (m) { console.log('__why ' + String(m).split('\n')[0].slice(0, 120)); });
console.log('__corpus ' + __corpus.tests + ' ' + __corpus.passed);
