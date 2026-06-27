var o = {a: 1, b: 2, c: 3};
var n = 0;
for (var i = 0; i < 300000; i = i + 1) {
  if (o.hasOwnProperty("b")) n = n + 1;
}
console.log(n);
