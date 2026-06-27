var sum = 0;
for (var i = 0; i < 150000; i = i + 1) {
  var o = {a: i, b: i + 1};
  o.a = o.a + 1;
  sum = sum + o.a + o.b;
}
console.log(sum);
