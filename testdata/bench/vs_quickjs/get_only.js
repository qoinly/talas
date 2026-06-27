var o = {a: 5, b: 7};
var s = 0;
for (var i = 0; i < 400000; i = i + 1) { s = s + o.a + o.b; }
console.log(s);
