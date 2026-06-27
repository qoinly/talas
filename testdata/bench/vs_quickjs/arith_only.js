var a = 5;
var b = 7;
var s = 0;
for (var i = 0; i < 400000; i = i + 1) { s = s + a + b; }
console.log(s);
