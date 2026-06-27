var s = 0;
for (var i = 0; i < 200000; i = i + 1) { var o = {a: i, b: i + 1}; s = s + 1; }
console.log(s);
