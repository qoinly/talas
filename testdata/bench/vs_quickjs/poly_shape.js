var f = (o) => o.v;
var a = {v: 1};
var b = {w: 0, v: 2};
var c = {x: 0, y: 0, v: 3};
var sum = 0;
for (var i = 0; i < 150000; i = i + 1) {
  sum = sum + f(a) + f(b) + f(c);
}
console.log(sum);
