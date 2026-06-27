// A representative pre/post transform (within Talas's 256 array cap): build records
// once, then map/filter/reduce them over many passes. A realistic mix - functions,
// objects, property reads, calls, loops, conditionals, arithmetic, array index/length -
// NOT a rigged arith loop biased toward register-deletable ops.
var make = (n) => { var r = {id: n, score: n * 3 + 1}; return r; };
var weigh = (r) => r.score * 2 - r.id;
var data = [];
for (var i = 0; i < 200; i = i + 1) {
  data.push(make(i));
}
var total = 0;
for (var pass = 0; pass < 500; pass = pass + 1) {
  for (var j = 0; j < data.length; j = j + 1) {
    var r = data[j];
    if (r.score > 300) {
      total = total + weigh(r);
    } else {
      total = total + r.id;
    }
  }
}
console.log(total);
