var f = () => {
  var s = 0;
  var a = 5;
  var b = 7;
  for (var i = 0; i < 400000; i = i + 1) { s = s + a + b; }
  return s;
};
console.log(f());
