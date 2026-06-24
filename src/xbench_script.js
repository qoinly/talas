var base = 100 + 200 + 300;
var greeting = "user" + "_" + "alice";
var nums = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
var pick = (i) => nums[i] + base;
var total = pick(0) + pick(3) + pick(9);
var fallback = nums[99] || base;
var label = greeting + ":" + total + ":" + nums.length + ":" + fallback;
console.log(label);
