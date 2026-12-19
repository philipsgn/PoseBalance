import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";

const code = await readFile(new URL("../web/static/breath-room.js", import.meta.url));
const {GuideTiming} = await import("data:text/javascript;base64," + code.toString("base64"));
const mirror = await readFile(new URL("../web/static/coach-mirror.js", import.meta.url));
const {shoulderTilt} = await import("data:text/javascript;base64," + mirror.toString("base64"));
for (const slope of [-.25,0,.25]) {
  const a = [50,20], b = [150,20+100*slope];
  assert.equal(shoulderTilt(a,b), Math.atan(slope));
  assert.equal(shoulderTilt(b,a), Math.atan(slope));
}
const timing = new GuideTiming([4, 2, 6].map(seconds => ({seconds})));

function sample(direction, band = "chest") {
  timing.reset();
  const results = [];
  for (let i = 0; i < 150; i++) {
    const seconds = i * .23;
    const phase = seconds % 12;
    const trend = phase < 4 ? direction : phase < 6 ? 0 : -direction;
    results.push(timing.compare(seconds, {trend, band}));
  }
  return results;
}

for (const sign of [1, -1, 0]) {
  const results = sample(sign);
  assert.ok(results.slice(0, 30).every(value => value === "close"));
  const expected = sign === 1 ? "aligned" : sign === -1 ? "opposite" : "close";
  assert.ok(results.slice(-50).every(value => value === expected));
}
sample(-1);
assert.equal(timing.compare(34.6, {trend:1, band:"abdomen"}), "close");
sample(1);
assert.equal(timing.compare(42, {trend:1, band:"chest"}), "close");
timing.reset();
for (let i = 0; i < 120; i++) {
  const phase = i * .25 % 12;
  const trend = phase >= 4 && phase < 6 ? -1 : 1;
  assert.equal(timing.compare(i * .25, {trend, band:"chest"}), "close");
}
console.log("PASS: aligned, inverted, still, band switch, stale and ambiguous motion");
