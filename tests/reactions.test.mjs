import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
const code = await readFile(new URL('../web/reactions.js', import.meta.url), 'utf8');
const {LiveReactions} = await import(`data:text/javascript;base64,${Buffer.from(code).toString('base64')}`);

function fixture() {
  let time = 0, next = 0, allowed = true, clips = ['угу', 'так'];
  const timers = new Map(), played = [], stopped = [];
  const reactions = new LiveReactions({
    now: () => time, eligible: () => allowed, buffers: () => clips,
    schedule: (fn, delay) => { const id = ++next; timers.set(id, {fn, at: time + delay}); return id; },
    unschedule: id => timers.delete(id),
    play: clip => { played.push(clip); return () => stopped.push(clip); },
  });
  const advance = ms => { time += ms; for (const [id, timer] of [...timers]) if (timer.at <= time) { timers.delete(id); timer.fn(); } };
  const utterance = (duration = 1600) => { reactions.speechStart(); advance(duration); reactions.speechEnd(); };
  return {reactions, played, stopped, advance, utterance,
    allow: value => { allowed = value; }, assets: value => { clips = value; }};
}

test('long utterance gets one optional reaction; meaningful answer cancels it', () => {
  const f = fixture(); f.utterance(); f.advance(1100);
  assert.deepEqual(f.played, ['угу']);
  f.reactions.cancel();
  assert.deepEqual(f.stopped, ['угу']);
  f.advance(10000); assert.equal(f.played.length, 1);
});

test('quick speech, quick answer, barge-in, and disabling suppress pending reactions', () => {
  for (const reason of ['quick', 'answer', 'barge-in', 'off']) {
    const f = fixture(); f.utterance(reason === 'quick' ? 500 : 1600);
    if (reason === 'answer') f.reactions.cancel();
    if (reason === 'barge-in') f.reactions.speechStart();
    if (reason === 'off') f.reactions.setEnabled(false);
    f.advance(5000); assert.deepEqual(f.played, [], reason);
  }
});

test('late assets cannot revive an expired reaction and activity gate blocks overlap', () => {
  const f = fixture(); f.assets([]); f.utterance(); f.advance(1100);
  f.assets(['угу']); f.advance(5000); assert.deepEqual(f.played, []);
  const g = fixture(); g.utterance(); g.allow(false); g.advance(1100);
  assert.deepEqual(g.played, []);
});

test('cooldown, skipped turns and alternating clips prevent mechanical repetition', () => {
  const f = fixture(); f.utterance(); f.advance(1100);
  f.utterance(); f.advance(1100); // Alternate opportunity omitted.
  f.utterance(); f.advance(1100); // Still in cooldown.
  assert.deepEqual(f.played, ['угу']);
  f.advance(18000); f.utterance(); f.advance(1100); // Omitted.
  f.utterance(); f.advance(1100);
  assert.deepEqual(f.played, ['угу', 'так']);
});

test('search phrase requires an ongoing search; completed lookup uses neutral thinking and never doubles', () => {
  let time = 0, callback, phase, stops = 0;
  const r = new LiveReactions({now:() => time, eligible:()=>true,
    buffers:p => { phase = p; return ['clip']; }, play:()=>()=>{stops++;},
    schedule:fn=>{ callback=fn; return 1; }, unschedule:()=>{}});
  r.speechStart(); time=1500; r.speechEnd(); r.searchStarted(); callback();
  assert.equal(phase, 'search');
  r.searchFinished(true); assert.equal(stops, 0); // Let a short phrase finish during generation.
  r.cancel(); assert.equal(stops, 1); // User/main answer always wins.
  r.lastPlayedAt=-Infinity; r.opportunities=0;
  r.speechStart(); time+=1500; r.speechEnd(); r.searchStarted(); r.searchFinished(true); callback();
  assert.equal(phase, 'thinking');
});
