// Listening sounds have their own lifecycle; they never enter response audio/history.
export class LiveReactions {
  constructor({eligible, buffers, play, now = () => performance.now(),
               delay = 1100, minimumSpeech = 1400, cooldown = 18000,
               schedule = (fn, ms) => setTimeout(fn, ms), unschedule = id => clearTimeout(id)}) {
    Object.assign(this, {eligible, buffers, play, now, delay, minimumSpeech, cooldown, schedule, unschedule});
    this.enabled = true;
    this.generation = 0;
    this.lastPlayedAt = -Infinity;
    this.opportunities = 0;
    this.lastClip = -1;
    this.speechBeganAt = null;
    this.phase = 'waiting';
  }
  cancel() {
    this.generation += 1;
    this.unschedule(this.timer);
    this.timer = null;
    this.stopPlaying?.();
    this.stopPlaying = null;
  }
  setEnabled(value) { this.enabled = value; if (!value) this.cancel(); }
  speechStart() { this.cancel(); this.phase = 'waiting'; this.speechBeganAt = this.now(); }
  searchStarted() { this.phase = 'search'; }
  searchFinished(searched) { this.phase = searched ? 'thinking' : 'waiting'; }
  speechEnd() {
    const duration = this.speechBeganAt == null ? 0 : this.now() - this.speechBeganAt;
    this.speechBeganAt = null;
    this.cancel();
    if (!this.enabled || duration < this.minimumSpeech) return;
    this.opportunities += 1;
    if (this.opportunities % 2 === 0) return;
    const generation = this.generation;
    this.timer = this.schedule(() => {
      this.timer = null;
      if (generation !== this.generation || !this.enabled || !this.eligible()
          || this.now() - this.lastPlayedAt < this.cooldown) return;
      const available = this.buffers(this.phase);
      if (!available.length) return; // Do not await a late fetch/decode and play out of turn.
      this.lastClip = (this.lastClip + 1) % available.length;
      this.lastPlayedAt = this.now();
      this.stopPlaying = this.play(available[this.lastClip]);
    }, this.delay);
  }
}
