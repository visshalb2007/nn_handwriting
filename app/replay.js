/* Training-replay controller: epoch scrubbing, play/pause, speed.
 * The selected epoch is broadcast to the app, which loads the real checkpoint
 * parameters for inference, network visualization and weight inspection.
 */

import { $, clamp, setText } from "./ui.js";

export class ReplayController {
  constructor({ onEpochChange, onPlayStateChange, onNeedTick }) {
    this.onEpochChange = onEpochChange || (() => {});
    this.onPlayStateChange = onPlayStateChange || (() => {});
    this.onNeedTick = onNeedTick || (() => {});
    this.slider = $("epochSlider");
    this.epochCurrent = $("epochCurrent");
    this.epochTotal = $("epochTotal");
    this.sliderEnd = $("sliderEnd");
    this.replayBtn = $("replayBtn");
    this.replayLabel = $("replayLabel");
    this.replayGlyph = $("replayGlyph");
    this.trainLossStat = $("trainLossStat");
    this.trainAccStat = $("trainAccStat");
    this.evalLossStat = $("evalLossStat");
    this.evalAccStat = $("evalAccStat");
    this.evalLossLabel = $("evalLossLabel");
    this.evalAccLabel = $("evalAccLabel");
    this.liveCkptBadge = $("liveCkptBadge");
    this.replayNote = $("replayNote");
    this.speedButtons = Array.from(document.querySelectorAll("#speedControl [data-speed]"));
    this.session = null;
    this.epoch = 0;
    this.playing = false;
    this.speed = 1;
    this.accum = 0;
    this.reducedMotion = false;
    this.slider.addEventListener("input", () => {
      if (this.playing) this.stop();
      this.goTo(Number(this.slider.value));
    });
    this.replayBtn.addEventListener("click", () => this.togglePlay());
    this.speedButtons.forEach((btn) => {
      btn.addEventListener("click", () => this.setSpeed(Number(btn.dataset.speed)));
    });
  }

  setReducedMotion(value) {
    this.reducedMotion = !!value;
  }

  setSession(session) {
    this.stop(false);
    this.session = session;
    this.epoch = session.finalEpoch;
    this.accum = 0;
    const max = session.finalEpoch;
    this.slider.min = "0";
    this.slider.max = String(max);
    this.sliderEnd.textContent = `${max} · final`;
    setText(this.epochTotal, String(max));
    this._updateStats();
    this._updatePlayButton();
  }

  _evalKeys() {
    const key = this.session.meta.eval_metric_key === "test" ? "test" : "val";
    const name = this.session.meta.eval_name || (key === "test" ? "Test" : "Val");
    return { key, name };
  }

  _updateStats() {
    const s = this.session;
    if (!s) return;
    const { key, name } = this._evalKeys();
    const e = this.epoch;
    const entry = s.history[e];
    setText(this.epochCurrent, String(e));
    this.slider.value = String(e);
    const pct = s.finalEpoch > 0 ? (e / s.finalEpoch) * 100 : 100;
    this.slider.style.setProperty("--fill", `${pct.toFixed(2)}%`);
    const evalAcc = entry[`${key}_acc`];
    const evalLoss = entry[`${key}_loss`];
    this.slider.setAttribute(
      "aria-valuetext",
      `Epoch ${e} of ${s.finalEpoch}. Train loss ${entry.train_loss.toFixed(4)}, ${name.toLowerCase()} accuracy ${(evalAcc * 100).toFixed(2)} percent.`
    );
    setText(this.trainLossStat, entry.train_loss.toFixed(4));
    setText(this.trainAccStat, `${(entry.train_acc * 100).toFixed(1)}%`);
    setText(this.evalLossLabel, `${name} loss`);
    setText(this.evalAccLabel, `${name} acc`);
    setText(this.evalLossStat, evalLoss.toFixed(4));
    setText(this.evalAccStat, `${(evalAcc * 100).toFixed(1)}%`);
    const isFinal = e === s.finalEpoch;
    this.liveCkptBadge.hidden = isFinal;
    if (!isFinal) setText(this.liveCkptBadge, `epoch ${e} · live checkpoint`);
    setText(
      this.replayNote,
      isFinal
        ? "Live inference uses the final exported weights."
        : "Earlier epoch loaded: live inference uses this checkpoint."
    );
  }

  _updatePlayButton() {
    this.replayBtn.setAttribute("aria-pressed", this.playing ? "true" : "false");
    this.replayBtn.classList.toggle("is-active", this.playing);
    setText(this.replayLabel, this.playing ? "Pause" : "Replay");
    setText(this.replayGlyph, this.playing ? "\u275A\u275A" : "\u25B7");
    this.replayBtn.title = this.playing
      ? "Pause the training replay (Space)"
      : "Play the training replay from the selected epoch (Space)";
    this.speedButtons.forEach((btn) => {
      const on = Number(btn.dataset.speed) === this.speed;
      btn.classList.toggle("is-active", on);
      btn.setAttribute("aria-pressed", on ? "true" : "false");
    });
  }

  setEpochExternal(epoch, { notify = false } = {}) {
    if (!this.session) return;
    const next = clamp(Math.round(Number(epoch) || 0), 0, this.session.finalEpoch);
    this.epoch = next;
    this._updateStats();
    if (notify) this.onEpochChange(next);
  }

  goTo(epoch, { notify = true } = {}) {
    if (!this.session) return;
    const next = clamp(Math.round(Number(epoch) || 0), 0, this.session.finalEpoch);
    this.epoch = next;
    this._updateStats();
    if (notify) this.onEpochChange(next);
  }

  nudge(delta) {
    if (!this.session) return;
    if (this.playing) this.stop();
    this.goTo(this.epoch + delta);
  }

  togglePlay() {
    if (this.playing) this.stop();
    else this.play();
  }

  play() {
    if (!this.session) return;
    if (this.session.finalEpoch <= 0) return;
    if (this.epoch >= this.session.finalEpoch) {
      this.epoch = 0;
      this._updateStats();
      this.onEpochChange(0);
    }
    this.playing = true;
    this.accum = 0;
    this._updatePlayButton();
    this.onPlayStateChange(true);
    this.onNeedTick();
  }

  stop(notify = true) {
    if (!this.playing) return;
    this.playing = false;
    this._updatePlayButton();
    if (notify) this.onPlayStateChange(false);
  }

  setSpeed(speed) {
    if (![0.5, 1, 2].includes(speed)) return;
    this.speed = speed;
    this._updatePlayButton();
  }

  stepInterval() {
    const base = this.reducedMotion ? 0.32 : 0.13;
    return base / this.speed;
  }

  /** Called from the app's master animation loop; returns true while playing. */
  onFrame(dt) {
    if (!this.playing || !this.session) return false;
    this.accum += dt;
    const interval = this.stepInterval();
    let guard = 0;
    while (this.playing && this.accum >= interval && guard++ < 8) {
      this.accum -= interval;
      if (this.epoch >= this.session.finalEpoch) {
        this.stop();
        break;
      }
      this.goTo(this.epoch + 1);
      if (this.epoch >= this.session.finalEpoch) {
        this.stop();
        break;
      }
    }
    return this.playing;
  }
}
