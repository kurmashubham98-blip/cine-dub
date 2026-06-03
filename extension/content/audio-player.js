export class AudioPlayer {
  constructor(video) {
    this.video = video;
    this.ctx = null;
    this.queue = [];
    this._activeNodes = new Set();
    this._playing = false;
    this._rafId = null;
    this._lookahead = 0.5;
    this._sampleRate = 24000;
  }

  enqueue(data) {
    const pcm = this._hexToFloat32(data.opus_data);
    if (pcm.length === 0) return;
    const chunk = {
      startTime: data.start_video_time,
      endTime: data.end_video_time,
      pcm,
      sampleRate: data.sample_rate || this._sampleRate,
      speakerId: data.speaker_id,
    };
    this._insertSorted(chunk);
    if (this._playing && this._rafId === null) {
      this._schedule();
    }
  }

  enqueueBinary(data) {
    if (!data || data.byteLength < 4) return;
    const view = new DataView(data);
    const magic = String.fromCharCode(
      view.getUint8(0), view.getUint8(1),
      view.getUint8(2), view.getUint8(3)
    );
    if (magic !== 'CINE') return;
    const videoTime = view.getFloat64(4, true);
    const sampleRate = view.getUint32(12, true);
    const pcmBytes = new Uint8Array(data, 16);
    const pcm = new Float32Array(pcmBytes.length / 2);
    for (let i = 0; i < pcm.length; i++) {
      pcm[i] = pcmBytes[i * 2] | (pcmBytes[i * 2 + 1] << 8);
      pcm[i] = pcm[i] / 32768.0;
    }
    const chunk = {
      startTime: videoTime,
      endTime: videoTime + (pcm.length / sampleRate),
      pcm,
      sampleRate,
      speakerId: 'binary',
    };
    this._insertSorted(chunk);
    if (this._playing && this._rafId === null) {
      this._schedule();
    }
  }

  flush() {
    this._stopAll();
    this.queue = [];
    if (this._rafId) {
      cancelAnimationFrame(this._rafId);
      this._rafId = null;
    }
  }

  pause() {
    if (!this._playing) return;
    this._playing = false;
    if (this._rafId) {
      cancelAnimationFrame(this._rafId);
      this._rafId = null;
    }
    this._stopAll();
  }

  resume() {
    if (this._playing) return;
    this._playing = true;
    if (this.video.paused) return;
    this._initContext();
    this._schedule();
  }

  _initContext() {
    if (this.ctx && this.ctx.state !== 'closed') return;
    this.ctx = new (window.AudioContext || window.webkitAudioContext)({
      latencyHint: 'playback',
    });
  }

  _schedule() {
    if (!this._playing || this.video.paused) {
      this._rafId = null;
      return;
    }
    const now = this.video.currentTime;
    const playbackRate = Math.max(0.25, this.video.playbackRate || 1);

    while (this.queue.length > 0) {
      const chunk = this.queue[0];
      if (chunk.startTime > now + this._lookahead) break;
      this.queue.shift();
      this._playChunk(chunk, now, playbackRate);
    }

    if (this.queue.length > 0) {
      this._rafId = requestAnimationFrame(() => this._schedule());
    } else {
      this._rafId = null;
    }
  }

  _playChunk(chunk, videoNow, playbackRate) {
    this._initContext();
    const ctx = this.ctx;
    if (ctx.state === 'suspended') {
      ctx.resume();
    }
    const delay = Math.max(0, (chunk.startTime - videoNow) / playbackRate);

    const buffer = ctx.createBuffer(1, chunk.pcm.length, chunk.sampleRate);
    buffer.getChannelData(0).set(chunk.pcm);

    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(ctx.destination);

    const scheduledTime = ctx.currentTime + delay;
    try {
      source.start(scheduledTime);
    } catch {
      return;
    }

    this._activeNodes.add(source);
    source.onended = () => {
      this._activeNodes.delete(source);
    };
  }

  _stopAll() {
    for (const node of this._activeNodes) {
      try {
        node.stop();
      } catch {
      }
      try {
        node.disconnect();
      } catch {
      }
    }
    this._activeNodes.clear();
  }

  _insertSorted(chunk) {
    let lo = 0;
    let hi = this.queue.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (this.queue[mid].startTime < chunk.startTime) lo = mid + 1;
      else hi = mid;
    }
    this.queue.splice(lo, 0, chunk);
  }

  _hexToFloat32(hex) {
    if (!hex || typeof hex !== 'string' || hex.length < 2) {
      return new Float32Array(0);
    }
    try {
      const bytes = new Uint8Array(
        hex.match(/.{1,2}/g).map((b) => parseInt(b, 16))
      );
      return new Float32Array(
        bytes.buffer, bytes.byteOffset, bytes.byteLength / 4
      );
    } catch {
      return new Float32Array(0);
    }
  }
}
