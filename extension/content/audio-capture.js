export class AudioCapture {
  constructor(video, onChunk) {
    this.video = video;
    this.onChunk = onChunk;
    this.ctx = null;
    this.source = null;
    this.node = null;
    this.running = false;
  }

  async start() {
    if (this.running) return;

    this.ctx = new (window.AudioContext || window.webkitAudioContext)({
      sampleRate: 16000,
      latencyHint: 'playback',
    });

    const processorUrl = chrome.runtime.getURL('content/audio-processor.js');
    await this.ctx.audioWorklet.addModule(processorUrl);

    this.source = this.ctx.createMediaElementSource(this.video);
    this.node = new AudioWorkletNode(this.ctx, 'audio-capture-processor');
    this.node.port.onmessage = (event) => this._onAudioEvent(event);

    this.source.connect(this.node);
    // Do NOT connect this.node to this.ctx.destination to keep original audio silent
    
    this.running = true;
  }

  _onAudioEvent(event) {
    if (!this.running) return;
    const { eventType, samples, sampleRate } = event.data;
    if (eventType !== 'audio') return;

    const pcm = this._float32ToInt16(samples);
    const b64 = this._arrayBufferToBase64(pcm);

    this.onChunk({
      type: 'AUDIO_CHUNK',
      data: {
        video_time: this.video.currentTime,
        sample_rate: sampleRate,
        pcm: b64,
      },
    });
  }

  _float32ToInt16(float32) {
    const len = float32.length;
    const int16 = new Int16Array(len);
    for (let i = 0; i < len; i++) {
      const s = Math.max(-1, Math.min(1, float32[i]));
      int16[i] = s < 0 ? s * 0x8000 : s * 0x7FFF;
    }
    return int16.buffer;
  }

  _arrayBufferToBase64(buffer) {
    const bytes = new Uint8Array(buffer);
    let binary = '';
    for (let i = 0; i < bytes.length; i++) {
      binary += String.fromCharCode(bytes[i]);
    }
    return btoa(binary);
  }

  stop() {
    this.running = false;
    if (this.node) {
      this.node.disconnect();
      this.node = null;
    }
    if (this.source) {
      this.source.disconnect();
      this.source = null;
    }
    if (this.ctx) {
      this.ctx.close();
      this.ctx = null;
    }
  }
}
