const CHUNK_FRAMES = 2048;

class AudioCaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._buffer = [];
    this._bufferLength = 0;
    this._targetRate = 16000;
    this._inputRate = sampleRate;
    this._ratio = this._inputRate / this._targetRate;
  }

  process(inputs, outputs, parameters) {
    const input = inputs[0];
    if (!input || !input[0]) return true;

    const channel = input[0];
    const len = channel.length;

    if (Math.abs(this._ratio - 1.0) > 0.01) {
      let srcIdx = 0;
      while (srcIdx < len) {
        const tgtIdx = Math.floor(srcIdx / this._ratio);
        if (tgtIdx < this._bufferLength + CHUNK_FRAMES) {
          this._buffer.push(channel[srcIdx]);
          this._bufferLength++;
        }
        srcIdx += this._ratio;
      }
    } else {
      for (let i = 0; i < len; i++) {
        this._buffer.push(channel[i]);
        this._bufferLength++;
      }
    }

    while (this._bufferLength >= CHUNK_FRAMES) {
      const chunk = this._buffer.splice(0, CHUNK_FRAMES);
      this._bufferLength -= CHUNK_FRAMES;
      this.port.postMessage({
        eventType: 'audio',
        samples: chunk,
        sampleRate: this._targetRate,
      });
    }

    return true;
  }
}

registerProcessor('audio-capture-processor', AudioCaptureProcessor);
