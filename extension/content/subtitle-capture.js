export class SubtitleCapture {
  constructor(sendMessage) {
    this.sendMessage = sendMessage;
    this._trackObserver = null;
    this._overlayObserver = null;
    this._sendTimer = null;
    this._cachedCues = [];
    this._lastSendMs = 0;
    this._sendIntervalMs = 2000;
    this._ytCaptured = false;
  }

  start() {
    this._observeTracks();
    this._interceptNetwork();
    this._scrapeCaptionOverlay();
    this._captureYouTube();
    this._startPeriodicSend();
  }

  flush() {
    if (this._cachedCues.length > 0) {
      this._sendCues();
    }
  }

  stop() {
    if (this._trackObserver) this._trackObserver.disconnect();
    if (this._overlayObserver) this._overlayObserver.disconnect();
    if (this._sendTimer) {
      clearInterval(this._sendTimer);
      this._sendTimer = null;
    }
    this._cachedCues = [];
  }

  _observeTracks() {
    const tracks = document.querySelectorAll('track[kind="subtitles"], track[kind="captions"]');
    tracks.forEach((t) => this._hookTrack(t));

    this._trackObserver = new MutationObserver((mutations) => {
      for (const m of mutations) {
        for (const node of m.addedNodes) {
          if (node.tagName === 'TRACK') {
            this._hookTrack(node);
          }
        }
      }
    });
    this._trackObserver.observe(document.body, { childList: true, subtree: true });
  }

  _hookTrack(trackEl) {
    const t = trackEl.track;
    if (!t) return;
    t.mode = 'hidden';
    t.addEventListener('cuechange', () => {
      const cues = Array.from(t.cues || []).map((cue) => ({
        text: cue.text,
        start: cue.startTime * 1000,
        end: cue.endTime * 1000,
      }));
      this._mergeCues(cues);
    });
  }

  _mergeCues(cues) {
    if (cues.length === 0) return;
    const existing = new Set(
      this._cachedCues.map((c) => `${c.start}-${c.end}-${c.text}`)
    );
    for (const cue of cues) {
      const key = `${cue.start}-${cue.end}-${cue.text}`;
      if (!existing.has(key)) {
        existing.add(key);
        this._cachedCues.push(cue);
      }
    }
  }

  _interceptNetwork() {
    const self = this;
    const originalFetch = window.fetch;

    window.fetch = async function (url, init) {
      if (typeof url === 'string' && /\.(vtt|srt|ttml|dfxp)(\?|$)/i.test(url)) {
        try {
          const resp = await originalFetch(url, init);
          const clone = resp.clone();
          const text = await clone.text();
          const ext = url.match(/\.(vtt|srt|ttml|dfxp)/i)?.[1]?.toLowerCase() || 'vtt';
          self.sendMessage({
            type: 'SUBTITLE_PAYLOAD',
            data: { text, format: ext, url },
          });
          return resp;
        } catch {
          return originalFetch(url, init);
        }
      }
      return originalFetch(url, init);
    };

    const originalXHROpen = XMLHttpRequest.prototype.open;
    XMLHttpRequest.prototype.open = function (method, url) {
      if (typeof url === 'string' && /\.(vtt|srt|ttml|dfxp)(\?|$)/i.test(url)) {
        this.addEventListener('load', () => {
          const text = this.responseText;
          const ext = url.match(/\.(vtt|srt|ttml|dfxp)/i)?.[1]?.toLowerCase() || 'vtt';
          self.sendMessage({
            type: 'SUBTITLE_PAYLOAD',
            data: { text, format: ext, url },
          });
        });
      }
      return originalXHROpen.apply(this, arguments);
    };
  }

  _scrapeCaptionOverlay() {
    const selectors = [
      '.captions-text span',
      '.player-captions-text span',
      '.caption-window span',
      '.subtitle-text',
      '.ytp-caption-segment',
      '[class*="caption"] [class*="text"]',
      '[class*="subtitle"] [class*="text"]',
      'textarea.captcha',
    ];

    const scrape = () => {
      for (const sel of selectors) {
        const els = document.querySelectorAll(sel);
        if (els.length > 0) {
          const combined = Array.from(els).map((el) => el.textContent).join(' ').trim();
          if (combined) {
            this._cachedCues.push({
              text: combined,
              start: 0,
              end: 0,
            });
          }
          return;
        }
      }
    };

    this._overlayObserver = new MutationObserver(scrape);
    this._overlayObserver.observe(document.body, {
      childList: true,
      subtree: true,
      characterData: true,
    });
  }

  _captureYouTube() {
    try {
      if (window.location.hostname.includes('youtube.com') && window.ytplayer) {
        const check = () => {
          if (window.ytplayer?.config?.args?.player_response) {
            try {
              const data = JSON.parse(
                decodeURIComponent(window.ytplayer.config.args.player_response)
              );
              const captions =
                data?.captions?.playerCaptionsTracklistRenderer?.captionTracks;
              if (captions && !this._ytCaptured) {
                this._ytCaptured = true;
                for (const track of captions) {
                  if (track.kind !== 'asr' && track.baseUrl) {
                    this.sendMessage({
                      type: 'SUBTITLE_PAYLOAD',
                      data: { url: track.baseUrl, format: 'vtt' },
                    });
                  }
                }
              }
            } catch {
            }
          }
        };
        const observer = new MutationObserver(check);
        observer.observe(document.getElementById('movie_player') || document.body, {
          childList: true,
          subtree: true,
        });
        setTimeout(check, 2000);
      }
    } catch {
    }
  }

  _startPeriodicSend() {
    this._sendTimer = setInterval(() => {
      if (this._cachedCues.length > 0) {
        this._sendCues();
      }
    }, this._sendIntervalMs);
  }

  _sendCues() {
    if (this._cachedCues.length === 0) return;
    const cues = this._cachedCues.splice(0);
    this.sendMessage({
      type: 'SUBTITLE_PAYLOAD',
      data: { cues },
    });
  }
}
