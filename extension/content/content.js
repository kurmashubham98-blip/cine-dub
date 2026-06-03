(() => {
  'use strict';

  let video = null;
  let audioCapture = null;
  let audioPlayer = null;
  let subtitleCapture = null;
  let sessionId = null;
  let bgPort = null;

  function findVideo() {
    return document.querySelector('video');
  }

  function isContextValid() {
    return !!chrome.runtime?.id;
  }

  async function init() {
    if (!isContextValid()) return;
    video = findVideo();
    if (!video) return;

    try {
      bgPort = chrome.runtime.connect({ name: 'cine-dub-audio' });

      bgPort.onMessage.addListener((msg) => {
        if (!isContextValid()) return;
        switch (msg.type) {
          case 'dub_chunk':
            audioPlayer?.enqueue(msg.data);
            break;
          case 'flush':
            audioPlayer?.flush();
            break;
          case 'status':
            if (msg.data?.state === 'reconnected') {
              audioPlayer?.flush();
            }
            break;
          case 'dub_binary':
            audioPlayer?.enqueueBinary(msg.data);
            break;
          case 'session_ready':
            sessionId = msg.sessionId;
            break;
          case 'subtitle_replay':
            subtitleCapture?.flush();
            break;
        }
      });

      bgPort.postMessage({ type: 'VIDEO_DETECTED' });
    } catch (e) {
      console.warn('cine-dub: Extension context invalidated. Please refresh the page.');
      return;
    }

    const modules = await Promise.all([
      import(chrome.runtime.getURL('content/audio-capture.js')),
      import(chrome.runtime.getURL('content/audio-player.js')),
      import(chrome.runtime.getURL('content/subtitle-capture.js')),
    ]);

    audioCapture = new modules[0].AudioCapture(video, sendViaPort);
    audioPlayer = new modules[1].AudioPlayer(video);
    subtitleCapture = new modules[2].SubtitleCapture(sendViaPort);

    await audioCapture.start();
    subtitleCapture.start();

    video.addEventListener('seeked', onSeek);
    video.addEventListener('pause', onPause);
    video.addEventListener('play', onPlay);
    video.addEventListener('ratechange', onRateChange);
  }

  function sendViaPort(msg) {
    if (bgPort && isContextValid()) {
      try {
        bgPort.postMessage(msg);
      } catch (e) {
        console.warn('cine-dub: Connection lost. Refresh required.');
      }
    }
  }

  function onSeek() {
    sendViaPort({ type: 'SEEK', data: { video_time: video.currentTime } });
    audioPlayer?.flush();
  }

  function onPause() {
    sendViaPort({ type: 'PAUSE', data: {} });
    audioPlayer?.pause();
  }

  function onPlay() {
    sendViaPort({ type: 'RESUME', data: { video_time: video.currentTime } });
    audioPlayer?.resume();
  }

  function onRateChange() {
    sendViaPort({
      type: 'SPEED_CHANGE',
      data: { rate: video.playbackRate },
    });
  }

  const observer = new MutationObserver(() => {
    if (!video || !document.contains(video)) {
      video = findVideo();
      if (video) init();
    }
  });
  observer.observe(document.body, { childList: true, subtree: true });

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
