(() => {
  'use strict';

  const statusDot = document.getElementById('statusDot');
  const statusText = document.getElementById('statusText');
  const deviceVal = document.getElementById('deviceVal');
  const engineVal = document.getElementById('engineVal');
  const vramVal = document.getElementById('vramVal');
  const voiceMode = document.getElementById('voiceMode');
  const srcLang = document.getElementById('srcLang');
  const tgtLang = document.getElementById('tgtLang');

  async function refreshStatus() {
    try {
      const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
      if (!tab) return;
      const resp = await chrome.runtime.sendMessage({ type: 'GET_STATUS', tabId: tab.id });
      if (resp?.connected) {
        statusDot.className = 'status-dot on';
        statusText.textContent = 'Connected';
      } else {
        statusDot.className = 'status-dot off';
        statusText.textContent = 'Disconnected';
      }
    } catch (e) {
      statusDot.className = 'status-dot off';
      statusText.textContent = 'Disconnected';
    }
  }

  async function fetchBackendInfo() {
    try {
      const resp = await fetch('http://localhost:8765/health');
      const data = await resp.json();
      deviceVal.textContent = data.device || '—';
      engineVal.textContent = data.tts_engine || '—';
      vramVal.textContent = data.vram_gb ? `${data.vram_gb} GB` : '—';
    } catch {
      deviceVal.textContent = 'offline';
      engineVal.textContent = '—';
      vramVal.textContent = '—';
    }
  }

  async function sendToActiveTab(type, data = {}) {
    try {
      const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
      if (!tab) return;
      chrome.runtime.sendMessage({ type, tabId: tab.id, data });
    } catch (e) {
      console.error('Failed to send to background:', e);
    }
  }

  chrome.storage.local.get(['voiceMode', 'srcLang', 'tgtLang'], (stored) => {
    const mode = stored.voiceMode || 'fidelity';
    document.querySelectorAll('.toggle-btn').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.mode === mode);
    });
    if (stored.srcLang) srcLang.value = stored.srcLang;
    if (stored.tgtLang) tgtLang.value = stored.tgtLang;

    sendToActiveTab('VOICE_MODE', { mode });
    sendToActiveTab('CONFIG', { src_lang: srcLang.value, tgt_lang: tgtLang.value });
  });

  voiceMode.addEventListener('click', (e) => {
    const btn = e.target.closest('.toggle-btn');
    if (!btn) return;
    const mode = btn.dataset.mode;
    document.querySelectorAll('.toggle-btn').forEach((b) => b.classList.toggle('active', b === btn));
    chrome.storage.local.set({ voiceMode: mode });
    sendToActiveTab('VOICE_MODE', { mode });
  });

  srcLang.addEventListener('change', () => {
    chrome.storage.local.set({ srcLang: srcLang.value });
    sendToActiveTab('CONFIG', { src_lang: srcLang.value });
  });

  tgtLang.addEventListener('change', () => {
    chrome.storage.local.set({ tgtLang: tgtLang.value });
    sendToActiveTab('CONFIG', { tgt_lang: tgtLang.value });
  });

  refreshStatus();
  fetchBackendInfo();
  setInterval(refreshStatus, 2000);
  setInterval(fetchBackendInfo, 5000);
})();
