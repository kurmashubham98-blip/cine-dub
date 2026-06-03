const WS_URL = 'ws://localhost:8765';

class DubClient {
  constructor(tabId) {
    this.ws = null;
    this.tabId = tabId;
    this.sessionId = `tab_${tabId}_${Date.now()}`;
    this.reconnectTimer = null;
    this.port = null;
  }

  async connect() {
    return new Promise((resolve, reject) => {
      this.ws = new WebSocket(`${WS_URL}/ws/${this.sessionId}`);
      this.ws.binaryType = 'arraybuffer';

      this.ws.onopen = () => {
        chrome.action.setBadgeText({ text: 'ON', tabId: this.tabId });
        chrome.action.setBadgeBackgroundColor({ color: '#22c55e', tabId: this.tabId });
        resolve();
      };

      this.ws.onmessage = (event) => {
        try {
          const msg = JSON.parse(event.data);
          if (this.port) {
            this.port.postMessage(msg);
          }
        } catch {
          if (this.port) {
            this.port.postMessage({ type: 'dub_binary', data: event.data });
          }
        }
      };

      this.ws.onclose = () => {
        chrome.action.setBadgeText({ text: 'OFF', tabId: this.tabId });
        chrome.action.setBadgeBackgroundColor({ color: '#ef4444', tabId: this.tabId });
        this.scheduleReconnect();
      };

      this.ws.onerror = (err) => {
        console.error(`Tab ${this.tabId} WS Error:`, err);
        reject(err);
      };
    });
  }

  send(message) {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(
        JSON.stringify({
          tab_id: this.sessionId,
          ...message,
        })
      );
    }
  }

  scheduleReconnect() {
    if (this.reconnectTimer) return;
    this.reconnectTimer = setTimeout(async () => {
      this.reconnectTimer = null;
      try {
        await this.connect();
      } catch (e) {
        this.scheduleReconnect();
      }
    }, 3000);
  }

  disconnect() {
    if (this.ws) {
      this.ws.onclose = null; // Prevent reconnect loop
      this.ws.close();
      this.ws = null;
    }
    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    this.port = null;
  }
}

class SessionManager {
  constructor() {
    this.clients = new Map();
  }

  getOrCreateClient(tabId) {
    if (!this.clients.has(tabId)) {
      this.clients.set(tabId, new DubClient(tabId));
    }
    return this.clients.get(tabId);
  }

  removeClient(tabId) {
    const client = this.clients.get(tabId);
    if (client) {
      client.disconnect();
      this.clients.delete(tabId);
    }
  }
}

const manager = new SessionManager();

chrome.runtime.onConnect.addListener((port) => {
  if (port.name !== 'cine-dub-audio') return;

  const tabId = port.sender?.tab?.id;
  if (!tabId) return;

  const client = manager.getOrCreateClient(tabId);
  client.port = port;

  port.onMessage.addListener(async (msg) => {
    switch (msg.type) {
      case 'VIDEO_DETECTED':
        if (!client.ws || client.ws.readyState !== WebSocket.OPEN) {
          try {
            await client.connect();
          } catch (e) {}
        }
        port.postMessage({ type: 'session_ready', sessionId: client.sessionId });
        break;

      case 'AUDIO_CHUNK':
      case 'SEEK':
      case 'PAUSE':
      case 'RESUME':
      case 'SPEED_CHANGE':
      case 'SUBTITLE_PAYLOAD':
      case 'CONFIG':
      case 'VOICE_MODE':
        client.send(msg);
        break;
    }
  });

  port.onDisconnect.addListener(() => {
    manager.removeClient(tabId);
  });
});

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  const tabId = msg.tabId || sender?.tab?.id;
  
  if (msg.type === 'GET_STATUS') {
    const client = manager.clients.get(tabId);
    sendResponse({
      connected: client?.ws?.readyState === WebSocket.OPEN,
      sessionId: client?.sessionId,
      active: !!client,
    });
    return true;
  }

  if (msg.type === 'VOICE_MODE' || msg.type === 'CONFIG') {
    if (tabId) {
      const client = manager.clients.get(tabId);
      if (client) {
        client.send(msg);
      }
    }
  }
});

chrome.tabs.onRemoved.addListener((tabId) => {
  manager.removeClient(tabId);
});

