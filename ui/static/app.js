/* ── State ────────────────────────────────────────────────────────────────── */
let currentThreadId = null;   // active thread_id (null = not yet created)
let isLoading = false;

/* ── DOM refs ─────────────────────────────────────────────────────────────── */
const messagesEl   = document.getElementById("messages");
const inputBox     = document.getElementById("inputBox");
const sendBtn      = document.getElementById("sendBtn");
const sourcesList  = document.getElementById("sourcesList");
const statusDot    = document.getElementById("statusDot");
const statusText   = document.getElementById("statusText");
const statusDetail = document.getElementById("statusDetail");
const welcomeCount = document.getElementById("welcomeCount");
const newChatBtn   = document.getElementById("newChatBtn");
const threadsList  = document.getElementById("threadsList");

/* ── Init ─────────────────────────────────────────────────────────────────── */
async function init() {
  try {
    const res  = await fetch("/api/status");
    const data = await res.json();
    if (data.vectorstore_ready) {
      statusDot.classList.add("ready");
      statusText.textContent    = "Vector store ready";
      statusDetail.textContent  = `${data.chunks_indexed.toLocaleString()} chunks indexed`;
      welcomeCount.textContent  = data.chunks_indexed.toLocaleString();
    } else {
      statusDot.classList.add("error");
      statusText.textContent   = "Not indexed";
      statusDetail.textContent = "Run python ingest.py first";
    }
  } catch {
    statusDot.classList.add("error");
    statusText.textContent = "";
  }
  await refreshThreadList();
}

/* ── Thread list ──────────────────────────────────────────────────────────── */
async function refreshThreadList() {
  try {
    const res = await fetch("/api/threads");
    const threads = await res.json();
    renderThreadList(threads);
  } catch {
    // silently ignore
  }
}

function renderThreadList(threads) {
  threadsList.innerHTML = "";
  if (threads.length === 0) {
    threadsList.innerHTML = `<li class="empty">No conversations yet</li>`;
    return;
  }
  threads.forEach(t => {
    const li = document.createElement("li");
    li.className = "thread-item" + (t.thread_id === currentThreadId ? " active" : "");
    li.dataset.threadId = t.thread_id;

    const title = document.createElement("span");
    title.className = "thread-title";
    title.textContent = t.title;

    const del = document.createElement("button");
    del.className = "thread-delete";
    del.textContent = "×";
    del.title = "Delete conversation";
    del.addEventListener("click", async (e) => {
      e.stopPropagation();
      await fetch(`/api/threads/${t.thread_id}`, { method: "DELETE" });
      if (currentThreadId === t.thread_id) startNewChat();
      await refreshThreadList();
    });

    li.appendChild(title);
    li.appendChild(del);
    li.addEventListener("click", () => loadThread(t.thread_id));
    threadsList.appendChild(li);
  });
}

async function loadThread(threadId) {
  if (isLoading) return;
  currentThreadId = threadId;

  try {
    const res = await fetch(`/api/threads/${threadId}/messages`);
    const data = await res.json();
    renderFullHistory(data.messages || []);
  } catch {
    renderFullHistory([]);
  }

  sourcesList.innerHTML = `<li class="empty">No sources yet</li>`;
  refreshThreadList();  // re-render to highlight active
}

function renderFullHistory(messages) {
  messagesEl.innerHTML = "";
  if (messages.length === 0) {
    showWelcome();
    return;
  }
  messages.forEach(m => appendMessage(m.role === "user" ? "user" : "bot", m.content));
}

/* ── Helpers ──────────────────────────────────────────────────────────────── */
function scrollToBottom() {
  messagesEl.scrollTo({ top: messagesEl.scrollHeight, behavior: "smooth" });
}

function setLoading(val) {
  isLoading = val;
  sendBtn.disabled  = val;
  inputBox.disabled = val;
}

function removeWelcome() {
  const welcome = messagesEl.querySelector(".welcome");
  if (welcome) welcome.remove();
}

function showWelcome() {
  messagesEl.innerHTML = `
    <div class="welcome">
      <span class="welcome-icon">🤖</span>
      <h2>Ask about your research papers</h2>
      <p>Your knowledge base is loaded with <strong>${welcomeCount.textContent}</strong> indexed chunks.</p>
    </div>`;
}

/* ── Render a message bubble ──────────────────────────────────────────────── */
function appendMessage(role, text) {
  removeWelcome();

  const wrap   = document.createElement("div");
  wrap.className = `message ${role === "user" ? "user" : "bot"}`;

  const avatar = document.createElement("div");
  avatar.className = "avatar";
  avatar.textContent = role === "user" ? "🧑" : "🤖";

  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.textContent = text;

  wrap.appendChild(avatar);
  wrap.appendChild(bubble);
  messagesEl.appendChild(wrap);
  scrollToBottom();
  return bubble;
}

/* ── Typing indicator ─────────────────────────────────────────────────────── */
function appendTyping() {
  removeWelcome();
  const wrap = document.createElement("div");
  wrap.className = "message bot typing";
  wrap.id = "typingIndicator";

  const avatar = document.createElement("div");
  avatar.className = "avatar";
  avatar.textContent = "🤖";

  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.innerHTML = `<div class="dot-flashing">
    <span></span><span></span><span></span>
  </div>`;

  wrap.appendChild(avatar);
  wrap.appendChild(bubble);
  messagesEl.appendChild(wrap);
  scrollToBottom();
}

function removeTyping() {
  const el = document.getElementById("typingIndicator");
  if (el) el.remove();
}

/* ── Render sources in sidebar ────────────────────────────────────────────── */
function renderSources(sources) {
  sourcesList.innerHTML = "";
  if (!sources || sources.length === 0) {
    sourcesList.innerHTML = `<li class="empty">No sources for this turn</li>`;
    return;
  }
  sources.forEach(src => {
    const match = src.match(/^(.+?)\s+\(p\.(.+)\)$/);
    const li = document.createElement("li");
    if (match) {
      li.innerHTML = `${match[1]} <span class="page-badge">p.${match[2]}</span>`;
    } else {
      li.textContent = src;
    }
    sourcesList.appendChild(li);
  });
}

/* ── Start a new blank chat ───────────────────────────────────────────────── */
function startNewChat() {
  currentThreadId = null;
  showWelcome();
  sourcesList.innerHTML = `<li class="empty">No sources yet</li>`;
  refreshThreadList();
}

/* ── Send a message ───────────────────────────────────────────────────────── */
async function sendMessage() {
  const text = inputBox.value.trim();
  if (!text || isLoading) return;

  inputBox.value = "";
  autoResize();

  appendMessage("user", text);
  appendTyping();
  setLoading(true);

  try {
    const body = { message: text };
    if (currentThreadId) body.thread_id = currentThreadId;

    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Server error ${res.status}`);
    }

    const data = await res.json();
    removeTyping();

    // Save the thread_id returned by server (important for first message)
    currentThreadId = data.thread_id;

    appendMessage("bot", data.reply);
    renderSources(data.sources);
    await refreshThreadList();

  } catch (err) {
    removeTyping();
    appendMessage("bot", `⚠️ Error: ${err.message}`);
  } finally {
    setLoading(false);
    inputBox.focus();
  }
}

/* ── Auto-resize textarea ─────────────────────────────────────────────────── */
function autoResize() {
  inputBox.style.height = "auto";
  inputBox.style.height = Math.min(inputBox.scrollHeight, 160) + "px";
}

/* ── Event listeners ──────────────────────────────────────────────────────── */
sendBtn.addEventListener("click", sendMessage);

inputBox.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
});

inputBox.addEventListener("input", autoResize);

newChatBtn.addEventListener("click", startNewChat);

/* ── Start ────────────────────────────────────────────────────────────────── */
init();
