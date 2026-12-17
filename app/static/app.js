const SESSION_KEY = 'grounded.session';
const messages = document.getElementById('messages');
const docsList = document.getElementById('docs');
const empty = document.getElementById('empty');
const engine = document.getElementById('engine');
const fileInput = document.getElementById('file');
const composer = document.getElementById('composer');
const questionInput = document.getElementById('question');
const send = document.getElementById('send');

let sessionId = null;

async function ensureSession() {
  const stored = localStorage.getItem(SESSION_KEY);
  if (stored) {
    sessionId = stored;
    return;
  }
  const response = await fetch('/api/sessions', { method: 'POST' });
  const body = await response.json();
  sessionId = body.session_id;
  localStorage.setItem(SESSION_KEY, sessionId);
}

function bubble(text, who) {
  const element = document.createElement('div');
  element.className = `msg ${who}`;
  const paragraph = document.createElement('p');
  paragraph.textContent = text;
  element.appendChild(paragraph);
  messages.appendChild(element);
  messages.scrollTop = messages.scrollHeight;
  return element;
}

function renderAnswer(body) {
  const element = document.createElement('div');
  element.className = 'msg bot';
  const tag = document.createElement('span');
  tag.className = 'tag';
  tag.textContent = body.method === 'llm' ? 'answered by model' : body.method === 'extractive-fallback' ? 'model failed, answered from the documents' : 'answered from the documents';
  const paragraph = document.createElement('p');
  paragraph.textContent = body.answer;
  element.append(tag, paragraph);

  if (body.sources.length) {
    const list = document.createElement('div');
    list.className = 'sources';
    for (const source of body.sources) {
      const item = document.createElement('div');
      item.className = 'source';
      const label = document.createElement('b');
      label.textContent = `[${source.number}] ${source.document}`;
      const snippet = document.createElement('span');
      snippet.className = 'snippet';
      snippet.textContent = source.snippet.slice(0, 260) + (source.snippet.length > 260 ? '…' : '');
      item.append(label, snippet);
      list.appendChild(item);
    }
    element.appendChild(list);
  }
  messages.appendChild(element);
  messages.scrollTop = messages.scrollHeight;
}

async function refreshDocuments() {
  const response = await fetch(`/api/sessions/${sessionId}/documents`);
  if (response.status === 404) {
    localStorage.removeItem(SESSION_KEY);
    await ensureSession();
    return refreshDocuments();
  }
  const documents = await response.json();
  docsList.innerHTML = '';
  empty.hidden = documents.length > 0;
  for (const doc of documents) {
    const item = document.createElement('li');
    item.className = 'doc';
    const name = document.createElement('span');
    name.className = 'name';
    name.textContent = doc.name;
    const size = document.createElement('span');
    size.className = 'size';
    size.textContent = `${Math.round(doc.characters / 1000)}k chars`;
    const remove = document.createElement('button');
    remove.type = 'button';
    remove.textContent = '×';
    remove.title = 'Remove';
    remove.addEventListener('click', async () => {
      await fetch(`/api/sessions/${sessionId}/documents/${doc.id}`, { method: 'DELETE' });
      refreshDocuments();
    });
    item.append(name, size, remove);
    docsList.appendChild(item);
  }
}

async function upload(files) {
  for (const file of files) {
    const data = new FormData();
    data.append('file', file);
    const response = await fetch(`/api/sessions/${sessionId}/documents`, { method: 'POST', body: data });
    if (!response.ok) {
      const body = await response.json();
      bubble(body.detail || `Could not read ${file.name}`, 'bot');
    }
  }
  await refreshDocuments();
}

async function ask(question) {
  bubble(question, 'user');
  send.disabled = true;
  try {
    const response = await fetch(`/api/sessions/${sessionId}/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question }),
    });
    if (!response.ok) {
      const body = await response.json();
      bubble(body.detail || 'Something went wrong.', 'bot');
      return;
    }
    renderAnswer(await response.json());
  } finally {
    send.disabled = false;
  }
}

composer.addEventListener('submit', async (event) => {
  event.preventDefault();
  const question = questionInput.value.trim();
  if (!question) return;
  questionInput.value = '';
  await ask(question);
});

fileInput.addEventListener('change', async () => {
  await upload([...fileInput.files]);
  fileInput.value = '';
});

document.getElementById('drop').addEventListener('dragover', (event) => event.preventDefault());
document.getElementById('drop').addEventListener('drop', async (event) => {
  event.preventDefault();
  await upload([...event.dataTransfer.files]);
});

document.getElementById('reset').addEventListener('click', async () => {
  localStorage.removeItem(SESSION_KEY);
  messages.innerHTML = '';
  await ensureSession();
  await refreshDocuments();
  bubble('New session. Upload a document to begin.', 'bot');
});

(async function start() {
  await ensureSession();
  await refreshDocuments();
  try {
    const response = await fetch('/api/health');
    const body = await response.json();
    engine.textContent = `engine: ${body.engine}`;
  } catch {
    engine.textContent = 'engine: unreachable';
  }
})();
