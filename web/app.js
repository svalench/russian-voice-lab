import {LiveReactions} from './reactions.js';
const $ = (id) => document.getElementById(id);
const labels = {
  loading: ['Загружаем модели', 'Первый запуск может занять несколько минут.'],
  ready: ['Готов к разговору', 'Включите микрофон и начните с любой фразы.'],
  listening: ['Слушаю вас', 'Говорите свободно. После паузы я отвечу.'],
  transcribing: ['Распознаю речь', 'Перевожу вашу реплику в текст.'],
  thinking: ['Формирую ответ', 'Скоро начну говорить.'],
  speaking: ['Говорю', 'Можете перебить меня в любой момент.'],
  error: ['Нужна ваша помощь', 'Подробности указаны в сообщении выше.'],
};
let socket, audioContext, mic, active = false, starting = false, ready = false, pending = false;
let micStream = null, startEpoch = 0;
let turnId = 0, audioHeader = null, nextAudioAt = 0, generationDone = false;
let lastVoiceAt = 0, speechEndAt = 0, voiceFrameAt = 0;
let chunks = [], records = new Map(), currentState = 'loading', lastStatus;
let configuredBackend;
let report = { started_at: new Date().toISOString(), turns: [] };
const reactionBuffers = new Map(), searchReactionBuffers = new Map(), thinkingReactionBuffers = new Map();
let reactionManifest;
const reactions = new LiveReactions({
  eligible: () => active && pending && audioContext?.state === 'running'
    && !chunks.some(c => !c.ended) && performance.now() - lastVoiceAt > 200,
  buffers: (phase) => (phase === 'search' ? searchReactionBuffers : phase === 'thinking' ? thinkingReactionBuffers : reactionBuffers).get($('voice').value) || [],
  play: (buffer) => {
    const source = audioContext.createBufferSource(), gain = audioContext.createGain();
    source.buffer = buffer; gain.gain.value = 0.7;
    source.connect(gain).connect(audioContext.destination);
    let ended = false;
    source.onended = () => { ended = true; source.disconnect(); gain.disconnect(); };
    source.start();
    return () => {
      if (ended) return;
      const at = audioContext.currentTime;
      gain.gain.cancelScheduledValues(at);
      gain.gain.setTargetAtTime(0, at, 0.004);
      try { source.stop(at + 0.02); } catch {}
    };
  },
});
async function preloadReactions() {
  if (!audioContext || !reactions.enabled) return;
  const voice = $('voice').value;
  if (reactionBuffers.has(voice)) return;
  try {
    reactionManifest ||= fetch('/static/assets/reactions/manifest.json').then(r => {
      if (!r.ok) throw new Error('No reaction sounds');
      return r.json();
    });
    const manifest = await reactionManifest;
    const decode = async files => Promise.all(files.map(async file => {
      const response = await fetch(`/static/assets/reactions/${file}`);
      if (!response.ok) throw new Error('No reaction sound');
      return audioContext.decodeAudioData(await response.arrayBuffer());
    }));
    const [neutral, searching, thinking] = await Promise.all([
      decode(manifest[voice] || []), decode(manifest._search?.[voice] || []), decode(manifest._thinking?.[voice] || manifest[voice] || []),
    ]);
    reactionBuffers.set(voice, neutral);
    searchReactionBuffers.set(voice, searching);
    thinkingReactionBuffers.set(voice, thinking);
  } catch { reactionManifest = null; /* Missing assets never block a conversation. */ }
}
function exportRecords() {
  return [...records.values()].map(({id,user,assistant,metrics,knowledge,interrupted,speech_started_at}) => ({id,user,assistant,metrics,knowledge,interrupted,speech_started_at}));
}

function state(name) {
  currentState = name;
  const [title, hint] = labels[name] || labels.ready;
  $('state').textContent = title;
  $('stateHint').textContent = hint;
  $('orb').className = `orb ${name}`;
}
function error(message) { $('error').textContent = message; $('error').hidden = false; }
function clearError() { $('error').hidden = true; }
function inputNotice(message) { $('inputNotice').textContent = message || ''; $('inputNotice').hidden = !message; }
function send(event) { if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify(event)); }
function updateControls() {
  $('start').disabled = !ready || active || starting || pending;
  $('stop').disabled = !active && !starting && !pending && !chunks.some(c => !c.ended);
  $('preview').disabled = !ready || active || starting || pending || chunks.some(c => !c.ended);
  $('voice').disabled = active || starting || pending || chunks.some(c => !c.ended);
  $('instruction').disabled = active || starting;
  $('responseStyle').disabled = active || starting || pending || chunks.some(c => !c.ended);
}
function row(role, text, id) {
  $('empty')?.remove();
  const box = document.createElement('div'); box.className = `message ${role}`;
  const title = document.createElement('div'); title.className = 'role'; title.textContent = role === 'user' ? 'ВЫ' : 'СОБЕСЕДНИК';
  const body = document.createElement('div'); body.className = 'body'; body.textContent = text;
  box.append(title, body); $('messages').append(box);
  const record = records.get(id) || {id, user: '', assistant: '', phrases: new Map()};
  record[role === 'user' ? 'userEl' : 'assistantEl'] = box;
  record[role] = text; records.set(id, record);
  $('messages').scrollTop = $('messages').scrollHeight;
  return box;
}
function getRecord(id) {
  if (!records.has(id)) records.set(id, {id, user: '', assistant: '', phrases: new Map()});
  return records.get(id);
}
function played(c) {
  if (!audioContext || c.start > audioContext.currentTime) return 0;
  return Math.min(c.samples.length, Math.max(0, Math.floor((audioContext.currentTime - c.start) * c.rate)));
}
function receipt() {
  return {turn_id: chunks[0]?.turn_id ?? turnId, chunks: chunks.map(c => [c.id, c.stoppedAt ?? played(c)])};
}
function stopAudio() {
  reactions.cancel();
  const ack = receipt();
  for (const c of chunks) {
    c.stoppedAt = played(c);
    c.source.onended = null;
    try { c.source.stop(); } catch {}
  }
  const rec = records.get(chunks[0]?.turn_id);
  if (rec && chunks.some(c => played(c) < c.samples.length)) {
    rec.interrupted = true;
    rec.assistantEl?.classList.add('interrupted');
    const full = [];
    for (const [id, phrase] of rec.phrases) {
      const parts = chunks.filter(c => c.phrase_id === id);
      if (phrase.ended && parts.length && parts.every(c => c.stoppedAt === c.samples.length)) full.push(phrase.text);
      else break;
    }
    if (rec.assistantEl) {
      rec.assistantEl.querySelector('.body').textContent = full.join(' ') || 'Ответ прерван';
      rec.assistant = full.join(' ');
      const tail = document.createElement('div'); tail.className = 'tail';
      tail.textContent = lastStatus?.recover_partial_history === false
        ? 'Прервано · сохраняются полностью озвученные фразы'
        : 'Прервано · озвученный фрагмент уточняется перед следующим ответом';
      rec.assistantEl.append(tail);
    }
  }
  chunks = []; nextAudioAt = 0; generationDone = false; pending = false;
  updateControls();
  return ack;
}
function interrupt(type) {
  const playback = stopAudio();
  turnId += 1;
  send({type, playback});
}
async function ensureAudio() {
  audioContext ||= new AudioContext({latencyHint: 'interactive'});
  await audioContext.resume();
  void preloadReactions();
}
async function connect() {
  if (socket?.readyState === WebSocket.OPEN) return;
  const opened = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/api/session`);
  socket = opened;
  let connected = false, connectionFailure = '';
  await new Promise((resolve, reject) => {
    opened.binaryType = 'arraybuffer';
    const timer = setTimeout(() => { opened.close(); reject(new Error('Не удалось подключиться к локальному серверу.')); }, 10000);
    opened.onmessage = (event) => {
      if (socket !== opened) { clearTimeout(timer); opened.close(); reject(new Error('Соединение заменено.')); return; }
      if (event.data instanceof ArrayBuffer) { receiveAudio(event.data); return; }
      const data = JSON.parse(event.data);
      if (data.type === 'error' && !connected) {
        connectionFailure = data.message;
        clearTimeout(timer); reject(new Error(connectionFailure));
      }
      if (data.type === 'connected') {
        connected = true;
        clearTimeout(timer);
        if (records.size) {
          report.turns.push(...exportRecords()); records.clear();
          const divider = document.createElement('p'); divider.className = 'small center';
          divider.textContent = 'Новое подключение · начат новый разговор'; $('messages').append(divider);
        }
        turnId = data.turn_id; resolve();
      }
      handle(data);
    };
    opened.onerror = () => { clearTimeout(timer); reject(new Error('Соединение с сервером недоступно.')); };
    opened.onclose = async (event) => {
      const message = connectionFailure || (event.code === 1013
        ? 'Разговор уже идёт в другой вкладке. Нажмите там «Остановить» и повторите здесь.'
        : 'Связь с локальным сервером потеряна. Проверьте терминал и начните разговор заново.');
      clearTimeout(timer); reject(new Error(message));
      if (socket !== opened) return;
      startEpoch += 1;
      const wasActive = active || starting;
      active = false; starting = false;
      stopAudio(); await stopMic();
      if (socket !== opened) return;
      $('connection').textContent = 'Отключено';
      if (wasActive || connectionFailure) error(message);
      updateControls(); state(connectionFailure ? 'error' : ready ? 'ready' : 'error');
    };
  });
  $('connection').textContent = 'Подключено';
}
function handle(data) {
  if (data.type === 'speech_rate' || (data.type === 'configured' && data.speech_rate)) {
    $('speechRate').value = data.value || data.speech_rate;
    return;
  }
  if (data.type === 'error') { reactions.cancel(); pending = false; error(data.message); state('error'); updateControls(); return; }
  if (data.type === 'cancelled') { reactions.cancel(); turnId = Math.max(turnId, data.turn_id); return; }
  if (data.type === 'audio') { if (data.turn_id === turnId) reactions.cancel(); audioHeader = data; return; }
  if (data.turn_id != null && data.turn_id !== turnId) return;
  switch (data.type) {
    case 'knowledge': {
      if (data.phase === 'searching') reactions.searchStarted();
      else {
        reactions.searchFinished(data.searched);
        getRecord(turnId).knowledge = data;
      }
      break;
    }
    case 'state': pending = ['transcribing', 'thinking'].includes(data.state); if (!chunks.some(c => !c.ended)) state(data.state); updateControls(); break;
    case 'transcript': row('user', data.text, turnId); break;
    case 'turn_replaced': {
      const previous = records.get(data.round_id);
      previous?.userEl?.remove(); previous?.assistantEl?.remove();
      records.delete(data.round_id);
      break;
    }
    case 'input_rejected': reactions.cancel(); pending = false; inputNotice(data.message); state(active ? 'listening' : 'ready'); updateControls(); break;
    case 'context': {
      getRecord(turnId).context = data;
      $('contextUsage').textContent = `Контекст: ${data.estimated ? '≈' : ''}${data.prompt_tokens} / ${data.limit_tokens} токенов · резерв ответа ${data.response_reserve_tokens}` +
        (data.omitted_messages ? ` · ранних сообщений вне окна: ${data.omitted_messages}` : ' · вся история в окне');
      break;
    }
    case 'text_delta': {
      const rec = getRecord(turnId); rec.assistant += data.text;
      if (!rec.assistantEl) row('assistant', rec.assistant, turnId);
      else rec.assistantEl.querySelector('.body').textContent = rec.assistant;
      $('messages').scrollTop = $('messages').scrollHeight; break;
    }
    case 'phrase': reactions.cancel(); getRecord(turnId).phrases.set(data.phrase_id, {text: data.text, ended: false}); break;
    case 'phrase_end': {
      const phrase = getRecord(turnId).phrases.get(data.phrase_id);
      if (phrase) phrase.ended = true;
      break;
    }
    case 'history_update': {
      const rec = records.get(data.round_id);
      if (rec) {
        rec.assistant = data.text;
        if (rec.assistantEl) {
          rec.assistantEl.querySelector('.body').textContent = data.text || 'Ответ прерван до начала речи';
          const tail = rec.assistantEl.querySelector('.tail');
          if (tail) tail.textContent = data.partial_omitted
            ? 'Прервано · в контексте только полностью озвученные фразы'
            : 'Прервано · сохранена только озвученная часть';
        }
      } break;
    }
    case 'metrics': {
      const rec = getRecord(turnId); rec.metrics = {...rec.metrics, ...data};
      $('metricAsr').textContent = lastStatus?.direct_audio ? 'Напрямую' : data.asr_ms == null ? '—' : `${data.asr_ms} мс`;
      $('metricLlm').textContent = `${data.llm_first_token_ms} мс`;
      $('metricRtf').textContent = data.tts_rtf == null ? '—' : `${data.tts_rtf.toFixed(2)}×`;
      break;
    }
    case 'done': reactions.cancel(); generationDone = true; maybeFinished(); break;
    case 'empty': reactions.cancel(); pending = false; inputNotice(data.message || 'Речь не удалось разобрать. Повторите реплику, пожалуйста.'); state(active ? 'listening' : 'ready'); updateControls(); break;
  }
}
function receiveAudio(bytes) {
  const meta = audioHeader; audioHeader = null;
  if (!meta || meta.turn_id !== turnId || !audioContext) return;
  const samples = new Float32Array(bytes);
  if (!samples.length) return;
  const buffer = audioContext.createBuffer(1, samples.length, meta.sample_rate);
  buffer.copyToChannel(samples, 0);
  const source = audioContext.createBufferSource(); source.buffer = buffer; source.connect(audioContext.destination);
  const start = Math.max(audioContext.currentTime + 0.025, nextAudioAt);
  const c = {id: meta.chunk_id, turn_id: turnId, phrase_id: meta.phrase_id, samples, rate: meta.sample_rate, start, source, ended: false};
  chunks.push(c); nextAudioAt = start + buffer.duration;
  if (chunks.length === 1) {
    const rec = getRecord(turnId);
    rec.metrics = {...rec.metrics, end_to_audio_ms: speechEndAt ? Math.round(performance.now() - speechEndAt + (start - audioContext.currentTime) * 1000) : null};
    $('metricFirst').textContent = rec.metrics.end_to_audio_ms == null ? '—' : `${(rec.metrics.end_to_audio_ms / 1000).toFixed(2)} с`;
  }
  source.onended = () => { c.ended = true; send({type: 'playback', ...receipt()}); maybeFinished(); };
  source.start(start); state('speaking'); updateControls();
}
function maybeFinished() {
  if (generationDone && chunks.every(c => c.ended)) {
    send({type: 'playback', ...receipt()});
    // Retain receipts until the next interruption/reset, but release source nodes.
    pending = false; state(active ? 'listening' : 'ready'); updateControls();
  }
}
async function disposeMic(instance, stream) {
  if (instance) { try { await instance.destroy(); } catch (err) { console.warn('VAD cleanup:', err.message); } }
  stream?.getTracks().forEach(track => track.stop());
}
async function stopMic() {
  const old = mic, stream = micStream; mic = null; micStream = null;
  await disposeMic(old, stream);
  if (!active) $('level').style.width = '0%';
}
$('start').onclick = async () => {
  if (starting || active) return;
  const epoch = ++startEpoch;
  let ownedStream, createdMic;
  starting = true; clearError(); updateControls();
  try {
    await ensureAudio(); await connect();
    if (epoch !== startEpoch) return;
    send({type: 'configure', mode: 'conversation', voice: $('voice').value, instruction: $('instruction').value, response_style: $('responseStyle').value, speech_rate: $('speechRate').value});
    if (!globalThis.vad) throw new Error('Не найдены локальные файлы VAD. Выполните ./scripts/setup.sh');
    const stream = ownedStream = await navigator.mediaDevices.getUserMedia({audio: {echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1}});
    if (epoch !== startEpoch) { stream.getTracks().forEach(track => track.stop()); return; }
    micStream = stream;
    createdMic = await vad.MicVAD.new({
      model: 'v5', startOnLoad: false, processorType: 'AudioWorklet', audioContext,
      baseAssetPath: '/static/assets/vad/', onnxWASMBasePath: '/static/assets/ort/',
      ortConfig: (ort) => { ort.env.wasm.numThreads = 1; },
      positiveSpeechThreshold: 0.45, negativeSpeechThreshold: 0.25,
      minSpeechMs: 64, preSpeechPadMs: 320, redemptionMs: Number($('pause').value),
      getStream: async () => stream,
      resumeStream: async () => {
        ownedStream = await navigator.mediaDevices.getUserMedia({audio: {echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1}});
        if (epoch !== startEpoch) { ownedStream.getTracks().forEach(track => track.stop()); throw new DOMException('Сессия остановлена', 'AbortError'); }
        micStream = ownedStream;
        return micStream;
      },
      onFrameProcessed: (probability, frame) => {
        if (!active || epoch !== startEpoch) return;
        let sum = 0; for (const x of frame) sum += x * x;
        const level = Math.min(100, Math.sqrt(sum / frame.length) * 600);
        $('level').style.width = `${level}%`; $('level').parentElement.setAttribute('aria-valuenow', Math.round(level));
        voiceFrameAt = performance.now();
        if (probability.isSpeech >= 0.25) { lastVoiceAt = voiceFrameAt; reactions.cancel(); }
        if (socket?.readyState === WebSocket.OPEN) {
          if (socket.bufferedAmount > 1_000_000) { error('Аудио не успевает передаваться. Начните сессию заново.'); void stop(); return; }
          socket.send(frame.buffer.slice(frame.byteOffset, frame.byteOffset + frame.byteLength));
        }
      },
      onSpeechStart: () => {
        if (!active || epoch !== startEpoch) return;
        inputNotice(''); clearError();
        interrupt('speech_start'); state('listening');
        reactions.speechStart();
        const rec = getRecord(turnId); rec.speech_started_at = new Date().toISOString();
      },
      onSpeechEnd: () => {
        if (!active || epoch !== startEpoch) return;
        speechEndAt = lastVoiceAt || performance.now(); send({type: 'speech_end'}); state('transcribing');
        reactions.speechEnd();
      },
      onVADMisfire: () => { if (active && epoch === startEpoch) { interrupt('speech_misfire'); state('listening'); } },
    });
    if (epoch !== startEpoch) { await disposeMic(createdMic, ownedStream); return; }
    mic = createdMic; active = true; await createdMic.start();
    if (epoch !== startEpoch) { await disposeMic(createdMic, ownedStream); return; }
    starting = false; state('listening'); updateControls();
  } catch (err) {
    if (epoch !== startEpoch) { await disposeMic(createdMic, ownedStream); return; }
    interrupt('stop');
    if (!mic && createdMic) await disposeMic(createdMic, ownedStream);
    active = false; starting = false; await stopMic(); updateControls(); state('error');
    error(err.name === 'NotAllowedError' ? 'Доступ к микрофону запрещён. Разрешите его в настройках браузера для localhost и нажмите «Начать разговор».' : err.name === 'NotFoundError' ? 'Микрофон не найден. Подключите микрофон и повторите.' : err.message);
  }
};
async function stop() {
  const epoch = ++startEpoch;
  active = false; starting = false;
  interrupt('stop'); await stopMic();
  if (epoch === startEpoch) { state(ready ? 'ready' : 'error'); updateControls(); }
}
$('stop').onclick = stop;
$('speechRate').onchange = () => send({type: 'set_speech_rate', value: $('speechRate').value});
$('liveReactions').onchange = () => {
  reactions.setEnabled($('liveReactions').checked);
  if (reactions.enabled) void preloadReactions();
};
$('voice').addEventListener('change', () => { reactions.cancel(); void preloadReactions(); });
$('preview').onclick = async () => {
  const epoch = ++startEpoch;
  clearError(); starting = true; updateControls();
  try {
    await ensureAudio(); await connect();
    if (epoch !== startEpoch) return;
    send({type: 'configure', mode: 'preview', voice: $('voice').value, instruction: $('instruction').value, response_style: $('responseStyle').value, speech_rate: $('speechRate').value});
    speechEndAt = 0; interrupt('preview'); pending = true; state('thinking');
  } catch (err) { if (epoch === startEpoch) error(err.message); } finally { if (epoch === startEpoch) { starting = false; updateControls(); } }
};
$('pause').oninput = () => {
  const delay = Number($('pause').value);
  $('pauseValue').value = delay ? `${delay} мс` : 'Без ожидания';
  mic?.setOptions({redemptionMs: delay});
};
$('reset').onclick = async () => {
  interrupt('reset'); records.clear(); report = {started_at: new Date().toISOString(), turns: []};
  inputNotice('');
  $('messages').replaceChildren();
  $('contextUsage').textContent = 'Контекст: ожидаем первую реплику';
  for (const id of ['metricFirst', 'metricAsr', 'metricLlm', 'metricRtf']) $(id).textContent = '—';
  if (mic) {
    const current = mic;
    try { await current.pause(); if (mic === current && active) await current.start(); }
    catch (err) { if (mic !== current || !active) return; if (err.name !== 'AbortError') error(err.message); await stop(); }
  }
  state(active ? 'listening' : ready ? 'ready' : 'loading');
};
$('export').onclick = () => {
  send({type: 'playback', ...receipt()});
  const turns = [...report.turns, ...exportRecords()];
  const blob = new Blob([JSON.stringify({...report, model_ids: lastStatus?.model_ids, turns}, null, 2)], {type: 'application/json'});
  const url = URL.createObjectURL(blob), link = document.createElement('a');
  link.href = url; link.download = `voice-lab-${new Date().toISOString().replace(/[:.]/g, '-')}.json`; link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
};
async function status() {
  try {
    const response = await fetch('/api/status'); if (!response.ok) throw new Error('Сервер недоступен');
    const data = await response.json(); lastStatus = data;
    $('modelBadge').textContent = data.model_label || `${data.llm_profile === 'small' ? 'Qwen3 1.7B' : 'Qwen3 4B'} · MLX`;
    if (configuredBackend !== data.backend && !active && !starting) {
      $('responseStyle').value = data.default_response_style || 'detailed';
      configuredBackend = data.backend;
    }
    $('backendNote').hidden = !data.direct_audio && !data.backend_note;
    $('backendNote').textContent = data.backend_note || (data.direct_audio ? 'Эксперимент LFM: речь поступает в модель напрямую, без расшифровки. Контекст хранит до 6 последних голосовых реплик; старые удаляются при заполнении окна.' : '');
    $('metricAsrLabel').textContent = data.direct_audio ? 'Вход речи' : 'Распознавание';
    labels.transcribing = data.direct_audio
      ? ['Обрабатываю речь', 'LFM получает вашу аудиозапись напрямую.']
      : ['Распознаю речь', 'Перевожу вашу реплику в текст.'];
    $('voiceBackend').textContent = `· ${{silero: 'Silero', piper: 'Piper', qwen: 'Qwen3'}[data.tts_backend] || data.tts_backend}`;
    $('speechRate').disabled = data.tts_backend !== 'silero';
    ready = data.state === 'ready' && data.assets_ready;
    $('models').textContent = Object.entries(data.models).map(([name, value]) => `${name.toUpperCase()} ${value === 'ready' ? '✓' : value === 'loading' ? 'загружается…' : 'ожидание'}`).join('   ·   ');
    $('resources').textContent = `${data.mlx_active_mb == null ? 'Процесс ' + (data.memory_mb / 1024).toFixed(1) : 'MLX ' + (data.mlx_active_mb / 1024).toFixed(1)} ГБ · доступно ОЗУ ${(data.available_memory_mb / 1024).toFixed(1)} ГБ · диск ${data.disk_free_gb} ГБ`;
    if (data.voices && [...$('voice').options].map(o => o.value).join('|') !== data.voices.join('|')) {
      const selected = $('voice').value;
      $('voice').replaceChildren(...data.voices.map(v => new Option(v, v)));
      if (data.voices.includes(selected)) $('voice').value = selected;
    }
    if (data.error) { error(data.error); state('error'); }
    else if (!data.assets_ready) { error('Не найдены локальные файлы VAD. Выполните ./scripts/setup.sh'); state('error'); }
    else if (ready && !active && !starting && ['loading', 'error'].includes(currentState)) state('ready');
    updateControls();
  } catch { ready = false; updateControls(); if (!active) { state('error'); error('Локальный сервер недоступен. Запустите ./scripts/run.sh'); } }
}
setInterval(() => { if (chunks.length) send({type: 'playback', ...receipt()}); }, 150);
setInterval(status, 2500); void status();
window.addEventListener('pagehide', () => { stopAudio(); socket?.close(); void stopMic(); });
