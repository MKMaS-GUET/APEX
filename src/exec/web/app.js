const CHUNK_TARGET_BYTES = 16 * 1024 * 1024; // 16MB per batch for large files
const LARGE_FILE_THRESHOLD_BYTES = 1024 * 1024 * 1024; // 1GB
const UPLOAD_PROGRESS_START = 5;
const UPLOAD_PROGRESS_END = 55;
const CREATE_PROGRESS_START = 55;
const DB_NAME_PATTERN = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;

const state = {
  activeDatabase: null,
  activeStats: null,
  existingDatabases: [],
  loadedDatabases: [],
  existingDetails: [],
  lastQueryData: null,
  createInProgress: false,
  actionInProgress: false,
  createTask: null,
  createProgressTimer: null
};

const els = {
  toast: document.getElementById('toast'),
  refreshAllBtn: document.getElementById('refreshAllBtn'),

  activeDbBadge: document.getElementById('activeDbBadge'),
  statSubjects: document.getElementById('statSubjects'),
  statPredicates: document.getElementById('statPredicates'),
  statObjects: document.getElementById('statObjects'),
  statTriples: document.getElementById('statTriples'),

  existingDbSelect: document.getElementById('existingDbSelect'),
  allDatabaseStatsCards: document.getElementById('allDatabaseStatsCards'),

  createForm: document.getElementById('createForm'),
  loadForm: document.getElementById('loadForm'),
  createDbName: document.getElementById('createDbName'),
  createFileInput: document.getElementById('createFileInput'),
  chooseFileBtn: document.getElementById('chooseFileBtn'),
  createSubmitBtn: document.getElementById('createSubmitBtn'),
  loadSubmitBtn: document.getElementById('loadSubmitBtn'),
  deleteDbBtn: document.getElementById('deleteDbBtn'),
  selectedFileName: document.getElementById('selectedFileName'),

  clearQueryBtn: document.getElementById('clearQueryBtn'),
  runQueryBtn: document.getElementById('runQueryBtn'),
  queryInput: document.getElementById('queryInput'),

  metricElapsed: document.getElementById('metricElapsed'),
  metricRows: document.getElementById('metricRows'),
  metricCols: document.getElementById('metricCols'),
  metricDensity: document.getElementById('metricDensity'),

  copyCsvBtn: document.getElementById('copyCsvBtn'),
  resultDbBadge: document.getElementById('resultDbBadge'),
  resultMeta: document.getElementById('resultMeta'),
  resultTableHead: document.querySelector('#resultTable thead'),
  resultTableBody: document.querySelector('#resultTable tbody'),
  rawJson: document.getElementById('rawJson'),

  progressModal: document.getElementById('progressModal'),
  progressTitle: document.getElementById('progressTitle'),
  progressStepText: document.getElementById('progressStepText'),
  progressBarFill: document.getElementById('progressBarFill'),
  progressPercentText: document.getElementById('progressPercentText'),
  cancelCreateBtn: document.getElementById('cancelCreateBtn')
};

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function formatNumber(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value)))
    return '-';
  return new Intl.NumberFormat('zh-CN').format(Number(value));
}

function formatMs(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value)))
    return '-';
  return Number(value).toFixed(3);
}

function formatTripleValue(stats) {
  if (!stats)
    return '-';
  if (Number(stats.triple_count) === 0 && stats.triple_count_exact === false)
    return 'N/A';
  return formatNumber(stats.triple_count);
}

function formatBytes(value) {
  const bytes = Number(value);
  if (!Number.isFinite(bytes) || bytes < 0)
    return '-';
  if (bytes < 1024)
    return `${bytes} B`;

  const units = ['KB', 'MB', 'GB', 'TB'];
  let size = bytes;
  let unitIdx = -1;
  while (size >= 1024 && unitIdx < units.length - 1) {
    size /= 1024;
    unitIdx += 1;
  }
  return `${size.toFixed(size >= 100 ? 0 : 2)} ${units[unitIdx]}`;
}

function showToast(message, isError = false) {
  els.toast.textContent = message;
  els.toast.style.background = isError
    ? 'rgba(130, 27, 27, 0.94)'
    : 'rgba(19, 33, 47, 0.94)';
  els.toast.classList.add('show');
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => els.toast.classList.remove('show'), 2800);
}

async function api(path, options = {}) {
  const headers = { ...(options.headers || {}) };
  if (!(options.body instanceof FormData))
    headers['Content-Type'] = headers['Content-Type'] || 'application/json';

  const response = await fetch(path, {
    ...options,
    headers
  });

  const text = await response.text();
  let data = {};
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    throw new Error(`响应不是有效 JSON: ${text.slice(0, 200)}`);
  }

  if (!response.ok || data.ok === false)
    throw new Error(data.message || `请求失败 (${response.status})`);

  return data;
}

function setActiveDatabaseStats(stats) {
  els.statSubjects.textContent = formatNumber(stats?.subject_count);
  els.statPredicates.textContent = formatNumber(stats?.predicate_count);
  els.statObjects.textContent = formatNumber(stats?.object_count);
  els.statTriples.textContent = formatTripleValue(stats);
}

function syncButtonStates() {
  const locked = state.createInProgress || state.actionInProgress;
  els.refreshAllBtn.disabled = locked;
  els.createDbName.disabled = state.createInProgress;
  els.createFileInput.disabled = state.createInProgress;
  els.chooseFileBtn.disabled = locked;
  els.createSubmitBtn.disabled = locked;
  els.existingDbSelect.disabled = locked || !state.existingDatabases.length;
  els.loadSubmitBtn.disabled = locked || !state.existingDatabases.length;
  els.deleteDbBtn.disabled = locked || !state.existingDatabases.length;
  els.queryInput.disabled = state.createInProgress;
  els.clearQueryBtn.disabled = state.createInProgress;
  els.cancelCreateBtn.disabled = !state.createInProgress;
  if (els.runQueryBtn.textContent !== '查询中...')
    els.runQueryBtn.disabled = locked || !state.activeDatabase;
}

function renderDatabaseStatsCards() {
  const detailsMap = new Map(state.existingDetails.map((item) => [item.name, item]));
  const selectedDb = els.existingDbSelect.value;

  if (!state.existingDatabases.length) {
    els.allDatabaseStatsCards.innerHTML = '<article class="snapshot-card">暂无数据库</article>';
    return;
  }

  els.allDatabaseStatsCards.innerHTML = state.existingDatabases.map((name) => {
    const detail = detailsMap.get(name) || { stats: {} };
    const stats = detail.stats || {};
    const safeName = escapeHtml(name);
    const activeTag = detail.active ? '<span class="snapshot-active">当前</span>' : '';
    const loadedTag = detail.loaded ? '<span class="snapshot-active">已加载</span>' : '';
    const tag = activeTag || loadedTag;
    const selectedClass = name === selectedDb ? ' is-selected' : '';
    return `
      <article class="snapshot-card${selectedClass}" data-db="${safeName}">
        <div class="snapshot-head">
          <span class="snapshot-name">${safeName}</span>
          ${tag}
        </div>
        <div class="snapshot-sections">
          <section class="snapshot-section">
            <p class="snapshot-section-title">Triples</p>
            <p class="snapshot-section-value">${escapeHtml(formatTripleValue(stats))}</p>
          </section>
          <div class="snapshot-size-grid">
            <div class="snapshot-item"><span class="k">索引总大小</span><span class="v">${escapeHtml(formatBytes(detail.index_size_bytes))}</span></div>
            <div class="snapshot-item"><span class="k">字典总大小</span><span class="v">${escapeHtml(formatBytes(detail.dictionary_size_bytes))}</span></div>
            <div class="snapshot-item"><span class="k">总占用空间</span><span class="v">${escapeHtml(formatBytes(detail.total_size_bytes))}</span></div>
          </div>
        </div>
      </article>`;
  }).join('');
}

function renderLoadSelect() {
  const previous = els.existingDbSelect.value;
  if (!state.existingDatabases.length) {
    els.existingDbSelect.innerHTML = '<option value="">没有可加载的数据库</option>';
    return;
  }

  els.existingDbSelect.innerHTML = state.existingDatabases
    .map((name) => {
      const safeName = escapeHtml(name);
      return `<option value="${safeName}">${safeName}</option>`;
    })
    .join('');

  if (previous && state.existingDatabases.includes(previous))
    els.existingDbSelect.value = previous;
  else if (state.activeDatabase && state.existingDatabases.includes(state.activeDatabase))
    els.existingDbSelect.value = state.activeDatabase;
}

function applyDashboardData(data) {
  state.activeDatabase = data.active_database || null;
  state.activeStats = data.active_database_stats || null;
  state.existingDatabases = data.existing_databases || [];
  state.loadedDatabases = data.loaded_databases || [];
  state.existingDetails = data.existing_database_details || [];

  els.activeDbBadge.textContent = state.activeDatabase
    ? `当前：${state.activeDatabase}`
    : '未激活数据库';

  setActiveDatabaseStats(state.activeStats);
  renderLoadSelect();
  renderDatabaseStatsCards();
  syncButtonStates();
}

async function refreshDashboard(silent = false, force = false) {
  if (state.createInProgress && !force)
    return;

  try {
    const data = await api('/apex/databases');
    applyDashboardData(data);
    if (!silent)
      showToast('数据已刷新');
  } catch (error) {
    showToast(error.message, true);
  }
}

function resetResultPanel() {
  state.lastQueryData = null;
  els.copyCsvBtn.disabled = true;
  els.metricElapsed.textContent = '-';
  els.metricRows.textContent = '-';
  els.metricCols.textContent = '-';
  els.metricDensity.textContent = '-';
  els.resultDbBadge.textContent = '数据库：-';
  els.resultMeta.textContent = '';
  els.resultTableHead.innerHTML = '';
  els.resultTableBody.innerHTML = '';
  els.rawJson.textContent = '';
}

function renderQueryResult(data) {
  state.lastQueryData = data;
  const vars = data.head?.vars || [];
  const rows = data.results?.bindings || [];
  const metrics = data.metrics || {};
  const queryStats = data.query_stats || {};
  const truncated = Boolean(data.results?.truncated ?? queryStats.truncated);
  const truncatedLimit = Number((data.results?.truncated_limit ?? queryStats.truncated_limit) || 1000);
  const totalRows = Number(queryStats.row_count ?? data.results?.count ?? rows.length);
  const returnedRows = Number(queryStats.returned_row_count ?? data.results?.returned_count ?? rows.length);

  els.resultDbBadge.textContent = `数据库：${data.database || '-'}`;
  els.metricElapsed.textContent = formatMs(metrics.elapsed_ms);
  els.metricRows.textContent = formatNumber(totalRows);
  els.metricCols.textContent = formatNumber(queryStats.column_count ?? vars.length);
  els.metricDensity.textContent = `${Number(queryStats.non_empty_ratio_percent || 0).toFixed(2)}%`;

  const truncationText = truncated ? `（已截断至 ${formatNumber(truncatedLimit)} 行）` : '';
  const timingParts = [
    `执行 ${formatMs(metrics.execute_ms)} ms`,
    `遍历 ${formatMs(metrics.build_group_ms)} ms`,
    `生成结果 ${formatMs(metrics.gen_result_ms)} ms`
  ].join(' · ');
  els.resultMeta.textContent =
    `总行数 ${formatNumber(totalRows)}${truncationText}，展示 ${formatNumber(rows.length)} 行，` +
    `单元格 ${formatNumber(queryStats.cell_count || returnedRows * vars.length)}，` +
    `平均长度 ${Number(queryStats.avg_value_chars || 0).toFixed(2)} ｜ ${timingParts}`;

  els.resultTableHead.innerHTML = `<tr>${vars.map((v) => `<th>${escapeHtml(v)}</th>`).join('')}</tr>`;
  if (rows.length) {
    els.resultTableBody.innerHTML = rows
      .map((row) => `<tr>${row.map((cell) => `<td>${escapeHtml(cell)}</td>`).join('')}</tr>`)
      .join('');
  } else {
    const colspan = Math.max(1, vars.length);
    els.resultTableBody.innerHTML = `<tr><td colspan="${colspan}">无结果</td></tr>`;
  }

  els.copyCsvBtn.disabled = !rows.length;
  els.rawJson.textContent = JSON.stringify(data, null, 2);
}

function escapeCsvCell(value) {
  const str = String(value ?? '');
  if (/[",\r\n]/.test(str))
    return `"${str.replace(/"/g, '""')}"`;
  return str;
}

async function copyResultsAsCsv() {
  const data = state.lastQueryData;
  const vars = data?.head?.vars || [];
  const rows = data?.results?.bindings || [];
  if (!rows.length)
    return;

  const lines = [
    vars.map(escapeCsvCell).join(','),
    ...rows.map((row) => row.map(escapeCsvCell).join(','))
  ];

  try {
    await navigator.clipboard.writeText(lines.join('\n'));
    showToast(`已复制 ${formatNumber(rows.length)} 行 CSV`);
  } catch {
    showToast('当前环境不支持剪贴板写入', true);
  }
}

function isNtFilename(filename) {
  return /\.nt$/i.test(String(filename || '').trim());
}

function assertNotBusy() {
  if (state.createInProgress) {
    showToast('创建进行中，请等待完成或取消', true);
    return false;
  }
  if (state.actionInProgress) {
    showToast('有操作正在进行，请稍候', true);
    return false;
  }
  return true;
}

function openProgressModal(title) {
  els.progressTitle.textContent = title;
  els.progressModal.classList.remove('hidden');
  els.progressModal.setAttribute('aria-hidden', 'false');
}

function closeProgressModal() {
  els.progressModal.classList.add('hidden');
  els.progressModal.setAttribute('aria-hidden', 'true');
}

function updateProgress(percent, text) {
  const safe = Math.max(0, Math.min(100, Math.round(Number(percent) || 0)));
  els.progressBarFill.style.width = `${safe}%`;
  els.progressPercentText.textContent = `${safe}%`;
  els.progressStepText.textContent = text || '处理中...';
}

function setUiLocked(locked) {
  state.createInProgress = locked;
  document.body.classList.toggle('ui-locked', locked);
  syncButtonStates();
}

function stopCreateProgressPolling() {
  if (state.createProgressTimer) {
    clearInterval(state.createProgressTimer);
    state.createProgressTimer = null;
  }
}

function startCreateProgressPolling() {
  stopCreateProgressPolling();

  let inFlight = false;
  state.createProgressTimer = setInterval(async () => {
    if (inFlight || !state.createTask || state.createTask.phase !== 'creating')
      return;

    inFlight = true;
    try {
      const data = await api('/apex/databases/create/progress');
      const backendPercent = Number(data.progress_percent);
      const percent = Number.isFinite(backendPercent)
        ? Math.max(CREATE_PROGRESS_START, Math.min(99, backendPercent))
        : CREATE_PROGRESS_START;
      const message = data.message ? `${data.step || '创建中'}：${data.message}` : (data.step || '创建中...');
      updateProgress(percent, message);
    } catch {
      // Keep current progress UI even if one poll fails.
    } finally {
      inFlight = false;
    }
  }, 700);
}

function ensureNotAborted(signal) {
  if (signal?.aborted)
    throw new DOMException('Aborted', 'AbortError');
}

// Split large .nt files on newline boundaries in O(N) without repeated string slicing.
async function* fileChunksByNewline(file, targetBytes, signal) {
  let offset = 0;
  while (offset < file.size) {
    ensureNotAborted(signal);
    const rawEnd = Math.min(file.size, offset + targetBytes);
    if (rawEnd >= file.size) {
      yield file.slice(offset, file.size, 'text/plain');
      break;
    }

    // Scan backwards from rawEnd within a small tail window to split cleanly on '\n'.
    const tailWindow = Math.min(64 * 1024, rawEnd - offset);
    const tailBytes = new Uint8Array(await file.slice(rawEnd - tailWindow, rawEnd).arrayBuffer());
    let cutOffset = rawEnd;
    for (let i = tailBytes.length - 1; i >= 0; i -= 1) {
      if (tailBytes[i] === 0x0a) {
        cutOffset = rawEnd - tailWindow + i + 1;
        break;
      }
    }

    yield file.slice(offset, cutOffset, 'text/plain');
    offset = cutOffset;
  }
}

async function uploadNtFileInBatches(database, file, controller) {
  ensureNotAborted(controller.signal);

  if (file.size <= 0)
    throw new Error('上传文件为空，无法创建数据库');

  const splitInChunks = file.size > LARGE_FILE_THRESHOLD_BYTES;
  updateProgress(2, splitInChunks ? '文件大于 1GB，按 16MB 分块上传...' : '文件不超过 1GB，单批上传...');

  const init = await api('/apex/databases/upload/init', {
    method: 'POST',
    body: JSON.stringify({ database, filename: file.name }),
    signal: controller.signal
  });

  const uploadId = init.upload_id;
  state.createTask.uploadId = uploadId;

  let uploadedBytes = 0;
  let batchCount = 0;
  if (splitInChunks) {
    for await (const chunkBlob of fileChunksByNewline(file, CHUNK_TARGET_BYTES, controller.signal)) {
      ensureNotAborted(controller.signal);

      const form = new FormData();
      form.append('upload_id', uploadId);
      form.append('chunk_index', String(batchCount));
      form.append('data_chunk', chunkBlob, `chunk_${batchCount}.nt`);

      await api('/apex/databases/upload/chunk', {
        method: 'POST',
        body: form,
        signal: controller.signal
      });

      uploadedBytes += chunkBlob.size;
      batchCount += 1;
      const ratio = Math.min(1, uploadedBytes / file.size);
      const progress = UPLOAD_PROGRESS_START + ((UPLOAD_PROGRESS_END - UPLOAD_PROGRESS_START) * ratio);
      updateProgress(progress, `正在上传第 ${batchCount} 批（${formatBytes(uploadedBytes)} / ${formatBytes(file.size)}）`);
    }
  } else {
    const form = new FormData();
    form.append('upload_id', uploadId);
    form.append('chunk_index', '0');
    form.append('data_chunk', file, file.name || 'data.nt');

    await api('/apex/databases/upload/chunk', {
      method: 'POST',
      body: form,
      signal: controller.signal
    });
    batchCount = 1;
    updateProgress(UPLOAD_PROGRESS_END, '单批上传完成');
  }

  return { uploadId, totalBatches: batchCount, splitInChunks };
}

function isCancelLikeError(error) {
  if (!error)
    return false;
  const msg = String(error.message || '');
  return error.name === 'AbortError' || /cancel/i.test(msg) || msg.includes('取消');
}

async function cancelCreateTask() {
  if (!state.createTask || state.createTask.cancelRequested)
    return;

  state.createTask.cancelRequested = true;
  els.cancelCreateBtn.disabled = true;
  updateProgress(Number(els.progressPercentText.textContent.replace('%', '')) || 5, '正在提交取消请求...');

  if (state.createTask.phase === 'uploading')
    state.createTask.uploadController?.abort();

  try {
    await api('/apex/databases/create/cancel', {
      method: 'POST',
      body: JSON.stringify({ upload_id: state.createTask.uploadId || '' })
    });
  } catch {
    // Ignore cancel API errors.
  }

  showToast(
    state.createTask.phase === 'uploading'
      ? '已取消上传与创建'
      : '已提交取消请求，等待当前步骤完成'
  );
}

async function createDatabase(event) {
  event.preventDefault();
  if (!assertNotBusy())
    return;

  const database = els.createDbName.value.trim();
  const file = els.createFileInput.files?.[0] || null;

  if (!database) {
    showToast('请填写数据库名', true);
    return;
  }
  if (!DB_NAME_PATTERN.test(database) || database.includes('..')) {
    showToast('数据库名仅允许字母、数字、下划线、连字符和点，且不能以点开头或包含 ..', true);
    return;
  }
  if (!file) {
    showToast('请先选择数据文件', true);
    return;
  }
  if (!isNtFilename(file.name)) {
    showToast('只支持 .nt 格式文件', true);
    return;
  }
  if (file.size <= 0) {
    showToast('上传文件为空，无法创建数据库', true);
    return;
  }

  const uploadController = new AbortController();
  state.createTask = {
    phase: 'uploading',
    uploadId: '',
    uploadController,
    cancelRequested: false
  };

  openProgressModal('创建数据库中');
  updateProgress(1, '准备开始任务...');
  setUiLocked(true);

  try {
    const uploadInfo = await uploadNtFileInBatches(database, file, uploadController);
    if (state.createTask.cancelRequested)
      throw new DOMException('Aborted', 'AbortError');

    state.createTask.phase = 'creating';
    const uploadSummary = uploadInfo.splitInChunks
      ? `上传完成，共 ${formatNumber(uploadInfo.totalBatches)} 批，开始创建数据库...`
      : '上传完成，开始创建数据库...';
    updateProgress(58, uploadSummary);
    startCreateProgressPolling();

    const data = await api('/apex/databases/create', {
      method: 'POST',
      body: JSON.stringify({ database, upload_id: uploadInfo.uploadId })
    });

    updateProgress(100, '数据库创建完成');
    showToast(data.message || '数据库创建成功');
    els.createFileInput.value = '';
    els.selectedFileName.textContent = '未选择文件';
  } catch (error) {
    if (isCancelLikeError(error) || state.createTask.cancelRequested)
      showToast('创建已取消');
    else
      showToast(error.message, true);
  } finally {
    stopCreateProgressPolling();
    setUiLocked(false);
    closeProgressModal();
    state.createTask = null;
    await refreshDashboard(true, true);
  }
}

async function loadDatabaseByName(database) {
  if (!assertNotBusy())
    return;
  if (!database) {
    showToast('没有可加载数据库', true);
    return;
  }

  state.actionInProgress = true;
  els.loadSubmitBtn.textContent = '加载中...';
  syncButtonStates();
  try {
    const data = await api('/apex/databases/load', {
      method: 'POST',
      body: JSON.stringify({ database })
    });
    showToast(data.message || '数据库加载成功');
    await refreshDashboard(true);
  } catch (error) {
    showToast(error.message, true);
  } finally {
    state.actionInProgress = false;
    els.loadSubmitBtn.textContent = '加载并切换';
    syncButtonStates();
  }
}

async function loadDatabase(event) {
  event.preventDefault();
  await loadDatabaseByName(els.existingDbSelect.value);
}

async function deleteDatabase() {
  if (!assertNotBusy())
    return;

  const database = els.existingDbSelect.value;
  if (!database) {
    showToast('没有可删除数据库', true);
    return;
  }

  const confirmed = window.confirm(`确认删除数据库 “${database}”？该操作不可恢复。`);
  if (!confirmed)
    return;

  state.actionInProgress = true;
  els.deleteDbBtn.textContent = '删除中...';
  syncButtonStates();
  try {
    const data = await api('/apex/databases/delete', {
      method: 'POST',
      body: JSON.stringify({ database })
    });
    if (state.activeDatabase === database)
      resetResultPanel();
    showToast(data.message || '数据库删除成功');
    await refreshDashboard(true, true);
  } catch (error) {
    showToast(error.message, true);
  } finally {
    state.actionInProgress = false;
    els.deleteDbBtn.textContent = '删除数据库';
    syncButtonStates();
  }
}

async function runQuery() {
  if (!assertNotBusy())
    return;

  const query = els.queryInput.value.trim();
  if (!query) {
    showToast('请输入查询语句', true);
    return;
  }

  els.runQueryBtn.disabled = true;
  els.runQueryBtn.textContent = '查询中...';

  try {
    const data = await api('/apex/query', {
      method: 'POST',
      body: JSON.stringify({ query })
    });
    renderQueryResult(data);
    if (data.database_stats)
      setActiveDatabaseStats(data.database_stats);
    showToast(`查询完成，共 ${formatNumber(data.results?.count || 0)} 行`);
  } catch (error) {
    showToast(error.message, true);
  } finally {
    els.runQueryBtn.textContent = '运行查询';
    syncButtonStates();
  }
}

function bindEvents() {
  els.refreshAllBtn.addEventListener('click', () => refreshDashboard());
  els.createForm.addEventListener('submit', createDatabase);
  els.cancelCreateBtn.addEventListener('click', cancelCreateTask);

  els.chooseFileBtn.addEventListener('click', () => {
    if (!assertNotBusy())
      return;
    els.createFileInput.click();
  });

  els.createFileInput.addEventListener('change', () => {
    let file = els.createFileInput.files?.[0] || null;
    if (file && !isNtFilename(file.name)) {
      showToast('仅支持 .nt 文件，已取消选择', true);
      els.createFileInput.value = '';
      file = null;
    }
    els.selectedFileName.textContent = file
      ? `${file.name} (${formatBytes(file.size)})`
      : '未选择文件';
  });

  els.existingDbSelect.addEventListener('change', () => renderDatabaseStatsCards());
  els.allDatabaseStatsCards.addEventListener('click', (event) => {
    const card = event.target.closest('.snapshot-card[data-db]');
    if (!card || !assertNotBusy())
      return;
    const db = card.dataset.db;
    if (db && state.existingDatabases.includes(db)) {
      els.existingDbSelect.value = db;
      renderDatabaseStatsCards();
    }
  });
  els.allDatabaseStatsCards.addEventListener('dblclick', (event) => {
    const card = event.target.closest('.snapshot-card[data-db]');
    if (!card || !assertNotBusy())
      return;
    const db = card.dataset.db;
    if (db && state.existingDatabases.includes(db)) {
      els.existingDbSelect.value = db;
      loadDatabaseByName(db);
    }
  });

  els.loadForm.addEventListener('submit', loadDatabase);
  els.deleteDbBtn.addEventListener('click', deleteDatabase);
  els.runQueryBtn.addEventListener('click', runQuery);
  els.clearQueryBtn.addEventListener('click', () => {
    els.queryInput.value = '';
    els.queryInput.focus();
  });
  els.copyCsvBtn.addEventListener('click', copyResultsAsCsv);

  els.queryInput.addEventListener('keydown', (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') {
      event.preventDefault();
      if (!els.runQueryBtn.disabled)
        runQuery();
    }
  });
}

function init() {
  bindEvents();
  resetResultPanel();
  syncButtonStates();
  refreshDashboard(true);
}

init();
