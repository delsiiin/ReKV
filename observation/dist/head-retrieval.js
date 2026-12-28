'use strict';

const headRetrieval = {controller: null, layer: null, trace: null, comparison: null, page: 0};
const retrievalPageSize = 12;

async function openSavedHeadRetrieval(job) {
  if (!/^[a-f0-9]{24}$/.test(job)) throw new Error('无效的观察任务 ID');
  const result = await api('/artifacts/' + job + '/result.json');
  const runs = result.compression_experiment?.runs;
  if (!runs || !Object.values(runs).some(run => compressionAnswers(run).some(a => a.head_retrieval))) {
    throw new Error('此任务没有逐 head 检索记录');
  }
  state.compression = result;
  prepareCompressionQuestions(result.compression_experiment);
  const select = $('compressionAnswerQuestion'), panel = $('headRetrievalPanel');
  select.removeEventListener('change', renderCompressionAnswer);
  select.addEventListener('change', prepareHeadRetrieval);
  const label = node('label', '', '问题');
  label.append(select);
  panel.querySelector('.cache-state-controls').prepend(label);
  $('controls').hidden = true;
  $('modelInfo').textContent = result.sample.video_id;
  document.querySelector('main').replaceChildren(panel);
  prepareHeadRetrieval();
}

function clearHeadRetrieval() {
  headRetrieval.controller?.abort();
  Object.assign(headRetrieval, {controller: null, layer: null, trace: null, comparison: null, page: 0});
  $('headRetrievalPanel').hidden = true;
  $('headRetrievalMap').replaceChildren();
  $('headRetrievalPages').hidden = true;
  $('headRetrievalDownload').hidden = true;
  $('headRetrievalSets').hidden = true;
}

function prepareHeadRetrieval() {
  const result = state.compression;
  const index = Number($('compressionAnswerQuestion').value);
  const side = $('headRetrievalSide');
  const runs = result.compression_experiment.runs;
  for (const option of side.options) {
    option.disabled = !compressionAnswers(runs[option.value])[index]?.head_retrieval;
  }
  const available = [...side.options].filter(option => !option.disabled);
  if (!available.length) { clearHeadRetrieval(); return; }
  if (!available.some(option => option.value === side.value)) side.value = available[0].value;
  const answer = compressionAnswers(runs[side.value])[index];
  headRetrieval.trace = answer.head_retrieval;
  const layers = $('headRetrievalLayer'), previous = layers.selectedIndex;
  layers.replaceChildren(...headRetrieval.trace.layer_files.map((_, i) => {
    const option = node('option', '', 'Layer ' + i);
    option.value = i;
    return option;
  }));
  layers.selectedIndex = Math.max(0, Math.min(previous, layers.length - 1));
  $('headRetrievalQuestion').textContent = 'Q' + answer.question_id + ' · ' + answer.question;
  $('headRetrievalPanel').hidden = false;
  headRetrieval.page = 0;
  loadHeadRetrievalLayer();
}

async function loadHeadRetrievalLayer() {
  headRetrieval.controller?.abort();
  const controller = new AbortController();
  headRetrieval.controller = controller;
  headRetrieval.layer = null;
  $('headRetrievalMap').replaceChildren();
  $('headRetrievalPages').hidden = true;
  $('headRetrievalDownload').hidden = true;
  $('headRetrievalSets').hidden = true;
  $('headRetrievalLegend').textContent = '正在读取所选层…';
  const filename = headRetrieval.trace.layer_files[$('headRetrievalLayer').selectedIndex];
  const url = '/artifacts/' + state.compression.job_id + '/' + filename;
  try {
    const response = await fetch(url, {signal: controller.signal});
    if (!response.ok) throw new Error('HTTP ' + response.status);
    const layer = await response.json();
    if (controller.signal.aborted) return;
    headRetrieval.comparison = compareKvHeadTopk(layer, headRetrieval.trace);
    headRetrieval.layer = layer;
    renderHeadRetrievalSets();
    renderHeadRetrieval();
    $('headRetrievalDownload').href = url;
    $('headRetrievalDownload').hidden = false;
  } catch (error) {
    if (!controller.signal.aborted) $('headRetrievalLegend').textContent = '读取检索分数失败 · ' + error.message;
  }
}

function compareKvHeadTopk(layer, trace) {
  const recent = new Set(trace.recent_frame_ids), actual = new Set(layer.selected_frame_ids);
  const candidates = new Set(layer.frame_ids);
  const actualRanked = layer.selected_frame_ids.filter(id => candidates.has(id));
  if (Array.isArray(layer.selected_by_head)) {
    const tokenCounts = layer.head_token_counts ?? {};
    const headHistSets = layer.selected_by_head.map(row => new Set(row.filter(id => candidates.has(id))));
    const sharedAll = new Set(actualRanked.filter(id => headHistSets.every(s => s.has(id))));
    const heads = layer.selected_by_head.map((row, h) => {
      const picked = headHistSets[h];
      const evicted = new Set(layer.frame_ids.filter(id => {
        const counts = tokenCounts[String(id)];
        return Array.isArray(counts) && h < counts.length && counts[h] <= 0;
      }));
      let usedTokens = layer.sink_tokens ?? 0;
      for (const id of row) {
        const counts = tokenCounts[String(id)];
        if (Array.isArray(counts) && h < counts.length) usedTokens += counts[h];
      }
      const ranked = [...picked].sort((a, b) => a - b);
      return {
        picked,
        evicted,
        usedTokens,
        common: ranked.filter(id => sharedAll.has(id)),
        headOnly: ranked.filter(id => !sharedAll.has(id)),
        actualOnly: actualRanked.filter(id => !picked.has(id)),
      };
    });
    return {
      mode: 'per_head_budget',
      budgetTokens: layer.budget_tokens ?? trace.qa_budget_tokens ?? null,
      recent, actual, candidates, actualRanked, sharedAll, heads,
    };
  }
  const group = layer.scores.length / trace.kv_heads;
  if (!Number.isInteger(group) || group < 1) throw new Error('Query head 与 KV head 数量不匹配');

  const heads = [];
  for (let head = 0; head < trace.kv_heads; head++) {
    const totals = new Float64Array(layer.frame_ids.length);
    for (const scores of layer.scores.slice(head * group, (head + 1) * group)) {
      scores.forEach((score, i) => { totals[i] += score; });
    }
    // A tied score keeps its column order in the recorded candidate array.
    const order = Array.from(totals.keys()).sort((i, j) => totals[j] - totals[i] || i - j);
    const ranked = order.slice(0, actualRanked.length).map(i => layer.frame_ids[i]);
    const picked = new Set(ranked);
    heads.push({picked, evicted: new Set(), usedTokens: null, common: ranked.filter(id => actual.has(id)),
      headOnly: ranked.filter(id => !actual.has(id)), actualOnly: actualRanked.filter(id => !picked.has(id))});
  }
  return {mode: 'shared_topk', budgetTokens: null, recent, actual, candidates, actualRanked, heads};
}

function renderHeadRetrievalSets() {
  const {mode, budgetTokens, recent, actual, actualRanked, sharedAll, heads} = headRetrieval.comparison;
  const ids = values => [...values].sort((a, b) => a - b).join(', ') || '—';
  if (mode === 'per_head_budget') {
    $('headRetrievalLegend').textContent = '逐 KV head 独立预算检索 · 层并集 ' + actual.size + ' 帧（历史并集 ' + actualRanked.length +
      '，全 head 共选 ' + sharedAll.size + '，近期保护 ' + recent.size + (budgetTokens != null ? '，预算 ' + budgetTokens + ' tok/head' : '') + '）。';
    const rows = heads.map((head, i) => [
      'KV ' + i + (head.usedTokens != null ? ' (' + head.usedTokens + ' tok)' : ''),
      ids([...head.picked, ...recent]),
      ids(head.common),
      ids(head.headOnly),
      ids(head.actualOnly),
      ids(head.evicted),
    ]);
    $('headRetrievalSetTable').replaceChildren(
      node('p', '', '层实际并集（含保护帧） · ' + ids(actual)),
      compressionTable(['KV head', '实际选中（含保护帧）', '全 head 共选', '部分 head 选中', '仅其他 head 选中', '该 head 0-bit 淘汰'], rows));
  } else {
    $('headRetrievalLegend').textContent = '本层实际选中 ' + actual.size + ' 帧（评分 ' + actualRanked.length +
      '，近期保护 ' + recent.size + '）。';
    const rows = heads.map((head, i) => ['KV ' + i, ids([...head.picked, ...recent]),
      ids(head.common), ids(head.headOnly), ids(head.actualOnly)]);
    $('headRetrievalSetTable').replaceChildren(
      node('p', '', '实际 Top-K（含保护帧） · ' + ids(actual)),
      compressionTable(['KV head', '独立 Top-K（含保护帧）', '共同评分入选', '仅 KV head 入选', '仅实际入选'], rows));
  }
  $('headRetrievalSets').hidden = false;
}

function formatHeadOverlap(shared, picked) {
  if (!picked) return '—（0/0）';
  const percent = Math.round(shared * 10000 / picked) / 100;
  return percent.toFixed(2) + '%（' + shared + '/' + picked + '）';
}

function renderHeadRetrieval() {
  const {layer, comparison, page} = headRetrieval;
  if (!layer) return;
  const {mode, budgetTokens, recent, actual, actualRanked, candidates, heads} = comparison;
  const isPerHead = mode === 'per_head_budget';
  const sharedRecent = [...recent].filter(id => actual.has(id)).length;
  const frames = state.compression.frames;
  const start = page * retrievalPageSize, visible = frames.slice(start, start + retrievalPageSize);
  const table = node('table', 'retrieval-matrix'), header = table.createTHead().insertRow();
  table.setAttribute('aria-label', 'Layer ' + layer.layer + (isPerHead ? ' 逐 head 实际选帧与层并集对照' : ' 独立选帧与实际选帧对照'));
  header.append(node('th', '', 'KV head / 帧 ID'));
  for (const frame of visible) {
    const id = frame.index, col = node('th', '', id + ' · ' + fmt(frame.timestamp, 1) + 's');
    const status = recent.has(id) ? '近期保护' : actual.has(id) ? (isPerHead ? '✓ 并集入选' : '✓ 实际入选') :
      candidates.has(id) ? '未选中' : '整帧淘汰';
    col.append(node('small', '', status));
    col.scope = 'col';
    header.append(col);
  }
  const body = table.createTBody();
  heads.forEach((head, index) => {
    const row = body.insertRow(), label = node('th', '', 'KV ' + index);
    label.scope = 'row';
    const picked = head.picked.size;
    if (isPerHead) {
      label.append(
        node('small', '', '选中 ' + (picked + recent.size) + ' 帧 · 占并集 ' + formatHeadOverlap(picked, actualRanked.length)),
        node('small', '', (head.usedTokens != null ? head.usedTokens + (budgetTokens != null ? '/' + budgetTokens : '') + ' tok' : '') + (head.evicted.size ? ' · 0bit淘汰 ' + head.evicted.size : '')));
    } else {
      const shared = head.common.length;
      label.append(node('small', '', '重合率 ' + formatHeadOverlap(shared + sharedRecent, picked + recent.size)),
                   node('small', '', '仅评分 ' + formatHeadOverlap(shared, picked)));
    }
    row.append(label);
    for (const {index: id} of visible) {
      const cell = row.insertCell();
      if (recent.has(id)) { cell.className = 'protected'; cell.textContent = '保护'; }
      else if (!candidates.has(id)) { cell.className = 'unscored'; cell.textContent = '整帧淘汰'; }
      else if (head.evicted?.has(id)) { cell.className = 'head-evicted'; cell.textContent = '0bit淘汰'; }
      else if (isPerHead) {
        if (head.picked.has(id) && comparison.sharedAll.has(id)) { cell.className = 'both'; cell.textContent = '共选'; }
        else if (head.picked.has(id)) { cell.className = 'head-only'; cell.textContent = '本 head'; }
        else if (actual.has(id)) { cell.className = 'actual-only'; cell.textContent = '他 head'; }
        else { cell.textContent = '未选'; }
      } else if (head.picked.has(id) && actual.has(id)) { cell.className = 'both'; cell.textContent = '共同'; }
      else if (head.picked.has(id)) { cell.className = 'head-only'; cell.textContent = '仅 KV'; }
      else if (actual.has(id)) { cell.className = 'actual-only'; cell.textContent = '仅实际'; }
      else { cell.textContent = '均未选'; }
    }
  });
  $('headRetrievalMap').replaceChildren(table);
  $('headRetrievalPages').hidden = frames.length <= retrievalPageSize;
  $('headRetrievalRange').textContent = '帧 ' + visible[0].index + '–' + visible.at(-1).index + ' / 共 ' + frames.length + ' 帧';
  $('headRetrievalPrev').disabled = start === 0;
  $('headRetrievalNext').disabled = start + visible.length >= frames.length;
}

$('headRetrievalPrev').addEventListener('click', () => { headRetrieval.page--; renderHeadRetrieval(); });
$('headRetrievalNext').addEventListener('click', () => { headRetrieval.page++; renderHeadRetrieval(); });
$('headRetrievalSide').addEventListener('change', prepareHeadRetrieval);
$('headRetrievalLayer').addEventListener('change', loadHeadRetrievalLayer);
document.addEventListener('observation:clear', clearHeadRetrieval);
