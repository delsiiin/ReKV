'use strict';
const frameQueryState = {controller: null, request: 0, data: null, selected: 0};
function frameQueryMeasures(isInfo) {
  return isInfo ? [
    {key: 'pre_softmax', prunedKey: 'pre_pruned', pruningMode: 'scheffe', label: 'Value-Innovation 信息核 ψ = π · ‖v − ȳ‖₂'},
    {key: 'post_softmax', label: 'Tempered Log-MGF 调温注意力权重 π'},
  ] : attentionMeasures;
}
function clearFrameQuery() {
  frameQueryState.controller?.abort(); frameQueryState.request++;
  frameQueryState.data = null; frameQueryState.selected = 0;
  $('frameQueryPanel').hidden = true; $('exportFrameQueryCsv').disabled = true;
  $('frameQueryMaps').replaceChildren();
  $('frameQueryMeta').textContent = ''; $('frameQueryMass').textContent = '';
  $('frameQueryReadout').textContent = '';
}
function frameQueryFrames() {
  const segment = state.result.segment_experiment.segments[Number($('frameQuerySegment').value)];
  $('frameQueryFrame').replaceChildren();
  segment.frame_indices.forEach((index, local) => {
    const frame = state.result.frames[index];
    const option = node('option', '', `段内 ${local+1}/${segment.frame_indices.length} · 帧 ${index+1} · ${fmt(frame.timestamp, 2)}s`);
    option.value = index; $('frameQueryFrame').append(option);
  });
}
function initFrameQuery() {
  clearFrameQuery();
  const experiment = state.result?.segment_experiment;
  if (!experiment) return;
  $('frameQueryPanel').hidden = false;
  const available = Boolean(experiment.frame_query_attention?.url);
  for (const id of ['frameQueryLayer', 'frameQueryHead', 'frameQuerySegment', 'frameQueryFrame']) {
    $(id).replaceChildren(); $(id).disabled = !available;
  }
  if ($('frameQueryStrategy')) {
    const strategies = experiment.frame_query_attention?.strategies || ['frame_mean_query'];
    const prevStrategy = $('frameQueryStrategy').value;
    $('frameQueryStrategy').replaceChildren();
    const optMean = node('option', '', '帧均值 Query（frame_mean_query）');
    optMean.value = 'frame_mean_query';
    $('frameQueryStrategy').append(optMean);
    if (strategies.includes('frame_info_nucleus')) {
      const optInfo = node('option', '', '信息核 Value-Innovation（frame_info_nucleus）');
      optInfo.value = 'frame_info_nucleus';
      $('frameQueryStrategy').append(optInfo);
    }
    $('frameQueryStrategy').value = strategies.includes(prevStrategy) ? prevStrategy : 'frame_mean_query';
    $('frameQueryStrategy').disabled = !available;
  }
  if ($('frameQueryScope')) {
    $('frameQueryScope').disabled = !available;
    if (!$('frameQueryScope').value) $('frameQueryScope').value = 'segment';
  }
  if (!available) {
    $('frameQueryMeta').textContent = '旧缓存没有帧均值 Query，请重新生成观察数据。'; return;
  }
  const all = node('option', '', '全部层平均'); all.value = 'all'; $('frameQueryLayer').append(all);
  for (let i = 0; i < state.result.model.layers; i++) {
    const option = node('option', '', `第 ${i+1} 层`); option.value = i; $('frameQueryLayer').append(option);
  }
  const allHeads = node('option', '', '全部 Heads 平均'); allHeads.value = 'all'; $('frameQueryHead').append(allHeads);
  const kvHeads = state.result.model.kv_heads ?? 0;
  for (let i = 0; i < kvHeads; i++) {
    const option = node('option', '', `KV Head ${i+1}（GQA 组平均）`); option.value = `kv:${i}`; $('frameQueryHead').append(option);
  }
  for (let i = 0; i < state.result.model.heads; i++) {
    const option = node('option', '', `Query Head ${i+1}`); option.value = i; $('frameQueryHead').append(option);
  }
  experiment.segments.forEach(segment => {
    const option = node('option', '', `Segment ${segment.id+1} · ${fmt(segment.first_timestamp, 1)}–${fmt(segment.last_timestamp, 1)}s`);
    option.value = segment.id; $('frameQuerySegment').append(option);
  });
  frameQueryFrames(); renderFrameQuery();
}
function syncAttentionSelection(source) {
  if (!state.result?.segment_experiment?.frame_query_attention?.url ||
      !state.result?.segment_experiment?.segment_attention?.url) return;
  const from = source === 'frame' ? 'frameQuery' : 'segmentAttention';
  const to = source === 'frame' ? 'segmentAttention' : 'frameQuery';
  if ($(to+'Segment').value !== $(from+'Segment').value) {
    $(to+'Segment').value = $(from+'Segment').value;
    source === 'frame' ? attentionFrames() : frameQueryFrames();
  }
  $(to+'Frame').value = $(from+'Frame').value;
  $(to+'Layer').value = $(from+'Layer').value;
  source === 'frame' ? renderSegmentAttention() : renderFrameQuery();
}
async function renderFrameQuery() {
  frameQueryState.controller?.abort(); const request = ++frameQueryState.request;
  frameQueryState.data = null; $('exportFrameQueryCsv').disabled = true;
  $('frameQueryMaps').replaceChildren(); $('frameQueryMass').textContent = '';
  const url = state.result?.segment_experiment?.frame_query_attention?.url;
  if (!url) return;
  const segment = $('frameQuerySegment').value, frame = $('frameQueryFrame').value, layer = $('frameQueryLayer').value;
  const head = $('frameQueryHead').value;
  const scope = $('frameQueryScope')?.value || 'segment';
  const strategy = $('frameQueryStrategy')?.value || 'frame_mean_query';
  const queryParams = strategy === 'frame_mean_query'
    ? {segment, frame, layer, head, scope}
    : {segment, frame, layer, head, scope, strategy};
  $('frameQueryMeta').textContent = strategy === 'frame_info_nucleus'
    ? '正在计算信息核 Value-Innovation 分数与调温注意力分布…'
    : (scope === 'frame' ? '正在计算当前帧均值 Query 对本帧 Key 的分数…' : '正在计算帧均值 Query 对整个 segment 的分数…');
  $('frameQueryReadout').textContent = '正在读取…';
  const controller = new AbortController(); frameQueryState.controller = controller;
  try {
    const response = await fetch(`${url}?${new URLSearchParams(queryParams)}`, {signal: controller.signal});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
    if (request !== frameQueryState.request) return;
    frameQueryState.data = data;
    const isInfo = data.scoring_strategy === 'frame_info_nucleus';
    const scopeText = (data.scope ?? scope) === 'frame' ? '逐帧独立 (frame)' : 'Segment 分段';
    const strategyPrefix = isInfo ? '信息核 Value-Innovation · ' : '';
    $('frameQueryMeta').textContent = `${strategyPrefix}RoPE 前 · ${scopeText} · ${layer === 'all' ? '全部层平均' : `第 ${Number(layer)+1} 层`} · ${frameQueryHeadLabel(data)} · ${data.query_count} 个帧 Query · ${data.segment_tokens} 个 Key`;
    $('frameQueryMass').textContent = isInfo
      ? `当前帧调温注意力权重和 ${fmt(data.frame_masses.find(f => f.frame_index === Number(frame))?.mass, 6)} · 帧内平均 ψ ${fmt(data.pre_frame_mean, 8)}`
      : `当前帧权重和 ${fmt(data.frame_masses.find(f => f.frame_index === Number(frame))?.mass, 6)} · 归一化范围权重和 ${fmt(data.segment_mass, 6)}`;
    const measures = frameQueryMeasures(isInfo);
    for (const measure of measures) renderAttentionMap(data, measure, data,
      {state: frameQueryState, readToken: readFrameQueryToken, target: 'frameQueryMaps'});
    $('exportFrameQueryCsv').disabled = false; readFrameQueryToken(frameQueryState.selected);
  } catch (error) {
    if (error.name === 'AbortError' || request !== frameQueryState.request) return;
    $('frameQueryMeta').textContent = `帧 Query / 信息核读取失败：${error.message}`;
    $('frameQueryReadout').textContent = '可重新选择帧、策略或层重试。';
  }
}
function frameQueryHeadLabel(data) {
  if (data.head == null || data.head === 'all') return '全部 Heads 平均';
  if (data.head_mode === 'kv_group' || String(data.head).startsWith('kv:')) {
    return `KV Head ${Number(data.kv_head)+1}（GQA 组平均）`;
  }
  return `Query Head ${Number(data.head)+1} → KV Head ${data.kv_head+1}`;
}
function readFrameQueryToken(index) {
  const data = frameQueryState.data; if (!data) return;
  const cell = state.result.spatial.cells[index];
  const isInfo = data.scoring_strategy === 'frame_info_nucleus';
  const scoreLine = isInfo
    ? `Value-Innovation ψ ${fmt(data.pre_softmax[index], 8)} · 调温注意力 π ${fmt(data.post_softmax[index], 8)}`
    : `Softmax 前 ${fmt(data.pre_softmax[index], 8)} · Softmax 后 ${fmt(data.post_softmax[index], 8)}`;
  $('frameQueryReadout').textContent = `Segment ${data.segment_index+1} · 帧 ${data.frame_index+1} · ${frameQueryHeadLabel(data)} · 图片 token #${index} · 全局 token #${data.frame_token_start+index}${cell ? ` · 空间行 ${cell.row+1} / 列 ${cell.col+1}` : ''}\n${scoreLine}`;
  $('frameQueryMaps').querySelectorAll('.attention-overlay rect').forEach(rect => {
    const selected = Number(rect.dataset.tokenIndex) === index;
    rect.setAttribute('stroke', selected ? '#ff8a24' : '#ffffff55');
    rect.setAttribute('stroke-width', selected ? 5 : 1);
  });
}
function frameQueryCsv(data) {
  const isInfo = data.scoring_strategy === 'frame_info_nucleus';
  const pre = isInfo && typeof scheffePruning === 'function'
    ? scheffePruning(data.pre_softmax, data.pre_pruned)
    : frameMeanPruning(data.pre_softmax);
  const post = frameMeanPruning(data.post_softmax);
  const header = 'segment_index,frame_index,layer,image_token,global_token,grid_row,grid_col,query_frames,normalization_key_tokens,pre_softmax,post_softmax,pre_frame_mean,post_frame_mean,pre_pruned,post_pruned,query_head,kv_head,scope,scoring_strategy';
  const rows = data.pre_softmax.map((value, i) => {
    const cell = state.result.spatial.cells[i];
    return [data.segment_index, data.frame_index, data.layer, i, data.frame_token_start+i, cell?.row ?? '', cell?.col ?? '', data.query_count, data.segment_tokens,
      value, data.post_softmax[i], pre.threshold, post.threshold, Number(pre.pruned[i]), Number(post.pruned[i]), data.head ?? 'all', data.kv_head ?? '', data.scope ?? 'segment', data.scoring_strategy ?? 'frame_mean_query'].join(',');
  });
  return header+'\n'+rows.join('\n');
}
$('exportFrameQueryCsv').addEventListener('click', () => {
  const data = frameQueryState.data; if (!data) return;
  const url = URL.createObjectURL(new Blob([frameQueryCsv(data)], {type: 'text/csv;charset=utf-8'}));
  const link = node('a'); link.href = url;
  const headTag = String(data.head ?? 'all').replace(':', '-');
  const stratTag = data.scoring_strategy === 'frame_info_nucleus' ? 'info-nucleus' : 'frame-query';
  link.download = `${stratTag}-${data.scope ?? 'segment'}-segment-${data.segment_index+1}-frame-${data.frame_index+1}-layer-${data.layer}-head-${headTag}.csv`;
  link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
});
$('frameQueryHead').addEventListener('change', renderFrameQuery);
if ($('frameQueryScope')) $('frameQueryScope').addEventListener('change', renderFrameQuery);
if ($('frameQueryStrategy')) $('frameQueryStrategy').addEventListener('change', renderFrameQuery);
for (const field of ['Segment', 'Frame', 'Layer']) {
  $('frameQuery'+field).addEventListener('change', () => {
    if (field === 'Segment') frameQueryFrames();
    renderFrameQuery(); syncAttentionSelection('frame');
  });
  $('segmentAttention'+field).addEventListener('change', () => syncAttentionSelection('summary'));
}
$('segmentAttentionSummary').addEventListener('change', () => syncAttentionSelection('summary'));
document.addEventListener('observation:clear', clearFrameQuery);
document.addEventListener('observation:result', initFrameQuery);
