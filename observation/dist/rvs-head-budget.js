'use strict';

const budgetPolicies = {native: '原版共享', shared_prob: 'Softmax 后共享', equal: '逐头等额',
  adaptive: '逐题动态', fixed: '跨视频固定配额'};
const budgetDirections = {suggested: '建议方向', reverse: '反向交换', random: '随机方向'};
let budgetResult = null;

function budgetMean(values) {
  const numbers = values.filter(Number.isFinite);
  return numbers.length ? numbers.reduce((a, b) => a + b, 0) / numbers.length : null;
}

function budgetExactMatch(question, policy) {
  if (!question.reference_tokens || !question.policies[policy]) return null;
  const normalize = text => text.normalize('NFKC').toLowerCase().replace(/[^\p{L}\p{N}]+/gu, ' ').trim();
  return Number(normalize(question.reference) === normalize(question.policies[policy].answer));
}

function budgetOptions(id, items, selected) {
  const select = $(id);
  select.replaceChildren(...items.map(([value, label]) => new Option(label, String(value))));
  if (items.some(([value]) => String(value) === String(selected))) select.value = String(selected);
}

function budgetBars(title, rows, format, probability = false) {
  const panel = node('div', 'budget-chart');
  panel.append(node('h3', '', title));
  const values = rows.map(row => row[1]).filter(Number.isFinite);
  const domain = Math.max(1e-10, ...values.map(Math.abs));
  for (const [label, value] of rows) {
    const row = node('div', 'budget-bar-row');
    const track = node('div', probability ? 'budget-track' : 'budget-track signed');
    if (Number.isFinite(value)) {
      const bar = node('span', value < 0 ? 'negative' : '');
      const width = probability ? 100 * Math.max(0, Math.min(1, value)) : 50 * Math.abs(value) / domain;
      bar.style.width = width + '%';
      bar.style.left = (probability ? 0 : value < 0 ? 50 - width : 50) + '%';
      track.append(bar);
    }
    row.append(node('span', '', label), track, node('span', '', format(value)));
    panel.append(row);
  }
  return panel;
}

function budgetMcSummary(questions, names) {
  const rows = names.map(name => {
    const policies = questions.map(q => q.policies[name]).filter(Boolean);
    const correct = policies.filter(p => p.correct).length;
    const tokens = budgetMean(policies.map(p => p.layers.reduce((total, layer) =>
      total + layer.visual_tokens.reduce((a, b) => a + b, 0), 0)));
    return {label: budgetPolicies[name], correct, total: policies.length, accuracy: correct/policies.length,
      margin: budgetMean(policies.map(p => p.margin)), tokens};
  });
  return [
    budgetBars('端到端五选一 · 生成答案正确率', rows.map(r => [r.label, r.accuracy]), pct, true),
    compressionTable(['策略', '答对 / 评估题数', '正确率', '平均正确选项分差', '平均视觉 head-token 数'],
      rows.map(r => [r.label, r.correct + ' / ' + r.total, pct(r.accuracy), fmt(r.margin, 5), fmt(r.tokens, 0)])),
    node('p', 'muted', '每个评估视频一道题。按贪心生成的 A–E 字母判分，无法解析的回答计错。分差为正确选项与最高分错误选项的对数概率之差。')
  ];
}

function budgetOpenEndedSummary(questions, names, videoMean) {
  const delta = name => videoMean(q => {
    const score = q.policies[name]?.reference_logp, equal = q.policies.equal.reference_logp;
    return Number.isFinite(score) && Number.isFinite(equal) ? score - equal : null;
  });
  return [
    budgetBars('端到端问答 · 相对等额的参考答案 Δ log P / token', names.map(k => [budgetPolicies[k], delta(k)]), v => fmt(v, 5)),
    compressionTable(['策略', '已生成 / 可评分题数', '参考答案文本匹配率', '平均参考答案 log P / token', '平均视觉 head-token 数（所有层）'],
      names.map(name => {
        const scored = questions.filter(q => Number.isFinite(q.policies[name]?.reference_logp)).length;
        return [budgetPolicies[name], `${questions.filter(q => q.policies[name]).length} / ${scored}`,
          pct(videoMean(q => budgetExactMatch(q, name))), fmt(videoMean(q => q.policies[name]?.reference_logp), 5),
          fmt(videoMean(q => q.policies[name] ? q.policies[name].layers.reduce((sum, l) =>
            sum + l.visual_tokens.reduce((a, b) => a+b, 0), 0) : null), 0)];
      })),
    node('p', 'muted', '文本匹配率比较生成回答与参考答案的完整文本，忽略大小写、标点和多余空白。同义改写可能计为未匹配。')
  ];
}

function renderBudgetCohort() {
  const study = budgetResult.compression_experiment.runs.after.head_budget;
  const p = budgetResult.parameters;
  const mc = study.dataset === 'EgoSchema';
  const videos = study.evaluation.slice(0, Number($('budgetCount').value));
  const questions = videos.flatMap(v => v.questions);
  const videoMean = fn => budgetMean(videos.map(v => budgetMean(v.questions.map(fn))));
  const ids = videos.map(v => v.sample_id).join('、');
  const calibration = study.calibration.map(v => v.sample_id).join('、') || '无';
  const source = mc ? 'EgoSchema · ' + study.split + ' · 种子 ' + study.seed : 'RVS ' + study.split;
  $('budgetProvenance').textContent = `${source} · 评估 ${videos.length} 个视频（${questions.length} 题） · 独立校准 ${study.calibration.length} 个视频 · ${p.sample_fps} FPS · 从 ${p.start_time}s 开始 · ${p.max_frames ?? '全部'} 帧 · ${p.dtype} · KV 预算 ${p.compression_budget_tokens} · Top-K ${p.compression_topk} · recent ${p.compression_recent_frames} · ${p.compression_granularity} / ${p.scoring_strategy} / ${p.scoring_scope}${p.rate_policy ? ' / ' + p.rate_policy : ''}。各评估视频等权。`;
  $('budgetSampleIds').querySelector('p').textContent = `评估：${ids}。校准：${calibration}。`;
  const container = $('budgetAggregate');
  const cov = Object.entries({equal: '逐头等额', adaptive: '逐题动态', oracle: '注意力上界'}).map(([key, label]) =>
    [label, videoMean(q => budgetMean(q.coverage.map(layer => layer.retained[key])))]);
  const directions = Object.entries(budgetDirections).map(([key, label]) => [label,
    videoMean(q => budgetMean(q.swaps.filter(s => s.direction === key).map(s => s.delta)))]);
  const names = Object.keys(budgetPolicies).filter(name => questions.some(q => q.policies[name]));
  const swapped = questions.filter(q => q.swaps.length).length;
  container.replaceChildren(
    budgetBars('历史注意力覆盖率 · 同次全候选前向、相同名额', cov, pct, true),
    budgetBars(mc ? '单层配额交换 · 相对等额的正确选项分差变化' : '单层配额交换 · 相对等额的参考答案 Δ log P / token', directions, v => fmt(v, 5)),
    node('p', 'muted', `有可评分交换的题数 ${swapped}/${questions.length}。正值表示${mc ? '正确选项相对最强错误选项的分差扩大' : '模型给参考答案的概率提高'}。`));
  const summary = mc ? budgetMcSummary(questions, names) : budgetOpenEndedSummary(questions, names, videoMean);
  container.append(...summary);
  if (!study.fixed_fractions) container.append(node('p', 'muted', '固定配额缺少可用校准数据。'));
  if (cov.every(row => row[1] == null)) container.append(node('p', 'muted', '当前样本没有可计量的历史注意力。'));
  const options = videos.flatMap(v => v.questions.map((q, i) => [v.sample_id + '/' + i,
    `${v.sample_id} · ${mc ? '题 ' + q.question_id : q.question_index == null ? '自定义' : '标注 ' + (q.question_index + 1)} · ${q.question}`]));
  budgetOptions('budgetQuestion', options, $('budgetQuestion').value);
  renderBudgetDetail();
}

function budgetCurves(layer) {
  const plot = node('figure', 'budget-curves');
  const count = layer.candidate_ids.length;
  plot.append(node('figcaption', '', '各 KV head 的累积覆盖率 · 横轴为按检索概率依次取用的历史帧数'));
  if (!layer.heads.some(h => h.coverage?.length)) {
    plot.append(node('p', 'muted', '该层没有可绘制的历史注意力。'));
    return plot;
  }
  const chart = csvg('svg', {viewBox: '0 0 560 160', role: 'img', 'aria-label': '各 KV head 的历史注意力覆盖曲线'});
  const x = n => 42 + 496*n/count, y = fraction => 133 - 118*fraction;
  for (const fraction of [0, .5, 1]) {
    chart.append(csvg('line', {x1:x(0), x2:x(count), y1:y(fraction), y2:y(fraction), stroke:'#dce5e8'}),
      csvg('text', {x:35, y:y(fraction)+4, 'text-anchor':'end'}, (100*fraction)+'%'));
  }
  const k = layer.history_budget;
  chart.append(csvg('line', {x1:x(k), x2:x(k), y1:y(0), y2:y(1), stroke:'#687b86', 'stroke-dasharray':'3 3'}));
  for (const rank of new Set([0, k, count])) chart.append(csvg('text', {x:x(rank), y:151, 'text-anchor':'middle'}, rank));
  const legend = node('div', 'budget-legend');
  layer.heads.forEach((head, i) => {
    if (!head.coverage?.length) return;
    const color = ['#087f80','#b45b28','#526ea6','#955888'][i % 4];
    const points = [0, ...head.coverage].map((v, n) => x(n)+','+y(v)).join(' ');
    const line = csvg('polyline', {points, fill:'none', stroke:color, 'stroke-width':2});
    line.append(csvg('title', {}, 'KV '+i));
    chart.append(line);
    const label = node('span', '', 'KV '+i);
    label.style.color = color;
    legend.append(label);
  });
  plot.append(chart, legend);
  return plot;
}

function renderBudgetDetail() {
  const [sid, index] = $('budgetQuestion').value.split('/');
  const study = budgetResult.compression_experiment.runs.after.head_budget;
  const video = study.evaluation.find(v => v.sample_id === sid);
  const q = video.questions[Number(index)];
  budgetOptions('budgetLayer', q.coverage.map(row => [row.layer, row.layer]), $('budgetLayer').value);
  const layer = Number($('budgetLayer').value), ref = q.coverage[layer];
  const names = Object.keys(budgetPolicies).filter(name => q.policies[name]);
  const detail = $('budgetDetail');
  const k = ref.history_budget;
  const mc = study.dataset === 'EgoSchema';
  const letter = n => Number.isInteger(n) ? String.fromCharCode(65+n) : '未解析';
  detail.replaceChildren(
    node('p', '', `${video.video_id} · 采样 ${video.timestamps.length} 帧（${fmt(video.timestamps[0], 2)}–${fmt(video.timestamps.at(-1), 2)}s） · ${ref.candidate_ids.length} 个历史候选 · ${video.recent_ids.length} 个保护帧 · 等额时每 head 取 ${k} 个历史帧`),
    node('p', '', q.question),
    ...(mc ? q.choices.map((choice, i) => node('div', 'muted', letter(i) + '. ' + choice.replace(/^[A-E]\.\s*/, ''))) : []),
    node('p', 'muted', '参考答案：' + (mc ? letter(q.gold) : q.reference || '无')),
    mc ? compressionTable(['策略', '本层各 head 历史配额', '生成回答', '判分', '正确选项分差'],
      names.map(n => {
        const policy = q.policies[n];
        return [budgetPolicies[n], policy.layers[layer].history_quotas.join(' / '), policy.answer,
          policy.correct ? '正确' : '错误', fmt(policy.margin, 5)];
      })) : compressionTable(['策略', '本层各 head 历史配额', '生成回答', '参考答案 log P / token'],
      names.map(n => [budgetPolicies[n], q.policies[n].layers[layer].history_quotas.join(' / '),
        q.policies[n].answer, fmt(q.policies[n].reference_logp, 5)])),
    budgetCurves(ref),
    compressionTable(['KV head', '历史注意力质量', '等额选帧覆盖率', '覆盖 90% 历史注意力所需帧数'],
      ref.heads.map((h, i) => [i, pct(h.history_mass), pct(h.coverage ? (k ? h.coverage[k-1] : 0) : null),
        h.coverage ? h.coverage.findIndex(value => value >= .9) + 1 : '—'])));
  if (q.swaps.length) detail.append(compressionTable(['交换层', '方向', '转出 → 接收 head', '交换历史帧数', mc ? '正确选项分差变化' : 'Δ log P / token'],
    q.swaps.map(s => [s.layer, budgetDirections[s.direction], `${s.donor} → ${s.recipient}`, s.amount, fmt(s.delta, 5)])));
  else detail.append(node('p', 'muted', '配额交换：' + q.swap_skip_reason));
}

function renderHeadBudget(result) {
  const study = result.compression_experiment.runs.after.head_budget;
  $('headBudgetPanel').hidden = !study;
  budgetResult = study ? result : null;
  if (!study) return;
  $('budgetPermalink').href = '/?head_budget=' + encodeURIComponent(result.job_id);
  budgetOptions('budgetCount', study.evaluation.map((_, i) => [i+1, i+1]), study.evaluation.length);
  renderBudgetCohort();
}

async function openSavedHeadBudget(job) {
  if (!/^[a-f0-9]{24}$/.test(job)) throw new Error('无效的观察任务 ID');
  const result = await api('/artifacts/' + job + '/result.json');
  if (!result.compression_experiment?.runs.after.head_budget) throw new Error('此任务没有逐头帧预算记录');
  renderHeadBudget(result);
  $('controls').hidden = true;
  $('modelInfo').textContent = result.compression_experiment.runs.after.head_budget.dataset ?? result.sample.video_id;
  document.querySelector('main').replaceChildren($('headBudgetPanel'));
}

$('budgetCount').addEventListener('change', renderBudgetCohort);
$('budgetQuestion').addEventListener('change', renderBudgetDetail);
$('budgetLayer').addEventListener('change', renderBudgetDetail);
document.addEventListener('observation:clear', () => {
  budgetResult = null;
  $('headBudgetPanel').hidden = true;
  $('budgetAggregate').replaceChildren();
  $('budgetDetail').replaceChildren();
});
