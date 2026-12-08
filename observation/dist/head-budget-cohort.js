// Embedded in the offline report. Cohorts follow the seeded evaluation order in run.json.
function average(values) {
  return values.reduce((sum,value)=>sum+value,0)/values.length;
}

function meanInterval(values) {
  const mean=average(values), n=values.length;
  if(n===1) return {mean};
  // Use the same video draws for each paired metric of a given cohort size.
  let seed=2026;
  const draws=[];
  for(let b=0;b<5000;b++){
    let sum=0;
    for(let i=0;i<n;i++){
      seed=(Math.imul(1664525,seed)+1013904223)>>>0;
      sum+=values[Math.floor(seed/4294967296*n)];
    }
    draws.push(sum/n);
  }
  draws.sort((a,b)=>a-b);
  function quantile(p){
    const index=(draws.length-1)*p, low=Math.floor(index);
    return draws[low]+(index-low)*(draws[low+1]-draws[low]);
  }
  return {mean,low:quantile(.025),high:quantile(.975)};
}

function cohortTable(parent,headers,rows) {
  const wrap=document.createElement('div'),table=document.createElement('table');
  wrap.className='scroll';
  const header=table.createTHead().insertRow();
  for(const label of headers){
    const th=document.createElement('th');th.textContent=label;header.append(th);
  }
  const body=table.createTBody();
  for(const row of rows) cells(body.insertRow(),row);
  wrap.append(table);parent.append(wrap);
  return table;
}

function heatmap(parent,label,matrix,unit) {
  // Each column is a decoder layer and each row is a KV head.
  const values=matrix.flat(), low=Math.min(...values), high=Math.max(...values);
  const title=document.createElement('h3');
  title.textContent=label;parent.append(title);
  const wrap=document.createElement('div'),table=document.createElement('table');
  wrap.className='scroll';table.className='cohort-heat';
  const header=table.createTHead().insertRow();
  for(const v of ['头／层',...matrix.map((_,i)=>i)]){
    const th=document.createElement('th');th.textContent=v;header.append(th);
  }
  const body=table.createTBody();
  for(let h=0;h<matrix[0].length;h++){
    const row=body.insertRow(),th=document.createElement('th');th.textContent='KV '+h;row.append(th);
    matrix.forEach((column,i)=>{
      const value=column[h],fraction=high===low?0.5:(value-low)/(high-low);
      const td=row.insertCell();
      td.style.backgroundColor='hsl(174 52% '+(95-62*fraction)+'%)';
      td.title='层 '+i+'，KV '+h+'：'+value.toFixed(3)+' '+unit;
      td.setAttribute('aria-label',td.title);
    });
  }
  wrap.append(table);parent.append(wrap);
  const scale=document.createElement('p');scale.className='note';
  scale.textContent='浅 → 深　'+low.toFixed(3)+' 至 '+high.toFixed(3)+' '+unit;
  parent.append(scale);
}

function subsetCoverage(samples) {
  const parent=el('coverageSubset'),layers=samples.flatMap(d=>d.layers);
  const heads=layers[0].history.length;
  const valid=layers.flatMap(l=>l.coverage).filter(c=>c.length);
  if(valid.length){
    const width=valid.reduce((n,c)=>Math.min(n,c.length),Infinity);
    const rows=Array.from({length:heads},(_,h)=>{
      const curves=layers.map(l=>l.coverage[h]).filter(c=>c.length);
      return curves.length?Array.from({length:width},(_,i)=>average(curves.map(c=>c[i]))):[];
    });
    const legend=document.createElement('div');legend.className='legend';
    rows.forEach((row,h)=>{
      const tag=document.createElement('span');tag.style.borderColor=colors[h%colors.length];
      tag.textContent='KV '+h;legend.append(tag);
    });
    const canvas=document.createElement('canvas');canvas.width=800;canvas.height=278;
    canvas.setAttribute('aria-label','所选样本的平均历史注意力覆盖曲线');
    parent.append(legend,canvas);draw(rows,k,canvas);
  }
  const next=samples[0].layers.map((l,i)=>l.next_mass.map((_,h)=>100*average(samples.map(d=>d.layers[i].next_mass[h]))));
  heatmap(parent,'均匀配额之后下一帧的注意力',next,'%');
  const fractions=layers.map(l=>l.retained).filter(Boolean);
  if(fractions.length){
    showRetained(Object.fromEntries(['equal','adaptive','oracle'].map((name,i)=>[name,average(fractions.map(f=>f[i]))])));
  }else{
    el('retained').textContent='所选样本没有可归一化的历史注意力。';
  }
}

function intervalValue(stat) {
  const value=stat.mean.toFixed(4);
  return stat.low===undefined?value:value+' ['+stat.low.toFixed(4)+', '+stat.high.toFixed(4)+']';
}

function swapLines(parent, rows) {
  const canvas=document.createElement('canvas');canvas.width=720;canvas.height=200;
  canvas.setAttribute('aria-label','各视频在三个交换方向上的正确选项分差变化');
  parent.append(canvas);
  const ctx=canvas.getContext('2d'),values=rows.flat();
  const limit=Math.max(.001,...values.map(Math.abs)), xs=[115,350,585],y=v=>88-72*v/limit;
  ctx.strokeStyle='#a8b5b8';ctx.beginPath();ctx.moveTo(60,y(0));ctx.lineTo(665,y(0));ctx.stroke();
  ctx.font='13px sans-serif';ctx.fillStyle='#334650';
  for(const tick of [-limit,0,limit]) ctx.fillText(tick.toFixed(3),4,y(tick)+4);
  Object.values(directions).forEach((label,i)=>ctx.fillText(label,xs[i]-12,190));
  function line(row,color,width){
    ctx.beginPath();ctx.strokeStyle=color;ctx.lineWidth=width;ctx.moveTo(xs[0],y(row[0]));
    row.slice(1).forEach((v,i)=>ctx.lineTo(xs[i+1],y(v)));ctx.stroke();
  }
  rows.forEach(row=>line(row,'#a7b7bc',1));
  line(xs.map((_,i)=>average(rows.map(row=>row[i]))),colors[0],3);
}

function subsetSwaps(samples) {
  const parent=el('swapsSubset'),names=Object.keys(directions);
  const values=samples.map(d=>run.layers.map(l=>names.map(name=>
    d.layers[l].swaps.find(s=>s.direction===name).margin-d.answers.equal[2])));
  const byVideo=values.map(layers=>names.map((_,i)=>average(layers.map(row=>row[i]))));
  const rows=run.layers.map((layer,i)=>[layer,...names.map((_,j)=>intervalValue(meanInterval(values.map(v=>v[i][j]))))]);
  rows.push(['跨层均值',...names.map((_,i)=>intervalValue(meanInterval(byVideo.map(v=>v[i]))))]);
  cohortTable(parent,['干预层',...Object.values(directions)],rows);
  swapLines(parent,byVideo);
  const note=document.createElement('p');note.className='note';
  note.textContent='细线代表各视频，粗线为均值。建议相对反向的分差变化为 '+
    intervalValue(meanInterval(byVideo.map(v=>v[0]-v[1])))+'，相对随机为 '+
    intervalValue(meanInterval(byVideo.map(v=>v[0]-v[2])))+'。';
  parent.append(note);
}

function subsetPolicies(samples) {
  const parent=el('policiesSubset');
  const rows=Object.entries(policies).map(([key,name])=>{
    const correct=samples.filter(d=>d.answers[key][1]).length;
    const delta=meanInterval(samples.map(d=>d.answers[key][2]-d.answers.equal[2]));
    const tokens=average(samples.map(d=>d.layers.reduce((sum,l)=>
      sum+l.policies[key][1].reduce((a,b)=>a+b,0),0)));
    return [name,correct+'/'+samples.length+' ('+(100*correct/samples.length).toFixed(1)+'%)',
      average(samples.map(d=>d.answers[key][2])).toFixed(4),intervalValue(delta),Math.round(tokens).toLocaleString()];
  });
  const table=cohortTable(parent,['策略','贪心正确率','平均分差','相对等额的分差变化','每题平均视觉 head-token'],rows);
  Object.keys(policies).forEach((key,i)=>{
    const cell=table.tBodies[0].rows[i].cells[1],meter=document.createElement('meter');
    meter.min=0;meter.max=samples.length;meter.value=samples.filter(d=>d.answers[key][1]).length;
    meter.setAttribute('aria-label',policies[key]+'答对的视频数');cell.append(meter);
  });
  const means=[],sds=[];
  samples[0].layers.forEach((layer,i)=>{
    const headMeans=[],headSDs=[];
    layer.policies.adaptive[0].forEach((_,h)=>{
      const counts=samples.map(d=>d.layers[i].policies.adaptive[0][h]);
      const mean=average(counts);headMeans.push(mean);
      headSDs.push(Math.sqrt(average(counts.map(v=>(v-mean)**2))));
    });
    means.push(headMeans);sds.push(headSDs);
  });
  heatmap(parent,'动态配额均值',means,'帧');
  if(samples.length>1) heatmap(parent,'动态配额跨视频标准差',sds,'帧');
}

function updateCohort() {
  const count=Number(el('cohortCount').value), samples=data.samples.slice(0,count);
  const full=count===data.samples.length && count>1;
  const sampleSelect=el('sample'), old=Number(sampleSelect.value)||0;
  sampleSelect.replaceChildren();
  addOptions(sampleSelect,samples.map((d,i)=>(i+1)+' · '+d.video_id));
  sampleSelect.value=Math.min(old,count-1);
  for(const id of ['coverage','swaps','policies']){
    el(id+'All').hidden=!full;
    const subset=el(id+'Subset');subset.hidden=full;subset.replaceChildren();
  }
  el('cohortInfo').textContent='按固定抽样顺序取前 '+count+' / '+data.samples.length+
    ' 个评估视频，每个视频一道题。'+run.calibration+' 个校准视频另计。'+
    (count===1?'单个视频仅显示实测值。':'区间为按视频配对自助抽样的 95% 区间。');
  if(full) showRetained(data.summary.coverage.retained_history_mass);
  else {subsetCoverage(samples);subsetSwaps(samples);subsetPolicies(samples);}
  render();
}
