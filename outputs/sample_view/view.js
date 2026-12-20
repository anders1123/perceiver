'use strict';

(() => {
  const assets = 'sample_view/assets/';
  const records = window.sampleManifest ?? {};
  const cache = new Map();
  const pending = new Map();
  const bundles = new Map();
  const decoded = new Map();
  const taskSelect = el('sample-task');
  const sampleSelect = el('sample-id');
  const encoderSelect = el('sample-encoder');
  const modelSelect = el('sample-model');
  const blockRange = el('sample-block');
  const blockValue = el('sample-block-value');
  const plot = el('qvz-overview');
  const queryControls = el('qvz-controls');
  const grid = el('qvz-grid');
  const fraction = el('patch-fraction');
  const fractionValue = el('patch-fraction-value');
  const patchPercentages = [1,5,10,20,30,40,50,60,70,80,90,100];
  fraction.min = '0';
  fraction.max = String(patchPercentages.length-1);
  fraction.step = '1';
  fraction.value = fraction.max;
  const zoomIn = el('qvz-zoom-in');
  const zoomOut = el('qvz-zoom-out');
  const zoomReset = el('qvz-zoom-reset');
  const taskOptions = Object.keys(records);
  const modelOptions = {
    ctranspath: [['8','8 blocks'],['1','1 block']],
    virchow: [['virchow-prism','Prism']],
    virchow2: [['virchow2-block8','8 blocks'],['virchow2-b1s1','b1s1']],
  };

  let previousCTransPath = '8';
  let projection, blockData, blockIndex = -1;
  let blockFrame = null, attentionTimer;
  let extent = 100, focusedQuery = null, focusedAttention = null, focusedPatches = null, valueSpace = null;
  let fractionFrame = null;
  const camera = {zoom:1,x:0,y:0};
  let drag = null;
  let loadTicket = 0, queryTicket = 0;
  const rememberedSamples = new Map();

  // Classic local scripts work when the report is opened from the filesystem.
  window.sampleAsset = (key, value) => {
    const request = pending.get(key);
    if (!request) return;
    cache.set(key,value);
    if (cache.size > 32) cache.delete(cache.keys().next().value);
    request.resolve(value);
  };
  window.sampleBundle = (key, entries) => {
    if (!pending.has(key)) return;
    bundles.set(key, new Map(Object.entries(entries)));
    if (bundles.size > 4) bundles.delete(bundles.keys().next().value);
    pending.get(key).resolve(bundles.get(key).get(key));
  };
  function local(key) {
    for (const entries of bundles.values()) {
      if (entries.has(key)) return Promise.resolve(entries.get(key));
    }
    if (cache.has(key)) {
      const value = cache.get(key);
      cache.delete(key);
      cache.set(key,value);
      return Promise.resolve(value);
    }
    if (pending.has(key)) return pending.get(key).promise;
    const script = make('script');
    script.src = assets + key + '.js';
    const entry = {};
    entry.promise = new Promise((resolve,reject) => {
      entry.resolve = resolve;
      script.onerror = () => reject(new Error('无法加载 ' + key));
      script.onload = () => reject(new Error('资源格式无效 ' + key));
    }).finally(() => {
      script.remove();
      pending.delete(key);
    });
    pending.set(key,entry);
    document.head.append(script);
    return entry.promise;
  }
  function unpack(key,packed) {
    if (!decoded.has(key)) {
      const bytes = Uint8Array.from(atob(packed),char => char.charCodeAt(0));
      const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
      const promise = new Response(stream).arrayBuffer().catch(error => {
        if (decoded.get(key) === promise) decoded.delete(key);
        throw error;
      });
      decoded.set(key,promise);
      if (decoded.size > 8) decoded.delete(decoded.keys().next().value);
    }
    return decoded.get(key);
  }
  async function loadArray(key) {
    return unpack(key,await local(key));
  }
  function options(select, entries) {
    select.replaceChildren(...entries.map(([value,label]) => {
      const option = make('option',label);
      option.value = value;
      return option;
    }));
  }
  function setModelOptions() {
    options(modelSelect,modelOptions[encoderSelect.value]);
    if (encoderSelect.value === 'ctranspath') modelSelect.value = previousCTransPath;
    modelSelect.disabled = modelOptions[encoderSelect.value].length < 2;
  }
  function setSamples() {
    const rows = records[taskSelect.value] ?? [];
    const entries = rows.flatMap(({name,actual,runs},i) =>
      encoderSelect.value !== 'ctranspath' && !modelOptions[encoderSelect.value].some(([key]) => runs[key]) ? []
        : [[i,String(i+1).padStart(2,'0') + ' · ' + name.split('.')[0]
          + (actual?.event === null ? ' · 结局缺失' : '')]]);
    options(sampleSelect,entries);
    const previous = rememberedSamples.get(taskSelect.value);
    if (entries.some(([index]) => String(index) === previous)) sampleSelect.value = previous;
  }
  function summary(entry, run) {
    const label = entry.actual?.label;
    const duration = Number.isFinite(entry.actual?.time) ? format(entry.actual.time)+' 天' : '随访时长缺失';
    const event = entry.actual?.event;
    const outcome = event == null ? '事件状态缺失' : event ? '事件已发生' : '删失';
    const actual = label ?? (entry.actual ? duration+' · '+outcome : '—');
    const prediction = run?.prediction;
    const predicted = prediction?.probabilities ? prediction.label
      : prediction ? '风险分数 ' + format(prediction.risk) : '—';
    const fields = [['真实值：',actual],['预测值：',predicted]];
    if (prediction?.probabilities) {
      const probability = prediction.probabilities[predicted];
      fields.push(['概率：',Number.isFinite(probability) ? probability.toFixed(3) : '—']);
    }
    const stats = el('sample-prediction');
    stats.replaceChildren();
    for (const [key,value] of fields) {
      const node = make('span');
      node.append(make('strong',key),document.createTextNode(value));
      stats.append(node);
    }
    el('sample-name').textContent = entry.name + ' · Fold 1 ' + (entry.split === 'test' ? '测试集' : '验证集');
    el('sample-metadata').textContent = run
      ? run.queries + ' 个 Query（含 CLS） · ' + run.tiles + ' 个 Patch · '
        + (run.slideCount ?? run.slides?.length) + ' 张切片 · ' + (run.source === 'queries' ? '已保存的 Query 轨迹' : '检查点重放')
      : '';
  }
  function unavailable(message) {
    const status = el('sample-status');
    status.textContent = message;
    status.hidden = !message;
    el('forward-chart').hidden = Boolean(message);
    el('sample-view').hidden = Boolean(message);
  }
  async function loadSample({restore = false} = {}) {
    const ticket = ++loadTicket;
    releaseProjection();
    queryControls.disabled = true;
    resetFractionControl();
    wsi.setAttention(null,null);
    sampleData = null;
    hideTooltip();
    const entry = sampleSelect.value === '' ? null : records[taskSelect.value]?.[Number(sampleSelect.value)];
    if (!entry) {
      wsi.clear();
      unavailable('当前任务与特征编码组合暂无已导出的单样本。');
      return;
    }
    summary(entry);
    const key = entry.runs[modelSelect.value];
    if (!key) {
      wsi.clear();
      unavailable(encoderSelect.value === 'ctranspath'
        ? '当前样本和模型组合的结果尚未导出。'
        : '当前样本和模型组合尚未导出。');
      return;
    }
    unavailable('正在加载样本…');
    try {
      const run = await local(key);
      if (ticket !== loadTicket || isOverall) return;
      const wsiKey = entry.wsi?.[encoderSelect.value] ?? 'wsi/samples/'+taskSelect.value+'/'+sampleSelect.value;
      projection = {key,wsiKey,count:run.blocks,frames:new Map(),spaces:new Map(),preloading:false};
      sampleData = run;
      if (!restore) currentStep = 0;
      const steps = run.steps ?? data.runs[run.blocks].steps;
      currentStep = Math.min(currentStep,steps.length-1);
      summary(entry,run);
      blockRange.max = run.blocks-1;
      blockRange.disabled = run.blocks === 1;
      unavailable('');
      wsi.load(wsiKey,run.tiles);
      render();
      selectBlock(Math.max(0,steps[currentStep][0]-1));
    } catch (error) {
      if (ticket === loadTicket && !isOverall) unavailable(error.message);
    }
  }
  function open() {
    if (!taskSelect.value) {
      options(taskSelect,taskOptions.map(key => [key,taskNames[key] ?? key]));
      if (taskOptions.includes(task.value)) taskSelect.value = task.value;
      setSamples();
      setModelOptions();
    }
    loadSample({restore:true});
  }

  function releaseProjection() {
    ++queryTicket;
    clearTimeout(attentionTimer);
    if (blockFrame !== null) cancelAnimationFrame(blockFrame);
    blockFrame = null;
    projection = null;
    blockIndex = -1;
    blockData = null;
    valueSpace = focusedQuery = focusedAttention = focusedPatches = drag = null;
    el('qvz-content').hidden = true;
    blockValue.textContent = '—';
  }

  function prepareValueSpace(session,key) {
    if (!session.spaces.has(key)) {
      const pendingSpace = local(key).then(async reference => {
        if (projection !== session) return null;
        let xy, extent = 100;
        for (const [x,y] of reference.v) extent = Math.max(extent,Math.abs(x),Math.abs(y));
        if (reference.fitCount > reference.v.length) {
          const points = await loadArray(key+'-full');
          if (projection !== session) return null;
          if (points.byteLength !== reference.fitCount*8) throw new Error('全量散点数据长度不一致。');
          xy = new Float32Array(points);
          for (const coordinate of xy) extent = Math.max(extent,Math.abs(coordinate));
        }
        return {...reference,xy,extent};
      }).catch(error => {
        session.spaces.delete(key);
        throw error;
      });
      session.spaces.set(key,pendingSpace);
    }
    return session.spaces.get(key);
  }

  function prepareBlock(session,index) {
    if (!session.frames.has(index)) {
      const key = session.key+'/block'+index;
      const frame = {};
      frame.ready = local(key).then(async data => {
        if (projection !== session) return;
        if (!data.values) throw new Error('该 Block 的 t-SNE 结果尚未生成。');
        const reference = await prepareValueSpace(session,data.values);
        if (!reference || projection !== session) return;
        let patchOwners, colors;
        if (reference.xy) {
          const weights = await loadArray(key+'-full');
          const ownerBytes = data.ownerBytes ?? 1;
          const offset = reference.fitCount*ownerBytes;
          if (weights.byteLength !== offset+reference.fitCount*data.panelQueries.length) {
            throw new Error('全量散点与注意力数据长度不一致。');
          }
          patchOwners = ownerBytes === 2
            ? new Uint16Array(weights,0,reference.fitCount)
            : new Uint8Array(weights,0,reference.fitCount);
          colors = new Uint8Array(weights,offset);
        }
        frame.data = {...data,...reference,key,index,patchOwners,colors};
      }).catch(error => {
        session.frames.delete(index);
        throw error;
      });
      session.frames.set(index,frame);
    }
    return session.frames.get(index);
  }

  function preloadBlocks(session,first) {
    if (session.preloading) return;
    session.preloading = true;
    const remaining = Array.from({length:session.count},(_,i) => i)
      .filter(i => i !== first).sort((a,b) => Math.abs(a-first)-Math.abs(b-first));
    // Limit background loading to two blocks. A requested frame can start immediately.
    const preload = async () => {
      while (projection === session && remaining.length) {
        try {
          await prepareBlock(session,remaining.shift()).ready;
        } catch {
          // A foreground request can retry a missing or failed resource.
        }
      }
    };
    preload();
    preload();
  }

  function queueBlockFrame() {
    if (blockFrame !== null) return;
    blockFrame = requestAnimationFrame(() => {
      blockFrame = null;
      const session = projection, index = blockIndex;
      if (!session || isOverall) return;
      const frame = prepareBlock(session,index);
      if (frame.data) {
        displayBlock(frame.data);
        preloadBlocks(session,index);
        return;
      }
      const current = () => projection === session && blockIndex === index && !isOverall;
      const previous = () => blockData ? ' · 当前显示 S'+blockData.index : '';
      el('qvz-status').textContent = '正在加载 S'+index+'…'+previous();
      frame.ready.then(() => {
        if (current()) queueBlockFrame();
      },error => {
        if (!current()) return;
        el('qvz-status').textContent = 'S'+index+' · '+error.message+previous();
        if (blockData) settleAttention(blockData);
        else wsi.setAttention(null,null,null,error.message);
        preloadBlocks(session,index);
      });
    });
  }

  function selectBlock(index) {
    if (!projection || index < 0 || index >= projection.count || blockIndex === index) return;
    ++queryTicket;
    blockIndex = index;
    blockRange.value = index;
    blockRange.setAttribute('aria-valuetext','S'+index);
    clearTimeout(attentionTimer);
    queueBlockFrame();
  }

  function settleAttention(data) {
    clearTimeout(attentionTimer);
    attentionTimer = setTimeout(() => {
      if (blockData === data && !isOverall && !focusedPatches) renderProjection();
    },150);
  }

  function displayBlock(data) {
    if (blockData !== data) {
      ++queryTicket;
      blockData = data;
      focusedAttention = focusedPatches = null;
      queryControls.disabled = true;
      resetFractionControl();
      extent = data.extent;
      if (valueSpace !== data.values) {
        valueSpace = data.values;
        Object.assign(camera,{zoom:1,x:0,y:0});
        drag = null;
      }
      el('qvz-content').hidden = false;
      blockValue.textContent = 'S'+data.index;
      describeProjection(activeQuery(data));
      el('qvz-selection').textContent = '前向投影预览 · 停止滑动后同步 Patch 注意力。';
      updateCamera();
    }
    const status = el('qvz-status');
    const label = projection.count === 1 ? 'S0 · t-SNE 坐标系'
      : data.index === 0 ? 'S0 · 独立 t-SNE 坐标系'
      : 'S1–S'+(projection.count-1)+' · 共享 t-SNE 坐标系';
    if (status.textContent !== label) status.textContent = label;
    settleAttention(data);
  }
  const queryLabel = i => i === 0 ? 'Query 0 · CLS' : 'Query ' + i;
  const palette = [
    [215,.09,.24], [288,.86,.26], [168,.62,.62], [36,.86,.38], [0,.62,.38],
    [216,.86,.70], [120,.62,.26], [348,.86,.50], [300,.86,.62], [168,.62,.38],
    [264,.86,.62], [312,.86,.38], [120,.62,.50], [336,.62,.70], [36,.86,.62],
    [240,.86,.50], [204,.86,.38],
  ];
  const swatch = i => palette[i] ?? [(i * 137.508) % 360, .68, .38 + .11*(i%3)];
  const color = (i,alpha=1,tone=swatch(i)[2]) => {
    const [hue,saturation] = swatch(i);
    return `hsl(${hue} ${saturation*100}% ${tone*100}% / ${alpha})`;
  };
  const wsi = window.createSampleWSI({
    local,unpack,assetURL:file => assets+file,color,queryLabel,
    weightColor:(i,weight) => {
      const strength = Math.pow(weight,0.65);
      return color(i,1,0.9*(1-strength)+swatch(i)[2]*strength);
    },
  });
  function attentionColor(i, weight) {
    const strength = weight**0.75;
    return color(i,0.12+0.88*strength,swatch(i)[2]*(1-0.38*strength));
  }
  function buttonTextColor(i) {
    const [hue,saturation,lightness] = swatch(i);
    const amplitude = saturation * Math.min(lightness,1-lightness);
    const linear = offset => {
      const angle = (offset+hue/30)%12;
      const srgb = lightness-amplitude*Math.max(-1,Math.min(angle-3,9-angle,1));
      return srgb <= 0.04045 ? srgb/12.92 : ((srgb+0.055)/1.055)**2.4;
    };
    const luminance = 0.2126*linear(0)+0.7152*linear(8)+0.0722*linear(4);
    return luminance > 0.179 ? '#000' : '#fff';
  }
  function canvasContext(canvas) {
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    const dpr = window.devicePixelRatio || 1;
    if (!w || !h) return null;
    const pw = Math.round(w*dpr), ph = Math.round(h*dpr);
    if (canvas.width !== pw || canvas.height !== ph) {
      canvas.width = pw;
      canvas.height = ph;
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr,0,0,dpr,0,0);
    ctx.clearRect(0,0,w,h);
    return {ctx,w,h};
  }
  function baseScale(w,h) {
    return Math.max(1,Math.min(w,h)-64)/(2*extent);
  }
  function redrawProjection() {
    if (!blockData || isOverall) return;
    const surface = canvasContext(plot);
    if (!surface) return;
    const {ctx,w,h} = surface;
    const {q,v,z,owners,xy,patchOwners,fitCount} = blockData;
    const index = activeQuery(blockData);
    const patches = focusedPatches;
    const scale = baseScale(w,h)*camera.zoom;
    const x = value => w/2 + (value-camera.x)*scale;
    const y = value => h/2 - (value-camera.y)*scale;
    ctx.strokeStyle = '#e6ede9';
    ctx.beginPath();
    ctx.moveTo(x(-extent),y(0)); ctx.lineTo(x(extent),y(0));
    ctx.moveTo(x(0),y(-extent)); ctx.lineTo(x(0),y(extent));
    ctx.stroke();
    const pointScale = Math.sqrt(camera.zoom);
    const pointColors = patches ? Array.from({length:256},(_,i) => attentionColor(index,i/255))
      : q.map((_,i) => color(i,0.3));
    const count = patches ? patches.indices.length : fitCount;
    const baseSize = patches ? Math.min(3,240/Math.sqrt(count)) : Math.min(2.4,480/Math.sqrt(count));
    const patchRadius = Math.min(7,baseSize*pointScale)/2;
    let lastShade = -1;
    for (let rank=0; rank<count; rank++) {
      const patch = patches ? patches.indices[count-1-rank] : rank;
      const i = patches?.inverse?.[patch] ?? patch;
      const px = x(xy ? xy[i*2] : v[i][0]);
      const py = y(xy ? xy[i*2+1] : v[i][1]);
      if (px < -patchRadius || px > w+patchRadius || py < -patchRadius || py > h+patchRadius) continue;
      const shade = patches ? patches.shades[count-1-rank] : (patchOwners ?? owners)[i];
      if (shade !== lastShade) {
        ctx.fillStyle = pointColors[shade];
        lastShade = shade;
      }
      ctx.beginPath();
      ctx.arc(px,py,patchRadius,0,2*Math.PI);
      ctx.fill();
    }
    const ids = index === null ? q.keys() : [index];
    for (const i of ids) {
      const radius = index === null ? 4.4 : 5.3;
      ctx.fillStyle = color(i);
      ctx.strokeStyle = '#27332e';
      ctx.lineWidth = index === null ? 0.7 : 1.5;
      ctx.beginPath();
      ctx.arc(x(z[i][0]),y(z[i][1]),radius,0,2*Math.PI);
      ctx.fill();
      ctx.stroke();
      const qx = x(q[i][0]), qy = y(q[i][1]);
      ctx.beginPath();
      ctx.moveTo(qx,qy-radius-1);
      ctx.lineTo(qx+radius,qy+radius);
      ctx.lineTo(qx-radius,qy+radius);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    }
    ctx.fillStyle = '#526364';
    ctx.font = '12px system-ui';
    ctx.fillText('t-SNE 1',w-53,h-10);
    ctx.fillText('t-SNE 2',8,16);
  }
  function updateCamera() {
    const limit = extent*(1-1/camera.zoom);
    camera.x = Math.max(-limit,Math.min(limit,camera.x));
    camera.y = Math.max(-limit,Math.min(limit,camera.y));
    plot.dataset.zoomed = String(camera.zoom > 1);
    el('qvz-zoom-value').textContent = Math.round(100*camera.zoom)+'%';
    zoomIn.disabled = camera.zoom >= 8;
    zoomOut.disabled = zoomReset.disabled = camera.zoom <= 1;
    redrawProjection();
  }
  function zoom(factor,offsetX = 0,offsetY = 0) {
    if (!blockData) return;
    const before = camera.zoom;
    camera.zoom = Math.max(1,Math.min(8,before*factor));
    const offset = (1/before-1/camera.zoom)/baseScale(plot.clientWidth,plot.clientHeight);
    camera.x += offsetX*offset;
    camera.y -= offsetY*offset;
    updateCamera();
  }
  async function loadQueryAttention(data,panel,isCurrent) {
    const count = data.fitCount;
    const filter = data.attentionFilter;
    if (!filter) throw new Error('此 Block 缺少 Patch 筛选数据。');
    const [buffer,sample] = await Promise.all([
      unpack(data.key+'/attention-bands',filter.bands),
      data.xy ? null : local(projection.wsiKey),
    ]);
    if (!isCurrent()) return null;
    const rowBytes = Math.ceil(count/2);
    const cutoffs = filter.cutoffs?.[panel];
    if (buffer.byteLength !== rowBytes*data.panelQueries.length || cutoffs?.length !== 11 ||
        (sample && sample.inverse?.length !== count)) {
      throw new Error('注意力数据长度不一致。');
    }
    const packed = new Uint8Array(buffer,panel*rowBytes,rowBytes);
    const inverse = sample?.inverse;
    const values = data.colors?.subarray(panel*count,(panel+1)*count) ?? data.panelWeights[panel];
    const bands = new Uint8Array(count);
    const weights = new Float32Array(count);
    const low = cutoffs[10], span = cutoffs[0]-low;
    for (let i=0; i<count; i++) {
      const band = (packed[i>>1] >> (4*(i%2))) & 15;
      const approximate = low + span*values[inverse ? inverse[i] : i]/255;
      bands[i] = band;
      // Keep the existing quantized weight within the exact bounds of its rank band.
      weights[i] = Math.max(cutoffs[band+1],Math.min(cutoffs[band],approximate));
    }
    const ranked = Uint32Array.from(bands,(_,i) => i).sort((a,b) => bands[a]-bands[b] || weights[b]-weights[a]);
    return {weights,ranked,inverse,cutoffs};
  }

  function updateFractionReadout(total) {
    const percent = patchPercentages[Number(fraction.value)];
    const count = total === undefined ? 0 : Math.ceil(total*percent/100);
    const label = total === undefined ? `${percent}%`
      : `${percent}% · ${count.toLocaleString()} / ${total.toLocaleString()} 个 token`;
    fractionValue.textContent = label;
    fraction.setAttribute('aria-valuetext',label);
    return {percent,count};
  }

  function resetFractionControl() {
    fraction.disabled = true;
    updateFractionReadout();
  }

  function renderAttentionFraction() {
    if (!focusedAttention || !blockData || focusedQuery === null || isOverall) return;
    const {ranked,weights,inverse,cutoffs} = focusedAttention;
    const {percent,count} = updateFractionReadout(ranked.length);
    const indices = ranked.subarray(0,count);
    const minimum = cutoffs[percent/10] ?? weights[indices.at(-1)];
    const maximum = cutoffs[0];
    const range = maximum-minimum;
    const shades = Uint8Array.from(indices,i => range ? Math.round(255*(weights[i]-minimum)/range) : 255);
    focusedPatches = {indices,weights,inverse,shades};
    wsi.setAttention(blockData,focusedQuery,focusedPatches);
    el('qvz-point-key').textContent = '· Patch 注意力';
    const key = el('qvz-weight-key');
    key.hidden = count === 0;
    if (count) {
      const ramp = make('i');
      ramp.style.background = `linear-gradient(to right, ${attentionColor(focusedQuery,0)}, ${attentionColor(focusedQuery,0.5)}, ${attentionColor(focusedQuery,1)})`;
      key.replaceChildren(ramp,document.createTextNode(format(minimum)+' – '+format(maximum)));
    }
    const status = el('qvz-selection');
    status.textContent = `显示 ${queryLabel(focusedQuery)} 权重前 ${percent}% · ${count.toLocaleString()} / ${ranked.length.toLocaleString()} 个 Patch。`;
    const top = Array.from(ranked.subarray(0,10), (patch,i) => i === 0 ? maximum : weights[patch]);
    const remaining = ranked.length > top.length ? 1-top.reduce((sum,value) => sum+value,0) : 0;
    const attentionValue = value => Number(value.toPrecision(4)).toString();
    const entries = top.map((value,i) => `#${i+1} ${attentionValue(value)}`);
    const remainderText = remaining < 0 ? '0（量化误差）' : attentionValue(remaining);
    status.append(make('br'),document.createTextNode(
      `Attention 前 ${top.length}（量化近似） · ${entries.join(' · ')}。其余权重之和约 ${remainderText}。`));
    redrawProjection();
  }

  function activeQuery(data) {
    return data.panelQueries.includes(focusedQuery) ? focusedQuery : null;
  }

  function describeProjection(index) {
    const title = index === null ? 'Cross-Attention · Q、V 与输出 Z' : queryLabel(index)+' · Q、V 与输出 Z';
    el('qvz-title').textContent = title;
    plot.setAttribute('aria-label','S'+blockData.index+' · '+title+'的 t-SNE 图');
    el('qvz-point-key').textContent = '· Patch Value V';
    el('qvz-weight-key').hidden = true;
  }

  async function showQuery(index, previewDrawn = false) {
    const data = blockData;
    if (!data) return;
    const ticket = ++queryTicket;
    const isCurrent = () => queryTicket === ticket && blockData === data && !isOverall;
    focusedQuery = index;
    focusedAttention = focusedPatches = null;
    resetFractionControl();
    describeProjection(index);
    el('qvz-back').hidden = index === null;
    [...grid.children].forEach((button,panel) => {
      button.setAttribute('aria-pressed',String(data.panelQueries[panel] === index));
    });
    if (!previewDrawn) updateCamera();
    const total = data.fitCount.toLocaleString();
    const status = el('qvz-selection');
    if (index === null) {
      wsi.setAttention(data,null);
      status.textContent = '总览显示全部 '+total+' 个 Patch。选中 Query 后可用 WSI 上方的滑条调整显示比例。';
      return;
    }
    status.textContent = '正在加载 '+queryLabel(index)+' 的 Patch 权重…';
    try {
      const weights = await loadQueryAttention(data,data.panelQueries.indexOf(index),isCurrent);
      if (!weights || !isCurrent()) return;
      focusedAttention = weights;
      fraction.disabled = false;
      renderAttentionFraction();
    } catch (error) {
      if (isCurrent()) {
        status.textContent = error.message;
        wsi.setAttention(data,index,null,error.message);
      }
    }
  }
  function renderProjection() {
    grid.replaceChildren(...blockData.panelQueries.map(i => {
      const button = make('button',queryLabel(i));
      button.type = 'button';
      button.style.setProperty('--query-color',color(i));
      button.style.setProperty('--query-text',buttonTextColor(i));
      button.title = '权重范围 ' + format(blockData.weightMin[i]) + ' 到 ' + format(blockData.weightMax[i]);
      button.addEventListener('click',() => showQuery(focusedQuery === i ? null : i));
      return button;
    }));
    queryControls.disabled = false;
    showQuery(activeQuery(blockData),true);
  }

  taskSelect.addEventListener('change',() => {setSamples(); loadSample();});
  sampleSelect.addEventListener('change',() => {
    rememberedSamples.set(taskSelect.value,sampleSelect.value);
    loadSample();
  });
  encoderSelect.addEventListener('change',() => {setModelOptions(); setSamples(); loadSample();});
  modelSelect.addEventListener('change',() => {
    if (encoderSelect.value === 'ctranspath') previousCTransPath = modelSelect.value;
    loadSample();
  });
  blockRange.addEventListener('input',() => {
    const first = run().steps.findIndex(([block]) => block === Number(blockRange.value)+1);
    if (first >= 0) moveTo(first);
  });
  fraction.addEventListener('input',() => {
    if (fractionFrame === null) fractionFrame = requestAnimationFrame(() => {
      fractionFrame = null;
      renderAttentionFraction();
    });
  });
  el('qvz-back').addEventListener('click',() => showQuery(null));
  zoomIn.addEventListener('click',() => zoom(1.4));
  zoomOut.addEventListener('click',() => zoom(1/1.4));
  zoomReset.addEventListener('click',() => {
    Object.assign(camera,{zoom:1,x:0,y:0});
    updateCamera();
  });
  plot.title = '用缩放按钮，或按住 Ctrl / ⌘ 滚动。放大后可拖动。';
  plot.addEventListener('wheel',event => {
    if (!blockData || !(event.ctrlKey || event.metaKey)) return;
    event.preventDefault();
    const rect = plot.getBoundingClientRect();
    zoom(event.deltaY < 0 ? 1.25 : 1/1.25,
         event.clientX-rect.left-rect.width/2,event.clientY-rect.top-rect.height/2);
  },{passive:false});
  plot.addEventListener('pointerdown',event => {
    if (camera.zoom <= 1 || event.button !== 0 || drag) return;
    drag = {id:event.pointerId,x:event.clientX,y:event.clientY};
    plot.setPointerCapture(event.pointerId);
  });
  plot.addEventListener('pointermove',event => {
    if (drag?.id !== event.pointerId) return;
    const scale = baseScale(plot.clientWidth,plot.clientHeight)*camera.zoom;
    camera.x -= (event.clientX-drag.x)/scale;
    camera.y += (event.clientY-drag.y)/scale;
    drag.x = event.clientX;
    drag.y = event.clientY;
    updateCamera();
  });
  plot.addEventListener('lostpointercapture',() => {drag = null;});
  const resize = new ResizeObserver(redrawProjection);
  resize.observe(plot);
  function close() {
    ++loadTicket;
    releaseProjection();
    wsi.clear();
  }
  window.singleSample = {open,selectBlock,close};
  const initialEncoder = new URLSearchParams(window.location.search).get('sample-encoder');
  if (initialEncoder === 'virchow' || initialEncoder === 'virchow2') {
    encoderSelect.value = initialEncoder;
    showOverall(false);
  }
})();
