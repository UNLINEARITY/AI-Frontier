import {classifyPeriodTrend, aggregateTerms, assertVersionSync, buildTermTimeSeries, filterDocIndices, getTermHitReports} from './terms.mjs';

const $ = selector => document.querySelector(selector);
const zh = document.documentElement.lang.startsWith('zh');
const lang = zh ? 'zh' : 'en';
const t = (en, cn) => zh ? cn : en;
const esc = value => String(value ?? '').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const pct = n => n == null ? '—' : (100*n).toFixed(1)+'%';
const root = new URL('.', import.meta.url);
const main = $('#explore');
const params = new URLSearchParams(location.search);
const get = async (name, version='') => {
  const response = await fetch(new URL(`terms/${name}.json?v=${version}`,root), {cache:'no-cache'});
  if (!response.ok) throw Error(response.status);
  return response.json();
};
const retry = `<button onclick="location.reload()">${t('Unable to load · Retry','加载失败 · 重试')} ↻</button>`;
let wc, docs, details, pending;
async function loadMore() {
  if (!pending) pending = Promise.all(['documents','term-details'].map(name=>get(name,wc.data_version)))
    .then(([d,x])=>{assertVersionSync(wc,d,x); docs=d; details=x;});
  return pending;
}
// Do not fetch the corpus while the reader is still at the hero.
if (!params.has('term') && location.hash !== '#explore') {
  await new Promise(resolve=>{
    const observer=new IntersectionObserver(entries=>{
      if(entries.some(e=>e.isIntersecting)){observer.disconnect();resolve();}
    },{rootMargin:'600px'});
    observer.observe(main);
  });
}
try {
  wc = await get('wordcloud');
  assertVersionSync(wc);
  start();
} catch(error) {
  console.error(error);
  main.innerHTML=retry;
} finally { main.removeAttribute('aria-busy'); }

function start() {
  const m=wc.meta;
  const byId = new Map(wc.terms.map(row=>[row[0],row]));
  const name = id => byId.get(id)?.[zh?2:1] || id;
  const titles = [t('Word cloud','词云'), t('Ranking','排行'), t('Lineages','谱系'), t('Publishers','厂商对比')];
  const controls = [
    ['year',t('All years','全部年份'),m.years.map(([y])=>[y,y])],
    ['group',t('All fields','全部领域'),m.groups],
    ['vendor',t('All publishers','全部厂商'),m.vendors],
    ['layer',t('All layers','全部技术层'),m.layers],
    ['trend',t('All trends','全部趋势'),Object.entries(m.trend_classes).map(([id,labels])=>[id,...labels])],
    ['scope',t('All reports','全语料'),m.corpus_scopes.slice(1)]
  ];
  const searchLabel=t('Find a technique','搜索技术术语');
  main.innerHTML=`<div class="xp-title">
    <h2>${t('Explore','技术探索')}</h2>
    <div id="view-mode" role="radiogroup" aria-label="${t('View','视图')}">
      ${titles.map((v,i)=>`<button role="radio" data-mode-index="${i}">${v}</button>`).join('')}
    </div>
    <div class="xp-tools">
      <input type="search" form="filters" aria-label="${searchLabel}" placeholder="${searchLabel}" id="query">
      <button id="refine" aria-expanded="true" aria-controls="filters"></button>
      <button id="xp-help" aria-label="${t('How to explore','使用说明')}" aria-controls="xp-guide" aria-expanded="false">?</button>
    </div></div>
    <div id="xp-guide" hidden><strong id="totals"></strong>
    <p>${t('Choose a term to see its trend and reports. Larger type means more documents mention it. Hover to highlight frequent pairings. Switch views for rankings, curated lineages or publisher comparisons.',
    '点选术语查看趋势和报告。字号越大，提及该词的文档越多。悬停可查看常一起出现的词。切换上方视图可查看排行、技术谱系或厂商对比。')}</p>
    <p>${t('Mention rate counts documents, not adoption. The solid line follows the term, the dashed line compares full texts or another term. Select a year on the chart to filter reports. Trends span all years, excluding undated documents. Some dates come from official launch pages.',
    '提及率按文档计数，不代表采用率。实线为所选术语，虚线对比仅全文或另一术语。点图中年份筛选报告，趋势保留全部年份。日期未知的文档不参与趋势，部分日期取自官方发布页。')}</p></div>
    <form id="filters">
    ${controls.map(([id,label,rows])=>`<select id="${id}" aria-label="${label}"><option value="">${label}</option>${rows.map(r=>`<option value="${esc(r[0])}">${esc(r[zh && r.length>=4?2:1])}</option>`).join('')}</select>`).join('')}
    <label><input type="checkbox" id="bench"> ${t('Benchmarks','含评测')}</label><button type="reset">↺ ${t('Reset','重置')}</button></form>
    <div class="xp-grid"><div id="plot"></div><aside id="inspect"></aside></div>`;
  for(const id of ['refine','xp-help']) {
    const button=$('#'+id), panel=$('#'+button.getAttribute('aria-controls'));
    button.onclick=()=>{
      panel.hidden=!panel.hidden;
      button.setAttribute('aria-expanded',String(!panel.hidden));
    };
  }
  const plot=$('#plot'), inspect=$('#inspect'), form=$('#filters');
  for (const el of form.elements) if(el.id && params.has(el.id)) {
    if(el.type==='checkbox') el.checked=true;
    else el.value=params.get(el.id);
  }
  let tab=+params.get('tab')||0, selected=params.get('term'), half=params.has('half');
  let compare=params.get('compare')||'';
  let filter, items, N, current, limit, line=Number(params.get('line'))||0;
  if (!titles[tab]) tab=0;
  const modes=$('#view-mode');
  const buttons=[...modes.querySelectorAll('button')];
  function markMode(index) {
    modes.style.setProperty('--mode',index);
    buttons.forEach((button,i)=>{
      button.setAttribute('aria-checked',String(index===i));
      button.tabIndex=index===i?0:-1;
    });
  }
  function chooseMode(index) {
    markMode(index);
    buttons[index].focus({preventScroll:true});
    if(index===tab)return;
    tab=index;
    render();
  }
  markMode(tab);
  modes.onclick=e=>{
    const button=e.target.closest('button');
    if(button)chooseMode(buttons.indexOf(button));
  };
  modes.onkeydown=e=>{
    const last=buttons.length-1;
    const next={ArrowLeft:(tab+last)%buttons.length,ArrowRight:(tab+1)%buttons.length,Home:0,End:last}[e.key];
    if(next===undefined)return;
    e.preventDefault();
    chooseMode(next);
  };
  let drag;
  modes.onpointerdown=e=>{
    if(e.button!==0 || !e.isPrimary)return;
    drag={id:e.pointerId,start:e.clientX};
  };
  modes.onpointermove=e=>{
    if(drag?.id!==e.pointerId || !e.buttons)return;
    if(!drag.active && Math.abs(e.clientX-drag.start)<6)return;
    drag.active=true;
    modes.setPointerCapture(e.pointerId);
    const rect=modes.getBoundingClientRect();
    const pos=(e.clientX-rect.left-4)/(rect.width-8)*buttons.length-.5;
    modes.classList.add('dragging');
    drag.pos=Math.max(0,Math.min(buttons.length-1,pos));
    modes.style.setProperty('--mode',drag.pos);
  };
  modes.onpointerup=modes.onpointercancel=e=>{
    if(drag?.id!==e.pointerId)return;
    modes.classList.remove('dragging');
    if(drag.active && e.type==='pointerup')chooseMode(Math.round(drag.pos));
    else markMode(tab);
    drag=null;
  };
  let initial=true;
  const arr = id => $(id).value ? [$(id).value] : [];
  function save() {
    const q=new URLSearchParams();
    for(const el of form.elements) if(el.id && el.value && (el.type!=='checkbox'||el.checked)) q.set(el.id,el.value);
    if(current) q.set('term',current.id);
    if(tab) q.set('tab',tab);
    if(line) q.set('line',line);
    if(compare) q.set('compare',compare);
    if(half) q.set('half','1');
    if(initial && location.hash!=='#explore') return;
    history.replaceState(history.state,'',location.pathname+'?'+q+'#explore');
    $('.language-link').search=q;
    $('.language-link').hash='explore';
  }
  function render() {
    filter={groups:arr('#group'),vendors:arr('#vendor'),years:arr('#year'),layers:arr('#layer'),
      corpusScope:$('#scope').value||'all',includeBenchmarks:$('#bench').checked};
    ({items,N}=aggregateTerms(wc,filter));
    const q=$('#query').value.trim().toLowerCase();
    items=items.filter(x=>byId.get(x.id).slice(0,5).join(' ').toLowerCase().includes(q));
    const trend=$('#trend').value;
    if(trend) {
      // Aggregate each era once, using the same non-time filters as the chart.
      const periods=m.eras.map(era=>{
        const years=m.years.map(([y])=>y).filter(y=>
          (era.start_year===null || +y>=era.start_year) && (era.end_year===null || +y<=era.end_year));
        if(!years.length) return {n:0,counts:new Map()};
        const result=aggregateTerms(wc,{...filter,years});
        return {n:result.N,counts:new Map(result.items.map(x=>[x.id,x.df]))};
      });
      items=items.filter(x=>classifyPeriodTrend(
        ...periods.flatMap(p=>[p.counts.get(x.id)||0,p.n]),m.trend_thresholds
      ).trendClass===trend);
    }
    current=items.find(x=>x.id===selected)||items[0];
    selected=current?.id;
    $('#totals').textContent=t(`${items.length} terms  /  ${N} documents`,`${items.length} 个术语  /  ${N} 篇文档`);
    const count=controls.filter(([id])=>$('#'+id).value).length+Number($('#bench').checked);
    $('#refine').textContent=t('Filters','筛选')+(count?' · '+count:'');
    limit=3;
    if(compare===selected || !byId.has(compare)) compare='';
    save();
    initial=false;
    if(!current) {
      plot.innerHTML=`<p>${t('No matches','暂无匹配')} · <button form="filters" type="reset">${t('Reset','重置')}</button></p>`;
      inspect.replaceChildren();
      return;
    }
    drawPlot();
    showTerm();
  }
  function drawPlot() {
    const old=new Map([...plot.querySelectorAll('.xp-word')].map(b=>[b.dataset.id,b.getBoundingClientRect()]));
    if(tab===0) {
      const top=items.slice(0,30);
      if(!top.includes(current)) top[top.length-1]=current;
      const words=top.map((x,i)=>{
        const weight=Math.sqrt(x.df/top[0].df);
        return `<button class="xp-word" data-id="${x.id}" style="--size:${weight};--tone:${byId.get(x.id)[5]%3};order:${i%2?i:-i}" title="${esc(x[zh?'labelZh':'labelEn'])} · ${pct(x.rate)}">${esc(name(x.id))}</button>`;
      });
      plot.innerHTML=`<div class="xp-cloud">${words.join('')}</div><span id="peek" aria-live="polite"></span>`;

      if(!matchMedia('(prefers-reduced-motion: reduce)').matches) {
        for(const b of plot.querySelectorAll('.xp-word')) {
          const a=old.get(b.dataset.id), r=b.getBoundingClientRect();
          b.animate([{transform:a?`translate(${a.x-r.x}px,${a.y-r.y}px)`:'scale(.92)',opacity:.25},{transform:'none',opacity:1}],{duration:340,easing:'ease-out'});
        }
      }
    } else if(tab===1) {
      plot.innerHTML=`<div class="xp-list">${items.map((x,i)=>bar(x.id,i+1,x[zh?'labelZh':'labelEn'],x.df,N)).join('')}</div>`;
    } else if(tab===2) {
      if(!details) {plot.textContent='…';return;}
      if(!details.lineages[line]) line=0;
      const family=details.lineages[line];
      plot.innerHTML=`<select id="family" aria-label="${titles[2]}">${details.lineages.map((f,i)=>`<option value="${i}" ${i===line?'selected':''}>${esc(f['name_'+lang])}</option>`).join('')}</select>
      ${family.stages.map(s=>`<article><small>${s.era}</small><h3>${esc(s['label_'+lang])}</h3><p>${esc(s['summary_'+lang])}</p>${s.term_ids.map(chip).join('')}</article>`).join('')}`;
      $('#family').onchange=e=>{line=+e.target.value;save();drawPlot();};
    } else {
      const counts=m.vendors.map(([id,label])=>({id,label,n:0,hits:0}));
      for(const di of filterDocIndices(wc,{...filter,vendors:[]})) {
        const doc=wc.docs[di], v=counts[doc[1]];
        v.n++;
        if(doc[6].some(([idx])=>idx===current.termIdx)) v.hits++;
      }
      plot.innerHTML=`<p>${esc(name(current.id))} · ${t('Across publishers','跨厂商提及率')}</p><div class="xp-list">${counts.filter(x=>x.n).sort((a,b)=>b.hits/b.n-a.hits/a.n||b.n-a.n).map((x,i)=>bar('',i+1,x.label,x.hits,x.n)).join('')}</div>`;
    }
    highlight();
  }
  function bar(id,i,label,n,total) {
    const tag=id?'button':'div';
    return `<${tag} class="xp-bar" data-id="${id}" style="--fill:${pct(n/total)}"><small>${String(i).padStart(2,'0')}</small><span>${esc(label)}</span><small>${n}/${total}</small><b>${pct(n/total)}</b></${tag}>`;
  }
  function highlight() {
    for(const b of plot.querySelectorAll('button[data-id]')) b.setAttribute('aria-pressed',b.dataset.id===selected);
  }
  function peek(x) {
    $('#peek').textContent=`${name(x.id)}   ${x.df}/${N}   ·   ${pct(x.rate)}`;
  }
  function chip(id) {
    return `<button class="xp-chip" data-id="${id}">${esc(name(id))} ↗</button>`;
  }

  function showTerm() {
    const x=current;
    const granularity=half?'half_year':'year';
    const {series,subsetTrend,missingDateN}=buildTermTimeSeries(wc,x.id,filter,{granularity});
    const overlay=compare?buildTermTimeSeries(wc,compare,filter,{granularity}).series:
      filter.corpusScope==='all'?buildTermTimeSeries(wc,x.id,{...filter,corpusScope:'fulltext'},{granularity}).series:null;
    const trend=m.trend_classes[subsetTrend.trendClass];
    inspect.innerHTML=`<h3 class="xp-name">${esc(x[zh?'labelZh':'labelEn'])}</h3>
      <div class="xp-stat"><b>${pct(x.rate)}</b> ${x.df} / ${N} ${t('documents','篇文档')} · ${trend[zh?1:0]}</div>
      <div class="xp-legend"><span>${t('Mention rate','提及率')}</span> <select id="compare" aria-label="${t('Compare with','对比术语')}">
        <option value="">${filter.corpusScope==='all'?t('┄ Full text','┄ 仅全文'):t('Compare…','对比术语…')}</option>
        ${wc.terms.filter(r=>r[0]!==selected).map(([id])=>`<option value="${id}">${esc(name(id))}</option>`).join('')}</select>
      <button id="period">${half?t('Half-year','半年'):t('Year','年度')} ⇄</button></div>
      <div id="chart"></div><div id="point"></div>
      <details id="xp-info"><summary>${t('Term details & reports','术语详情与报告')} <span>${x.df}</span></summary>
        <div id="definition"></div><div id="related"></div><div id="sources">…</div>
      </details>`;
    const info=$('#xp-info');
    info.ontoggle=()=>{
      if(!info.open)return;
      loadMore().then(()=>{
        if(current===x && info.isConnected)populate();
      }).catch(error=>{console.error(error);if(info.isConnected)$('#sources').innerHTML=retry;});
    };
    $('#compare').value=compare;
    $('#compare').onchange=e=>{compare=e.target.value;save();showTerm();};
    $('#period').onclick=()=>{half=!half;save();showTerm();};
    const max=Math.max(.1,...[...series,...(overlay||[])].map(s=>s.rate||0));
    const X=i=>17+366*i/Math.max(1,series.length-1), Y=r=>112-98*r/max;
    function path(rows) {
      return rows.map((s,i)=>{
        if(s.rate===null)return '';
        if(!i||rows[i-1].rate===null)return `M${X(i)} ${Y(s.rate)}`;
        const mid=(X(i)+X(i-1))/2;
        return `C${mid} ${Y(rows[i-1].rate)} ${mid} ${Y(s.rate)} ${X(i)} ${Y(s.rate)}`;
      }).join(' ');
    }
    $('#chart').innerHTML=`<svg viewBox="0 0 400 142" aria-hidden="true">
      <path stroke="var(--line)" d="M17 14H383M17 63H383M17 112H383"/>
      ${overlay?`<path d="${path(overlay)}" fill="none" stroke="var(--muted)" stroke-dasharray="4 4" stroke-width="1.6"/>`:''}
      <path d="${path(series)}" fill="none" stroke="var(--accent)" stroke-width="2.5"/>
      ${series.map((s,i)=>`<g>${s.rate===null?'':`<circle cx="${X(i)}" cy="${Y(s.rate)}" r="${filter.years.includes(s.bucket.slice(0,4))?6:3.5}" fill="var(--accent)"/>`}
      <text x="${X(i)}" y="133" text-anchor="middle" fill="var(--muted)" font-size="11">${half?s.bucket.slice(2).replace('-',''):s.bucket}</text></g>`).join('')}</svg>
      ${series.map((s,i)=>`<button data-p="${i}" aria-label="${s.bucket} ${pct(s.rate)}" style="left:${X(i)/4}%;width:${Math.min(8,90/series.length)}%"></button>`).join('')}`;
    const point=i=>{
      const s=series[i];
      $('#point').textContent=`${s.bucket}   ${s.df}/${s.N} · ${pct(s.rate)}${overlay?'   ┄ '+pct(overlay[i].rate):''}`;
    };
    const active=series.findLastIndex(s=>s.inActiveRange && s.N);
    point(active<0?series.length-1:active);
    $('#point').title=t(`Undated: ${missingDateN}`,`日期未知：${missingDateN}`);
    for(const b of inspect.querySelectorAll('[data-p]')) {
      b.onfocus=b.onpointerenter=()=>point(+b.dataset.p);
      b.onclick=()=>{
        const y=series[+b.dataset.p].bucket.slice(0,4);
        $('#year').value=filter.years.includes(y)?'':y;
        render();
      };
    }
    if(tab===2 && !details) loadMore().then(()=>{
      if(tab===2 && current===x)drawPlot();
    }).catch(error=>{console.error(error);plot.innerHTML=retry;});
  }
  function populate() {
    const d=details.terms[selected];
    $('#definition').textContent=d['definition_'+lang]||'';
    $('#related').innerHTML=d.top_cooccurrences.slice(0,4).map(([i])=>chip(wc.terms[i][0])).join('');
    const {reports}=getTermHitReports(wc,docs,selected,filter,{lang,siteRoot:root.href});
    function list() {
      $('#sources').innerHTML=reports.slice(0,limit).map(r=>`<a href="${esc(r.url)}"><span>${esc(r.title)}</span><small>${r.publishedDate||'—'} · ×${r.tf} ${r.kind==='reader'?'→':'↗'}</small></a>`).join('')+
        (limit<reports.length?`<button id="more">+ ${t('Show more','加载更多')}</button>`:'');
      if($('#more'))$('#more').onclick=()=>{limit+=15;list();};
    }
    list();
  }
  plot.onpointerover=e=>{
    const id=e.target.closest('.xp-word')?.dataset.id;
    if(!id)return;
    peek(items.find(x=>x.id===id));
    const near=new Set();
    const pairs=new Map();
    const idx=byId.get(id);
    for(const di of filterDocIndices(wc,filter)) {
      const terms=wc.docs[di][6];
      if(!terms.some(([i])=>wc.terms[i]===idx))continue;
      for(const [i] of terms) pairs.set(i,(pairs.get(i)||0)+1);
    }
    for(const [i] of [...pairs].sort((a,b)=>b[1]-a[1]).slice(0,8))near.add(wc.terms[i][0]);
    for(const b of plot.querySelectorAll('.xp-word')) b.classList.toggle('dim',near.size>0&&b.dataset.id!==id&&!near.has(b.dataset.id));
  };
  plot.onpointerleave=()=>{
    if($('#peek'))$('#peek').textContent='';
    for(const b of plot.querySelectorAll('.dim'))b.classList.remove('dim');
  };
  main.addEventListener('click',e=>{
    const b=e.target.closest('button');
    if(!b)return;
    if(b.dataset.id) {
      selected=b.dataset.id;
      if(!items.some(x=>x.id===selected)) {
        const target=selected;
        form.reset();
        selected=target;
        $('#bench').checked=byId.get(selected)[6];
      }
      render();
      if(matchMedia('(max-width: 850px)').matches) inspect.scrollIntoView({block:'nearest'});
    }
  });
  $('#query').oninput=render;
  form.onsubmit=e=>{e.preventDefault();if(current) inspect.scrollIntoView({block:'start'});};
  form.onreset=()=>{compare='';half=false;selected=null;setTimeout(render,0);};
  form.oninput=e=>{
    if(e.target.id==='layer' && m.layers.find(r=>r[0]===e.target.value)?.[3])$('#bench').checked=true;
    render();
  };
  render();
  if(location.hash==='#explore') main.scrollIntoView({block:'start',behavior:'instant'});
}
