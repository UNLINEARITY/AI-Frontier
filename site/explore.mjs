import {mountCloud} from './curved-cloud.mjs';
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
let wc, details, detailsRequest, reportsRequest;
function loadDetails() {
  return detailsRequest ??= get('term-details',wc.data_version).then(data=>{
    assertVersionSync(wc,null,data);
    details=data;
  });
}
function loadReports() {
  return reportsRequest ??= get('documents',wc.data_version).then(data=>{
    assertVersionSync(wc,data);
    return data;
  });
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
  // Fetch ahead, but keep initial font measurement out of an active scroll.
  // A direct link to a term or the explorer should render immediately.
  if (!params.has('term') && location.hash !== '#explore') {
    await new Promise(resolve=>{
      let timer;
      function finish() {
        clearTimeout(timer);
        removeEventListener('scroll', schedule);
        resolve();
      }
      function schedule() {
        clearTimeout(timer);
        timer=setTimeout(finish,100);
      }
      addEventListener('scroll', schedule, {passive:true});
      schedule();
    });
  }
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
    <p>${t('Drag in any direction to browse all terms. Select one to see its trend and reports. Larger type means more documents mention it. Select a word to highlight related terms. Click the detail title to center it or empty space in the cloud to clear highlights. Switch views for rankings, curated lineages or publisher comparisons.',
    '向任意方向拖动可循环浏览全部术语，点选查看趋势和报告。字号越大，提及该词的文档越多。点选后相关词也会高亮。点击详情标题可居中定位，点击词云空白处可取消高亮。切换上方视图可查看排行、技术谱系或厂商对比。')}</p>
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
  let cloud,focused;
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
    ({items,N}=aggregateTerms(wc,{...filter,includeZeroDf:!!filter.years.length}));
    const fallbackNormalize = s => String(s ?? '').normalize('NFKC').toLocaleLowerCase().replaceAll('π', 'pi').replace(/[^\p{L}\p{N}]/gu, '');
    const searchApi = globalThis.frontierSearch || {
      normalize: fallbackNormalize,
      tokenize: q => String(q ?? '').trim().split(/\s+/).map(fallbackNormalize).filter(Boolean),
      matches: (h, ts) => ts.every(tok => h.includes(tok)),
    };
    const qTokens = searchApi.tokenize($('#query').value);
    if (qTokens.length) {
      items = items.filter(x => searchApi.matches(searchApi.normalize(byId.get(x.id).slice(0, 5).join(' ')), qTokens));
    }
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
    // A year with zero mentions is still meaningful for the selected term.
    const pinned=items.find(x=>x.id===selected);
    items=items.filter(x=>x.df>0);
    current=pinned||items[0];
    selected=current?.id;
    if(focused!==selected || !current?.df)focused=null;
    $('#totals').textContent=t(`${items.length} terms  /  ${N} documents`,`${items.length} 个术语  /  ${N} 篇文档`);
    const count=controls.filter(([id])=>$('#'+id).value).length+Number($('#bench').checked);
    $('#refine').textContent=t('Filters','筛选')+(count?' · '+count:'');
    limit=3;
    if(compare===selected || !byId.has(compare)) compare='';
    save();
    initial=false;
    cloud?.destroy();
    cloud=null;
    if(!current) {
      plot.innerHTML=`<p>${t('No matches','暂无匹配')} · <button form="filters" type="reset">${t('Reset','重置')}</button></p>`;
      inspect.replaceChildren();
      return;
    }
    if(items.length || tab>=2)drawPlot();
    else plot.innerHTML=`<p>${t('No mentions this year','本年度暂无提及')} · <button id="all-years">${t('All years','全部年份')}</button></p>`;
    showTerm();
  }
  function drawPlot() {
    if(tab===0) {
      // Share font instances across nearby frequencies. Counts stay exact.
      const words=items.map((x,i)=>`<button class="xp-word" data-id="${x.id}" tabindex="${i===0?0:-1}" style="--size:${Math.round(Math.sqrt(x.df/items[0].df)*32)/32};--tone:${byId.get(x.id)[5]%3}" aria-label="${esc(name(x.id))}">${esc(name(x.id))}</button>`);
      plot.innerHTML=`<div class="xp-cloud" role="group" aria-label="${t('Drag to explore terms','拖动浏览术语')}">${words.join('')}</div>
        <div class="xp-cloud-foot"><span id="peek"></span><button id="xp-locate"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true"><circle cx="12" cy="12" r="8"/><path d="M12 1v5m0 12v5M1 12h5m12 0h5"/><circle cx="12" cy="12" r="2" fill="currentColor"/></svg></button><button id="xp-center" aria-label="${t('Center most frequent term','回到高频词中心')}" title="${t('Center most frequent term','回到高频词中心')}">◎</button></div>`;
      cloud=mountCloud($('.xp-cloud'),()=>plot.onpointerleave());
      $('#xp-center').onclick=()=>cloud.reset();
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
    if(cloud)return cloud.refresh(focused,focused?neighbors(focused):null);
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
    const english=zh && /\p{Script=Han}/u.test(x.labelZh)
      ? x.labelEn.replace(/\s*\(([^()]+)\)$/, (suffix,abbr)=>x.labelZh.includes(abbr)?'':suffix) : '';
    const label=`${esc(x[zh?'labelZh':'labelEn'])}${english?`<span lang="en">${esc(english)}</span>`:''}`;
    const locate=t('Center in word cloud','在词云中定位');
    if(cloud) {
      const button=$('#xp-locate');
      button.disabled=!x.df;
      button.title=locate+' · '+name(x.id);
      button.setAttribute('aria-label',button.title);
    }
    inspect.innerHTML=`<h3 class="xp-name">${cloud && x.df?`<button id="xp-title-locate" title="${locate}">${label}</button>`:label}</h3>
      <div class="xp-stat"><b>${pct(x.rate)}</b> ${x.df} / ${N} ${t('documents','篇文档')} · ${trend[zh?1:0]}</div>
      <div id="definition"></div>
      <div class="xp-legend"><span>${t('Mention rate','提及率')}</span> <select id="compare" aria-label="${t('Compare with','对比术语')}">
        <option value="">${filter.corpusScope==='all'?t('┄ Full text','┄ 仅全文'):t('Compare…','对比术语…')}</option>
        ${wc.terms.filter(r=>r[0]!==selected).map(([id])=>`<option value="${id}">${esc(name(id))}</option>`).join('')}</select>
      <button id="period">${half?t('Half-year','半年'):t('Year','年度')} ⇄</button></div>
      <div id="chart"></div><div id="point"></div>
      <div id="related"></div>
      <details id="xp-info"><summary>${t('Reports','相关报告')} <span>${x.df}</span></summary>
        <div id="sources">…</div>
      </details>`;
    const info=$('#xp-info');
    info.hidden=!x.df;
    info.ontoggle=()=>{
      if(!info.open)return;
      loadReports().then(docs=>{
        if(current===x && info.isConnected && info.open)populateReports(docs);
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
    const yearOf=s=>s.bucket.slice(0,4);
    const active=s=>filter.years.includes(yearOf(s));
    const chart=$('#chart');
    const readout=$('#point');
    const setYear=year=>{
      $('#year').value=year;
      render();
    };
    if($('#all-years'))$('#all-years').onclick=()=>setYear('');
    chart.innerHTML=`<svg viewBox="0 0 400 142" aria-hidden="true">
      <path stroke="var(--line)" d="M17 14H383M17 63H383M17 112H383"/>
      ${overlay?`<path d="${path(overlay)}" fill="none" stroke="var(--muted)" stroke-dasharray="4 4" stroke-width="1.6"/>`:''}
      <path d="${path(series)}" fill="none" stroke="var(--accent)" stroke-width="2.5"/>
      ${series.map((s,i)=>`<g class="${active(s)?'chosen':''}">
        ${active(s)?`<rect x="${X(i)-17}" y="4" width="34" height="137" rx="6" fill="var(--accent-soft)"/>
          <path stroke="var(--accent)" stroke-dasharray="3 3" d="M${X(i)} 6V118"/>`:''}
        ${s.rate===null?'':`<circle cx="${X(i)}" cy="${Y(s.rate)}" r="${active(s)?6:3.5}" fill="var(--accent)"/>`}
        <text data-year="${i}" x="${X(i)}" y="133" text-anchor="middle" fill="var(--muted)" font-size="11">${half?s.bucket.slice(2).replace('-',''):s.bucket}</text></g>`).join('')}</svg>
      ${series.map((s,i)=>`<button data-p="${i}" aria-pressed="${active(s)}" aria-label="${s.bucket} ${pct(s.rate)}" style="left:${X(i)/4}%;top:${Y(s.rate??0)/1.42}%"></button>`).join('')}`;
    const restore=()=>{
      readout.textContent=`${filter.years[0]||t('All years','全部年份')}   ${x.df}/${N} · ${pct(x.rate)}`;
    };
    const point=i=>{
      const s=series[i];
      readout.textContent=`${s.bucket}   ${s.df}/${s.N} · ${pct(s.rate)}${overlay?'   ┄ '+pct(overlay[i].rate):''}`;
    };
    restore();
    readout.title=t(`Undated: ${missingDateN}`,`日期未知：${missingDateN}`);
    for(const node of chart.querySelectorAll('[data-p],[data-year]')) {
      const i=Number(node.dataset.p??node.dataset.year);
      node.onfocus=()=>point(i);
      node.onpointerenter=e=>{if(e.pointerType!=='touch')point(i);};
      node.onblur=node.onpointerleave=restore;
    }
    // Slide to preview a bucket without changing report filters. Taps still select.
    let scrub, suppressClickUntil=0;
    chart.onpointerdown=e=>{
      if(e.pointerType!=='touch' || !e.isPrimary || !series.length)return;
      scrub={id:e.pointerId,x:e.clientX,y:e.clientY,rect:chart.getBoundingClientRect()};
    };
    chart.onpointermove=e=>{
      if(scrub?.id!==e.pointerId || !scrub.rect.width)return;
      const dx=Math.abs(e.clientX-scrub.x);
      if(!scrub.drag && (dx<7 || dx<Math.abs(e.clientY-scrub.y)))return;
      if(!scrub.drag) try { chart.setPointerCapture(e.pointerId); } catch {}
      scrub.drag=true;
      const pos=((e.clientX-scrub.rect.left)/scrub.rect.width*400-17)/366;
      const i=Math.round(Math.max(0,Math.min(1,pos))*(series.length-1));
      if(scrub.index===i)return;
      scrub.index=i;
      chart.querySelector('[data-scrub]')?.removeAttribute('data-scrub');
      chart.querySelector('[data-year="'+i+'"]')?.parentNode?.setAttribute('data-scrub','');
      point(i);
    };
    const endScrub=e=>{
      if(scrub?.id!==e.pointerId)return;
      if(scrub.drag) {
        suppressClickUntil=performance.now()+400;
        chart.querySelector('[data-scrub]')?.removeAttribute('data-scrub');
        restore();
      }
      if(chart.hasPointerCapture?.(e.pointerId)) try { chart.releasePointerCapture(e.pointerId); } catch {}
      scrub=null;
    };
    chart.onpointerup=chart.onpointercancel=chart.onlostpointercapture=endScrub;
    chart.onclick=e=>{
      if(e.detail && e.pointerType!=='mouse' && performance.now()<suppressClickUntil) {suppressClickUntil=0;return;}
      const index=e.target.dataset.p??e.target.dataset.year;
      if(index===undefined) {
        if(filter.years.length)setYear('');
        else restore();
        return;
      }
      const s=series[index];
      setYear(active(s)?'':yearOf(s));
      if(e.detail===0)$('#chart [data-p="'+index+'"]')?.focus({preventScroll:true});
    };
    function showDetails() {
      if(!info.isConnected)return;
      const d=details.terms[x.id];

      $('#definition').textContent=d['definition_'+lang]||'';
      $('#related').innerHTML=d.top_cooccurrences.slice(0,4).map(([i])=>chip(wc.terms[i][0])).join('');
    }
    if(details)showDetails();
    else loadDetails().then(()=>{
      if(!info.isConnected)return;
      if(cloud && focused)highlight();
      showDetails();
      if(tab===2)drawPlot();
    }).catch(error=>{
      console.error(error);
      if(info.isConnected)$('#definition').innerHTML=retry;
    });
  }
  function populateReports(docs) {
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
    if(!id) {if(e.target.closest('.xp-cloud'))plot.onpointerleave();return;}
    if(e.pointerType==='touch'||e.target.closest('.moving'))return;
    peek(items.find(x=>x.id===id));
    cloud?.hover(id);
  };
  function neighbors(id) {
    const near=new Set();
    const pairs=new Map();
    const idx=byId.get(id);
    for(const di of filterDocIndices(wc,filter)) {
      const terms=wc.docs[di][6];
      if(!terms.some(([i])=>wc.terms[i]===idx))continue;
      for(const [i] of terms) pairs.set(i,(pairs.get(i)||0)+1);
    }
    for(const [i] of [...pairs].sort((a,b)=>b[1]-a[1]).slice(0,8))near.add(wc.terms[i][0]);
    for(const [i] of details?.terms[id]?.top_cooccurrences.slice(0,4)||[])near.add(wc.terms[i][0]);
    return near;
  }
  plot.onpointerleave=()=>{
    if($('#peek'))$('#peek').textContent='';
    cloud?.hover();
  };
  main.addEventListener('click',e=>{
    const b=e.target.closest('button');
    if(!b && e.target.closest('.xp-cloud')) {
      focused=null;
      plot.onpointerleave();
      highlight();
      return;
    }
    if(b?.id==='xp-locate' || b?.id==='xp-title-locate') {
      focused=selected;
      highlight();
      cloud.locate(selected);
      if(matchMedia('(max-width: 850px)').matches)plot.scrollIntoView({block:'nearest'});
      return;
    }
    if(!b && filter.years.length && !e.target.closest('a,button,input,select,label,summary,#chart,.xp-cloud,#family') &&
        (e.target===inspect || e.target===plot || e.target===main || e.target.matches('.xp-grid,#point,.xp-cloud-foot'))) {
      $('#year').value='';
      render();
    }
    if(!b)return;
    if(b.dataset.id) {
      focused=selected=b.dataset.id;
      if(b.classList.contains('xp-word')) {
        current=items.find(x=>x.id===selected);
        limit=3;
        if(compare===selected)compare='';
        highlight();

        save();
        showTerm();
        if(matchMedia('(max-width: 850px)').matches)inspect.scrollIntoView({block:'nearest'});
        return;
      }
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
