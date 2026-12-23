import {test} from 'node:test';
import assert from 'node:assert/strict';
import {createRequire} from 'node:module';

const engine = process.env.AF_TEST_BROWSER;
const origin = process.env.AF_TEST_ORIGIN || 'http://127.0.0.1:8765';
test('Explore filters, trends, routes and responsive layout', {skip:!engine,timeout:60000}, async()=>{
  const browser=await createRequire(import.meta.url)('playwright')[engine].launch();
  try {
    const page=await browser.newPage();
    const errors=[];
    page.on('pageerror',e=>errors.push([page.url(),e.stack||e.message]));
    await page.route('**/*',r=>r.request().url().startsWith(origin+'/')?r.continue():r.abort());
    const corpus=await (await page.request.get(origin+'/terms/wordcloud.json')).json();
    const top=corpus.terms.filter(v=>!v[6]).sort((a,b)=>b[9]-a[9])[0];
    const emerging=corpus.terms.filter(v=>!v[6] && v[7]==='emerging').length;
    for(const [prefix,width] of [['cn/',1280],['',390]]) {
      await page.setViewportSize({width,height:900});
      await page.goto(origin+'/'+prefix+'index.html');
      await page.click('[data-section="explore"]');
      await page.waitForSelector('#definition:not(:empty)');
      assert.ok(await page.isVisible('#definition'));
      assert.ok(await page.isVisible('#related button'));
      assert.equal(await page.isVisible('#sources'),false);
      assert.equal(await page.isVisible('.xp-name [lang=en]'),!!prefix);
      await page.click('#chart [data-p="0"]');
      assert.equal(await page.inputValue('#year'),'2022');
      assert.equal(await page.locator('#chart .chosen').count(),1);
      await page.locator('#chart').click({position:{x:60,y:6}});
      assert.equal(await page.inputValue('#year'),'');
      assert.equal(await page.locator('#chart .chosen').count(),0);
      await page.click('#xp-info summary');
      await page.waitForSelector('#sources a',{timeout:5000});
      assert.ok((await page.innerText('.xp-stat')).includes(top[9]+' / '+corpus.docs.length));
      assert.ok((await page.getAttribute('#sources a','href')).startsWith(origin+'/'+prefix+'abstracts/'));
      await page.selectOption('#compare','supervised-fine-tuning');
      assert.match(page.url(),/compare=supervised-fine-tuning/);
      await page.click('#period');
      assert.equal(await page.locator('[data-p]').count(),10);
      assert.equal(await page.isVisible('#filters'),true);
      await page.click('#refine');
      assert.equal(await page.isVisible('#filters'),false);
      await page.click('#refine');
      await page.selectOption('#trend','emerging');
      assert.equal(parseInt(await page.textContent('#totals'),10),emerging);
      await page.selectOption('#trend','');
      await page.fill('#query','GRPO');
      await page.click('.xp-word[data-id="group-relative-policy-optimization"]');
      await page.selectOption('#vendor','deepseek');
      await page.selectOption('#scope','fulltext');
      await page.click('button[type="reset"]');
      await page.waitForFunction(n=>parseInt(document.querySelector('#totals').textContent.split('/')[1],10)===n,corpus.docs.length);
      for(const tab of [1,2,3,0]) {
        await page.click('[data-mode-index="'+tab+'"]');
        assert.equal(await page.getAttribute('#view-mode [aria-checked=true]','data-mode-index'),String(tab));
        assert.ok(await page.locator('#plot').innerText());
        assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
      }
      await page.keyboard.press('ArrowRight');
      assert.equal(await page.getAttribute('#view-mode [aria-checked=true]','data-mode-index'),'1');
      const box=await page.locator('#view-mode').boundingBox();
      await page.mouse.move(box.x+box.width*.375,box.y+20);
      await page.mouse.down();
      await page.mouse.move(box.x+box.width*.625,box.y+20,{steps:6});
      await page.mouse.up();
      await page.selectOption('#family','2');
      await page.click('#plot .xp-chip');
      await page.click('[data-theme-choice=dark]');
      await page.click('.language-link');
      await page.waitForURL(url=>url.pathname===(prefix?'/index.html':'/cn/index.html') && url.hash==='#explore');
      await page.evaluate(()=>window.frontierArrival);
      assert.equal(await page.inputValue('#family'),'2');
      await page.waitForSelector('#definition:not(:empty)');
      assert.ok(await page.isVisible('#definition'));
      assert.ok(await page.isVisible('#related button'));
      assert.equal(await page.isVisible('#sources'),false);
      await page.click('#xp-info summary');
      await page.waitForSelector('#sources a',{timeout:5000});
    }
    assert.deepEqual(errors,[]);
  } finally {await browser.close();}
});

test('curved cloud pans without selecting, supports wraparound and resets', {skip:!engine,timeout:50000},async()=>{
  const browser=await createRequire(import.meta.url)('playwright')[engine].launch();
  try {
    const page=await browser.newPage({viewport:{width:1280,height:950}});
    await page.route('**/*',r=>r.request().url().startsWith(origin+'/')?r.continue():r.abort());
    await page.goto(origin+'/cn/#explore');
    const cloud=page.locator('.xp-cloud');
    await cloud.waitFor();
    const expected=await page.evaluate(async()=>{
      const data=await (await fetch('../terms/wordcloud.json')).json();
      return data.terms.filter(t=>!t[6] && t[9]>0).map(t=>t[0]).sort();
    });
    // Words mount over several frames; wait until the cloud holds every visible term.
    await page.waitForFunction(count=>document.querySelectorAll('.xp-cloud .xp-word').length===count,expected.length);
    const ids=await cloud.locator('.xp-word').evaluateAll(nodes=>nodes.map(n=>n.dataset.id));
    assert.deepEqual([...ids].sort(),expected);
    const box=await cloud.boundingBox();
    const first=cloud.locator('.xp-word').first();
    const center=await first.boundingBox();
    assert.ok(Math.abs(center.x+center.width/2-box.x-box.width/2)<2);
    // A click while the locator is animating used to clear the selection.
    assert.equal(await page.locator('.xp-cloud-foot #xp-locate + #xp-center').count(),1);
    await page.click('#xp-title-locate');
    await page.mouse.click(center.x+center.width/2,center.y+center.height/2);
    assert.equal(await first.getAttribute('aria-pressed'),'true');
    const second=cloud.locator('.xp-word').nth(1);
    await second.click();
    assert.equal(await second.getAttribute('aria-pressed'),'true');
    assert.equal(await first.getAttribute('aria-pressed'),'false');
    assert.equal((await cloud.boundingBox()).height,box.height);
    await first.click();
    const title=await page.innerText('.xp-name');
    const other=await cloud.locator('.xp-word').nth(1).boundingBox();
    await page.mouse.move(other.x+other.width/2,other.y+other.height/2);
    await page.mouse.down();
    await page.mouse.move(box.x+box.width-20,box.y+30,{steps:8});
    await page.mouse.up();
    await page.waitForFunction(()=>!document.querySelector('.xp-cloud').classList.contains('moving'));
    assert.equal(await page.innerText('.xp-name'),title);
    const after=await first.boundingBox();
    assert.ok(!after || Math.abs(after.x-center.x)>40);
    assert.equal(await first.getAttribute('aria-pressed'),'true');
    await page.click('#xp-locate');
    await page.waitForFunction(()=>!document.querySelector('.xp-cloud').classList.contains('moving'));
    const located=await first.boundingBox();
    assert.ok(Math.abs(located.x-center.x)<2 && Math.abs(located.y-center.y)<2);
    await page.selectOption('#year','2025');
    await page.click('#xp-locate');
    await page.waitForFunction(()=>!document.querySelector('.xp-cloud').classList.contains('moving'));
    const blank=await cloud.evaluate(el=>{
      const box=el.getBoundingClientRect();
      for(let y=20;y<box.height;y+=4)for(let x=20;x<box.width;x+=4){
        if(document.elementFromPoint(box.left+x,box.top+y)===el)return {x,y};
      }
    });
    assert.ok(blank);
    await cloud.click({position:blank});
    assert.equal(await cloud.locator('[aria-pressed=true]').count(),0);
    assert.equal(await page.inputValue('#year'),'2025');
    assert.equal(await page.innerText('.xp-name'),title);
    await page.selectOption('#year','');
    await page.click('#xp-center');
    await page.keyboard.press('ArrowLeft');
    assert.equal(await page.evaluate(()=>document.activeElement.dataset.id),ids.at(-1));
    await page.keyboard.press('Enter');
    assert.equal(await cloud.locator('[aria-pressed=true]').getAttribute('data-id'),ids.at(-1));
    await page.keyboard.press('ArrowRight');
    assert.equal(await page.evaluate(()=>document.activeElement.dataset.id),ids[0]);
    await page.selectOption('#trend','emerging');
    // The emerging class depends on the term corpus; derive the expected count with the site's own classifier.
    const defaults=await page.evaluate(()=>({corpusScope:document.querySelector('#scope').value||'all',includeBenchmarks:document.querySelector('#bench').checked}));
    const expectedEmerging=await(async()=>{
      const fs=await import('node:fs');
      const wc=JSON.parse(fs.readFileSync(new URL('../terms/wordcloud.json',import.meta.url),'utf8'));
      const {aggregateTerms,classifyPeriodTrend}=await import('../site/terms.mjs');
      const filter={groups:[],vendors:[],years:[],layers:[],...defaults};
      const periods=wc.meta.eras.map(era=>{
        const years=wc.meta.years.map(([y])=>y).filter(y=>(era.start_year===null||+y>=era.start_year)&&(era.end_year===null||+y<=era.end_year));
        if(!years.length)return {n:0,counts:new Map()};
        const result=aggregateTerms(wc,{...filter,years});
        return {n:result.N,counts:new Map(result.items.map(x=>[x.id,x.df]))};
      });
      return aggregateTerms(wc,{...filter,includeZeroDf:false}).items
        .filter(x=>x.df>0&&classifyPeriodTrend(...periods.flatMap(p=>[p.counts.get(x.id)||0,p.n]),wc.meta.trend_thresholds).trendClass==='emerging').length;
    })();
    assert.equal(await cloud.locator('.xp-word').count(),expectedEmerging);
  } finally {await browser.close();}
});

test('word cloud distributes seam spacing evenly and wraps offscreen',async()=>{
  const {arrange}=await import('../site/curved-cloud.mjs');
  for(const width of [360,740]){
    const words=Array.from({length:487},(_,i)=>({width:45+(i*37)%150,height:16+Math.floor(32/(1+i/10))}));
    const {horizontal,vertical}=arrange(words,width,320);
    assert.equal(words[0].x,0);
    assert.equal(words[0].y,0);
    for(const axis of [horizontal,vertical]) {
      assert.ok(axis.period>0);
      for(const v of [-32,0,87])assert.ok(Math.abs(axis.project(v+axis.period)-v)<1e-6);
    }
    for(const y of new Set(words.map(w=>w.y))) {
      const row=words.filter(w=>w.y===y).sort((a,b)=>a.x-b.x);
      const gaps=row.map((w,i)=>{
        const next=row[(i+1)%row.length];
        return next.x-w.x+(i===row.length-1?horizontal.period:0)-(w.width+next.width)/2;
      });
      assert.ok(Math.min(...gaps)>15);
      assert.ok(Math.max(...gaps)-Math.min(...gaps)<1e-6);
    }
  }
});
