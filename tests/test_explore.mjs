import {test} from 'node:test';
import assert from 'node:assert/strict';
import {createRequire} from 'node:module';

const engine = process.env.AF_TEST_BROWSER;
test('Explore filters, trends, routes and responsive layout', {skip:!engine,timeout:60000}, async()=>{
  const browser=await createRequire(import.meta.url)('playwright')[engine].launch();
  try {
    const page=await browser.newPage();
    const errors=[];
    page.on('pageerror',e=>errors.push([page.url(),e.stack||e.message]));
    const origin='http://127.0.0.1:8765';
    await page.route('**/*',r=>r.request().url().startsWith(origin+'/')?r.continue():r.abort());
    for(const [prefix,width] of [['cn/',1280],['',390]]) {
      await page.setViewportSize({width,height:900});
      await page.goto(origin+'/'+prefix+'index.html');
      await page.click('[data-section="explore"]');
      await page.click('#xp-info summary');
      await page.waitForSelector('#sources a',{timeout:5000});
      assert.match(await page.innerText('.xp-stat'),/273.*667/);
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
      assert.match(await page.innerText('#totals'),/^36 /);
      await page.selectOption('#trend','');
      await page.fill('#query','GRPO');
      await page.click('.xp-word[data-id="group-relative-policy-optimization"]');
      await page.selectOption('#vendor','deepseek');
      await page.selectOption('#scope','fulltext');
      await page.click('button[type="reset"]');
      await page.waitForFunction(()=>document.querySelector('#totals').textContent.includes('667'));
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
      await page.click('#xp-info summary');
      await page.waitForSelector('#sources a',{timeout:5000});
    }
    assert.deepEqual(errors,[]);
  } finally {await browser.close();}
});
