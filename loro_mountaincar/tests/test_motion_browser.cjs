"use strict";
const {chromium}=require('playwright');
const f=require('node:fs'), path=require('node:path'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const dir=path.resolve('.runs/improvements');
const ready=!process.argv.includes('--preview');
f.mkdirSync(dir,{recursive:true});
const file=ready?path.resolve('../docs/MountainCar轨迹回放.html'):path.resolve(dir,'preview-motion.html');
(async()=>{
  const roots=[process.env.ProgramFiles,process.env['ProgramFiles(x86)']].filter(Boolean);
  const candidates=roots.flatMap(root=>['Google/Chrome/Application/chrome.exe','Microsoft/Edge/Application/msedge.exe'].map(item=>path.join(root,item)));
  const exe=[chromium.executablePath(),...candidates].find(p=>f.existsSync(p));
  const browser=await chromium.launch({headless:true,executablePath:exe,args:['--disable-gpu','--disable-background-networking']});
  try{
    const page=await browser.newPage({viewport:{width:1150,height:868},locale:'zh-CN'});
    const errs=[];
    page.on('pageerror',e=>errs.push(e.message));
    page.on('console',m=>{if(m.type()==='error')errs.push(m.text())});
    page.on('request',req=>assert(req.url().startsWith('file:')));
    await page.goto(pathToFileURL(file).href);
    await page.waitForFunction(()=>document.querySelectorAll('.result')[1]?.textContent);
    const labels=async()=>page.locator('.result').allTextContents();
    assert.deepEqual(await labels(),['200 步未到顶','125 步到顶']);
    const slider=page.locator('#time');
    const jump=async n=>slider.evaluate((el,n)=>{el.value=n;el.dispatchEvent(new Event('input'))},n);
    await jump(90);
    const checkWidth=async()=>{
      const w=await page.evaluate(()=>[document.body.scrollWidth,innerWidth]);
      assert(w[0]<=w[1],JSON.stringify(w));
    };
    await checkWidth();
    await page.screenshot({path:path.join(dir,'viewer-desktop.png'),fullPage:true});
    await page.locator('#home').click();
    assert.equal(await slider.inputValue(),'0');
    await page.locator('#play').click();
    await page.waitForFunction(()=>Number(document.getElementById('time').value)>=3);
    await page.locator('#play').click();
    await jump(125);
    assert.equal(await page.locator('.pa').last().textContent(),'已到顶');
    await page.locator('#preset').selectOption('2');
    assert.deepEqual(await labels(),['200 步未到顶','125 步到顶']);
    if(ready){
      for(let i=0;i<=6;i++){
        await page.locator('#preset').selectOption(String(i));
        const count=await page.locator('#seed option').count();
        assert.equal(count, i===2||i===6?5:10);
        await page.locator('#seed').selectOption(String(42068+count));
        await page.locator('#start').selectOption('63');
        await jump(100);
      }
      await page.locator('#preset').selectOption('3');
      await page.locator('#seed').selectOption('42069');
      assert.equal(await page.locator('.when').first().locator('option').count(),6);
      await page.locator('.which').first().selectOption('reset/RBC');
      await page.locator('.when').first().selectOption('0');
      await page.locator('.when').last().selectOption('0');
      await jump(25);
      assert.equal(await page.locator('.px').first().textContent(),await page.locator('.px').last().textContent());
      await page.locator('#preset').selectOption('5');
    }
    await page.emulateMedia({colorScheme:'dark'});
    for(const width of [320,375,430,800,810,952,1120]){
      await page.setViewportSize({width,height:840});
      await checkWidth();
      if([320,810].includes(width)){
        await page.screenshot({path:path.join(dir,'viewer-'+width+'.png'),fullPage:true});
      }
    }
    if(ready){
      // Each model and checkpoint must be selectable at every applicable seed.
      const count=await page.evaluate(()=>{
        const q=document.querySelector('.which'),stage=document.querySelector('.when'),s=document.getElementById('seed');
        const other=document.querySelectorAll('.which')[1];
        function change(el,v){el.value=v;el.dispatchEvent(new Event('change'))}
        change(other,'keep/RBC');
        let num=0;
        for(const option of Array.from(q.options)){
          change(q,option.value);
          for(const seed of Array.from(s.options)){
            change(s,seed.value);
            for(const t of Array.from(stage.options)){
              change(stage,t.value);
              if(!document.querySelector('.total').textContent.includes('/ 64'))throw new Error('missing test count');
              num++;
            }
          }
        }
        return num;
      });
      assert.equal(count,956);
      const fingerprints=await page.evaluate(async()=>{
        const raw=new Float32Array((D.n_steps+D.n_models*64)*2);
        let offset=0;
        for(const key of D.order){
          const [,g,a,s,b]=key.match(/^tracks\/(\w+)\/(\w+)_(\d+)\/b(\d+)\.npz$/);
          D.trials[g+'/'+a][s][b].forEach((id,i)=>{
            const trial=loadTrial(D,id,i);
            raw.set(trial.states,offset);
            offset+=trial.states.length;
          });
        }
        if(offset!==raw.length)throw new Error('unexpected size');
        const buf=await crypto.subtle.digest('SHA-256',raw);
        const hash=[...new Uint8Array(buf)].map(n=>n.toString(16).padStart(2,'0')).join('');
        return [hash,D.observations_sha256];
      });
      assert.equal(fingerprints[0],fingerprints[1]);
      console.log('All browser observations matched',fingerprints[0]);
      await page.locator('#preset').selectOption('0');
      await page.locator('#seed').selectOption('42069');
      await page.locator('#start').selectOption('0');
      await jump(125);
      assert.deepEqual(await labels(),['200 步未到顶','125 步到顶']);
    }
    assert.deepEqual(errs,[]);
    console.log('BROWSER OK',ready?'published':'local preview',await labels());
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
