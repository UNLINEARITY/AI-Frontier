// Lay out measured word boxes on a repeating plane. Positions stay fixed while
// panning. Only draw the patch under the lens.
const wrap = (value, period) => value - Math.round(value / period) * period;
const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));

export function arrange(words, width, height) {
  const area = words.reduce((sum,w)=>sum+(w.width+18)*(w.height+9),0);
  const aspect = width / height;
  const span = Math.max(width*1.55, Math.sqrt(area*aspect));
  const rows = [];
  let top=0, bottom=0;
  for(const [index,word] of words.entries()) {
    // Fill the corners of the repeating tile with less frequent terms.
    const radial=clamp((1-index/words.length)*3,0,1);
    const half = (word.width+16)/2;
    // Choose the nearest available slot, including a fresh row above or below.
    let row, x, best=Infinity;
    for(const r of rows) {
      const px = r.right<=-r.left ? r.right+half : r.left-half;

      const cost = Math.hypot(px/aspect,r.y*radial);
      if(cost<best) { row=r; x=px; best=cost; }
    }
    const h=word.height+10;
    const y=!rows.length ? 0 : bottom<=-top ? bottom+h/2 : top-h/2;
    if(!row || (Math.abs(y)<best && Math.abs(y)<span/(2*aspect))) {
      row={y,left:0,right:0,words:[]};
      rows.push(row);
      top=Math.min(top,y-h/2);
      bottom=Math.max(bottom,y+h/2);
      x=0;
    }
    row.left=Math.min(row.left,x-half);
    row.right=Math.max(row.right,x+half);
    row.words.push(word);
    word.x=x;
    word.y=row.y;
  }
  // Share one circumference across rows. Distribute each short row's
  // spare width over every gap, including the one across the wrap boundary.
  const circumference=Math.max(...rows.map(r=>r.right-r.left));
  // A label must clear the far edge before its center wraps. Include the
  // widest glyph run in the inverse projection of the viewport.
  const repeatX=circumference>Math.max(width*1.7,width*1.18+Math.max(...words.map(w=>w.width)));
  if(repeatX) {
    for(const row of rows) {
      row.words.sort((a,b)=>a.x-b.x);
      const origin=row.words.findIndex(w=>w.x===0);
      const gap=(circumference-(row.right-row.left))/row.words.length;
      row.words.forEach((word,i)=>{word.x+=(i-origin)*gap;});
    }
  }
  // Small result sets fit without repetition. Bound the pan on any axis
  // that cannot hide a full seam beyond the viewport.
  function axis(lo,hi,size,repeat) {
    const span=hi-lo;
    if(repeat)return {period:span,project:v=>wrap(v,span),pan:v=>wrap(v,span)};
    const inset=Math.min(span/2,size*.36);
    return {project:v=>v, pan:v=>clamp(v,lo+inset,hi-inset)};
  }
  return {
    horizontal:repeatX ? axis(0,circumference,width,true)
      : axis(Math.min(...rows.map(r=>r.left)),Math.max(...rows.map(r=>r.right)),width,false),
    vertical:axis(top,bottom,height,bottom-top>height*1.66+2*Math.max(...words.map(w=>w.height)))
  };
}

export function mountCloud(el, onMove) {
  const words=Array.from(el.children,button=>({button,label:button.textContent,id:button.dataset.id,tone:36*Number(button.style.getPropertyValue("--tone"))}));
  const reduced=matchMedia('(prefers-reduced-motion: reduce)');
  let width, height, horizontal, vertical, panX=0, panY=0, frame, pointer, moving=false;
  const canvas=document.createElement('canvas');
  canvas.setAttribute('aria-hidden','true');
  el.prepend(canvas);
  const ctx=canvas.getContext('2d');
  let ratio,accent,hovered,related,dragged=false;
  // Cache only the working set, not a bitmap for every term in the corpus.
  const strips=new Map();
  let pixels=0;
  function colors() {
    strips.clear();
    pixels=0;
    const style=getComputedStyle(el);
    accent=style.getPropertyValue('--accent').trim();
    const ink=style.getPropertyValue('--ink').trim();
    for(const w of words)w.color='color-mix(in srgb,'+ink+','+accent+' '+w.tone+'%)';
  }
  function draw(w,cx,cy,sx,sy,slope,curve,depth) {
    const strong=w.selected || (!related && w.id===hovered);
    ctx.globalAlpha=strong?1:!related?depth:related.has(w.id) ? .86:.48*depth+.08;
    const color=strong?accent:w.color;
    const x=ratio*cx, y=ratio*cy;
    const scale=ratio*sx*w.width/w.natural;
    const base=w.height*.27;
    const curved=w.width>=width*.13;
    let strip=strips.get(w);
    if(strip && strip.color!==color) {
      pixels-=strip.image.width*strip.image.height;
      strips.delete(w);
      strip=null;
    }
    if(!strip) {
      const image=document.createElement('canvas');
      const text=image.getContext('2d');
      text.font=w.font;
      text.letterSpacing=w.spacing;
      // Bend short runs together to keep English kerning and avoid issuing
      // a separate texture draw for every letter of a long technical term.
      const runs=curved?w.label.match(/.{1,3}/gu):[w.label];
      const pad=Math.ceil(w.height*.17);
      let cursor=-text.measureText(w.label).width/2, left=0;
      const cells=runs.map(g=>{
        const advance=text.measureText(g).width;
        const pos=curved?cursor+advance/2:0;
        const size=Math.ceil((advance+2*pad)*ratio);
        const cell={left,size,pos,u:2*pos/w.natural};
        cursor+=advance;
        left+=size;
        return cell;
      });
      image.width=left;
      image.height=Math.ceil((w.height+2*pad)*ratio);
      text.font=w.font;
      text.letterSpacing=w.spacing;
      text.textAlign='center';
      text.fillStyle=color;
      text.scale(ratio,ratio);
      cells.forEach(({left,size},i)=>text.fillText(runs[i],(left+size/2)/ratio,image.height/(2*ratio)+base));
      strip={image,cells,color};
      pixels+=image.width*image.height;
      while(pixels>8_000_000 && strips.size) {
        const key=strips.keys().next().value, old=strips.get(key).image;
        pixels-=old.width*old.height;
        strips.delete(key);
      }
    }
    strips.delete(w);
    strips.set(w,strip);
    const {image,cells}=strip;
    for(const {left,size,pos,u} of cells) {
      const tangent=slope+4*curve*u*ratio*sy/(w.natural*scale);
      ctx.setTransform(scale/ratio,scale*tangent/ratio,0,sy,x+pos*scale,y+pos*scale*slope+curve*u*u*ratio*sy);
      ctx.drawImage(image,left,0,size,image.height,-size/2,-image.height/2,size,image.height);
    }
    if(w.selected) {
      ctx.fillStyle=color;
      ctx.setTransform(scale,scale*slope,0,ratio*sy,x,y);
      ctx.fillRect(-w.natural/2+4,base+3,w.natural-8,1.8);
    }
  }
  function paint(updateTargets=true) {
    const a=width/2,b=height/2;
    ctx.resetTransform();
    ctx.clearRect(0,0,canvas.width,canvas.height);
    const project=(v,r)=>Math.atan(.66*v/r)*r/.66;
    const bend=x=>1-.19*(x/a)**2;
    let nearest, distance=Infinity;
    for(const w of words) {
      const dx=horizontal.project(w.x-panX), dy=vertical.project(w.y-panY);
      const half=w.width/2;
      const visible=Math.abs(dx)<a*1.18+half && Math.abs(dy)<b*1.66+w.height;
      if(updateTargets && !moving && w.visible!==visible) {
        w.button.hidden=!visible;
        w.visible=visible;
      }
      if(!visible)continue;
      const left=project(dx-half,a),right=project(dx+half,a);
      const cx=(left+right)/2,y=project(dy,b),cy=y*bend(cx);
      const sx=(right-left)/w.width;
      const sy=bend(cx)/(1+(.66*dy/b)**2);
      const scaleY=Math.min(sy,Math.sqrt(sx)),scaleX=Math.min(sx,Math.sqrt(sy));
      const slope=-.38*y*cx/(a*a);
      const curve=-.19*y*(half*scaleX/a)**2/scaleY;
      const depth=clamp(1-.34*(cx/a)**2-.26*(cy/b)**2,.35,1);
      draw(w,a+cx,b+cy,scaleX,scaleY,slope,curve,depth);
      // Keep native keyboard and pointer targets. Their positions only need
      // updating when the surface stops, never during drag or inertia.
      if(updateTargets && !moving) {
        const d=cx*cx+cy*cy;
        if(d<distance){nearest=w;distance=d;}
        w.button.style.transform='translate('+(a+cx-half)+'px,'+(b+cy-w.height/2)+'px) skewY('+Math.atan(slope)+'rad) scale('+scaleX+','+scaleY+')';
      }
    }
    if(nearest && el.querySelector('[tabindex="0"]')?.hidden) {
      el.querySelector('[tabindex="0"]').tabIndex=-1;
      nearest.button.tabIndex=0;
    }
  }
  function layout() {
    if(!el.clientWidth || (width===el.clientWidth && height===el.clientHeight))return;
    width=el.clientWidth;
    height=el.clientHeight;
    ratio=Math.min(devicePixelRatio,2);
    canvas.width=Math.round(width*ratio);
    canvas.height=Math.round(height*ratio);
    colors();
    const anchor=words.find(w=>w.button.tabIndex===0)||words[0];
    for(const w of words) {
      w.button.hidden=false;
      w.button.style.width='';
      w.button.style.height='';
      w.visible=null;
    }
    for(const w of words) {
      w.natural=w.button.offsetWidth+8;
      w.width=Math.min(width*.88,w.natural);
      const css=getComputedStyle(w.button);
      w.font=css.fontWeight+' '+css.fontSize+' '+css.fontFamily;
      w.spacing=css.letterSpacing;
      w.height=w.button.offsetHeight;
    }
    for(const w of words) {
      w.button.style.width=w.width+'px';
      w.button.style.height=w.height+'px';
    }
    ({horizontal,vertical}=arrange(words,width,height));
    panX=horizontal.pan(anchor.x);
    panY=vertical.pan(anchor.y);
    paint();
  }
  const theme=new MutationObserver(()=>{colors();paint();});
  theme.observe(document.documentElement,{attributes:true,attributeFilter:['data-theme','data-palette']});
  const observer=new ResizeObserver(layout);
  observer.observe(el);
  function stop() {
    cancelAnimationFrame(frame);
    frame=0;
    const finish=moving;
    moving=false;
    el.classList.remove('moving');
    if(finish)paint();
  }
  function move(dx,dy) {
    panX=horizontal.pan(panX-dx);
    panY=vertical.pan(panY-dy);
  }
  let pressedWord;
  // Pointer capture also sends the click following a drag to the background.
  el.addEventListener('click',e=>{
    if(!e.detail)return;
    const word=pressedWord;
    pressedWord=null;
    if(dragged) e.stopPropagation();
    else if(word && word!==e.target) {
      // A tap during inertia starts on the canvas container, even if the
      // pointer is over a word. Dispatch once through the native word button.
      e.stopPropagation();
      word.click();
    }
  },true);
  el.onpointerdown=e=>{
    if(!e.isPrimary || e.button!==0)return;
    dragged=false;
    pressedWord=null;
    if(words.length===1)return;
    const inMotion=moving;
    stop();
    const hit=inMotion?document.elementFromPoint(e.clientX,e.clientY):e.target;
    if(hit?.matches('.xp-word') && el.contains(hit))pressedWord=hit;
    pointer={id:e.pointerId,x:e.clientX,y:e.clientY,time:e.timeStamp,vx:0,vy:0};
  };
  el.onpointermove=e=>{
    const p=pointer;
    if(!p || p.id!==e.pointerId || !e.buttons)return;
    const dx=e.clientX-p.x,dy=e.clientY-p.y;
    // Let a vertical start scroll the page. Once engaged horizontally,
    // dragging still explores both axes of the curved surface.
    if(!moving && e.pointerType==='touch') {
      if(p.vertical)return;
      if(Math.abs(dy)>=6 && Math.abs(dy)>Math.abs(dx)) {p.vertical=true;return;}
      if(Math.abs(dy)>Math.abs(dx))return;
    }
    if(!moving && Math.hypot(dx,dy)<6)return;
    if(!moving) {
      moving=true;
      dragged=true;
      el.setPointerCapture(e.pointerId);
      el.classList.add('moving');
      onMove();
    }
    const dt=Math.max(8,e.timeStamp-p.time);
    p.vx=.45*p.vx+.55*dx/dt;
    p.vy=.45*p.vy+.55*dy/dt;
    p.x=e.clientX;p.y=e.clientY;p.time=e.timeStamp;
    move(dx,dy);
    if(!frame)frame=requestAnimationFrame(()=>{frame=0;paint();});
  };
  el.onpointercancel=el.onpointerup=e=>{
    const p=pointer;
    if(!p || p.id!==e.pointerId)return;
    pointer=null;
    if(e.type==='pointercancel')pressedWord=null;
    if(!moving)return;
    cancelAnimationFrame(frame);
    frame=0;
    if(e.type==='pointercancel' || reduced.matches || e.timeStamp-p.time>90) {stop();return;}
    let last=performance.now();
    const speed=Math.max(1,Math.hypot(p.vx,p.vy)/1.8);
    p.vx/=speed;p.vy/=speed;
    function coast(now) {
      const dt=clamp(now-last,1,38);
      last=now;
      const friction=Math.exp(-dt/175);
      const travel=175*(1-friction);
      move(p.vx*travel,p.vy*travel);
      p.vx*=friction;p.vy*=friction;
      paint();
      if(Math.hypot(p.vx,p.vy)>.025) frame=requestAnimationFrame(coast);
      else stop();
    }
    frame=requestAnimationFrame(coast);
  };

  function focusWord(i) {
    stop();
    const word=words[i];
    panX=horizontal.pan(word.x);panY=vertical.pan(word.y);
    paint();
    for(const w of words)w.button.tabIndex=w===word?0:-1;
    word.button.focus({preventScroll:true});
  }
  el.onkeydown=e=>{
    const i=words.findIndex(w=>w.button===e.target);
    const next={Home:0,End:words.length-1,ArrowLeft:i-1,ArrowRight:i+1,ArrowUp:i-1,ArrowDown:i+1}[e.key];
    if(next===undefined)return;
    e.preventDefault();
    focusWord((next+words.length)%words.length);
  };
  layout();
  return {
    reset:()=>focusWord(0),
    locate(id) {
      const word=words.find(w=>w.id===id);
      if(!word)return;
      stop();
      const x=panX,y=panY,start=performance.now();
      const dx=horizontal.project(word.x-x),dy=vertical.project(word.y-y);
      for(const w of words)w.button.tabIndex=w===word?0:-1;
      moving=true;
      el.classList.add('moving');
      function center(now) {
        const t=reduced.matches?1:clamp((now-start)/320,0,1);
        const progress=1-(1-t)**3;
        panX=x+dx*progress;
        panY=y+dy*progress;
        if(t===1){stop();return;}
        paint();
        frame=requestAnimationFrame(center);
      }
      center(start);
    },
    hover(id) {
      if(hovered===id)return;
      hovered=id;
      if(!moving && !related)paint(false);
    },
    refresh(id,near){
      related=near;
      for(const w of words) {
        const selected=w.id===id;
        if(w.selected===selected)continue;
        w.selected=selected;
        w.button.setAttribute('aria-pressed',selected);
      }
      paint(false);
    },
    destroy(){cancelAnimationFrame(frame);theme.disconnect();observer.disconnect();}
  };
}
