// Breath amplitude comes from the guide clock, never inferred from the camera.
export function shoulderTilt(a, b) {
  const [left, right] = a[0] < b[0] ? [a, b] : [b, a];
  return Math.atan2(right[1] - left[1], right[0] - left[0]);
}

export function createMirror(canvas, mode, reduced, initialPlate) {
  const ctx = canvas.getContext("2d");
  let current, target, frame, expiry, last = 0, previous;
  // Keep resources scoped to this open guide. The server's static cache
  // covers revisits; no Worker, GL context or continuous background clock.
  const figures = new Map();
  if (initialPlate?.naturalWidth) figures.set(canvas.dataset.view || "front",initialPlate);
  function plate(side, level=0) {
    const name = (side ? "side" : "front") + (level ? "-"+level : "");
    if (!figures.has(name)) {
      const image = new Image();
      figures.set(name,image);
      image.onload = () => {
        if (!target || figures.get(name) !== image) return;
        previous = null;
        preview(true);
      };
      image.src = new URL("./assets/atlas_m9/breath-"+name+".webp?v=20261222_m96",import.meta.url);
    }
    const image = figures.get(name);
    return image.naturalWidth ? image : null;
  }

  function draw(now) {
    const began=performance.now();
    if(!target||document.hidden){frame=0;return}
    const mix = reduced.matches ? 1 : 1 - Math.exp(-(now - last) / 80);
    last = now;

    let moving = false;
    for(const i of [1,2])for(const k of [0,1]){
      const delta=target[i][k]-current[i][k];
      if(Math.abs(delta)>.45)moving=true;
      current[i][k]+=delta*mix;
    }

    const [, a, b] = current;
    const tilt = Math.max(-0.28, Math.min(0.28, shoulderTilt(a, b)));

    const dialog = canvas.closest("dialog");
    const rawAir = parseFloat(canvas.style.getPropertyValue("--air")||dialog?.style.getPropertyValue("--air")) || 0;
    const air = Math.max(0, Math.min(1, rawAir));
    const profile=canvas.dataset.view==="side";
    if(!moving&&previous&&previous.air===air&&previous.tilt===tilt&&previous.profile===profile){
      frame=0;
      return;
    }
    const art=plate(profile);
    if(!art){frame=0;return}
    // One phase clock drives both the five pre-rendered 3D thoracic volumes
    // and the cutaway. Only retain the current view and its adjacent volumes.
    const index=air*4, lo=Math.floor(index), hi=Math.ceil(index);
    const low=lo ? plate(profile,lo) : art;
    const high=hi!==lo ? plate(profile,hi) : low;
    const key=profile?"side":"front";
    for(const [name,img] of figures){
      if(!name.startsWith(key) || (name!==key && ![lo,hi].includes(Number(name.split("-")[1])))){
        img.onload=null;figures.delete(name);
      }
    }
    const pose=low||high||art;
    previous={air,tilt,profile};
    const scale=canvas.width/640;
    ctx.setTransform(scale,0,0,scale,0,0);
    ctx.clearRect(0,0,640,480);
    seated(ctx,air,tilt*.28,profile,pose,high,low&&high?index-lo:0);
    canvas.dataset.renderMs=(performance.now()-began).toFixed(3);
    canvas.dataset.frames=String((+canvas.dataset.frames||0)+1);
    frame=!reduced.matches&&moving?requestAnimationFrame(draw):0;
  }

  function preview(immediate=false, paced=false) {
    // Leave the phase clock untouched. Only redraw the slowly moving chest
    // at most 30 times per second. Scrubs, view changes and first paint bypass it.
    if (paced && previous && performance.now()-last < 1000/30 - 1) return;
    if (!target) {
      current = target = [[320,0],[194,150],[446,150]];
      mode.textContent = "Minh họa";
      canvas.width=canvas.id==="roomRig"?960:800;canvas.height=canvas.width*3/4;
      canvas.hidden = false;
    }
    if(immediate){
      cancelAnimationFrame(frame);draw(performance.now());
    }else if(!frame)frame=requestAnimationFrame(draw);
  }
  function reset() {
    clearTimeout(expiry);
    cancelAnimationFrame(frame);
    previous=current=target=null;
    delete canvas.dataset.frames;
    delete canvas.dataset.renderMs;
    for(const image of figures.values())image.onload=null;
    figures.clear();
    frame = 0;
    canvas.hidden = true;
    canvas.width=canvas.height=1;
    mode.textContent = "Minh họa";

  }

  function releaseTilt(){
    clearTimeout(expiry);
    if(!current)preview();
    mode.textContent="Minh họa";
    target=[[320,0],[194,150],[446,150]];
    preview();
  }
  function update(rig) {
    if (!rig) { releaseTilt(); return; }
    clearTimeout(expiry);
    expiry = setTimeout(releaseTilt, 900);
    const pts = rig.map((p) => p && [640 * p[0], 480 * p[1]]);
    if(!pts[1]||!pts[2]){releaseTilt();return}
    if(!current)preview();
    target = pts;
    if (current?.length !== pts.length) current = pts;
    canvas.hidden = false;
    mode.textContent = "Theo chuyển động vai";
    if (!frame) frame = requestAnimationFrame(draw);
  }

  // Transfer the decoded illustration, never a camera frame, to the call.
  return { reset, update, preview, currentPlate:()=>figures.get(canvas.dataset.view || "front") };
}

// Illustrated projection. Each rib has a posterior arc, a lateral turn and
// an anterior segment. The last two pairs stop before the sternum.
let bronchi;
function bronchialPaths(){
  const paths=Array.from({length:6},()=>new Path2D());
  function branch(x,y,len,dir,level){
    const u=x+Math.sin(dir)*len,v=y+Math.cos(dir)*len;
    const t=paths[level];t.moveTo(x,y);t.quadraticCurveTo(.45*x+.55*u,y+.34*(v-y),u,v);
    if(level){branch(u,v,len*.69,dir*.77-.58,level-1);branch(u,v,len*.73,dir*.75+.62,level-1)}
  }
  branch(12,58,38,.92,5);branch(37,77,32,-.025,4);branch(39,78,31,2.77,4);
  return paths;
}
function drawThorax(c,a){
  const dx=1+.054*a,dy=1+.024*a;
  function stroke(path,color,width=1){
    c.strokeStyle=color;c.lineWidth=width;c.stroke(path);
  }
  function fill(path,color){c.fillStyle=color;c.fill(path)}
  function gradient(g,...colors){
    colors.forEach((s,i)=>g.addColorStop(i/(colors.length-1),s));return g;
  }
  function glow(x,y,r,col){
    const g=gradient(c.createRadialGradient(x,y,0,x,y,r),col,"#0c786900");
    c.fillStyle=g;c.fillRect(x-r,y-r,2*r,2*r);
  }
  c.lineCap="round";
  glow(0,104-107*a,171,"#43e6bc54");
  const pearl=gradient(c.createLinearGradient(-119,0,119,0),"#b6d4cdb0","#fff6e0","#c6d8d7cf","#fffae6","#b6d4cdb0");
  for(let i=0;i<12;i++){
    const bone=new Path2D();bone.roundRect(-9-i*.3,-125+i*20,18+i*.6,16,5);
    fill(bone,"#afd7dd50");stroke(bone,"#d3fffbb0");
  }
  for(const s of [-1,1]){
    c.save();c.scale(s,1);
    stroke(new Path2D("M4 -113 C38 -111 87 -156 142 -130"),"#98ded18c",7);
    stroke(new Path2D("M4 -115 C38 -113 87 -158 142 -132"),"#f3f3dccc",2.5);
    c.scale(dx,dy);

    function rib(i,front){
      const p=new Path2D(),r=48+61*Math.sin(.234*i+.15);
      const stop=i<7?3.04:i<10?2.8-.14*(i-7):1.61-.24*(i-10);
      const start=front?1.37:0,end=front?stop:1.37;
      for(let j=0;j<=24;j++){
        const t=start+(end-start)*j/24,depth=-Math.cos(t)*r*.72*(1+.10*a);
        const x=(7+r*Math.sin(t))*(1+depth/1100);
        const y=-122+i*18.6+Math.sin(.83*t)*(26+i*1.1-11*a)+depth*.133;
        if(j)p.lineTo(x,y);else p.moveTo(x,y);
      }
      return p;
    }
    for(let i=0;i<12;i++)stroke(rib(i,false),"#d9f4e565",5);
    c.save();c.translate(0,-95);c.scale(1,1+.088*a);
    const lung=shape("M21 4 C42 -22 77 26 86 69 C97 112 113 180 85 183 Q51 170 19 160 C1 146 42 109 17 77 Q3 33 21 4");
    fill(lung,gradient(c.createRadialGradient(57,95,8,54,90,108),"#8bdbca","#429d91","#256d70","#153f4f"));
    stroke(lung,"#98f5d0",1.6);
    c.save();c.clip(lung);
    glow(58,163-a*98,75,"#c2ffce84");
    bronchi??=bronchialPaths();
    bronchi.forEach((path,level)=>stroke(path,level>3?"#d3ffdfbb":"#d3ffdf72",.48+level*level*.15));
    c.restore();c.restore();
    const main=shape("M0 -169 L0 -53 Q1 -42 34 -19");
    stroke(main,"#a2ebdf8c",11);stroke(main,"#e9fff6be",2);
    for(let i=0;i<12;i++){
      const p=rib(i,true);
      stroke(p,"#07474955",10);
      stroke(p,pearl,5.5);
      c.save();c.translate(0,-2);stroke(p,"#fff9dfc9",1.25);c.restore();
      if(i<10){
        c.save();c.translate(0,7);stroke(p,"#b4ffdf33",4);c.restore();
      }
    }
    c.restore();
  }
  c.scale(dx,1);
  const dome=new Path2D(),high=46+51*a;
  dome.moveTo(-109,127+13*a);
  dome.bezierCurveTo(-90,high,-59,high-19,0,high+12);
  dome.bezierCurveTo(64,high-19,86,high,109,127+13*a);
  const tail=new Path2D(dome);
  tail.lineTo(86,162);tail.quadraticCurveTo(0,132,-86,162);tail.closePath();
  fill(tail,gradient(c.createLinearGradient(0,high,0,165),"#ffc499ab","#e6957477","#ffaa6600"));
  stroke(dome,"#b75d47",15);stroke(dome,"#e59f78",9);stroke(dome,"#fff2cf",1.6);
}


// The two 3D surfaces are baked by scripts/atlas_m93.py. The 640×480
// camera is shared by the mat, the plate and the projected anatomy.
const paths = new Map();
function shape(d){
  if(!paths.has(d))paths.set(d,new Path2D(d));
  return paths.get(d);
}

function mat(c,side) {
  const y=410;
  c.save();
  c.translate(320,y);
  // The seated load and the lower shin cast separate, short contact shadows.
  function shadow(x,y,w,h,color){
    c.save(); c.translate(x,y);c.scale(w,h);
    const g=c.createRadialGradient(0,0,0,0,0,1);
    g.addColorStop(0,color);g.addColorStop(1,"#00192300");
    c.fillStyle=g;c.fillRect(-1,-1,2,2);c.restore();
  }
  shadow(0,10,310,49,"#020c17b5");
  const fabric=c.createLinearGradient(0,-30,0,29);
  fabric.addColorStop(0,"#49656a"); fabric.addColorStop(1,"#829c9d");
  const pad=shape("M-200 -40 L200 -40 Q210 -40 217 -34 L271 17 Q280 26 254 26 H-254 Q-280 26 -271 17 L-217 -34 Q-210 -40 -200 -40Z");
  c.translate(0,5);c.fillStyle="#344c55";c.fill(pad);c.translate(0,-5);
  c.fillStyle=fabric;c.fill(pad);
  c.strokeStyle="#d6eee754";c.lineWidth=1;c.stroke(pad);
  if(side) {
    shadow(0,-5,209,28,"#052330df");
    shadow(-64,-1,83,10,"#00111c");
    shadow(96,-2,58,11,"#00121f");
  }else{
    shadow(0,-16,210,42,"#001928ee");
    shadow(0,-3,157,14,"#00121f");
    shadow(-96,-11,73,17,"#00121fdb");
  }
  c.restore();
}

function vertebrae(c,side){
  c.save();
  for(let i=0;i<21;i++){
    const y=119+9.05*i;
    const x=side?240-11*Math.sin((y-121)/42):320;
    const width=3+i*.16;
    c.fillStyle="#435e68"; c.beginPath();
    c.roundRect(x-width,y,2*width,8,2); c.fill();
    const g=c.createLinearGradient(x-width,y,x+width,y+6);
    g.addColorStop(0,"#faf6e0");g.addColorStop(1,"#9cb9b7");c.fillStyle=g;
    c.beginPath();c.roundRect(x-width,y,2*width,6.2,1.6);c.fill();
    if(side){
      c.fillStyle="#cfdbd6";
      c.beginPath(); c.moveTo(x-width,y+1); c.lineTo(x-width-6,y+5); c.lineTo(x-width,y+6);c.fill();
    }
  }
  c.restore();
}

function lateral(c,a){
  c.save();
  c.translate(232,205);c.scale(1+.058*a,1);
  const lung=shape("M4 37 Q-1 -24 14 -42 Q22 -54 34 -40 Q57 -20 66 21 Q68 42 59 40 Q33 24 4 44Z");
  const light=c.createRadialGradient(34,34-52*a,1,28,0,59);
  light.addColorStop(0,"#8bdbca");light.addColorStop(.7,"#359385");light.addColorStop(1,"#1b4e5c");
  c.save();c.scale(1,1+.065*a);c.fillStyle=light;c.fill(lung);
  c.lineWidth=1.5;c.strokeStyle="#c5f9e0";
  c.stroke(shape("M32 -65 Q37 -41 25 -17 L31 6 L20 31 M26 -17 L49 3 L57 22 M30 4 L40 24 M31 -13 L42 -16 M24 -12 L14 -3 L12 21 M39 -5 L45 11"));
  c.restore();
  for(let i=0;i<12;i++){
    const r=28+42*Math.sin(.24*i+.03),y=-51+i*8;
    c.beginPath();c.moveTo(8-11*Math.sin((y+84)/42),y);c.bezierCurveTo(15,y-4,r,y-3-a*5,r,y+13-7*a);
    c.lineWidth=4;c.strokeStyle="#14394288";c.stroke();
    c.lineWidth=2.5;c.strokeStyle="#d9ede1ce";c.stroke();
    c.lineWidth=.85;c.strokeStyle="#ffefce";c.stroke();
  }
  c.strokeStyle="#b75d47";c.lineWidth=6;
  c.beginPath();c.moveTo(1,55);c.quadraticCurveTo(32,5+36*a,69,50);c.stroke();
  c.lineWidth=3.4;c.strokeStyle="#f2ac7f";c.stroke();
  c.restore();
}

function seated(c,air,tilt,side,image,next,mix) {
  mat(c,side);
  c.save();
  // A small coronal shear mirrors the observed shoulder slope without
  // mistaking a shrug for inhalation or rotating the contact surface.
  if(tilt){
    c.save();c.beginPath();c.rect(0,294,640,186);c.clip();
    c.drawImage(image,0,0,640,480);c.restore();
    c.beginPath();c.rect(0,0,640,295);c.clip();
    c.transform(1,tilt,0,1,0,-320*tilt);
  }
  c.drawImage(image,0,0,640,480);
  if(next && mix>0){
    c.save();
    c.globalAlpha=mix;
    c.drawImage(next,0,0,640,480);
    c.restore();
  }
  c.save();
  if(side)c.translate(9,5);
  else c.translate(0,8);
  c.globalCompositeOperation="source-atop";
  c.lineCap="round";c.lineJoin="round";
  const center=side?260:320;
  c.save();c.translate(center,212);c.scale(side?.55:.72,1);
  const window=c.createRadialGradient(0,0,28,0,0,101);
  window.addColorStop(0,"#0f3e49ed");
  window.addColorStop(.48,"#153e47ca");
  window.addColorStop(1,"#123c4900");
  c.fillStyle=window;c.fillRect(-102,-102,204,204);c.restore();
  c.globalAlpha=side?.58:.31;
  vertebrae(c,side);
  c.globalAlpha=1;
  if(side){
    c.globalAlpha=.88; lateral(c,air);
    // Preserve the visible near-arm contour through the cutaway.
    c.save();
    c.clip(shape("M222 171 C225 135 271 139 270 174 Q269 220 281 246 L337 280 L320 297 Q264 277 252 259 Q224 206 222 171"));
    const veil=c.createLinearGradient(246,151,277,282);
    veil.addColorStop(0,"#ffffffcd");
    veil.addColorStop(.38,"#e2eeeb2f");
    veil.addColorStop(.68,"#e2eeeb33");
    veil.addColorStop(1,"#ffffffcf");
    c.fillStyle=veil;c.fillRect(210,146,137,142);
    c.globalAlpha=.24;c.drawImage(image,-9,-5,640,480);
    c.restore();
  }
  else{
    c.save();c.translate(center,207-2*air);c.scale(.435,.435);c.globalAlpha=.90;
    drawThorax(c,air);
    c.restore();
  }
  c.restore();
  c.restore();
}
