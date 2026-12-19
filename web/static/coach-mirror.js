// Front-facing articulated illustration. Coordinates are already mirrored by the server.
export function shoulderTilt(a,b) {
  const [left,right] = a[0] < b[0] ? [a,b] : [b,a];
  return Math.atan2(right[1]-left[1],right[0]-left[0]);
}

export function createMirror(canvas, mode, reduced) {
  const ctx = canvas.getContext("2d");
  let current, target, frame, expiry, last = 0;
  function draw(now) {
    if (now-last < 32 && !reduced.matches) {
      frame = requestAnimationFrame(draw);
      return;
    }
    const mix = reduced.matches ? 1 : 1-Math.exp(-(now-last)/72);
    last = now;
    let moving = false;
    current = target.map((point,i) => point.map((v,k) => {
      const d = v-current[i][k];
      if (Math.abs(d) > .45) moving = true;
      return current[i][k] + d*mix;
    }));
    const [head,a,b,e,f,w,v] = current;
    const width = Math.hypot(a[0]-b[0],a[1]-b[1]);
    const mid = [(a[0]+b[0])/2,(a[1]+b[1])/2];
    const tilt = shoulderTilt(a,b);
    ctx.clearRect(0,0,640,480);
    function oval(x,y,rx,ry,fill) {
      ctx.beginPath();
      ctx.ellipse(x,y,rx,ry,0,0,2*Math.PI);
      ctx.fillStyle=fill;
      ctx.fill();
    }
    function porcelain(x,y,r) {
      const g=ctx.createRadialGradient(x-r*.45,y-r*.52,r*.06,x,y,r*1.13);
      g.addColorStop(0,"#fffbea");
      g.addColorStop(.54,"#aadfd8");
      g.addColorStop(.88,"#4a979e");
      g.addColorStop(1,"#153b51");
      return g;
    }
    function limb(p,q,r) {
      ctx.save();
      ctx.translate(...p);
      ctx.rotate(Math.atan2(q[1]-p[1],q[0]-p[0]));
      const length=Math.hypot(q[0]-p[0],q[1]-p[1]);
      const g=ctx.createLinearGradient(0,-r,0,r);
      ["#65989e","#f6fae8","#a4dcd6","#285b6a"].forEach((c,i)=>g.addColorStop(i/3,c));
      ctx.fillStyle=g;
      ctx.beginPath();
      ctx.roundRect(-r,-r,length+2*r,r*2,r);
      ctx.fill();
      ctx.restore();
    }
    limb(mid,head,width*.103);
    limb(a,e,width*.117);
    limb(b,f,width*.117);
    ctx.save();
    ctx.translate(...mid);
    ctx.rotate(tilt);
    ctx.scale(width,width);
    ctx.fillStyle=porcelain(0,.23,.79);
    ctx.beginPath();
    ctx.moveTo(-.5,0);
    ctx.bezierCurveTo(-.42,-.17,.42,-.17,.5,0);
    ctx.bezierCurveTo(.53,.32,.32,.45,.4,1.25);
    ctx.lineTo(-.4,1.25);
    ctx.bezierCurveTo(-.32,.45,-.53,.32,-.5,0);
    ctx.fill();
    ctx.strokeStyle="#387989";
    ctx.lineWidth=.008;
    ctx.beginPath();
    ctx.moveTo(-.42,.02);
    ctx.quadraticCurveTo(0,.33,.42,.02);
    ctx.stroke();
    const pulse=parseFloat(canvas.closest("dialog").style.getPropertyValue("--air"))||0;
    oval(0,.21,.12+.05*pulse,.12+.05*pulse,"#32eec85c");
    oval(0,.21,.062,.062,"#155764");
    oval(0,.21,.031+.018*pulse,.031+.018*pulse,"#acfff4");
    ctx.restore();
    for (const [shoulder,elbow,wrist] of [[a,e,w],[b,f,v]]) {
      oval(...shoulder,.121*width,.121*width,porcelain(...shoulder,.125*width));
      oval(...elbow,.099*width,.099*width,"#205567");
      limb(elbow,wrist,width*.086);
      oval(...wrist,.086*width,.104*width,porcelain(...wrist,.105*width));
    }
    ctx.save();
    ctx.translate(...head);
    ctx.scale(width,width);
    const lean=Math.max(-.32,Math.min(.32,(head[0]-mid[0])/width));
    ctx.rotate(lean+.45*tilt);
    oval(-.228,-.016,.035,.08,"#559ea3");
    oval(.228,-.016,.035,.08,"#559ea3");
    oval(0,-.025,.239,.273,porcelain(0,-.025,.268));
    oval(lean*.16,-.02,.215,.161,"#0b3444");
    oval(lean*.16,-.004,.207,.143,"#082533");
    for(const side of [-1,1]) oval(side*.083+lean*.27,-.012,.019,.041,"#87ffe1");
    oval(lean*.27,.071,.038,canvas.closest("dialog").classList.contains("talking") ?
        .012+.018*Math.abs(Math.sin(now/85)) : .006,"#72eee0");
    ctx.restore();
    if (!reduced.matches && moving) frame=requestAnimationFrame(draw);
    else frame=0;
  }
  function reset() {
    clearTimeout(expiry);
    cancelAnimationFrame(frame);
    current=target=null;
    frame=0;
    canvas.hidden=true;
    mode.textContent="Minh họa";
    ctx.clearRect(0,0,640,480);
  }
  function update(rig) {
    if (!rig) return reset();
    clearTimeout(expiry);
    expiry=setTimeout(reset,900);
    const pts=rig.map(p=>p && [640*p[0],480*p[1]]);
    const span=Math.abs(pts[1][0]-pts[2][0]);
    // Rest occluded limbs instead of holding a stale hand position.
    for(const i of [1,2]) {
      const side=pts[i][0]>pts[3-i][0]?1:-1;
      if(!pts[i+2]) {
        pts[i+2]=[pts[i][0]+side*.12*span,pts[i][1]+.68*span];
        pts[i+4]=null;
      }
      pts[i+4]??=[pts[i+2][0]-side*.11*span,pts[i+2][1]+.63*span];
    }
    target=pts;
    current??=pts;
    canvas.hidden=false;
    mode.textContent="Gương chuyển động";
    if(!frame) frame=requestAnimationFrame(draw);
  }
  return {reset,update};
}
