// Right-handed model space. X points to anatomical left, Y up, Z anterior.
// Rigid relative rotations share the same pivot in parent and child space.
// DQ blending avoids collapsing the socket when the two orientations diverge.
const rad=Math.PI/180;
const X=a=>[Math.sin(a*rad/2),0,0,Math.cos(a*rad/2)];
const Z=a=>[0,0,Math.sin(a*rad/2),Math.cos(a*rad/2)];
const conjugate=([x,y,z,w])=>[-x,-y,-z,w];
const product=([a,b,c,d],[x,y,z,w])=>[
 d*x+a*w+b*z-c*y,d*y-a*z+b*w+c*x,d*z+a*y-b*x+c*w,d*w-a*x-b*y-c*z];
const rotate=(q,p)=>product(product(q,[...p,0]),conjugate(q)).slice(0,3);
function down(v){
  const [x,y,z]=v,q=[z,0,-x,Math.hypot(...v)-y];
  const n=Math.hypot(...q);
  return q.map(u=>u/n);
}
function link(parent,p,q,offset=[0,0,0]){
  const a=parent?rotate(parent.q,p).map((v,i)=>v+parent.t[i]):p;
  const t=rotate(q,p).map((v,i)=>a[i]-v+offset[i]);
  return {q,t,d:product([...t,0],q).map(x=>x*.5)};
}
function rig({move:m,time,bad,bend=0}){
  const alternate=[4,5,7,8].includes(m);
  const u=(1-Math.cos(time*Math.PI*(alternate?4:2)))/2;
  const err=bad?u:0;
  let lean=0,hip=0,neck=0,roll=0,lift=0;
  switch(m){
    case 1:lift=err*.52;break;
    case 2:case 10:neck=err*25;lean=-14*err;break;
    case 3:hip=54+13*u-20*err;lean=54+13*u+10*err;break;
    case 4:roll=err*17;break;
    case 5:hip=lean=11*u;break;
    case 6:hip=lean=36*u;break;
    case 7:hip=-90;lean=-90-16*err;break;
    case 8:hip=90;lean=90-18*err;break;
    case 9:
      // Lift the pelvis between a supported forearm and bent knees.
      roll=58+16*u-16*err;break;
    case 11:hip=lean=-90-27*u-13*err;neck=13*u;break;
    default:hip=51*bend;lean=90*bend;
  }
  const angles=[0,.20,.39,.57,.73,.87,.95,1];
  const spine=[.49,1,1.83,2.8,3.83,4.88,5.85,6.58];
  const B=[];
  for(let i=0;i<8;i++){
    const a=hip+(lean-hip)*angles[i]+neck*(i>=6?i-5:0)*.5;
    B.push(link(B[i-1],[0,spine[i],.14],product(Z(roll),X(a)),[0,i===5?lift:0,0]));
  }
  for(const s of [-1,1]){
    const side=s===(time<.5?1:-1),reach=side?u:0;
    let arm=14,fore=10,upper=0,lower=-8,thigh=0,shin=0,foot=0,spread=0,val=0;
    switch(m){
      case 1:arm=fore=10+80*u;lower=0;break;
      case 2:case 10:arm=55+96*u;fore=173-18*u;lower=0;break;
      case 3:{
        // Solve elbow flexion for a steady, elevated wrist target.
        const z=11.05-12.8*Math.sin(hip*rad),y=12.8*Math.cos(hip*rad)-3.35;
        const mid=-Math.atan2(z,y)/rad;
        const half=Math.acos(Math.min(1,Math.hypot(z,y)/4.54))/rad;
        arm=fore=0;upper=mid+half;lower=mid-half;thigh=shin=hip;foot=34;break;
      }
      case 4:spread=37*reach;arm=fore=26;break;
      case 5:thigh=(side?-72:-9)*u;shin=(side?10:89)*u;foot=side?0:58*u;val=-err*13;upper=-25;lower=-105;break;
      case 6:thigh=-68*u;shin=27*u;upper=lower=-85*u;val=-14*err;break;
      case 7:thigh=-178+74*reach;shin=-90-14*reach;foot=shin;upper=lower=-90-76*(!side?u:0);arm=fore=2;break;
      case 8:thigh=91*reach+err*20*(side?1:0);shin=92;foot=178-85*reach;upper=lower=side?0:-92*u;arm=fore=0;break;
      case 9:
        shin=91;foot=118;arm=s<0?0:roll+6;fore=s<0?0:roll+6;
        lower=s<0?-90:0;break;
      case 11:thigh=-152+38*u;shin=-28+26*u;upper=lower=-90+5*u;break;
      default:upper=0;lower=-6;
    }
    const align=down([s*1.45,-1.76,-.02]);
    const straighten=product(down(rotate(align,[s*1.18,-1.04,1.63])),align);
    const shoulder=link(B[5],[s*1.68,5.25,.15],product(product(Z(s*arm),X(upper)),align));
    const elbow=link(shoulder,[s*3.13,3.49,.13],product(product(Z(s*fore),X(lower)),straighten));
    const leg=(pitch,z,base)=>product(product(Z(z),X(pitch)),base);
    const incline=m===9?90-16*u+16*err:0;
    const femur=link(B[0],[s*1.1,.49,.12],leg(thigh,incline+s*(spread+val),down([s*.48,-4.18,.2])));
    const tibia=link(femur,[s*1.58,-3.69,.32],leg(shin,incline+s*(spread-val),down([s*.62,-3.76,-.33])));
    const ankle=link(tibia,[s*2.2,-7.45,-.01],leg(foot,incline+s*spread,X(0)));
    B.push(shoulder,elbow,femur,tibia,ankle);
  }
  for(const [i,s] of [[9,-1],[14,1]]){
    const palm=B[i],q=product(X(-99),down([1.18*s,-1.04,1.63]));
    B.push(link(palm,[4.31*s,2.45,1.76],(m===3 || (m===9 && s<0) || (m===8 && (time<.5?s===1:s===-1)))?q:palm.q));
  }
  return {B,u};
}
export async function loadFigure(deep,signal){
  const url=new URL("./assets/atlas/"+(deep?"dissection":"atelier")+".bin.gz?v=m5",import.meta.url);
  const res=await fetch(url,{signal});
  if(!res.ok)throw Error("Atlas "+res.status);
  const buf=await new Response(res.body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
  const [n,count]=new Uint32Array(buf,0,2);
  const src=new Uint8Array(buf,8,n*18),xyz=new Int16Array(buf,8,n*9);
  const base=new Float32Array(n*4);
  for(let i=0;i<n;i++){
    for(let j=0;j<3;j++)base[4*i+j]=xyz[9*i+j]/2500;
    base[4*i+3]=src[i*18+9];
    if(!deep && Math.abs(base[i*4])>3.6 && base[i*4+2]>1.45){
      const t=Math.max(0,Math.min(1,(base[i*4+2]-1.45)/.56));
      src[i*18+10]=base[i*4]<0?9:14;
      src[i*18+11]=base[i*4]<0?18:19;
      src[i*18+14]=Math.round(255*(1-t));src[i*18+15]=255-src[i*18+14];
      src[i*18+16]=src[i*18+17]=0;
    }
  }
  return {src,base,n,idx:new Uint32Array(buf,8+n*18+n%2*2,count)};
}
function skin(mesh,state,P){
  const {B,u}=rig(state),{src,base,n}=mesh;
  const hip=state.bend||([5,6,7,8].includes(state.move)?u:0);
  const reach=[1,2,10].includes(state.move)?u:0;
  for(let i=0;i<n;i++){
    const k=i*4,j=i*18;
    let x=base[k],y=base[k+1],z=base[k+2];
    // Local corrective shapes at the posterior hip fold and the deltoid.
    if(hip && y<2 && y>-1.7 && z<0)z-=.16*hip*Math.exp(-1.6*(y-.2)**2-2*(Math.abs(x)-.73)**2)*(-z);
    if(reach && y>4 && y<6)y+=.15*reach*Math.exp(-4*(Math.abs(x)-1.54)**2-3*(y-5.2)**2);
    const ref=B[src[j+10]].q;
    let a=0,b=0,c=0,d=0,e=0,f=0,g=0,h=0;
    for(let l=0;l<4;l++){
      if(!src[j+14+l])continue;
      const joint=B[src[j+10+l]],q=joint.q,r=joint.d;
      let w=src[j+14+l];
      if(l && q[0]*ref[0]+q[1]*ref[1]+q[2]*ref[2]+q[3]*ref[3]<0)w=-w;
      a+=w*q[0];b+=w*q[1];c+=w*q[2];d+=w*q[3];
      e+=w*r[0];f+=w*r[1];g+=w*r[2];h+=w*r[3];
    }
    const m=2/(a*a+b*b+c*c+d*d);
    const tx=b*z-c*y,ty=c*x-a*z,tz=a*y-b*x;
    P[i*3]=x+m*(d*tx+b*tz-c*ty+d*e-h*a+b*g-c*f);
    P[i*3+1]=y+m*(d*ty+c*tx-a*tz+d*f-h*b+c*e-a*g);
    P[i*3+2]=z+m*(d*tz+a*ty-b*tx+d*g-h*c+a*f-b*e);
  }
}
function normals(P,F,N){
  N.fill(0);
  for(let i=0;i<F.length;i+=3){
    const a=F[i]*3,b=F[i+1]*3,c=F[i+2]*3;
    const x=P[b]-P[a],y=P[b+1]-P[a+1],z=P[b+2]-P[a+2];
    const u=P[c]-P[a],v=P[c+1]-P[a+1],w=P[c+2]-P[a+2];
    const l=y*w-z*v,m=z*u-x*w,n=x*v-y*u;
    N[a]+=l;N[a+1]+=m;N[a+2]+=n;
    N[b]+=l;N[b+1]+=m;N[b+2]+=n;
    N[c]+=l;N[c+1]+=m;N[c+2]+=n;
  }
}

// Position and lighting stay separate from bind-space fibre coordinates.
const vertex=`#version 300 es
in vec3 position,normal;
in vec4 bindPose;
uniform mat3 view;
uniform vec4 fit;
uniform bool bake;
out vec3 N,P;
flat out int tag;
void main(){
 vec3 a=view*position;
 float w=1.-a.z/55.;
 gl_Position=vec4((a.xy-fit.xy*w)*fit.zw,-a.z/28.,w);
 if(bake){
   gl_Position=vec4((vec2(gl_VertexID%128,gl_VertexID/128)+.5)/64.-1.,0.,1.);
   gl_PointSize=1.;
 }
 N=view*normalize(normal);
 P=bindPose.xyz;
 tag=int(bindPose.w);
}`;
const fragment=`#version 300 es
precision highp float;
in vec3 N,P;
flat in int tag;
uniform int selected;
uniform bool bake;
uniform float groups[14];
out vec4 outColor;
void main(){
 vec3 n=normalize(N);
 if(n.z<0.)n=-n;
 float x=abs(P.x),y=P.y,z=P.z;
 vec3 ivory=vec3(.91,.882,.796), jade=vec3(.23,.81,.74),coral=vec3(1.,.46,.29);
 vec3 c=ivory;
 float fibre=0.,line=x,shine=.24;
 if(tag==33){c=vec3(.25,.48,.49);shine=.04;}else if(tag>=2){
   if(tag==32){outColor=vec4(1.,.46,.16,1.);return;}
   c=tag==3?vec3(.26,.66,.67):tag<6?ivory:vec3(.56,.76,.72);
   if(tag==selected || (selected==26 && tag==4 && y<3.1) || (selected==9 && tag==2 && y>5.35))c=coral;
   if(tag>=6){
     fibre=.97;
     if(tag==10||tag==11||tag==14||tag==15||tag==22)line=y-.28*x;
     else if(tag==6||tag==16||tag==28)line=atan(y-4.7,x-1.6)*1.65;
     else if(tag==12||tag==23||tag==27)line=y+.72*x;
     else line=x+.28*z+.07*sin(y*2.);
   }
 }else if(tag==1){
   c=mix(vec3(.074,.195,.19),ivory,smoothstep(.049,.068,length(vec2(x-.304,y-7.274))));
 }else if(y>5.72){
   float cap=smoothstep(7.07,7.12,y-.54*z+.23*x*x-.115*P.x+.06*sin(9.*P.x+z));
   c=mix(vec3(.98,.84,.72),vec3(.115,.235,.258)+.025*sin(94.*(x-.47*z+.26*y)),cap);
   if(z>1.12){
     float brow=abs(y-7.465+.33*(x-.28)*(x-.28)+.034*x);
     c=mix(c,vec3(.32,.25,.19),(1.-smoothstep(.009,.035,brow))*smoothstep(.12,.21,x)*(1.-smoothstep(.4,.51,x)));
     c=mix(c,vec3(.81,.47,.4),(1.-smoothstep(.02,.064,abs(y-6.895-.28*x*x)))*(1.-smoothstep(.125,.23,x)));
   }
 }else{
   int zone=0;
   bool arm=x>1.85&&y>0.;
   if(arm)zone=y>4.48?1:y>3.4?(z>.13?10:9):0;
   else if(y>4.92)zone=x>1.18?1:2;
   else if(y>3.28)zone=z>.22?3:(x<.8?2:4);
   else if(y>1.03)zone=5;
   else if(y>-.91)zone=6;
   else if(y> -3.48)zone=z>.28?7:8;
   c=vec3(.79,.862,.826);
   if(!arm && y<1.12 && y> -2.32){
     c=vec3(.09,.235,.26);
     if(abs(y-1.)<.046||abs(y+2.22)<.025)c=jade*.72;
   } else if(y< -7.12)c=vec3(.91,.89,.77);
   else if((arm&&y<2.47&&z>1.63)||y>5.57)c=vec3(.98,.84,.72);
   else if(y>1.12){
     c=mix(c,vec3(.46,.68,.66),.31*smoothstep(1.,1.32,x));
     if(!arm && abs(x-.12-.23*(5.56-y))<.014)c=ivory;
   }
   if(zone>0){
    if(y>1.1 && y<5.65 && !arm){
      float bundle=exp(-pow(abs(x-.57+.07*sin(y*1.9))/.33,2.));
      float grain=z<0.?x+.17*y:y+.21*x;
      c=mix(c,vec3(.34,.68,.65),.24*bundle);
      c+=.048*sin(grain*80.)*(1.-smoothstep(.6,2.,fwidth(grain*80.)));
    }
    float w=groups[zone];
    float edgeBlend=smoothstep(0.,.24,abs(y-1.03))*smoothstep(0.,.12,abs(y-4.92));
    if(w>0.)c=mix(c,w>1.?jade:coral,.22+.64*edgeBlend);
    if(zone==3)line=atan(y-4.92,x-1.58)*1.24;
    else if(zone==2)line=y+.54*x;
    else if(zone==1)line=x+.65*y-.36*z;
    else if(zone==6||zone==5)line=y-.7*x;
    else line=x+.125*y+.17*sin(y*1.8);
    fibre=w>0.?.84:.18;
   }
 }
 if(fibre>0.){
   float stripe=line*99.+.9*sin(23.*line)+.5*sin(9.*y);
   float micro=(1.-smoothstep(.9,3.2,fwidth(stripe)))*sin(stripe);
   c+=fibre*(.076*micro+.024*cos(line*19.));
   n=normalize(n+vec3(micro*.095*fibre,0.,0.));
   c=mix(c,ivory,.31*fibre*pow(abs(sin(line*4.)),18.));
 }
 if(bake){outColor=vec4(c,1.);return;}
 vec3 L=normalize(vec3(-.57,.74,.69));
 float soft=max(0.,dot(n,L)*.67+.44);
 float edge=pow(1.-max(0.,n.z),2.5);
 vec3 rim=vec3(.38,.92,.91)*(edge*.56+.32*max(0.,dot(n,normalize(vec3(.85,.42,-.61)))));
 vec3 lit=c*(vec3(.43,.51,.54)+soft*vec3(.64,.57,.49))+rim;
 lit+=shine*pow(max(0.,dot(n,normalize(L+vec3(0,0,1)))),28.);
 outColor=vec4(lit,1.);
}`;
function shader(gl,type,source){
 const s=gl.createShader(type);
 gl.shaderSource(s,source);gl.compileShader(s);
 if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(s));
 return s;
}
// Bind-space colours for the independent software path. No GL calls or readback.
function softwareColors(base,state,bench){
 const colors=new Uint8Array(base.length+(bench?32:0));
 for(let i=0;i<colors.length;i+=4){
   const x=Math.abs(base[i]),y=base[i+1],z=base[i+2],tag=base[i+3];
   let rgb;
   if(i>=base.length)rgb=0x487575;
   else if(state.layer){
     rgb=tag===state.branch||tag===32?0xff9c61:tag===2||tag===3?0xeae1c9:
       tag===14?0x70ccb9:tag===4?0x87bdbd:0xdb886c;
   }else if(tag===1)rgb=Math.hypot(x-.304,y-7.274)<.06?0x173536:0xfff5de;
   else if(y>5.72)rgb=y-.54*z+.23*x*x-.115*base[i]+.06*Math.sin(9*base[i]+z)>7.1?0x1e3b42:0xfad6b7;
   else{
     const arm=x>1.85&&y>0;
     const zone=arm?(y>4.48?1:y>3.4?(z>.13?10:9):0):y>4.92?(x>1.18?1:2):
       y>3.28?(z>.22?3:x<.8?2:4):y>1.03?5:y>-.91?6:y>-3.48?(z>.28?7:8):0;
     rgb=state.active.includes(zone)?0xf19169:state.stable.includes(zone)?0x55cbb0:
       !arm&&y<1.12&&y>-2.32?0x173c43:y< -7.12?0xe8e3c4:
       (arm&&y<2.47&&z>1.63)||y>5.57?0xfad6b7:0xc3dcd3;
   }
   colors[i]=rgb>>16;colors[i+1]=rgb>>8;colors[i+2]=rgb;colors[i+3]=255;
 }
 return colors;
}

export function surface(canvas,software=false){
 if(software)return renderer(canvas,null);

 const gl=canvas.getContext("webgl2",{alpha:true,antialias:true});
 if(!gl)throw Error("WebGL2");
 const program=gl.createProgram();
 gl.attachShader(program,shader(gl,gl.VERTEX_SHADER,vertex));
 gl.attachShader(program,shader(gl,gl.FRAGMENT_SHADER,fragment));
 gl.linkProgram(program);
 if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));
 gl.useProgram(program);gl.enable(gl.DEPTH_TEST);
 return renderer(canvas,gl,program);
}
function renderer(canvas,gl,program){
 const tags=new Float32Array(14);
 const loc=name=>gl.getUniformLocation(program,name);
 const [position,normal,bind,faces]=gl?Array.from({length:4},()=>gl.createBuffer()):[];
 function upload(name,buf,array,size){
   const id=gl.getAttribLocation(program,name);
   gl.bindBuffer(gl.ARRAY_BUFFER,buf);gl.bufferData(gl.ARRAY_BUFFER,array,gl.DYNAMIC_DRAW);
   gl.enableVertexAttribArray(id);gl.vertexAttribPointer(id,size,gl.FLOAT,false,0,0);
 }
 // On slow WebGL implementations, shade moving surfaces in the worker.
 // Bake the same bind-space material once per exercise, including the highlights.
 let P,N,F,key,paintKey,paint,fast;
 const cpu=motionSurface();
 const info=gl?.getExtension("WEBGL_debug_renderer_info");
 let slowFrames=info && /swiftshader|llvmpipe|software/i.test(gl.getParameter(info.UNMASKED_RENDERER_WEBGL))?2:0;
 return (mesh,state)=>{
   const {layer,branch=0,angle,w,h,zoom,move}=state;
   if(gl?.isContextLost())throw Error("WebGL2 context lost");
   fast=!gl||(!layer && state.moving && slowFrames>=2);
   const start=performance.now();
   const bench=move===3;
   const id=layer+"-"+branch+"-"+bench;
   if(key!==id){
    key=id;P=new Float32Array((mesh.n+(bench?8:0))*3);N=new Float32Array(P.length);
    const {base,idx}=mesh;
    F=idx;
    if(layer){
      const picked=[];
      for(let i=0;i<idx.length;i+=3){
        const t=base[4*idx[i]+3];
        if(layer===3?t===2||t===3||t===32:layer===2?[2,3,4,14].includes(t):t<=5||t===branch||(!branch&&[17,18,19,20,25].includes(t)))
          picked.push(idx[i],idx[i+1],idx[i+2]);
      }
      F=new Uint32Array(picked);
      for(let i=0;i<mesh.n;i++){
        for(let k=0;k<3;k++)P[i*3+k]=base[i*4+k];
      }
      normals(P,F,N);
    }
    if(gl){
    let attributes=base;
    if(bench){
      attributes=new Float32Array(base.length+32);
      attributes.set(base);
      for(let j=0;j<8;j++)attributes[base.length+4*j+3]=33;
      const box=[0,1,2,1,3,2,4,6,5,5,6,7,0,4,1,1,4,5,2,3,6,3,7,6,0,2,4,2,6,4,1,5,3,3,5,7];
      F=new Uint32Array(idx.length+box.length);
      F.set(idx);F.set(box.map(k=>mesh.n+k),idx.length);
    }
    upload("bindPose",bind,attributes,4);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,faces);gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,F,gl.STATIC_DRAW);
    }
   }
   if(!layer){
     skin(mesh,state,P);
     if(bench){
       let shelf=Infinity,floor=Infinity,front=-Infinity;
       for(let i=0;i<mesh.n;i++){
         const j=i*3;
         floor=Math.min(floor,P[j+1]);
         if(mesh.base[i*4+2]>1.85&&mesh.base[i*4+1]>0&&Math.abs(mesh.base[i*4])>3.75){
           shelf=Math.min(shelf,P[j+1]);front=Math.max(front,P[j+2]);
         }
       }
       for(let k=0;k<8;k++)P.set([k&1?2.65:-2.65,k&2?shelf:floor,front+(k&4?.4:-2)],3*(mesh.n+k));
     }
     normals(P,F,N);
   }
   const a=angle*rad,C=Math.cos(a),S=Math.sin(a);
   let left=Infinity,right=-Infinity,top=-Infinity,bottom=Infinity,ax=0,ay=0,num=0;
   for(let k=0;k<(layer?F.length:P.length/3);k++){
     const i=layer?F[k]:k,j=i*3;
     const w=1-(C*P[j+2]-S*P[j])/55;
     const x=(C*P[j]+S*P[j+2])/w,y=P[j+1]/w;
     if(x<left)left=x;if(x>right)right=x;if(y<bottom)bottom=y;if(y>top)top=y;
     if(layer&&mesh.base[i*4+3]===branch&&P[j]>0){ax+=x;ay+=y;num++}
   }
   const cx=(left+right)/2;
   let height=top-bottom;
   if(move>0&&!layer)height=Math.max(height,[0,17.7,21,14,17.6,17.5,17.4,10,10,9,21,8][move]);
   const span=({1:17,7:18,8:20,9:16,11:14})[move]||0;
   const scale=zoom*Math.min(.92*h/height,.92*w/Math.max(span*Math.abs(S),right-left));
   const cy=move>=7&&move!==10?(top+bottom)/2:bottom+.46*h/scale*zoom;
   let bitmap;
   if(!gl){
     const key=id+":"+move;
     if(paintKey!==key){paint=softwareColors(mesh.base,state,bench);paintKey=key}
   }else if(!fast || paintKey!==move){
     gl.uniformMatrix3fv(loc("view"),false,[C,0,-S,0,1,0,S,0,C]);
     gl.uniform4f(loc("fit"),cx,cy,2*scale/w,2*scale/h);
     gl.uniform1i(loc("selected"),branch);
     tags.fill(0);
     for(const t of state.stable)tags[t]=2;
     for(const t of state.active)tags[t]=1;
     gl.uniform1fv(loc("groups[0]"),tags);
     upload("position",position,P,3);upload("normal",normal,N,3);
     if(fast){
       if(P.length/3>128*128)throw Error("Motion palette capacity exceeded");
       canvas.width=canvas.height=128;
       gl.viewport(0,0,128,128);
       gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
       gl.uniform1i(loc("bake"),1);
       gl.drawArrays(gl.POINTS,0,P.length/3);
       paint=new Uint8Array(128*128*4);
       gl.readPixels(0,0,128,128,gl.RGBA,gl.UNSIGNED_BYTE,paint);
       gl.uniform1i(loc("bake"),0);paintKey=move;
     }else{
       if(canvas.width!==w)canvas.width=w;
       if(canvas.height!==h)canvas.height=h;
       gl.viewport(0,0,w,h);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
       gl.drawElements(gl.TRIANGLES,F.length,gl.UNSIGNED_INT,0);
       bitmap=canvas.transferToImageBitmap?.() ?? canvas;
       if(!layer && state.moving && performance.now()-start>32)slowFrames++;
     }
   }
   if(fast)bitmap=cpu(P,N,F,paint,C,S,cx,cy,scale,w,h);
   let gx=0,contacts=0;
   if(!layer)for(let j=0;j<P.length;j+=3){
     const z=1-(C*P[j+2]-S*P[j])/55;
     if(P[j+1]/z<bottom+.24){gx+=(C*P[j]+S*P[j+2])/z;contacts++}
   }
   const ground=[contacts ? .5+(gx/contacts-cx)*scale/w : .5,.5+(bottom-cy)*scale/h];
   const anchor=num?[.5+(ax/num-cx)*scale/w,.5-(ay/num-cy)*scale/h]:
     branch===9?[.5,.13]:branch===26?[.5,.72]:branch===32?[.5,.5]:null;
   return {ground,anchor,bitmap,fast};
 };
}

// Depth-tested Gouraud preview for software-only contexts. Geometry and fitting
// are shared with the detailed shader, never interpolated between screenshots.
function motionSurface(){
  const plane=typeof document==="undefined"?new OffscreenCanvas(1,1):document.createElement("canvas");
  plane.width=plane.height=1;
  const ctx=plane.getContext("2d");
  let screen,light,pixels,image,depth;
  return (P,N,F,paint,C,S,cx,cy,scale,w,h)=>{
    if(plane.width!==w || plane.height!==h){
      plane.width=w;plane.height=h;
      image=ctx.createImageData(w,h);pixels=image.data;
      depth=new Float32Array(w*h);
    }
    if(!screen || screen.length!==P.length){
      screen=new Float32Array(P.length);light=new Float32Array(P.length);
    }
    depth.fill(-Infinity);pixels.fill(0);
    for(let i=0,k=0;i<P.length;i+=3,k+=4){
      const z=C*P[i+2]-S*P[i],d=1/(1-z/55);
      screen[i]=w*.5+((C*P[i]+S*P[i+2])*d-cx)*scale;
      screen[i+1]=h*.5-(P[i+1]*d-cy)*scale;
      screen[i+2]=z*d;
      const a=N[i],b=N[i+1],c=N[i+2];
      const inv=(C*c-S*a<0?-1:1)/Math.sqrt(a*a+b*b+c*c+1e-14);
      const x=(C*a+S*c)*inv,y=b*inv,f=(C*c-S*a)*inv;
      const soft=Math.max(0,(-.49*x+.637*y+.594*f)*.67+.44);
      const rim=255*(.56*(1-f)**3+.32*Math.max(0,.753*x+.372*y-.54*f));
      let l=Math.max(0,-.275*x+.357*y+.893*f);
      l*=l;l*=l;l*=l;l*=l;
      const gloss=60*l*l;
      light[i]=paint[k]*(.43+.64*soft)+.38*rim+gloss;
      light[i+1]=paint[k+1]*(.51+.57*soft)+.92*rim+gloss;
      light[i+2]=paint[k+2]*(.54+.49*soft)+.91*rim+gloss;
    }
    for(let i=0;i<F.length;i+=3){
      const a=3*F[i],b=3*F[i+1],c=3*F[i+2];
      const ax=screen[a],ay=screen[a+1],bx=screen[b],by=screen[b+1],cx=screen[c],cy=screen[c+1];
      const x0=Math.max(0,Math.ceil(Math.min(ax,bx,cx))),x1=Math.min(w-1,Math.floor(Math.max(ax,bx,cx)));
      const y0=Math.max(0,Math.ceil(Math.min(ay,by,cy))),y1=Math.min(h-1,Math.floor(Math.max(ay,by,cy)));
      if(x1<x0||y1<y0)continue;
      const area=(bx-ax)*(cy-ay)-(by-ay)*(cx-ax);
      if(Math.abs(area)<1e-6)continue;
      const ux=(cy-ay)/area,vx=(ay-by)/area,uy=(ax-cx)/area,vy=(bx-ax)/area;
      for(let y=y0;y<=y1;y++){
        let u=ux*(x0-ax)+uy*(y-ay),v=vx*(x0-ax)+vy*(y-ay);
        for(let x=x0;x<=x1;x++,u+=ux,v+=vx){
          const t=1-u-v;
          if(u<-.00001||v<-.00001||t<-.00001)continue;
          const j=y*w+x,z=t*screen[a+2]+u*screen[b+2]+v*screen[c+2];
          if(z<=depth[j])continue;
          depth[j]=z;
          for(let r=0;r<3;r++)pixels[4*j+r]=t*light[a+r]+u*light[b+r]+v*light[c+r];
          pixels[4*j+3]=255;
        }
      }
    }
    ctx.putImageData(image,0,0);
    return plane.transferToImageBitmap?.() ?? plane;
  };
}
