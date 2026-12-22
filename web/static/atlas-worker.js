import {loadFigure, surface} from "./figure.js?v=20261220_m6";
const meshes=[];
let canvas,draw;
self.onmessage=async ({data})=>{
  try{
    const level=Number(data.layer!==0);
    const mesh=await (meshes[level]??=loadFigure(level));
    if(!canvas){canvas=new OffscreenCanvas(data.w,data.h);draw=surface(canvas)}

    const images=[],ground=[],start=performance.now();
    let anchor,fast;
    for(let i=0;i<(data.pair?2:1);i++){
      const view=draw(mesh,{...data,bad:i===1});
      anchor=view.anchor;ground.push(view.ground);
      fast=view.fast;images.push(view.bitmap);
    }
    self.postMessage({images,ground,anchor,fast,ms:performance.now()-start,revision:data.revision},images);
  }catch(e){self.postMessage({error:String(e)})}
};
