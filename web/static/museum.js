// Native playback keeps the web UI independent of GPU support and per-frame skinning.
import {regions} from "./anatomy.js?v=20261222_m96";
const reduce = matchMedia("(prefers-reduced-motion: reduce)");
const views = ["Chính diện", "Sau lưng", "Nghiêng", "Cúi 90°"];
const stills = ["front","back","side","bend"];
const angleCues = [
  "Bước 1 · Soi chênh vai (SHD_norm), mào chậu (PHD_norm) & độ nghiêng thân",
  "Bước 2 · Soi 2 xương bả vai, tam giác eo–tay & rãnh sống lưng",
  "Bước 3 · Soi trục tai–vai–hông, đầu nhô trước & độ võng lưng",
  "Bước 4 · Soi độ cong trục lưng khi gập 70°–115° (tránh che khuất 2D)",
];
const buttons = list => list.map((v,i)=>'<button type="button" data-index="'+i+'">'+v+'</button>').join("");
const asset = name => new URL("./assets/atlas_m9/"+name+"?v=20261222_m96",import.meta.url).href;

const coreClips = {
  7: ["01-dead-bug"], 8: ["02-bird-dog"],
  9: ["03a-side-plank", "03b-side-plank"],
  11: ["04-bridge"], 12: ["05-plank", "plank-level"],
  13: ["06-cat-cow"], 14: ["07-pelvic-tilt"], 15: ["08-childs-pose"]
};
function coreAsset(file) {
  return new URL("./assets/training/core60v4/" + file, import.meta.url).href;
}

const rehabClips = {
  1: ["01-arm-abduction"],
  2: ["02-arm-vw"],
  3: ["03-elevated-pushup"],
  4: ["04-leg-abduction"],
  5: ["05-leg-lunge"],
  6: ["06-squat"],
  10: ["10-wall-slide"],
};
function rehabAsset(file) {
  return new URL("./assets/training/rehab60v1/" + file, import.meta.url).href;
}

const gymClips = {
  16: ["01-pushup"],
  17: ["02-goblet-squat"],
  18: ["03-dumbbell-row"],
  19: ["04-overhead-press"],
  20: ["05-dumbbell-rdl"],
  21: ["06-lateral-raise"],
  22: ["07a-dumbbell-lunge", "07b-dumbbell-lunge"],
};
function gymAsset(file) {
  return new URL("./assets/training/gym60v1/" + file, import.meta.url).href;
}

export function mountPlate(host, training = false) {
  host.classList.add("atlas");
  host.dataset.renderer="m96-vp9-webp";
  let labels=training ? ["Góc mẫu","Góc đối diện","Góc chéo"] : views;
  host.innerHTML = `
    <div class="angles" role="group" aria-label="Góc nhìn">${buttons(labels)}</div>
    <div class="specimen" tabindex="0" role="group" aria-label="Dùng phím trái phải để đổi góc nhìn">
      <figure><img class="atlas-poster" alt=""><video hidden muted playsinline loop preload="none" class="atlas-motion"></video></figure>
      <span role="status"></span>
    </div>
    <div class="orbit">
      <button class="play"></button><button class="slow" aria-label="Đổi tốc độ">0.5×</button>
      <button class="turn" aria-expanded="false">${training?"Tua":"Xoay 360°"}</button>
      <button class="reset" aria-label="Đặt lại góc nhìn">↺</button>
    </div>
    <div class="angles adjust" hidden><input type="range" aria-label="${training?"Tiến độ động tác":"Góc xoay"}" max="1000" value="0"><output></output></div>
    <small class="legend"><b class="pace"></b><a target="_blank" rel="noopener" hidden>Écorché · CC BY-SA ↗</a></small>`;
  const $ = s=>host.querySelector(s);
  const stage=$(".specimen"), poster=$("img"), film=$("video"), play=$(".play"), slow=$(".slow");
  const turn=$(".turn"), adjust=$(".adjust"), scrub=$("input"), status=$('[role="status"]');
  const room=document.querySelector("#training"), note=document.querySelector("#atlasNote");
  const credit=$(".legend a");
  credit.href=new URL("./assets/atlas/credits.txt",import.meta.url);
  let move=0, angle=0, visible=false, playing=!reduce.matches, rate=1, at=0, branch="", revision=0;
  const clip=()=>{
    if(!training) return null;
    if(coreClips[move]?.[angle]) return { kind: "core", file: coreClips[move][angle] };
    if(rehabClips[move]?.[angle]) return { kind: "rehab", file: rehabClips[move][angle] };
    if(gymClips[move]?.[angle]) return { kind: "gym", file: gymClips[move][angle] };
    return null;
  };
  const clipUrl=(c,ext)=>c.kind==="core"?coreAsset(c.file+ext):c.kind==="gym"?gymAsset(c.file+ext):rehabAsset(c.file+ext);
  const name=()=>training?"m"+move+"-"+angle:"front";
  const eligible=()=>visible && !document.hidden && !document.body.classList.contains("in-workspace")
    && !host.closest("[hidden]") && (training ? room.open && move && !document.querySelector("dialog[open]:not(#training)") : !document.querySelector("dialog[open]"));
  // Rest and turntable share one native decoder. Never use idle time as yaw.
  let resting = !training && !reduce.matches;
  function controls(){
    play.textContent=playing?"Ⅱ Tạm dừng":training?"▶ Phát":"▶ Xoay";
    play.setAttribute("aria-pressed",playing);
    if (resting) {
      play.textContent="Ⅱ Dừng hình";
      play.setAttribute("aria-pressed","true");
    }
    slow.setAttribute("aria-pressed",rate===.5);
    slow.textContent=rate===.5?"1×":"0.5×";
    turn.setAttribute("aria-expanded",!adjust.hidden);
    $(".angles").querySelectorAll("button").forEach((b,i)=>b.setAttribute("aria-pressed",!branch && i===angle));
    scrub.value=Math.round(at*1000);
    $("output").textContent=Math.round(at*(training?100:360))+(training?"%":"°");
  }
  function unload(){
    revision++;
    film.hidden=true;
    poster.hidden=false;
    if(film.hasAttribute("src")){
      film.pause();
      film.removeAttribute("src");
      film.preload="none";
      film.load();
    }
  }
  function fallback(){
    unload();
    playing=false;resting=false;
    status.textContent="Đang xem ảnh tĩnh. Nhấn phát để thử lại.";
    controls();
  }
  function sync(){
    if(!eligible()) { unload(); return; }
    if(branch) return;
    if(!playing && !resting) {
      if(training && at>0 && !film.hasAttribute("src")) load();
      return;
    }
    if(!film.hasAttribute("src")) load();
    const id=revision;
    film.play().catch(e=>{if(id===revision && e.name!=="AbortError")fallback()});
  }
  function load(){
    status.textContent="";
    // Seeking a paused clip has no play() call to override preload="none".
    // Only the visible angle should fetch a frame, including in reduced motion.
    film.preload="auto";
    const id=++revision;
    film.onloadedmetadata=()=>{
      if(id!==revision)return;
      if(!resting && at>0)film.currentTime=at*film.duration;
      film.playbackRate=rate;
    };
    film.onloadeddata=film.onseeked=()=>{
      if(id!==revision || film.readyState<2 || film.seeking)return;
      film.hidden=false;
      poster.hidden=true;
    };
    film.onerror=()=>{if(id===revision)fallback()};
    const activeClip = clip();
    film.src=activeClip?clipUrl(activeClip,".mp4"):asset((resting?stills[angle]+"-rest":name())+".webm");
    film.load();
  }
  film.ontimeupdate=()=>{
    if(!resting && !film.hidden && film.duration && !film.seeking){
      at=film.currentTime/film.duration;
      if(!adjust.hidden)controls();
    }
  };
  function picture(){
    const key=training?name():branch||stills[angle];
    poster.alt=training?catalog[move][0]+" · "+labels[angle]:branch?$(".pace").textContent:views[angle];
    film.setAttribute("aria-label",training || resting ? poster.alt : "Toàn thân xoay 360°");
    const activeClip = clip();
    poster.src=activeClip?clipUrl(activeClip,".webp"):asset(key+".webp");
    credit.hidden=!branch;
    if(!branch)$(".pace").textContent=training?"Minh họa chuyển động · "+catalog[move][0]:angleCues[angle];
    if(!training)note.textContent="Chọn từng vùng để xem nhóm cơ bám quanh cột sống, vai trò giữ trục và bài tập bảo vệ tương ứng.";
    if (training && move===12) $(".pace").textContent = angle ? "Kê chân trên bục · thân ngang" : "Trên sàn · thân thẳng, nghiêng nhẹ";
    status.textContent="";
    controls();
  }
  function select(i){
    if(training && film.duration && !film.seeking)at=film.currentTime/film.duration;
    unload();
    branch="";
    angle=i;
    if(!training){resting=i!==3 && !reduce.matches;playing=false;at=[0,.5,.25,0][i]}
    adjust.hidden=true;
    picture();
    sync();
  }
  $(".angles").onclick=e=>{if(e.target.matches("button"))select(+e.target.dataset.index)};
  let origin=null;
  stage.onpointerdown=e=>{
    if(!e.isPrimary || e.button!==0)return;
    stage.setPointerCapture(e.pointerId);
    origin=e.clientX;
  };
  stage.onpointercancel=()=>{origin=null};
  stage.onpointerup=e=>{
    if(!e.isPrimary || origin===null)return;
    const dx=e.clientX-origin;
    origin=null;
    if(labels.length>1 && Math.abs(dx)>30)select((angle+(dx<0?1:-1)+labels.length)%labels.length);
  };
  stage.onkeydown=e=>{
    if(labels.length===1 || !["ArrowLeft","ArrowRight"].includes(e.key))return;
    e.preventDefault();
    select((angle+(e.key==="ArrowRight"?1:-1)+labels.length)%labels.length);
  };
  play.onclick=()=>{
    if(resting){resting=false;unload();controls();return}
    playing=!playing;
    if(!playing)film.pause();
    else if(!training){angle=0;branch="";picture()}
    controls();sync();
  };
  slow.onclick=()=>{rate=rate===1?.5:1;film.playbackRate=rate;controls()};
  turn.onclick=()=>{
    if(!training && (resting || branch || angle!==0)){
      resting=false;unload();branch="";angle=0;playing=true;picture();sync();
    }
    adjust.hidden=!adjust.hidden;controls();if(!adjust.hidden)scrub.focus()};
  scrub.oninput=()=>{
    if(resting){resting=false;unload()}
    playing=false;
    film.pause();
    at=Math.min(.999,+scrub.value/1000);
    if(!training){angle=0;branch="";picture()}
    if(!film.hasAttribute("src"))load();
    else if(film.duration) film.currentTime=at*film.duration;
    controls();
  };
  function start(id){
    if(training){
      labels=coreClips[id] ? (id===9 ? ["Bên A","Bên B"] : id===12 ? ["Trên sàn","Kê chân"] : ["Góc mẫu"]) : gymClips[id] ? (id===22 ? ["Bên A","Bên B"] : ["Góc mẫu"]) : rehabClips[id] ? ["Góc mẫu"] : ["Góc mẫu","Góc đối diện","Góc chéo"];
      const bar=$(".angles");
      bar.hidden=labels.length===1;
      bar.innerHTML=buttons(labels);
      bar.setAttribute("aria-label",(id===9||id===22)?"Chọn bên tập":id===12?"Chọn điểm tựa chân":"Góc nhìn");
      stage.setAttribute("aria-label",labels.length===1 ? catalog[id][0] : "Dùng phím trái phải để đổi bên hoặc góc nhìn");
      host.dataset.renderer=coreClips[id]?"core60v4":gymClips[id]?"gym60v1":rehabClips[id]?"rehab60v1":"m96-vp9-webp";
    }
    unload();move=id;angle=0;branch="";at=0;rate=1;
    adjust.hidden=true;playing=training&&!reduce.matches;resting=!training&&!reduce.matches;
    picture();sync();
  }
  $(".reset").onclick=()=>start(move);
  new IntersectionObserver(([entry])=>{visible=entry.isIntersecting;sync()}).observe(stage);
  const observer=new MutationObserver(sync);
  observer.observe(document.body,{attributeFilter:["class"]});
  for(const e of [...document.querySelectorAll("dialog"),host,host.parentElement])
    observer.observe(e,{attributeFilter:["open","hidden"]});
  document.addEventListener("visibilitychange",sync);
  window.addEventListener("pagehide",unload);
  window.addEventListener("pageshow",sync);
  reduce.addEventListener("change",()=>{if(reduce.matches){playing=false;resting=false;unload();controls()}});
  if(!training){
    start(0);
    $(".angles").hidden=true;
    $(".orbit").hidden=true;

    const panel=document.querySelector("#atlasRegions"),branches=document.querySelector("#atlasBranches");
    const link=document.querySelector("#atlasLink"),info=document.querySelector("#atlasInfo");
    panel.innerHTML=buttons(regions.map(r=>r[0]));
    [...panel.children].forEach((b,k)=>{if(regions[k][1]===null)b.dataset.kind="xray"});
    function showRegion(i,preview){
      const [,id,tip,items]=regions[i];
      [...panel.children].forEach((b,k)=>b.setAttribute("aria-pressed",k===i));
      document.querySelectorAll("#academySpine details").forEach(d=>d.open=false);
      branches.innerHTML=buttons(items.map(r=>r[1]));
      function choose(j,show){
        const [tag,name,fibre,cue,view]=items[j];
        [...branches.children].forEach((b,k)=>b.setAttribute("aria-pressed",j===k));
        info.innerHTML=
          "<div class=\"atlas-row\"><span class=\"atlas-kicker\">Chịu tải</span><p><strong>"+fibre+"</strong> · "+cue+"</p></div>"+
          "<div class=\"atlas-row\"><span class=\"atlas-kicker\">Cột sống</span><p>"+tip+"</p></div>";
        if(!show)return;
        unload();playing=false;resting=false;branch="region"+tag;angle=0;at=0;adjust.hidden=true;
        $(".pace").textContent=name+" · "+fibre;
        picture();
      }
      choose(0,preview);
      branches.onclick=e=>{if(e.target.matches("button"))choose(+e.target.dataset.index,true)};
      link.textContent=id===null?"Khám phá 17 đốt sống ↗":"▶ Xem động tác · "+(id?catalog[id][0]:"Thở cơ hoành")+" ↗";
      link.href=id===null?"#spine":"#training/"+(!id?"breath":(id===10||id>=16)?"gym":id>6?"core":"balance")+(id?"/"+id:"");
    }
    panel.onclick=e=>{if(e.target.matches("button"))showRegion(+e.target.dataset.index,true)};
    showRegion(0,true);
  }
  return start;
}

// Educational examples only. These IDs never extend the six server-side exercise IDs.
// Title, prime movers, stabilizers, names, three cues, breathing, common error, principle.
export const catalog = {
  1:["Dang tay",[1],[2,5],"Delta","Cơ thang và cơ lõi","Đứng vững, buông tay|Nâng hai tay sang ngang|Hạ chậm cùng lúc","Thở ra khi nâng, hít vào khi hạ.","Nhún vai, nghiêng người.","So khoảng cách từ tai đến vai để nhận ra bên nhấc sớm."],
  2:["Tay V–W",[1,2],[5],"Delta và cơ thang","Cơ bụng","Đặt hai tay hình W|Duỗi lên hình V trong tầm dễ chịu|Thu khuỷu về W","Thở ra khi vươn, hít vào khi thu.","Ưỡn sườn hoặc rướn cổ.","Theo dõi đường đi của hai khuỷu giúp nhận ra bên đi nhanh hơn."],
  3:["Chống đẩy cao",[3,9,1],[5,6],"Ngực, tay sau và vai","Cơ lõi và mông","Chống hai tay lên mặt tựa chắc|Gập khuỷu, hạ thân theo một trục|Đẩy đều hai tay","Hít vào khi hạ, thở ra khi đẩy.","Võng lưng hoặc lệch vai.","Giữ sườn và chậu cùng di chuyển để thân không võng giữa hai điểm tựa."],
  4:["Dang chân",[6],[5],"Mông nhỡ","Cơ bụng chéo","Đứng cạnh tay vịn chắc|Đưa một chân sang bên|Thu về và đổi chân","Thở ra khi dang, hít vào khi thu.","Nghiêng thân, nhấc hông.","So độ ngang của hai mào chậu khi đổi chân trụ."],
  5:["Chùng chân",[7,6],[5,8],"Đùi trước và mông","Cơ lõi và đùi sau","Đứng hai chân rộng bằng hông|Bước tới, hạ chậu trong tầm kiểm soát|Đạp chân trước trở về rồi đổi bên","Hít vào khi hạ, thở ra khi đứng lên.","Gối đổ vào trong hoặc chậu xoay.","Quan sát gối đi theo hướng bàn chân thay vì cố xuống sâu."],
  6:["Squat",[7,6],[5,8],"Đùi trước và mông","Cơ lõi và đùi sau","Chia đều lực dưới hai bàn chân|Đẩy hông ra sau, gập gối|Đứng lên với lưng ở tư thế tự nhiên","Hít vào khi hạ, thở ra khi đứng.","Nhấc gót, lệch hông hoặc gối khép.","Giữ áp lực hai bàn chân tương đương giúp nhận ra lúc dồn người sang một bên."],
  7:["Dead Bug",[5],[6],"Cơ ngang bụng và cơ chéo","Cơ đa liên và mông","Nằm ngửa, nâng tay và co gối|Duỗi tay và chân đối diện trong tầm ngắn|Thu về, đổi bên","Thở ra khi duỗi, hít vào khi thu.","Võng thắt lưng hoặc nín thở.","Rút ngắn tầm duỗi nếu sườn nhấc lên. Tay chân càng xa thân càng khó giữ trục."],
  8:["Bird-Dog",[6,5],[1,2],"Mông và cơ đa liên","Đai vai và cơ bụng","Chống hai tay và hai gối|Vươn tay và chân đối diện|Thu chậm về giữa rồi đổi bên","Thở ra khi vươn, hít vào khi thu.","Nâng chân quá cao, xoay chậu.","Thử giữ hai mào chậu ngang nhau khi thay đổi điểm tựa."],
  9:["Side Plank chống gối",[5,6],[1],"Cơ chéo bụng, vuông thắt lưng và mông nhỡ","Vai","Nằm nghiêng, gập gối, khuỷu dưới vai|Nâng hông nhẹ trên cẳng tay và gối|Hạ chậm, đổi bên","Thở ra khi nâng, thở đều khi giữ.","Sụp vai, xoay ngực về trước.","Hai bên thân lần lượt chống lại lực kéo nghiêng. Không ép vào tầm gây khó chịu."],
  10:["Trượt tay trên tường",[2],[1,5],"Cơ thang và cơ quanh bả vai","Vai và cơ lõi","Đứng tựa tường, hai khuỷu gập|Trượt hai tay lên vừa tầm|Hạ tay đồng thời","Thở ra khi nâng, hít vào khi hạ.","Rướn cằm hoặc ưỡn lưng.","So độ cao hai khuỷu mà không ép vai vào tường."],
  12:["Plank cẳng tay",[5],[1,6],"Cơ bụng","Vai và mông","Đặt khuỷu tay dưới vai, hai cẳng tay song song|Tựa trên mũi chân, giữ đầu và thân thẳng hàng|Hạ gối để kết thúc","Thở đều khi giữ tư thế.","Võng lưng hoặc nâng hông quá cao.","Giữ lực đều trên hai cẳng tay."],
  11:["Cầu mông",[6,8],[5],"Mông và đùi sau","Cơ lõi","Nằm ngửa, co gối, đặt hai chân vững|Ấn đều bàn chân và nâng hông|Hạ chậu chậm","Thở ra khi nâng, hít vào khi hạ.","Ưỡn thắt lưng hoặc đẩy lệch bên.","So hai bên chậu để giữ chuyển động ở hông thay vì bẻ lưng."],
  13:["Mèo – Bò",[5,2],[6],"Cơ bụng sâu và cơ cạnh sống","Mông và đai vai","Chống hai tay dưới vai, hai gối dưới hông|Thở ra cuộn nhẹ lưng lên (Mèo), thu cằm|Hít vào trả trung lập và mở ngực nhẹ (Bò)","Thở ra khi gù nhẹ, hít vào khi mở ngực.","Ưỡn gắt thắt lưng hoặc rướn cổ.","Biên độ vừa phải theo trục dọc, giúp nhận biết độ linh hoạt từng đoạn cột sống mà không bẻ lưng dưới."],
  14:["Nghiêng chậu nằm ngửa",[5],[6],"Cơ ngang bụng và bụng dưới","Cơ mông","Nằm ngửa co gối, bàn chân và lòng bàn tay chạm thảm|Thở ra nhẹ nhàng áp vùng thắt lưng sát thảm|Giữ ngắn rồi thả lỏng về trung lập","Thở ra khi ép nhẹ thắt lưng, hít vào khi thả.","Nín thở hoặc nhấc bổng hông lên như cầu mông.","Chuyển động nhỏ giúp kích hoạt cơ lõi sâu bảo vệ thắt lưng trước khi vào bài nâng tay chân."],
  15:["Tư thế Em bé giãn lưng",[2,5],[6],"Cơ cạnh sống và cơ xô","Hơi thở cơ hoành","Quỳ hạ hông sát gót, mở gối vừa phải|Vươn dài hai tay về trước, hạ trán gần thảm|Thở chậm để lồng ngực sau nở đều","Hít vào sâu mở lồng ngực sau, thở ra thả lỏng vai.","Gồng cổ hoặc ép gối quá sâu khi thấy đau.","Động tác giải áp nhẹ nhàng giúp thư giãn nhóm cơ cạnh sống sau buổi tập cơ lõi."],
  16:["Hít đất tiêu chuẩn",[3,9,1],[5,6],"Ngực lớn, tay sau và vai trước","Cơ lõi và mông","Chống hai tay rộng hơn vai một chút, thân thẳng một trục|Gập khuỷu mở ~45° hạ ngực gần sàn|Đẩy đều hai tay lên, giữ bụng siết chắc","Hít vào khi hạ, thở ra khi đẩy.","Võng thắt lưng hoặc bè khuỷu ngang 90°.","Xây lực đẩy cân đối mặt trước thân trên đồng thời rèn cơ lõi chống võng lưng dưới."],
  17:["Squat ôm tạ đơn",[7,6],[2,5,8],"Đùi trước và mông","Lưng trên và cơ lõi (tạ đơn minh họa 5 kg)","Ôm dọc 1 tạ đơn nhẹ (2–5 kg) sát trước xương ức|Đẩy hông ra sau, hạ gối theo hướng mũi chân, lưng thẳng|Đạp đều hai bàn chân đứng dậy, ngực luôn mở","Hít vào khi hạ, thở ra khi đứng lên.","Gập lưng dưới, nhấc gót hoặc chụm gối vào trong.","Khối tạ trước ngực giúp giữ cột sống thẳng tự nhiên và giảm tải nén dọc so với gánh tạ sau vai."],
  18:["Chèo tạ đơn hai tay",[2,1],[5,6],"Cơ xô, cơ trám và cầu vai giữa","Cơ dựng sống và hông (tạ đơn minh họa 2×5 kg)","Gập bản lề hông khoảng 35–40°, lưng phẳng trung lập, gối mềm|Kéo hai tạ đơn (2–5 kg) sát sườn về phía túi quần|Hạ chậm có kiểm soát, giữ cổ thẳng hàng lưng","Thở ra khi kéo, hít vào khi hạ.","Cong lưng dưới, giật thân người hoặc rụt vai về tai.","Khỏe nhóm cơ kéo phía sau là trụ cột giữ hai vai mở cân đối và chống gù lưng ngồi lâu."],
  19:["Đẩy vai tạ đơn cân bằng",[1,9],[5,2],"Cơ delta trước/giữa và tay sau","Cơ lõi chống ưỡn lưng (tạ đơn minh họa 2×5 kg)","Cầm hai tạ đơn (2–5 kg) ngang vai trong mặt phẳng bả vai|Siết bụng giữ sườn gọn, đẩy đều hai tạ lên trên đầu|Hạ chậm về vị trí ban đầu không ưỡn thắt lưng","Thở ra khi đẩy lên, hít vào khi hạ.","Ưỡn thắt lưng để lấy đà hoặc đẩy lệch một bên vai.","Tải nhẹ hai tay độc lập giúp nhận ra bên vai yếu hơn và bảo vệ khớp vai trong mặt phẳng an toàn."],
  20:["Romanian Deadlift tạ đơn",[6,8],[2,5],"Mông lớn và đùi sau","Cơ cạnh sống (tạ đơn minh họa 2×5 kg)","Đứng vững hai chân rộng bằng hông, giữ hai tạ nhẹ (2–5 kg) sát đùi|Đẩy hông ra sau giữ lưng phẳng, tạ trượt dọc xuống giữa ống chân|Siết mông kéo hông về thẳng đứng","Hít vào khi gập hông xuống, thở ra khi đứng lên.","Cong tròn thắt lưng hoặc để tạ rời xa cẳng chân.","Rèn bản lề hông chuẩn để nâng vật hằng ngày bằng chuỗi cơ sau thay vì đè lực vào đĩa đệm lưng dưới."],
  21:["Nâng tạ ngang vai",[1],[5,2],"Cơ delta giữa","Đai vai và cơ lõi (tạ đơn minh họa 2×5 kg)","Đứng thẳng, vai thả lỏng, khuỷu hơi mềm, cầm tạ nhẹ (2–5 kg)|Nâng đều hai tay chếch trước nhẹ lên ngang tầm vai|Hạ chậm có kiểm soát, không buông rơi tạ","Thở ra khi nâng, hít vào khi hạ.","Nhún cầu vai trên hoặc đung đưa thân người.","Tăng sức bền đai vai hai bên đồng đều, hỗ trợ ổn định tư thế đứng thẳng tự nhiên."],
  22:["Chùng chân cầm tạ đơn",[7,6],[5,8],"Đùi trước và mông nhỡ","Cơ lõi và ổn định khung chậu (tạ đơn minh họa 2×5 kg)","Đứng so le hai chân, hai tay thả thẳng cầm tạ nhẹ (2–5 kg)|Hạ hông thẳng đứng đến khi hai gối gần vuông góc|Đạp đều bàn chân trước đứng lên rồi đổi bên","Hít vào khi hạ, thở ra khi đứng lên.","Gối trước đổ vào trong, thân gập chúi về trước hoặc lệch chậu.","Bài đơn chân nhẹ giúp phát hiện chênh lệch lực giữa hai bên và củng cố cơ mông nhỡ bảo vệ cột sống thắt lưng."]
};
export function describe(id, group) {
  const [,,,main,stabilizer,steps,breath,error,why]=catalog[id];
  const pane=document.querySelector("#trainingCues");
  pane.innerHTML=`<div class="key"><span>Chủ vận · ${main}</span><span>Ổn định · ${stabilizer}</span></div>
    <ol>${steps.split("|").map(s=>"<li>"+s+"</li>").join("")}</ol>
    <p>${breath} <b>Tránh</b> · ${error}</p>
    <p>${why} ${group==="gym"?"Khởi đầu bằng bên yếu hơn, giữ biên độ hai bên giống nhau, dừng ngay khi vai/hông lệch rõ hoặc đau.":"So hai bên 1:1 trong tầm dễ chịu, không cố ép đối xứng."}</p>`;
}
