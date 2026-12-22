/**
 * Procedural 3D Interactive Spine Atlas & 68-Landmark (AASCE T1-L5) Visualizer.
 * Zero external dependencies — works identically on FastAPI and static GitHub Pages.
 */

const _VERTEBRA_SPECS = [
  // Cervical C1-C7 (outside 68-landmark T1-L5 Cobb scope)
  ["C1", "Đốt đội (Atlas)", "cervical", "Cổ · C1", "Cung xương hình nhẫn không có thân đốt, đỡ trực tiếp nền sọ.", "Đảm nhiệm ~50% biên độ gật đầu (gập – duỗi cổ) tại khớp chẩm–đội.", "Giữ cằm thu nhẹ về trục cổ, tránh ngửa cổ đột ngột khi ngồi máy tính.", "Cân bằng trọng tâm đầu trên trục cổ"],
  ["C2", "Đốt trục (Axis)", "cervical", "Cổ · C2", "Có mỏm nha hướng lên làm trục xoay tự nhiên cho đốt đội C1.", "Thực hiện ~50% chuyển động xoay đầu sang trái – phải của vùng cổ.", "Xoay đầu chậm rãi trong tầm thoải mái, tránh bẻ khớp cổ.", "Giải phóng căng cơ gáy nông và sâu"],
  ["C3", "Đốt sống cổ C3", "cervical", "Cổ · C3", "Thân đốt nhỏ hình bầu dục, mỏm gai chẻ đôi giữ dây chằng gáy.", "Gập, duỗi và nghiêng bên phối hợp tạo đường ưỡn cổ sinh lý.", "Đặt màn hình ngang tầm mắt để giảm lực cúi cổ về trước.", "Giữ trục tai – vai thẳng hàng"],
  ["C4", "Đốt sống cổ C4", "cervical", "Cổ · C4", "Đoạn chuyển tiếp giữa cổ trên linh hoạt và cổ dưới chịu tải.", "Cho phép nghiêng bên và xoay đều trong mặt phẳng trán – ngang.", "Thả lỏng hai vai khi hít sâu, tránh rụt vai lên tai.", "Thư giãn cơ thang trên và cơ nâng vai"],
  ["C5", "Đốt sống cổ C5", "cervical", "Cổ · C5", "Đỉnh đường cong ưỡn cổ tự nhiên khi nhìn từ mặt nghiêng 90°.", "Biên độ gập – duỗi lớn, dễ chịu lực đòn bẩy khi cúi xem điện thoại.", "Nâng điện thoại gần tầm mắt thay vì gập cổ kéo dài.", "Củng cố cơ gập cổ sâu"],
  ["C6", "Đốt sống cổ C6", "cervical", "Cổ · C6", "Thân đốt dày hơn vùng cổ giữa, chuyển lực xuống khung ngực.", "Gập – duỗi phối hợp cùng đai vai khi vươn tay lên cao.", "Kiểm tra vai cân bằng ở Bước 1–2 trước khi tập mở vai.", "Phối hợp nâng tay chữ V – hạ chữ W"],
  ["C7", "Đốt lồi cổ C7", "cervical", "Cổ · C7", "Mỏm gai sau nhô rõ nhất vùng đáy cổ, là mốc giải phẫu bề mặt.", "Chuyển tiếp giữa vùng cổ di động cao và khung ngực T1 cố định bởi sườn 1.", "Dùng làm mốc trực quan cân bằng đường cổ – vai khi đứng thẳng.", "Ổn định khớp bản lề cổ – ngực"],
  // Thoracic T1-T12 (landmarks #1..#48)
  ["T1", "Đốt sống ngực T1", "thoracic", "Ngực · T1", "Gắn đôi xương sườn số 1 tạo cửa trên lồng ngực và nền tựa đai vai.", "Biên độ gập hạn chế nhờ lồng ngực, xoay nhẹ quanh trục thân.", "Quan sát độ cân bằng mỏm vai; độ cong ngực cao liên quan vùng T1–T5 (PT).", "Tăng nhận thức mở ngực trên nhẹ nhàng"],
  ["T2", "Đốt sống ngực T2", "thoracic", "Ngực · T2", "Thân đốt hình tim đặc trưng vùng ngực trên, tiếp khớp 2 cặp sườn kề.", "Độ xoay và nghiêng bên vừa phải, ổn định đường vai phía sau.", "Tránh đeo balo nặng một bên vai gây kéo lệch phức hợp PT trên.", "Dang tay ngang giữ trục thân cân"],
  ["T3", "Đốt sống ngực T3", "thoracic", "Ngực · T3", "Nằm ngang mức gai vai, là tầng đầu chịu áp lực gù ngồi học lâu.", "Phối hợp nâng sườn trên khi hít vào sâu bằng cơ hoành.", "Không ngồi khom lưng liên tục; đứng dậy xoay nhẹ vai sau mỗi 45 phút.", "Giữ bả vai trượt êm quanh lồng ngực"],
  ["T4", "Đốt sống ngực T4", "thoracic", "Ngực · T4", "Tầng chuyển giao thường gặp làm đốt giới hạn trên (UTV) của đường cong ngực.", "Giảm gập bên nhờ vòng sườn kín nối trực tiếp ra xương ức.", "Trong Tab 2, T1–T12 định hình phần lớn độ cong ngực trên và ngực chính.", "Thở cơ hoành 360° giãn sườn lưng"],
  ["T5", "Đốt sống ngực T5", "thoracic", "Ngực · T5", "Thân đốt chịu uốn dọc trung bình, ống sống hẹp gọn theo cấu trúc ngực.", "Xoay thân nhẹ trong lồng ngực; không nên vặn xoắn mạnh khi cột sống nghi ngờ vẹo.", "Tuyệt đối tránh tư thế Yoga vặn xoắn sâu tự phát nếu chưa có chỉ định.", "Kích hoạt cơ lưng giữa chữ W"],
  ["T6", "Đốt sống ngực T6", "thoracic", "Ngực · T6", "Gần đỉnh gù sinh lý vùng ngực giữa, mỏm gai chúc dốc xuống dưới.", "Di động xoay thân chiếm ưu thế hơn gập duỗi tại vùng ngực giữa.", "Nhận biết gồ lồng ngực một bên khi cúi 90° (quan sát sàng lọc Tab 1 Bước 4).", "Cân bằng hơi thở hai lá phổi"],
  ["T7", "Đốt sống ngực T7", "thoracic", "Ngực · T7", "Điểm đỉnh thường gặp của đường cong ngực chính (Main Thoracic Apex).", "Khi vẹo ngực tiến triển, đốt đỉnh xoay trục kéo khung sườn tạo bên lồi.", "Đây là vị trí nhạy cảm trên ảnh X-quang AASCE; kiểm tra bởi bác sĩ nếu nghi lệch.", "Giữ trục cột sống ổn định khi tập tay"],
  ["T8", "Đốt sống ngực T8", "thoracic", "Ngực · T8", "Nằm ngay vùng lồng ngực giữa, tiếp khớp sụn sườn giả tạo vòm nâng thở.", "Nở sang ngang khi cơ hoành hạ xuống ở pha hít vào 4 giây.", "Đặt hai tay áp nhẹ lên sườn dưới để cảm nhận mở đều hai bên.", "Đồng bộ nhịp thở 4–2–6"],
  ["T9", "Đốt sống ngực T9", "thoracic", "Ngực · T9", "Tầng cuối của nhóm đốt sống ngực giữa trước khi mở sang sườn tự do.", "Chuyển tải mô-men giữa lồng ngực trên và đoạn bản lề ngực–thắt lưng.", "Quan sát khe eo hai bên khi đứng quay lưng (Tab 1 Bước 2).", "Giữ thân trung tính khi dang chân bên"],
  ["T10", "Đốt sống ngực T10", "thoracic", "Ngực · T10", "Đoạn chuyển tiếp sườn cuối nối sụn chung, chịu tải xoay khi đi bộ tự nhiên.", "Độ linh hoạt xoay thân tăng nhẹ khi xuống các tầng ngực dưới.", "Bước đi thả lỏng hai tay tự nhiên trong Tab 1 Bước 5 để đánh giá nhịp dáng đi.", "Điều hòa chuyển động chéo vai – hông"],
  ["T11", "Đốt sống ngực T11", "thoracic", "Ngực · T11", "Gắn sườn cụt số 11 không nối xương ức, tạo vùng bản lề ngực–thắt lưng.", "Thường nằm gần đốt giới hạn dưới (LTV) của vẹo ngực hoặc đầu vẹo TL.", "Duy trì gồng nhẹ cơ lõi bảo vệ vùng bản lề khi chống đẩy nghiêng tường.", "Chống đẩy trên mặt tựa cao vững lõi"],
  ["T12", "Đốt sống ngực T12", "thoracic", "Ngực · T12", "Đốt bản lề ngực–thắt lưng: mặt khớp trên kiểu ngực, mặt khớp dưới kiểu thắt lưng.", "Cho phép gập – duỗi tăng mạnh đột ngột trong khi hạn chế xoay quá mức.", "Kiểm tra đường lưng từ T12 xuống L5 khi cúi nghiêng 90° tránh gù gập một điểm.", "Gập hông chuẩn thay vì bẻ cong thắt lưng"],
  // Lumbar L1-L5 (landmarks #49..#68)
  ["L1", "Đốt sống thắt lưng L1", "lumbar", "Thắt lưng · L1", "Khởi đầu đoạn thắt lưng không có xương sườn, thân đốt rộng theo chiều ngang.", "Bắt đầu đường cong ưỡn thắt lưng (lordosis) chịu tải trọng phần thân trên.", "Giữ cơ bụng chéo ôm nhẹ khung sườn, tránh ưỡn võng lưng quá mức.", "Ổn định thắt lưng khi Squat / Lunge"],
  ["L2", "Đốt sống thắt lưng L2", "lumbar", "Thắt lưng · L2", "Thân đốt lớn hình thận và mỏm ngang chắc làm điểm bám cơ thắt lưng–chậu.", "Gập – duỗi theo mặt phẳng đứng dọc rất tốt nhưng rất ít xoay trục.", "Chú ý cân đối hai chân và đường khung chậu ngang (PHD_norm).", "Tập chùng chân kiểm soát trục gối"],
  ["L3", "Đốt sống thắt lưng L3", "lumbar", "Thắt lưng · L3", "Trung tâm đường ưỡn thắt lưng, thường là đỉnh của đường cong thắt lưng (TL).", "Phân bổ lực nén trục dọc từ toàn bộ thân trên xuống cột sống dưới.", "Đoạn L1–L5 khép lại bộ 68 mốc trên X-quang toàn trục để tính góc TL.", "Squat kiểm soát đều hai bên chậu"],
  ["L4", "Đốt sống thắt lưng L4", "lumbar", "Thắt lưng · L4", "Nằm ngang đường nối hai mào chậu, đốt trụ vững nâng đỡ tải trọng ngồi.", "Đĩa đệm L4–L5 có biên độ gập trước lớn và chịu nén cao khi ngồi gù lưng.", "Đứng thẳng hoặc tựa lưng đúng điểm tì để giảm tải tĩnh lên L4.", "Kiểm soát độ sâu an toàn khi gập hông"],
  ["L5", "Đốt sống thắt lưng L5", "lumbar", "Thắt lưng · L5", "Đốt di động to và nêm nhất (mốc #65–68), tựa trực tiếp lên nền xương cùng S1.", "Góc bản lề thắt lưng–cùng chịu lực cắt cao nhất của toàn cột sống.", "Bảo vệ vững cột sống dưới bằng hơi thở bụng 360° trước khi nâng vật.", "Khép lại chuỗi 17 đốt (68 mốc AASCE)"],
  // Sacral S1-S5
  ["S1-S5", "Khối xương cùng (S1–S5)", "sacral", "Cùng–Cụt · S1–S5", "Năm đốt sống hợp nhất thành khối xương tam giác nối vào hai cánh chậu.", "Không gập rời từng đốt; truyền toàn bộ trọng lực thân thể xuống khung chậu và chân.", "Nằm ngoài phạm vi 68 mốc T1–L5; độ nghiêng khối cùng phản ánh qua cân bằng hông.", "Chân trụ vững làm nền cho toàn trục lưng"],
];

export const SPINE_VERTEBRAE = _VERTEBRA_SPECS.map((row, idx) => {
  const [id, name, regionKey, regionLabel, structure, motion, postureTip, exerciseFocus] = row;
  const isThoracolumbar = idx >= 7 && idx <= 23; // T1 (idx 7) .. L5 (idx 23) => 17 vertebrae
  const tlIndex = isThoracolumbar ? idx - 7 : -1;
  const landmarkStart = isThoracolumbar ? tlIndex * 4 + 1 : null;
  const landmarkEnd = isThoracolumbar ? tlIndex * 4 + 4 : null;
  const yNorm = -0.88 + (idx / (_VERTEBRA_SPECS.length - 1)) * 1.76;
  // Anatomical sagittal curve: cervical lordosis (+z), thoracic kyphosis (-z), lumbar lordosis (+z)
  let sagittalZ = 0;
  if (idx <= 6) {
    sagittalZ = 0.085 * Math.sin(((idx + 0.5) / 7) * Math.PI);
  } else if (idx <= 18) {
    sagittalZ = -0.145 * Math.sin(((idx - 6.5) / 12) * Math.PI);
  } else if (idx <= 23) {
    sagittalZ = 0.115 * Math.sin(((idx - 18.5) / 5) * Math.PI);
  } else {
    sagittalZ = -0.095;
  }
  const widthScale = idx <= 6 ? 0.58 + idx * 0.025
    : idx <= 18 ? 0.74 + (idx - 7) * 0.025
    : idx <= 23 ? 1.04 + (idx - 19) * 0.045
    : 1.38;
  const heightScale = idx <= 6 ? 0.62
    : idx <= 18 ? 0.78 + (idx - 7) * 0.018
    : idx <= 23 ? 1.04
    : 1.65;

  return {
    index: idx,
    id,
    name,
    regionKey,
    regionLabel,
    structure,
    motion,
    postureTip,
    exerciseFocus,
    isThoracolumbar,
    tlIndex,
    landmarkRange: isThoracolumbar ? [landmarkStart, landmarkEnd] : null,
    cobbScope: !isThoracolumbar
      ? "Ngoài dải 68 mốc T1–L5"
      : idx <= 12
        ? "Đoạn Ngực trên / Ngực chính (PT / MT)"
        : idx <= 18
          ? "Đoạn Ngực chính / Bản lề (MT / TL)"
          : "Đoạn Thắt lưng (TL / L)",
    yNorm,
    sagittalZ,
    widthScale,
    heightScale,
  };
});

const { sin, cos, PI } = Math;
const rad = PI / 180;
const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
const sub = (a,b) => a.map((x,i) => x-b[i]);
const unit = v => { const d = Math.hypot(...v) || 1; return v.map(x => x/d); };
const cross = ([x,y,z],[a,b,c]) => [y*c-z*b,z*a-x*c,x*b-y*a];
const corners = ["TL","TR","BL","BR"];
const levels = SPINE_VERTEBRAE.map(v => .96 * v.heightScale + .12);
const centers = levels.map((h,i) => levels.slice(0,i).reduce((a,b) => a+b,0) + h/2);
const height = centers[24]+4.25;
const point = (i, angle) => {
  // Smooth coronal bend between T4 and T10. The endplate tangents differ by angle.
  const y = centers[i], a = centers[10], b = centers[16], d = b-a;
  const t = clamp((y-a)/d,0,1), slope = Math.tan(angle*rad/2);
  const x = slope * (d*t*(1-t) - 4*Math.tanh(Math.max(0,a-y,y-b)/4));
  const z = SPINE_VERTEBRAE[i].sagittalZ*8;
  return [x,z,Math.atan(slope*(2*t-1)/Math.cosh(Math.max(0,a-y,y-b)/4)**2)];
};

// Generate closed rings and smooth normals once per shape change. Units are illustrative.
function sculpt(angle) {
  const vertices=[], faces=[], anchors=[];
  let i, transform;
  function surface(n, m, sample, material=0) {
    const base=vertices.length/8;
    for (let j=0;j<=m;j++) {
      for (let k=0;k<n;k++) {
        const u=k*2*PI/n, v=j/m, e=.0001;
        const at=(s,t) => transform(...sample(s,clamp(t,0,1)));
        const a=at(u,v);
        const normal=unit(cross(sub(at(u,v+e),at(u,v-e)),sub(at(u+e,v),at(u-e,v))));
        vertices.push(...a,...normal,material,i);
        if (j) {
          const p=base+j*n+k, q=base+j*n+(k+1)%n;
          faces.push(p-n,q-n,p,p,q-n,q);
        }
      }
    }
  }
  function tube(path, radius, material=0, steps=9, sides=10) {
    const rings=[];
    for(let j=0;j<=steps;j++){
      const t=j/steps, c=path(t);
      const tangent=unit(sub(path(t+.001),path(t-.001)));
      const a=unit(cross(tangent,Math.abs(tangent[1])>.92?[0,0,1]:[0,1,0]));
      const b=cross(a,tangent), [ra,rb]=radius(t);
      rings.push([c,a.map(x=>x*ra),b.map(x=>x*rb)]);
    }
    surface(sides,steps,(u,v)=>{
      const j=Math.min(steps-1,Math.floor(v*steps)), f=v*steps-j;
      const ring=([c,a,b],k)=>c[k]+a[k]*cos(u)+b[k]*sin(u);
      return [0,1,2].map(k=>ring(rings[j],k)*(1-f)+ring(rings[j+1],k)*f);
    },material);
  }
  function knob(x,y,z,w,h,d,mat=0) {
    surface(12,8,(u,v)=>{
      const a=(v-.5)*3.135;
      return [x+w*cos(u)*cos(a),y+h*sin(a),z+d*sin(u)*cos(a)];
    },mat);
  }
  for (const v of SPINE_VERTEBRAE) {
    i=v.index;
    const [x,z,tilt]=point(i,angle), y=centers[i];
    const neck=i<7, chest=i>=7 && i<19, lumbar=i>=19;
    const w=1.11*v.widthScale, h=levels[i]*(neck ? .406 : .389), d=w*.78;
    transform=(a,b,c)=>[x+a*cos(tilt)-b*sin(tilt),y+b*cos(tilt)+a*sin(tilt),z+c];
    anchors.push({center:transform(0,0,0),pins:corners.map((_,k)=>
      transform((k%2?1:-1)*w*.96,(k<2?-1:1)*h,.17*d))});
    if(i===24) {
      // Fused sacral plate, alae, paired foramina and tapering coccyx.
      const width=t=>.26+1.68*(1-t)**1.18+.35*sin(PI*t*2)*Math.exp(-3*t);
      const depth=t=>-1.38*sin(t*2.05);
      surface(48,36,(u,t)=>{
        const a=width(t)*cos(u), b=t*3.45-.71;
        const r=.18+.48*(1-t)+.028*cos(t*PI*10);
        return [a,b,depth(t)+r*sin(u)];
      });
      knob(0,-.64,0,1.88,.22,.65);
      for(const sign of [-1,1]){
        knob(sign*1.51,-.21,-.19,.58,.64,.52);
        for(let j=0;j<4;j++){
          const t=.21+j*.184, a=sign*width(t)*.49, b=t*3.45-.71;
          for(const face of [-1,1]){
            const c=depth(t)+face*(.18+.48*(1-t))*.87;
            knob(a,b,c,.173-j*.018,.135,.074,3);
          }
        }
      }
      for(let j=0;j<4;j++) knob(0,2.78+j*.265,-1.22+.11*j,.29-.057*j,.195,.18-j*.025);
      continue;
    }
    if(i===0){
      surface(32,12,(u,t)=>[(1+.17*cos(t*2*PI))*cos(u),.18*sin(t*2*PI),-.43+.92*sin(u)]);
    } else {
      if(i===1) knob(0,-.51,0,.24,.54,.25);
      const profile=[[.015,-.94],[.73,-.96],[.96,-1],[1.014,-.91],[1,-.78],
        [.952,-.64],[.916,-.32],[.905,0],[.924,.4],[.964,.72],[1.02,.87],[.99,.99],[.82,1],[.015,.94]];
      surface(36,profile.length-1,(u,t)=>{
        const q=t*(profile.length-1), j=Math.min(profile.length-2,Math.floor(q)), f=q-j;
        const [r,b]=profile[j].map((v,k)=>v+(profile[j+1][k]-v)*f);
        const kidney=sin(u)<0 ? .23*cos(u*2)**2:0;
        const ridge=.018*cos(u*8+i)*sin(PI*t)+.011*sin(u*5+6*t);
        return [w*(r+ridge)*cos(u)*(1+.03*sin(3*u)),h*b*(1+.047*cos(4*u)),
          d*(r+ridge)*(sin(u)+kidney)];
      });
      // Annular lamellae bridge adjacent endplates, following the sagittal offset.
      const [nx,nz,nt]=point(i+1,angle);
      const gap=centers[i+1]-y-h-(i===23 ? .73 : levels[i+1]*.39);
      const growth=SPINE_VERTEBRAE[i+1].widthScale/v.widthScale;
      surface(32,10,(u,t)=>{
        const r=(.94+.034*sin(PI*t)+.017*cos(6*PI*t))*(1+(growth-1)*t);
        return [w*r*cos(u)+(nx-x)*t*.22,h-.06+t*(gap+.12)+(nt-tilt)*w*cos(u)*t,
          d*r*sin(u)+(nz-z)*t];
      },1);
    }
    for(const side of [-1,1]){
      // Pedicles and posterior arch surround an open spinal canal.
      tube(t=>[side*w*(.58+.31*sin(PI*t)-.54*t*t),-.03-.11*sin(PI*t),-d*.32-t*1.38],
        t=>[.15+.09*sin(PI*t),.17+.08*cos(2*PI*t)]);
      knob(side*w*.81,-.23,-d-.47,.235,.32,.23);
      knob(side*w*.74,.27,-d-.39,.21,.28,.22);
      const reach=w+(neck ? .51:chest ? .91:1.05);
      tube(t=>[side*(w*.66+(reach-w*.66)*t),-.22*t+.13*sin(PI*t),-d-.15-.41*t],
        t=>{const r=(.21-.085*sin(PI*t))*(t===1 ? .22:1);return [r,r*.91];});
      knob(side*reach,-.21,-d-.56,.16,.15,.16);
      if(chest && i<=16){
        const span=3.25+2.28*sin((i-7)*.245);
        tube(t=>[side*(w*.87+(span-w*.87)*sin(t*2.01)),.02-.28*sin(t*PI)+2.28*t*t,
          -d*.5-1.44*sin(PI*t)+3.55*t**3],t=>[.087*(1-.74*t),.125*(1-.65*t)],2,24,8);
      }
    }
    const length=neck ? .68:chest?1.56:1.24;
    const drop=neck ? .17:chest ? .58+.69*sin((i-7)*PI/11):.36;
    tube(t=>[0,drop*Math.max(0,t)**1.38,-d*.32-1.23-length*t],
      t=>[lumbar ? .215:.205-.15*t,lumbar ? .28+.11*t:.24-.165*t]);
    if(lumbar) knob(0,drop,-d*.32-1.23-length,.2,.37,.15);
  }
  return {vertices:new Float32Array(vertices),faces:new Uint32Array(faces),anchors};
}


// Orthographic CPU rasterizer. Interpolate lit vertices with a per-pixel depth test
// so even a browser without WebGL can rotate the overlapping arches and ribs.
function paint(ctx, mesh, project, yaw, pitch, selected) {
  const {width:W,height:H}=ctx.canvas;
  const {vertices:v,faces}=mesh;
  if(mesh.frame?.width!==W || mesh.frame?.height!==H){
    mesh.frame=ctx.createImageData(W,H);
    mesh.depth=new Float32Array(W*H);
  }
  const frame=mesh.frame, rgba=frame.data;
  rgba.fill(0);
  const depth=mesh.depth.fill(-Infinity);
  const p=mesh.projected ??= new Float32Array(v.length);
  const cy=cos(yaw), sy=sin(yaw), cp=cos(pitch), sp=sin(pitch);
  for(let j=0;j<v.length;j+=8){
    const [x,y,z]=project(v[j],v[j+1],v[j+2]);
    p[j]=x; p[j+1]=y; p[j+2]=z;
    const nx=v[j+3]*cy+v[j+5]*sy, nz=v[j+5]*cy-v[j+3]*sy;
    const ny=v[j+4]*cp-nz*sp, front=nz*cp+v[j+4]*sp;
    const mat=v[j+6], focus=v[j+7]===selected;
    const key=(-.53*nx-.67*ny+.52*front)*Math.sign(front);
    const rim=(1-Math.abs(front))**3;
    const ao=.87+.13*clamp((v[j+2]+2)/2,0,1);
    const light=clamp((.23+.75*Math.max(0,key)+.24*rim+.12*Math.abs(front))*ao,0,1);
    // Ivory cortex (#f0ece4, #cfc9be, #6f6c67), cool fill and grazing light.
    const l=(light<.62?53+light*246:206+(light-.62)*110)
      + 4*sin(17*v[j]+12*v[j+1])*cos(20*v[j+2]);
    const tint=mat===0 && focus ? .41 : 0;
    p[j+3]=mat===3?41:mat===1?l*.47:l*(1-.65*tint);
    p[j+4]=mat===3?43:mat===1?l*.63:l*.974+rim*6+34*tint;
    p[j+5]=mat===3?47:mat===1?l*.71:l*.922+rim*19+51*tint;
    p[j+6]=mat===2?clamp(105+z*16-12*Math.abs(v[j]),9,120):mat===1?207:255;
  }
  for(let f=0;f<faces.length;f+=3){
    const a=faces[f]*8,b=faces[f+1]*8,c=faces[f+2]*8;
    const x=p[a],y=p[a+1],u=p[b]-x,vb=p[b+1]-y,s=p[c]-x,t=p[c+1]-y;
    const det=u*t-s*vb;
    if(Math.abs(det)<.0001) continue;
    const left=Math.max(0,Math.ceil(x+Math.min(0,u,s)));
    const right=Math.min(W-1,Math.floor(x+Math.max(0,u,s)));
    const top=Math.max(0,Math.ceil(y+Math.min(0,vb,t)));
    const bottom=Math.min(H-1,Math.floor(y+Math.max(0,vb,t)));
    for(let row=top;row<=bottom;row++) for(let col=left;col<=right;col++){
      const m=((col-x)*t-(row-y)*s)/det,n=((row-y)*u-(col-x)*vb)/det,r=1-m-n;
      if(Math.min(m,n,r)<-1e-5) continue;
      const k=row*W+col, z=p[a+2]*r+p[b+2]*m+p[c+2]*n;
      if(depth[k]>=z) continue;
      depth[k]=z;
      for(let channel=0;channel<4;channel++){
        const d=channel+3;
        rgba[4*k+channel]=p[a+d]*r+p[b+d]*m+p[c+d]*n;
      }
    }
  }
  ctx.putImageData(frame,0,0);
}

function el(tag,cls,text=""){
  const node=document.createElement(tag);
  node.className=cls;
  node.textContent=text;
  return node;
}

export function createSpineAtlas(mountEl,options={}){
  if(!mountEl) return null;
  const reduced=matchMedia("(prefers-reduced-motion: reduce)");
  let selected=SPINE_VERTEBRAE.find(v=>v.id===options.initialId)||SPINE_VERTEBRAE[13];
  let mode="anatomy", yaw=.36, pitch=.055, velocity=0, spin=!reduced.matches;
  let active=false, raf=0, last=0, drag=null, zoom=1, hits=[], mesh, previousAngle;
  const shell=el("div","spine-atlas"), rail=el("nav","spine-rail");
  rail.setAttribute("aria-label","Chọn đốt sống");
  const stage=el("section","spine-stage-wrap"), frame=el("div","spine-canvas-frame");
  const canvas=el("canvas","spine-canvas"), ctx=canvas.getContext("2d");
  const inspector=el("aside","spine-inspector"), bar=el("div","spine-bar");
  const modes=el("div","spine-modes"), views=el("div","spine-view-presets");
  const control=el("div","spine-cobb-control"), slider=el("input","spine-slider");
  const value=el("output","spine-cobb-num","24°");
  slider.type="range"; slider.min=0; slider.max=60; slider.value=24;
  slider.setAttribute("aria-label","Góc Cobb mô phỏng");
  control.append(slider,value,el("small","spine-cobb-note","Mô phỏng trên mặt phẳng trán, không dùng để chẩn đoán."));
  control.hidden=true;
  frame.append(canvas);
  bar.append(modes,views);
  stage.append(frame,bar,control);
  shell.append(rail,stage,inspector);
  mountEl.replaceChildren(shell);
  const rows=SPINE_VERTEBRAE.map(v=>{
    const row=el("button","spine-row",v.id.replace("-","–"));
    row.dataset.vertebraId=v.id;
    row.setAttribute("aria-label",v.name);
    row.onclick=e=>{if(!e.detail) select(v.id);};
    const label=({0:"Cổ",7:"Ngực",19:"Thắt lưng",24:"Cùng"})[v.index];
    if(label) row.prepend(el("span","spine-region",label));
    rail.append(row);
    return row;
  });
  function inspect(){
    const v=selected;
    rows.forEach((r,i)=>r.setAttribute("aria-current",String(i===v.index)));
    const id=el("h2","spine-detail-title",v.id.replace("-","–"));
    inspector.replaceChildren(id,el("p","spine-name",v.name));
    for(const [label,copy] of [["Cấu trúc",v.structure],["Cơ sinh học",v.motion],["Tư thế an toàn",v.postureTip]]){
      inspector.append(el("h3","spine-section",label),el("p","spine-copy",copy));
    }
    if(v.landmarkRange){
      inspector.append(el("h3","spine-section","AASCE · Mốc "+v.landmarkRange.join("–")));
      const ul=el("ul","spine-corner-list");
      corners.forEach((code,k)=>{
        const li=el("li","",["Trên trái","Trên phải","Dưới trái","Dưới phải"][k]);
        li.prepend(el("b","",code)); ul.append(li);
      });
      inspector.append(ul);
    } else inspector.append(el("p","spine-scope","Ngoài dải 68 mốc T1–L5"));
    canvas.setAttribute("aria-label","Mô hình cột sống 3D · "+v.name);
  }
  function select(id){
    const v=SPINE_VERTEBRAE.find(v=>v.id===id);
    if(!v) return;
    selected=v; inspect(); options.onSelect?.(v); request();
  }
  // Scrub the ruler without changing page scroll or losing keyboard focus.
  rail.onpointerdown=e=>{
    if(e.button!==0) return;
    const row=e.target.closest(".spine-row");
    if(row) row.setPointerCapture(e.pointerId);
  };
  rail.onpointermove=e=>{
    if(!e.target.hasPointerCapture(e.pointerId)) return;
    const rect=rail.getBoundingClientRect();
    const index=clamp(Math.floor((e.clientY-rect.top)*rows.length/rect.height),0,rows.length-1);
    if(index!==selected.index) select(SPINE_VERTEBRAE[index].id);
  };
  rail.onclick=e=>{
    if(!e.detail) return;
    const row=document.elementFromPoint(e.clientX,e.clientY)?.closest(".spine-row");
    if(row && rail.contains(row)) select(row.dataset.vertebraId);
  };
  function stop(){ spin=false; velocity=0; }
  function preset(angle){
    stop(); yaw=angle*rad; pitch=0; zoom=1; request();
  }
  for(const [key,title] of [["anatomy","Giải phẫu"],["landmarks68","68 mốc"],["cobb","Góc Cobb"]]){
    const btn=el("button","spine-mode-btn",title);
    btn.dataset.mode=key;
    btn.onclick=()=>{
      mode=key; control.hidden=mode!=="cobb";
      if(mode!=="anatomy") preset(0);
      else preset(20);
      request();
    };
    modes.append(btn);
  }
  for(const angle of [0,90,180]){
    const btn=el("button","spine-view",angle+"°");
    btn.onclick=()=>preset(angle);
    views.append(btn);
  }
  slider.oninput=()=>{value.value=slider.value+"°"; request();};


  function draw(){
    const W=frame.clientWidth,H=frame.clientHeight;
    if(!W||!H) return;
    const ratio=drag ? 1 : Math.min(2,Math.max(1.5,devicePixelRatio));
    if(canvas.width!==Math.round(W*ratio)||canvas.height!==Math.round(H*ratio)){
      canvas.width=Math.round(W*ratio); canvas.height=Math.round(H*ratio);
    }
    const angle=mode==="cobb"?Number(slider.value):0;
    if(previousAngle!==angle){mesh=sculpt(angle);previousAngle=angle;}
    const scale=Math.min((H-28)/height,W/(angle>40?17:12))*zoom;
    const cy=cos(yaw), sy=sin(yaw), cp=cos(pitch), sp=sin(pitch);
    function project(x,y,z){
      return [W/2+(x*cy+z*sy)*scale,H/2+((y-height/2)*cp-(z*cy-x*sy)*sp)*scale,z*cy*cp-x*sy*cp+(y-height/2)*sp];
    }
    paint(ctx,mesh,(...args)=>{
      const [x,y,z]=project(...args); return [x*ratio,y*ratio,z];
    },yaw,pitch,selected.index);
    ctx.setTransform(ratio,0,0,ratio,0,0);
    hits=mesh.anchors.map(({center})=>project(...center));
    const aqua="#a0e7e6";
    function line(x,y,xx,yy,color=aqua){
      ctx.strokeStyle=color; ctx.lineWidth=.9;
      ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(xx,yy);ctx.stroke();
    }
    function text(label,x,y,align="left"){
      ctx.font="12px system-ui";ctx.textAlign=align;ctx.textBaseline="middle";
      ctx.fillStyle=aqua;ctx.fillText(label,x,y);
    }
    if(mode==="landmarks68"){
      for(const v of SPINE_VERTEBRAE.filter(v=>v.isThoracolumbar)){
        const focus=v===selected;
        mesh.anchors[v.index].pins.forEach((pin,k)=>{
          const [x,y]=project(...pin);
          ctx.beginPath();ctx.arc(x,y,focus?2.6:2,0,2*PI);
          ctx.fillStyle=focus?"#caffff":"rgba(101, 222, 234, 0.72)";ctx.fill();
          if(focus){
            const side=(k%2?1:-1)*(cy<0?-1:1);
            const tx=W/2+side*Math.min(W*.37,scale*4),ty=y+(k<2?-11:11);
            line(x,y,tx,ty);text(corners[k],tx+side*5,ty,side>0?"left":"right");
          }
        });
      }
    } else if(mode==="cobb"){
      // In lateral view keep the measurement in a separate frontal projection.
      const frontal=Math.abs(sy)<.04 && Math.abs(pitch)<.02;
      const sign=frontal && cy<0?-1:1;
      const x=frontal?W/2:W*.76;
      const half=angle*rad/2, length=frontal?Math.min(W*.31,4.4*scale):W*.115;
      const mid=H/2+((centers[10]+centers[16])/2-height/2)*scale;
      for(const [idx,s,label] of [[10,-1,"UTV"],[16,1,"LTV"]]){
        const y=mid+s*(frontal?(centers[16]-centers[10])*scale/2+.39*levels[idx]*scale:36);
        const slope=sign*s*Math.tan(half);
        line(x-length,y-length*slope,x+length,y+length*slope);
        text(label,x+length,y+length*slope+s*12,"right");
      }
      const ox=frontal?x+length*.67:x, R=frontal?30:19;
      for(const s of [-1,1]) line(ox,mid,ox+R*cos(half),mid+s*R*sin(half),"#8fced0");
      ctx.beginPath();ctx.arc(ox,mid,R,-half,half);ctx.stroke();
      text(angle+"°",Math.min(W-29,ox+R+4),mid);
      if(!frontal) text("Mặt trán",x,mid+65,"center");
    } else {
      const [x,y]=hits[selected.index], tx=clamp(x+scale*3.25,0,W-52);
      line(x+scale*1.16,y,tx,y,"#74b9be"); text(selected.id.replace("-","–"),tx+6,y);
    }
    for(const btn of modes.children) btn.setAttribute("aria-pressed",String(btn.dataset.mode===mode));
    for(const btn of views.children) btn.setAttribute("aria-pressed",String(cos(yaw-parseInt(btn.textContent)*rad)>.9999));
  }
  function request(){
    if(active&&!document.hidden&&!raf) raf=requestAnimationFrame(tick);
  }
  function tick(now){
    raf=0;
    // Idle motion is intentionally slow. Avoid repainting imperceptible subpixel changes.
    if(spin && !reduced.matches && now-last<65 && last){ request(); return; }
    const dt=clamp(now-last,0,100); last=now;
    if(!reduced.matches && !drag){
      yaw+=(spin ? .000035 : velocity)*dt;
      velocity*=Math.exp(-dt/245);
    }
    draw();
    if(!reduced.matches && !drag && (spin||Math.abs(velocity)>.00002)) request();
  }
  canvas.onpointerdown=e=>{
    stop(); canvas.setPointerCapture(e.pointerId);
    drag={x:e.clientX,y:e.clientY,startX:e.clientX,startY:e.clientY,t:e.timeStamp,moved:false};
  };
  canvas.onpointermove=e=>{
    if(!drag) return;
    const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
    if(Math.hypot(e.clientX-drag.startX,e.clientY-drag.startY)>4) drag.moved=true;
    yaw+=dx*.009; pitch=clamp(pitch+dy*.004,-.38,.38);
    velocity=clamp(dx*.009/Math.max(8,e.timeStamp-drag.t),-.006,.006);
    Object.assign(drag,{x:e.clientX,y:e.clientY,t:e.timeStamp}); request();
  };
  canvas.onpointerup=e=>{
    if(!drag) return;
    if(!drag.moved){
      const {left,top}=canvas.getBoundingClientRect();
      const distances=hits.map(([x,y])=>Math.hypot((e.clientX-left-x)*.36,e.clientY-top-y));
      const nearest=Math.min(...distances);
      if(nearest<frame.clientHeight*.044) select(SPINE_VERTEBRAE[distances.indexOf(nearest)].id);
    }
    if(!drag.moved||e.timeStamp-drag.t>90||reduced.matches) velocity=0;
    drag=null;request();
  };
  canvas.onpointercancel=()=>{drag=null;stop();};
  canvas.addEventListener("wheel",e=>{
    e.preventDefault();zoom=clamp(zoom-Math.sign(e.deltaY)*.1,.8,1.7);request();
  },{passive:false});
  reduced.addEventListener("change",()=>{stop();request();});
  document.addEventListener("visibilitychange",request);
  new ResizeObserver(request).observe(frame);
  inspect();
  return {select,getSelected:()=>selected,setActive(flag){
    active=Boolean(flag);
    if(active) request();
    else {
      cancelAnimationFrame(raf);raf=0;drag=null;velocity=0;
      mesh=previousAngle=undefined;hits=[];canvas.width=canvas.height=1;
    }
  }};
}
