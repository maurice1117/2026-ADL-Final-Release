// Reusable TA-anchor grade calculator (phases 1 and 2). Markup:
// <div class="calc anchor-calc" data-tas="80,120,200" data-you="100"></div>
// Rule (adlmarket/report.py anchor_value / grade): sort TA scores ascending; the TA at
// position floor(p/100 x (n-1)) is the anchor; 10th pct -> 0.15, 80th pct -> 0.85;
// your grade is the straight line through both anchors at your score, not capped.
(function(){
  const pos=(n,p)=>Math.floor(p/100*(n-1)+1e-9);
  document.querySelectorAll('.anchor-calc').forEach(el=>{
    el.innerHTML=`<label>TA 在這個 economy 的平均原始分數（逗號分隔）<input class="tas" value="${el.dataset.tas||''}"></label>
<label>你的平均原始分數<input class="you" type="number" value="${el.dataset.you||''}"></label>
<div class="out"></div><svg viewBox="0 0 400 170" role="img" aria-label="錨點直線"></svg>`;
    const tasIn=el.querySelector('.tas'),youIn=el.querySelector('.you'),out=el.querySelector('.out'),svg=el.querySelector('svg');
    const draw=()=>{
      const tas=tasIn.value.split(/[,，\s]+/).filter(x=>x.trim()!=='').map(Number).filter(x=>!isNaN(x)).sort((a,b)=>a-b);
      const you=parseFloat(youIn.value);
      if(tas.length<2||isNaN(you)){out.textContent='至少輸入 2 個 TA 分數和你的分數。';svg.innerHTML='';return;}
      const il=pos(tas.length,10),ih=pos(tas.length,80),lo=tas[il],hi=tas[ih];
      if(hi===lo){out.innerHTML='兩個錨點分數相同，無法畫線（程式回傳 None）。';svg.innerHTML='';return;}
      const g=0.15+(you-lo)*(0.85-0.15)/(hi-lo);
      out.innerHTML=`排序後：${tas.join('、')}<br>低錨點 = 第 ${il+1} 名（由低到高）的 <b>${lo}</b> → 0.15；高錨點 = 第 ${ih+1} 名的 <b>${hi}</b> → 0.85<br>你的 grade = 0.15 + (${you} − ${lo}) × 0.70 / (${hi} − ${lo}) = <b>${g.toFixed(3)}</b>${g>1?'（超過 1：程式不設上限，期末總分才會截到該 phase 權重）':g<0?'（低於 0：期末會截到 0）':''}`;
      const xs=[...tas,you],xmin=Math.min(...xs),xmax=Math.max(...xs),pad=(xmax-xmin)*0.1||1;
      const X=v=>20+(v-(xmin-pad))/((xmax+pad)-(xmin-pad))*360;
      const gl=x=>0.15+(x-lo)*0.7/(hi-lo);
      const gs=[gl(xmin-pad),gl(xmax+pad),0,1,g];const gmin=Math.min(...gs),gmax=Math.max(...gs);
      const Y=v=>150-(v-gmin)/(gmax-gmin||1)*130;
      let s=`<line x1="20" y1="${Y(0)}" x2="380" y2="${Y(0)}" stroke="#d8d6cf"/><text x="382" y="${Y(0)+4}" font-size="10" fill="#6b6b66">0</text>`;
      s+=`<line x1="20" y1="${Y(1)}" x2="380" y2="${Y(1)}" stroke="#d8d6cf" stroke-dasharray="3 3"/><text x="382" y="${Y(1)+4}" font-size="10" fill="#6b6b66">1</text>`;
      s+=`<line x1="${X(xmin-pad)}" y1="${Y(gl(xmin-pad))}" x2="${X(xmax+pad)}" y2="${Y(gl(xmax+pad))}" stroke="#1d1d1b"/>`;
      tas.forEach((t,k)=>{const a=k===il||k===ih;s+=`<circle cx="${X(t)}" cy="${a?Y(gl(t)):158}" r="${a?5:3.5}" fill="${a?'#1d1d1b':'#fff'}" stroke="#1d1d1b"/>`;});
      s+=`<circle cx="${X(you)}" cy="${Y(g)}" r="6" fill="#a33a1f"/><text x="${X(you)+8}" y="${Y(g)-6}" font-size="11" fill="#a33a1f">你 ${g.toFixed(2)}</text>`;
      svg.innerHTML=s;
    };
    tasIn.oninput=youIn.oninput=draw;draw();
  });
})();
