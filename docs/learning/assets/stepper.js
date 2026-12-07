// Reusable step-through walkthrough. Markup:
// <div class="stepper"><ol><li>step 1</li><li>step 2</li>...</ol></div>
// Shows one step at a time with 上一步 / 下一步 buttons; earlier steps stay visible (dimmed).
(function(){
  document.querySelectorAll('.stepper').forEach(st=>{
    const steps=[...st.querySelectorAll('ol > li')];
    let i=0;
    const bar=document.createElement('div');bar.className='stepper-bar';
    const prev=document.createElement('button');prev.textContent='← 上一步';
    const next=document.createElement('button');next.textContent='下一步 →';
    const pos=document.createElement('span');pos.className='stepper-pos';
    bar.append(prev,pos,next);st.append(bar);
    const show=()=>{
      steps.forEach((s,k)=>{s.hidden=k>i;s.classList.toggle('current',k===i);});
      pos.textContent=`${i+1} / ${steps.length}`;
      prev.disabled=i===0;next.disabled=i===steps.length-1;
    };
    prev.onclick=()=>{if(i>0){i--;show();}};
    next.onclick=()=>{if(i<steps.length-1){i++;show();}};
    show();
  });
})();
