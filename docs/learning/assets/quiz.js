// Reusable multiple-choice quiz. Markup:
// <div class="quiz" data-explain="..."><p class="q">Q</p>
//   <button class="opt">A</button><button class="opt" data-correct>B</button>...
//   <div class="fb"></div></div>
// Optional <p class="score" id="quiz-score"></p> shows the running total.
(function(){
  const quizzes=[...document.querySelectorAll('.quiz:not(.recall)')];
  let done=0,right=0;
  const score=document.getElementById('quiz-score');
  const show=()=>{if(score)score.textContent=`已作答 ${done} / ${quizzes.length}，第一次就答對 ${right} 題`;};
  quizzes.forEach(qz=>{
    let answered=false;
    const fb=qz.querySelector('.fb');
    qz.querySelectorAll('button.opt').forEach(b=>b.addEventListener('click',()=>{
      const ok=b.hasAttribute('data-correct');
      b.classList.add(ok?'right':'wrong');
      if(!answered){answered=true;done++;if(ok)right++;show();}
      fb.textContent=(ok?'✓ 正確。':'✗ 再想想。')+(ok&&qz.dataset.explain?' '+qz.dataset.explain:'');
    }));
  });
  show();
})();
