'use strict';
const $=id=>document.getElementById(id);
const UI_REVISION='1.0.0';
const state={mode:localStorage.getItem('nl_v5_mode')||'binance',view:'overview',loading:false,modalId:null,modalStage:'oos',modalPage:0};
const escapeHTML=v=>String(v??'').replace(/[&<>"']/g,x=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[x]));
const fmt=(v,d=2)=>v==null||!Number.isFinite(Number(v))?'—':Number(v).toLocaleString('es-ES',{minimumFractionDigits:d,maximumFractionDigits:d});
const tm=v=>v?new Date(Number(v)).toLocaleString('es-ES',{day:'2-digit',month:'2-digit',year:'numeric',hour:'2-digit',minute:'2-digit',second:'2-digit',timeZone:'UTC',timeZoneName:'short'}):'—';
const sign=(v,d=3)=>v==null?'—':`<span class="${Number(v)>=0?'good':'bad'}">${Number(v)>=0?'+':''}${fmt(v,d)}</span>`;
const badge=s=>`<span class="status ${escapeHTML(s)}">${escapeHTML(({active:'TOP 20',shadow:'SHADOW',qualified:'EN COLA',rejected:'RECHAZADA',paused:'PAUSADA',retired:'RETIRADA'})[s]||s)}</span>`;
async function api(endpoint,method='GET',body){const r=await fetch('/api/'+endpoint,{method,headers:{'Content-Type':'application/json'},body:body?JSON.stringify(body):undefined});const obj=await r.json().catch(()=>({}));if(!r.ok)throw Error(obj.detail||`HTTP ${r.status}`);return obj;}
const query=p=>Object.entries(p).filter(([_,v])=>v!==undefined&&v!==null).map(([k,v])=>encodeURIComponent(k)+'='+encodeURIComponent(v)).join('&');
function notify(msg){const n=$('notice');n.textContent=msg;n.classList.remove('hidden');setTimeout(()=>n.classList.add('hidden'),8000);}
function view(name){state.view=name;document.querySelectorAll('.view').forEach(e=>e.classList.toggle('hidden',e.id!=='view-'+name));document.querySelectorAll('.nav-btn').forEach(e=>e.classList.toggle('active',e.dataset.view===name));$('viewTitle').innerHTML=escapeHTML(({overview:'Resumen',top:'Top 20',shadow:'Shadow',research:'Investigación',promising:'Prometedoras',trades:'Operaciones cerradas',open_positions:'Operaciones abiertas',manager:'Gestora IA',correlation:'Correlación',laboratory:'Laboratorio',events:'Eventos',system:'Sistema'})[name])+' <span>/ V1.0.0</span>';if(name==='correlation')fetchCorrelation();else if(name==='laboratory'){loadLaboratoryConfig();refreshLaboratory()}else if(name==='system')loadSystem().catch(e=>notify(e.message));else refreshTables();}
function chart(id,rows,keys,colors,axis='ts'){const node=$(id);if(!rows||rows.length<2){node.innerHTML='<div class="empty">Aún no hay suficientes muestras.</div>';return;}const w=880,h=245,bl=64,br=16,bt=12,bb=34;const pts=rows.filter(r=>keys.every(k=>Number.isFinite(Number(r[k]))));if(pts.length<2){node.innerHTML='<div class="empty">Sin datos válidos</div>';return}const values=pts.flatMap(r=>keys.map(k=>+r[k]));let ymin=Math.min(...values),ymax=Math.max(...values);let pad=(ymax-ymin)*.12||Math.abs(ymax)*.0001||.1;ymin-=pad;ymax+=pad;const xmin=+pts[0][axis],xmax=+pts.at(-1)[axis];const xp=x=>bl+(x-xmin)/Math.max(1,xmax-xmin)*(w-bl-br),yp=y=>bt+(ymax-y)/(ymax-ymin)*(h-bt-bb);let str=`<svg viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" role="img" aria-label="Gráfica histórica">`;
for(let i=0;i<=4;i++){const y=bt+(h-bt-bb)*i/4;str+=`<line x1="${bl}" y1="${y}" x2="${w-br}" y2="${y}" stroke="#31445e" stroke-opacity=".5"/><text x="${bl-7}" y="${y+4}" text-anchor="end" font-size="11" fill="#8a9eb8">${fmt(ymax-(ymax-ymin)*i/4,2)}</text>`;}keys.forEach((k,j)=>{const points=pts.map(p=>xp(+p[axis]).toFixed(2)+','+yp(+p[k]).toFixed(2)).join(' ');str+=`<polyline points="${points}" fill="none" stroke="${colors[j]}" stroke-width="2.1" stroke-linejoin="round"/>`;});str+='</svg>';node.innerHTML=str;}
function updateSnapshot(d){$('equity').textContent=fmt(d.global_equity);$('equitySecond').textContent=fmt(d.global_equity);$('pnl').innerHTML=sign(d.global_pnl);$('dd').textContent=fmt(100*d.global_drawdown)+'%';$('active').textContent=d.active+' / '+d.max_active;$('shadowNum').textContent='Shadow: '+d.shadow+' · En cola: '+d.qualified;$('closed').textContent=fmt(d.closed,0);$('open').textContent='Abiertas: '+d.open_positions;$('models').textContent=fmt(d.models,0);$('rounds').textContent='Rondas: '+d.rounds+(state.mode==='laboratory'&&d.virtual_ts?' · Vela virtual: '+tm(d.virtual_ts):'');$('balance').textContent=fmt(d.global_realized);$('floating').innerHTML=sign(d.global_floating);$('realized').textContent='Balance realizado: '+fmt(d.global_realized);$('learned').textContent=d.manager_samples;const cf=d.counterfactual||{};$('cfStatus').textContent=`${cf.ready?'Predictor activo':'Explorando'} · TOP resueltos ${cf.resolved||0} · favorables ${cf.favorable||0} · pendientes ${cf.pending||0} · no evaluables ${cf.censored||0} · muestras sin etiqueta ${cf.legacy_unusable||0}`;if($('adaptiveStats'))$('adaptiveStats').textContent=`Gestora: ${cf.individual_mode||'SIN MUESTRAS'} · Integrantes TOP cubiertos en las últimas 20 comparaciones: ${cf.top_comparison_coverage??0}/20 · Predictores: ${(cf.horizon_models||[]).map(h=>h.horizon_bars+' velas: '+h.samples+' etiquetas ('+h.informative+' económicas), '+h.distinct_bars+' instantes, error '+h.mae).join(' · ')||'Sin etiquetas contrafactuales'}`;
chart('equityChart',d.equity_series,['equity','realized_balance'],['#3de2c6','#6e9fff']);chart('quoteChart',d.quotes,['bid','ask'],['#51d6ba','#76a4ff']);const s=d.worker||{},run=s.process_alive&&s.responding&&s.mode===state.mode;const livePid=s.process_alive&&s.mode===state.mode;const noHeartbeat=livePid&&!s.responding;const badgeEl=$('statusBadge');badgeEl.className='badge '+(d.kill_switch||(!livePid&&s.stage==='ERROR')?'error':run?'on':noHeartbeat?'warning':'off');badgeEl.textContent=d.kill_switch?'RIESGO GLOBAL':s.mode===state.mode&&s.stage==='ERROR'?'● ERROR':run?'● MOTOR ACTIVO':noHeartbeat?'● SIN LATIDO':'● DETENIDO';$('sideStatus').textContent=badgeEl.textContent;$('stage').textContent=s.mode===state.mode?s.stage||'Arrancando':'Motor detenido';updateErrorPanel(s);$('detail').textContent=s.mode===state.mode?s.detail||'—':'Selecciona el modo e inicia';const proc=s.children||{};if(state.mode==='laboratory'){const lab=proc.laboratory||{}; $('marketProc').textContent='REPLAY '+(lab.stage||'—');$('researchProc').textContent='PPO + INDICADORES';$('managerProc').textContent='IA EVALUADORA + GESTORA';}else for(const [name,id] of [['paper','marketProc'],['research','researchProc'],['manager','managerProc']]){const p=proc[name]||{};$(id).textContent=name.toUpperCase()+' '+(p.process_alive?'●':'○')+' '+(p.stage||'—');} $('lastRefresh').textContent='Actualizado '+new Date().toLocaleTimeString('es-ES');if(d.kill_switch)notify('KILL SWITCH persistente: equity menor o igual al suelo de 4.000 USDC.');}
const layouts={
 top:{table:'models',params:{status_filter:'active'},cols:['Modelo','Estado','OOS neto','Top neto','Edad top','Cierres',''],row:m=>`<td>#${m.id}</td><td>${badge(m.status)}</td><td>${sign(m.val_pnl)}</td><td>${sign(m.equity-100)}</td><td>${m.observed_bars} velas</td><td>${m.paper_closed}</td>${inspect(m.id)}`},
 shadow:{table:'models',params:{status_filter:'shadow'},cols:['Modelo','Estado','OOS neto','Shadow neto','Edad shadow','Cierres',''],row:m=>`<td>#${m.id}</td><td>${badge(m.status)}</td><td>${sign(m.val_pnl)}</td><td>${sign(m.shadow_equity==null?null:m.shadow_equity-100)}</td><td>${m.shadow_bars} velas</td><td>${m.shadow_closed}</td>${inspect(m.id)}`},
 research:{table:'models',params:{status_filter:'all'},cols:['Modelo','Ronda','Estado','Train neto','OOS neto','OOS cierres',''],row:m=>`<td>#${m.id}</td><td>#${m.round_id}</td><td>${badge(m.status)}</td><td>${sign(m.train_pnl)}</td><td>${sign(m.val_pnl)}</td><td>${m.val_trades}</td>${inspect(m.id)}`},
 promising:{table:'promising',cols:['Modelo','Estado','OOS neto','OOS cierres','Revisiones','Última revisión','Predicción',''],row:m=>`<td>#${m.id}</td><td>${badge(m.status)}</td><td>${sign(m.val_pnl)}</td><td>${m.val_trades}</td><td>${m.review_count}</td><td>${tm(m.last_review_bar)}</td><td>${m.last_prediction==null?'—':sign(m.last_prediction,4)}</td>${inspect(m.id)}`},
 candidate_reviews:{table:'candidate_reviews',cols:['Modelo','Vela revisada','Predicción','Correlación','Decisión','Fecha'],row:r=>`<td><button class="inspect" data-inspect="${r.model_id}">#${r.model_id} ↗</button></td><td>${tm(r.bar_ts)}</td><td>${sign(r.score,4)}</td><td>${r.correlation==null?'N/D':fmt(r.correlation,3)}</td><td>${escapeHTML(r.decision||'—')}</td><td>${tm(r.reviewed_ms)}</td>`},
 selection_correlations:{table:'selection_correlations',cols:['Modelo','Referencia','Acción','Similitud','Fuente','Fecha'],row:r=>`<td>#${r.model_id}</td><td>${r.reference_id==null?'—':'#'+r.reference_id}</td><td>${escapeHTML(r.action)}</td><td>${fmt(r.similarity,3)}</td><td>${escapeHTML(r.source||'—')}</td><td>${tm(r.created_ms)}</td>`},
 rounds:{table:'rounds',cols:['Ronda','Inicio','Candidatas','Aptas','Ventana','Estado'],row:r=>`<td>#${r.id}</td><td>${tm(r.started_ms)}</td><td>${r.created}</td><td>${r.approved}</td><td>${r.reused?'REUTILIZADA':'NUEVA'}</td><td>${escapeHTML(r.status)}</td>`},
 trades:{table:'trades',cols:['Modelo','Lado','Apertura (hora)','Cierre (hora)','Entrada','Salida','Neto','Motivo'],row:t=>`<td>#${t.model_id}</td><td>${escapeHTML(t.side)}</td><td>${tm(t.opened_ts)}</td><td>${tm(t.closed_ts)}</td><td>${fmt(t.entry)}</td><td>${fmt(t.exit)}</td><td>${sign(t.net,5)}</td><td>${escapeHTML(t.reason)}</td>`},
 shadow_trades:{table:'shadow_trades',cols:['Modelo','Lado','Apertura (hora)','Cierre (hora)','Entrada','Salida','Neto','Motivo'],row:t=>`<td>#${t.model_id}</td><td>${escapeHTML(t.side)}</td><td>${tm(t.opened_ts)}</td><td>${tm(t.closed_ts)}</td><td>${fmt(t.entry)}</td><td>${fmt(t.exit)}</td><td>${sign(t.net,5)}</td><td>${escapeHTML(t.reason)}</td>`},
 positions:{table:'positions',cols:['Modelo','Lado','Hora apertura','Precio entrada','Precio actual','Nominal','PnL neto est.','Última cotización'],row:r=>`<td><button class="inspect" data-inspect="${r.model_id}">#${r.model_id} ↗</button></td><td>${escapeHTML(r.side)}</td><td>${tm(r.opened_ts)}</td><td>${fmt(r.entry,2)}</td><td>${fmt(r.mark_price,2)}</td><td>${fmt(r.notional,2)}</td><td>${sign(r.estimated_net,5)}</td><td>${tm(r.quote_ts)}</td>`},
 shadow_positions:{table:'shadow_positions',cols:['Modelo','Lado','Hora apertura','Precio entrada','Precio actual','Nominal','PnL neto est.','Última cotización'],row:r=>`<td><button class="inspect" data-inspect="${r.model_id}">#${r.model_id} ↗</button></td><td>${escapeHTML(r.side)}</td><td>${tm(r.opened_ts)}</td><td>${fmt(r.entry,2)}</td><td>${fmt(r.mark_price,2)}</td><td>${fmt(r.notional,2)}</td><td>${sign(r.estimated_net,5)}</td><td>${tm(r.quote_ts)}</td>`},
 manager_scores:{table:'manager_scores',cols:['Modelo','Nivel','Pronóstico neto','Incertidumbre','Top neto','Shadow neto','Últ. 6h','Suavidad','Cierres efectivos','Concentración'],row:r=>`<td><button class="inspect" data-inspect="${r.id}">#${r.id} ↗</button></td><td>${badge(r.status)}</td><td>${sign(r.predicted_net,4)}</td><td>${fmt(r.uncertainty,3)}</td><td>${sign(r.top_net,3)}</td><td>${sign(r.shadow_net,3)}</td><td>${sign(r.paper_recent,3)}</td><td>${fmt(r.smoothness,3)}</td><td>${fmt(r.effective_closes,2)}</td><td>${fmt(r.concentration,2)}</td>`},
 manager_portfolio_decisions:{table:'manager_portfolio_decisions',cols:['Saliente','Candidata','Esperado LCB','Cierres evidencia','Segmentos +','Edad SHADOW','Neto marginal','DD Δ','Solap. pérdidas','Direcc. antes','Direcc. después','Pearson 288','Pearson 2000','Decisión','Fecha'],row:r=>`<td>${r.incumbent_id==null?'—':'#'+r.incumbent_id}</td><td><button class="inspect" data-inspect="${r.candidate_id}">#${r.candidate_id} ↗</button></td><td>${sign(r.expected_lcb,4)}</td><td>${r.evidence_trades}</td><td>${r.positive_segments}</td><td>${r.survival_bars} / ${r.survival_closes}</td><td>${sign(r.portfolio_delta_net,4)}</td><td>${r.portfolio_dd_delta==null?'N/D':sign(-r.portfolio_dd_delta*100,3)+' pp'}</td><td>${r.loss_overlap==null?'N/D':fmt(r.loss_overlap,3)}</td><td>${r.directional_imbalance_before==null?'N/D':fmt(100*r.directional_imbalance_before,1)+'%'}</td><td>${r.directional_imbalance_after==null?'N/D':fmt(100*r.directional_imbalance_after,1)+'%'}</td><td>${r.pearson_recent==null?'N/D':fmt(r.pearson_recent,3)}</td><td>${r.pearson_structural==null?'N/D':fmt(r.pearson_structural,3)}</td><td>${escapeHTML(r.decision)}</td><td>${tm(r.created_ms)}</td>`},
 membership_events:{table:'membership_events',cols:['Modelo','Decisión','Motivo','Puntuación','Gestora','Fecha'],row:e=>`<td>#${e.model_id}</td><td>${escapeHTML(e.event)}</td><td>${escapeHTML(e.reason)}</td><td>${fmt(e.score,4)}</td><td>${escapeHTML(e.selection_mode||'—')}</td><td>${tm(e.ts)}</td>`},
 portfolio_events:{table:'portfolio_events',cols:['Modelo','Evento','Delta neto','Balance realizado','Motivo','Fecha'],row:e=>`<td>#${e.model_id}</td><td>${escapeHTML(e.event)}</td><td>${sign(e.delta_net,5)}</td><td>${fmt(e.balance_after,4)}</td><td>${escapeHTML(e.detail)}</td><td>${tm(e.ts)}</td>`},
 counterfactuals:{table:'counterfactuals',params:{status_filter:'swap'},cols:['Tipo','Sale / Mantiene','Alternativa','Decisión','Vencimiento','Mantener','Sustituir','Ventaja','Resultado'],row:e=>`<td>${escapeHTML(e.kind)}</td><td>#${e.model_id}</td><td>${e.peer_id==null?'—':'#'+e.peer_id}</td><td>${escapeHTML(e.kind==='sample'?'SEGUIMIENTO':e.decision)}</td><td>${tm(e.due_ts)}</td><td>${e.state==='resolved'?sign(e.keep_delta,4):'—'}</td><td>${e.state==='resolved'?sign(e.replace_delta,4):'—'}</td><td>${e.state==='resolved'?sign(e.advantage,4):'—'}</td><td>${escapeHTML(e.state==='resolved'?(e.advantage==null?'EVALUADA':Math.abs(e.advantage)<1e-9?'EMPATE':((e.advantage>0)===(e.decision==='REPLACE')?'ACERTADA':'DESFAVORABLE')):e.state==='censored'?e.reason:'PENDIENTE')}</td>`},
 manager_samples:{table:'manager_samples',cols:['Modelo','Fuente','Creada','Evaluación','Recompensa posterior','Estado'],row:e=>`<td>#${e.model_id}</td><td>${escapeHTML(e.venue)}</td><td>${tm(e.start_ts)}</td><td>${tm(e.due_ts)}</td><td>${e.learned_reward==null?'—':sign(e.learned_reward,5)}</td><td>${escapeHTML(e.resolved_ms?(e.learned_reward==null?(e.resolution||'NO EVALUABLE'):'APRENDIDA'):'PENDIENTE')}</td>`},
 events:{table:'events',cols:['Hora','Nivel','Proceso','Mensaje'],row:e=>`<td>${tm(e.ts)}</td><td>${escapeHTML(e.level)}</td><td>${escapeHTML(e.stage)}</td><td class="msg">${escapeHTML(e.message)}</td>`}
};
function inspect(mid){return `<td><button class="inspect" data-inspect="${mid}">INSPECCIONAR ↗</button></td>`;}
const sortKeys={
 top:['id',null,'val_pnl','equity','observed_bars','paper_closed',null],
 shadow:['id',null,'val_pnl','shadow_equity','shadow_bars','shadow_closed',null],
 promising:['id',null,'val_pnl','val_trades','review_count','last_review_bar','last_prediction',null],
 research:['id','round_id',null,'train_pnl','val_pnl','val_trades',null],
 rounds:['id','started_ms','created','approved',null,null],
 trades:['model_id',null,'opened_ts','closed_ts',null,null,'net',null],
 shadow_trades:['model_id',null,'opened_ts','closed_ts',null,null,'net',null],
 manager_scores:['id',null,'predicted_net','uncertainty','top_net','shadow_net',null,null,null,null],
 counterfactuals:[null,null,null,null,'due_ts',null,null,'advantage',null]
};
const listState={};let renderSeq=0;
function ensureList(name){if(listState[name])return;listState[name]={offset:0,limit:25,search:'',sort:'id',direction:'desc'};const parent=$('list-'+name),d=layouts[name];if(!parent)return;const opts=name==='counterfactuals'?'<select data-filter><option value="swap">Relevos TOP</option><option value="shadow_swap">Relevos SHADOW</option><option value="sample">Evaluaciones individuales</option><option value="all">Todas</option></select>':name==='research'?'<select data-filter><option value="all">Todos</option><option value="active">Top</option><option value="shadow">Shadow</option><option value="qualified">En cola</option><option value="rejected">Rechazados</option><option value="retired">Retirados</option><option value="paused">Pausados</option></select>':'';parent.innerHTML=`<div class="list-controls"><div class="filters">${opts}${['top','shadow','research','promising'].includes(name)?'<input data-search placeholder="Buscar ID de modelo" inputmode="numeric">':''}</div><label class="tiny">Filas <select data-size><option>25</option><option>50</option><option>100</option></select></label></div><div class="table-scroll"><table><thead><tr>${d.cols.map((x,i)=>{const k=sortKeys[name]?.[i];return k?`<th><button type="button" class="sort-head" data-sort="${k}">${escapeHTML(x)} <span class="sort-chevron">↕</span></button></th>`:'<th>'+escapeHTML(x)+'</th>'}).join('')}</tr></thead><tbody data-rows><tr><td class="empty" colspan="${d.cols.length}">Cargando…</td></tr></tbody></table></div><div class="pager"><span data-counter>—</span><button data-prev>Anterior</button><button data-next>Siguiente</button></div>`;parent.querySelectorAll('[data-sort]').forEach(b=>b.onclick=()=>{
 const st=listState[name],k=b.dataset.sort;
 st.direction=st.sort===k&&st.direction==='desc'?'asc':'desc';st.sort=k;st.offset=0;
 parent.querySelectorAll('[data-sort]').forEach(h=>h.querySelector('.sort-chevron').textContent=h.dataset.sort===st.sort?(st.direction==='asc'?'↑':'↓'):'↕');
 fetchList(name);
});parent.querySelector('[data-size]').onchange=e=>{listState[name].limit=+e.target.value;listState[name].offset=0;fetchList(name)};const filter=parent.querySelector('[data-filter]');if(filter)filter.onchange=e=>{d.params.status_filter=e.target.value;listState[name].offset=0;fetchList(name)};const search=parent.querySelector('[data-search]');if(search)search.oninput=e=>{clearTimeout(listState[name].timer);listState[name].timer=setTimeout(()=>{listState[name].search=e.target.value.trim();listState[name].offset=0;fetchList(name)},350)};parent.querySelector('[data-prev]').onclick=()=>{listState[name].offset=Math.max(0,listState[name].offset-listState[name].limit);fetchList(name)};parent.querySelector('[data-next]').onclick=()=>{listState[name].offset+=listState[name].limit;fetchList(name)};}
async function fetchList(name){ensureList(name);const st=listState[name],d=layouts[name],el=$('list-'+name);if(!el)return;const args={mode:state.mode,limit:st.limit,offset:st.offset,...d.params};args.sort=st.sort;args.direction=st.direction;if(st.search)args.search=st.search;try{const r=await api(`list/${d.table}?${query(args)}`);let body=el.querySelector('[data-rows]');body.innerHTML=r.rows.length?r.rows.map(row=>'<tr>'+d.row(row)+'</tr>').join(''):`<tr><td colspan="${d.cols.length}" class="empty">Sin resultados</td></tr>`;el.querySelector('[data-counter]').textContent=r.total?`${r.offset+1}–${r.offset+r.rows.length} de ${fmt(r.total,0)}`:'0 resultados';el.querySelector('[data-prev]').disabled=st.offset===0;el.querySelector('[data-next]').disabled=st.offset+st.limit>=r.total;}catch(e){el.querySelector('[data-rows]').innerHTML=`<tr><td colspan="${d.cols.length}" class="empty">${escapeHTML(e.message)}</td></tr>`;}}
async function refreshTables(){const mapping={top:['top'],shadow:['shadow'],research:['research','rounds'],promising:['promising','candidate_reviews'],trades:['trades','shadow_trades'],open_positions:['positions','shadow_positions'],manager:['membership_events','manager_scores','portfolio_events','manager_samples','counterfactuals','manager_portfolio_decisions','selection_correlations'],events:['events']};await Promise.all((mapping[state.view]||[]).map(fetchList));}

let corrPage=0,corrSize=25;
const pctCorr=v=>v==null?'N/D':fmt(100*v,1)+'%';
const corrPaint=v=>v==null?'corr-unknown':v<=-.50?'corr-negative':Math.abs(v)<.50?'corr-neutral':v>=.90?'corr-high':v>=.65?'corr-mid':'corr-low';
function renderCorrMatrix(target,matrix,label){
  const ids=matrix?.ids||[],cells=matrix?.cells||[];
  if(!ids.length){target.innerHTML='<div class="empty">Sin modelos en esta etapa.</div>';return;}
  let h=`<div class="tiny corr-matrix-label">${escapeHTML(label)} · ${ids.length} modelos · celda = Pearson reciente</div><table class="corr-table"><thead><tr><th>ID</th>${ids.map(id=>`<th>#${id}</th>`).join('')}</tr></thead><tbody>`;
  ids.forEach((mid,i)=>{h+=`<tr><th>#${mid}</th>`;ids.forEach((_,j)=>{
    const c=cells[i]?.[j],r=c?.recent||c,s=c?.structural,b=c?.robustness;
    const v=r?.pearson??c?.pearson??null;
    const title=`Pearson ${matrix.windows?.recent_bars||288}: ${v==null?'N/D':fmt(v,3)} · ${matrix.windows?.structural_bars||2000}: ${s?.pearson==null?'N/D':fmt(s.pearson,3)} · Robustez 9 tramos: ${b?.pearson==null?'N/D':fmt(b.pearson,3)} · Solapamiento pérdidas: ${c?.loss_overlap==null?'N/D':fmt(c.loss_overlap,3)} · Correlación pérdidas: ${r?.downside_pearson==null?'N/D':fmt(r.downside_pearson,3)} · Pérdida simultánea: ${r?.joint_loss_rate==null?'N/D':fmt(r.joint_loss_rate,3)} · N=${r?.observations??c?.observations??0} · ${c?.source||'N/D'}`;
    h+=`<td class="${corrPaint(v)}" title="${escapeHTML(title)}">${v==null?'N/D':fmt(v,2)}</td>`;
  });h+='</tr>'});h+='</tbody></table>';target.innerHTML=h;
}
async function fetchCorrelation(){
  const target=$('corrMatrix'),shadowTarget=$('corrShadowMatrix'),table=$('corrCandidates');if(!target||!table)return;
  try{
    const d=await api('correlation?'+query({mode:state.mode,limit:corrSize,offset:corrPage*corrSize}));
    const p=d.portfolio||{};
    $('corrInfo').textContent=`Ventanas ${d.top.windows?.recent_bars||288}/${d.top.windows?.structural_bars||2000} velas · robustez 9 tramos · umbral de aviso ${fmt(d.duplicate_limit,2)}`;
    if($('corrPortfolio'))$('corrPortfolio').innerHTML=`<div><span>LONG abierto</span><strong>${fmt(p.long_notional,2)} USDC · ${p.long_positions||0} posiciones</strong></div><div><span>SHORT abierto</span><strong>${fmt(p.short_notional,2)} USDC · ${p.short_positions||0} posiciones</strong></div><div><span>Desequilibrio direccional</span><strong>${fmt(100*(p.directional_imbalance||0),1)}%</strong></div><div><span>Pares Pearson ≥ 0,90</span><strong>${p.high_corr_090||0} / ${p.pairs||0}</strong></div><div><span>Pearson medio reciente</span><strong>${p.mean_recent_pearson==null?'N/D':fmt(p.mean_recent_pearson,3)}</strong></div><div><span>Solapamiento medio de pérdidas</span><strong>${p.mean_loss_overlap==null?'N/D':fmt(p.mean_loss_overlap,3)}</strong></div>`;
    renderCorrMatrix(target,d.top,'TOP 20');
    if(shadowTarget)renderCorrMatrix(shadowTarget,d.shadow,'SHADOW');
    let html=`<div class="list-controls"><span class="tiny">${d.total} candidatas cualificadas / SHADOW / retiradas</span><label>Filas <select id="corrSize"><option>25</option><option>50</option><option>100</option></select></label></div><div class="table-scroll"><table><thead><tr><th>Modelo</th><th>Estado</th><th>Robustez neta</th><th>Pearson 288</th><th>Pearson 2000</th><th>Pearson 9 tramos</th><th>Solapamiento pérdidas</th><th>Referencia TOP</th><th>Fuente</th></tr></thead><tbody>`;
    html+=d.candidates.length?d.candidates.map(r=>`<tr><td><button class="inspect" data-inspect="${r.id}">#${r.id} ↗</button></td><td>${badge(r.status)}</td><td>${sign(r.val_pnl)}</td><td>${r.recent_max_pearson==null?'N/D':fmt(r.recent_max_pearson,3)}</td><td>${r.structural_max_pearson==null?'N/D':fmt(r.structural_max_pearson,3)}</td><td>${r.robustness_max_pearson==null?'N/D':fmt(r.robustness_max_pearson,3)}</td><td>${r.mean_loss_overlap==null?'N/D':fmt(r.mean_loss_overlap,3)}</td><td>${r.most_similar==null?'—':'#'+r.most_similar}</td><td>${escapeHTML(r.source||'—')}</td></tr>`).join(''):'<tr><td class="empty" colspan="9">Sin candidatas</td></tr>';
    html+='</tbody></table></div>';
    html+=`<div class="pager"><span>${d.total?`${d.offset+1}–${d.offset+d.candidates.length} de ${d.total}`:'0 modelos'}</span><button id="corrPrev" ${corrPage===0?'disabled':''}>Anterior</button><button id="corrNext" ${(corrPage+1)*corrSize>=d.total?'disabled':''}>Siguiente</button></div>`;
    table.innerHTML=html;$('corrSize').value=String(corrSize);
    $('corrSize').onchange=e=>{corrSize=+e.target.value;corrPage=0;fetchCorrelation()};
    $('corrPrev').onclick=()=>{corrPage=Math.max(0,corrPage-1);fetchCorrelation()};
    $('corrNext').onclick=()=>{corrPage++;fetchCorrelation()};
  }catch(e){target.innerHTML='<div class="empty">'+escapeHTML(e.message)+'</div>';if(shadowTarget)shadowTarget.innerHTML='<div class="empty">'+escapeHTML(e.message)+'</div>'}
}

function tradeTable(data){const tbody=data.trades.length?data.trades.map(t=>`<tr><td>${t.trade_no}</td><td>${escapeHTML(t.side)}</td><td>${tm(t.opened_ts)}</td><td>${tm(t.closed_ts)}</td><td>${fmt(t.entry,2)}</td><td>${fmt(t.exit,2)}</td><td>${sign(t.net,5)}</td><td>${fmt(t.equity,4)}</td><td>${escapeHTML(t.reason)}</td></tr>`).join(''):'<tr><td colspan="9" class="empty">Sin cierres todavía</td></tr>';return `<div class="table-scroll"><table><thead><tr><th>Trade</th><th>Lado</th><th>Hora apertura</th><th>Hora cierre</th><th>Entrada</th><th>Salida</th><th>Net USDC</th><th>Equity</th><th>Motivo</th></tr></thead><tbody>${tbody}</tbody></table></div><div class="pager"><span>${data.total?`${data.offset+1}–${data.offset+data.trades.length} de ${data.total}`:'0 trades'}</span><button id="modalPrev" ${data.offset===0?'disabled':''}>Anterior</button><button id="modalNext" ${data.offset+data.limit>=data.total?'disabled':''}>Siguiente</button></div>`;}
const inspectedFormula=new Map();
async function showModelFamily(mid,tick){
 try{
  const cacheKey=`${state.mode}:${mid}`;
  let d=inspectedFormula.get(cacheKey);
  if(!d){d=await api(`models/${mid}?${query({mode:state.mode})}`);inspectedFormula.set(cacheKey,d);}
  if(tick!==modalCounter)return;
  const kind=({'symbolic':'INDICADOR INVENTADO','indicator':'INDICADOR PARAMÉTRICO','neural':'PPO NEURONAL'})[d.policy_type]||'ESTRATEGIA';
  $('modalStats').insertAdjacentHTML('beforeend',`<span>Familia: <b>${kind}</b></span>`);
  if(d.policy_type==='symbolic' && d.symbolic_formula){
   $('tradeListing').insertAdjacentHTML('afterbegin',`<details class="compact-help"><summary>Fórmula inventada (${Number(d.symbolic_nodes)||0} nodos)</summary><code>${escapeHTML(d.symbolic_formula)}</code></details>`);
  }
 }catch(_){/* No alterar la curva por un fallo de metadatos opcionales. */}
}
let modalCounter=0;
async function showInspector(mid,stage='oos',reset=true){if(stage==='robustness')return showRobustness(mid);const tick=++modalCounter;if(reset)state.modalPage=0;state.modalId=mid;state.modalStage=stage;$('downloadNeuralModel').href=`/api/models/${mid}/download?${query({mode:state.mode})}`;$('downloadNeuralModel').download=`NeuralLeague_modelo_${mid}_${state.mode}.zip`;$('modal').classList.remove('hidden');$('modalName').textContent='Modelo #'+mid;$('stageTabs').querySelectorAll('button').forEach(b=>b.classList.toggle('selected',b.dataset.stage===stage));$('tradeChart').innerHTML='<div class="empty">Cargando curva…</div>';$('tradeListing').innerHTML='';try{const d=await api(`models/${mid}/equity-by-trade?${query({mode:state.mode,stage,limit:25,offset:state.modalPage*25})}`);if(tick!==modalCounter)return;$('modalStats').innerHTML=`<span>Etapa: <b>${stage.toUpperCase()}</b></span><span>Cierres: <b>${d.closed}</b></span><span>Neto: ${sign(d.total_net,5)}</span><span>Equity realizada: <b>${fmt(d.final_equity,4)}</b></span><span>DD cierres: <b>${fmt(100*d.drawdown_realized,2)}%</b></span>`;chart('tradeChart',d.points,['equity'],['#3de2c6'],'trade_no');$('tradeListing').innerHTML=tradeTable(d);$('csvModel').href=`/api/models/${mid}/equity-by-trade.csv?${query({mode:state.mode,stage})}`;$('modalPrev').onclick=()=>{state.modalPage--;showInspector(mid,stage,false)};$('modalNext').onclick=()=>{state.modalPage++;showInspector(mid,stage,false)};showModelFamily(mid,tick);}catch(e){if(tick===modalCounter){$('tradeChart').innerHTML='<div class="empty">'+escapeHTML(e.message)+'</div>';$('tradeListing').innerHTML='';}}}
async function showRobustness(mid){
  const tick=++modalCounter;
  state.modalId=mid;state.modalStage='robustness';
  $('modal').classList.remove('hidden');$('modalName').textContent='Modelo #'+mid;
  $('stageTabs').querySelectorAll('button').forEach(b=>b.classList.toggle('selected',b.dataset.stage==='robustness'));
  $('tradeChart').innerHTML='<div class="empty">Cargando nueve pruebas históricas…</div>';
  $('tradeListing').innerHTML='';$('modalStats').innerHTML='';
  $('downloadNeuralModel').href=`/api/models/${mid}/download?${query({mode:state.mode})}`;
  $('csvModel').href=`/api/models/${mid}/robustness.csv?${query({mode:state.mode})}`;
  try{
    const d=await api(`models/${mid}/robustness?${query({mode:state.mode})}`);
    if(tick!==modalCounter)return;
    if(!d.available){$('tradeChart').innerHTML=`<div class="empty">${escapeHTML(d.message)}</div>`;return;}
    $('modalStats').innerHTML=`<span>Universo visible: <b>${fmt(d.total_bars,0)} evaluadas</b></span><span>Pruebas: <b>${d.segments} tramos</b></span><span>Beneficio neto agregado: ${sign(d.combined_pnl,5)}</span><span>Cierres: <b>${d.combined_trades}</b></span><span>DD virtual: <b>${fmt(d.combined_dd*100,2)}%</b></span><span>Resultado: <b>${d.approved?'APTA':'RECHAZADA'}</b></span>`;
    chart('tradeChart',d.points,['equity'],['#3de2c6'],'bar_index');
    let html='<details class="compact-help"><summary>Sobre la curva</summary><p>'+escapeHTML(d.chart_note)+'</p></details>';
    html+='<div class="table-scroll"><table><thead><tr><th>Prueba</th><th>Origen</th><th>Inicio</th><th>Fin</th><th>Velas</th><th>Cierres</th><th>Neto USDC</th><th>DD</th></tr></thead><tbody>';
    html+=d.tests.map(t=>`<tr><td>${t.segment_no}</td><td>${t.kind==='OOS_RECIENTE'?'OOS reciente':'Histórica aleatoria'}</td><td>${tm(t.start_ts)}</td><td>${tm(t.end_ts)}</td><td>${t.actual_bars!=null&&t.actual_bars<t.bars?`${t.actual_bars}/${t.bars} (STOP)`:t.bars}</td><td>${t.trades}</td><td>${sign(t.pnl,5)}</td><td>${fmt(100*t.drawdown,2)}%</td></tr>`).join('');
    $('tradeListing').innerHTML=html+'</tbody></table></div>';
    showModelFamily(mid,tick);
  }catch(e){if(tick===modalCounter)$('tradeChart').innerHTML='<div class="empty">'+escapeHTML(e.message)+'</div>';}
}
const labFieldSpec=[
 ['interval','Temporalidad',null,null,null],
 ['lab_neural_fraction','PPO neuronal (fracción)',0,1,.05],
 ['lab_symbolic_fraction','Indicador inventado (fracción)',0,1,.05],
 ['lab_universe_bars','Histórico (velas)',150,1000000,1],
 ['lab_warmup_bars','Inicio (velas)',60,1000000,1],
 ['train_bars','Velas TRAIN',24,100000,1],
 ['oos_bars','OOS (velas)',24,100000,1],
 ['robust_blocks','Tramos',1,50,1],
 ['robust_block_bars','Velas / tramo',16,20000,1],
 ['lab_bars_per_tick','Avance / ciclo',1,10000,1],
 ['lab_tick_seconds','Segundos / ciclo',0,3600,.1],
 ['lab_research_every_bars','Investigar cada N velas',1,100000,1],
 ['lab_manager_every_bars','Gestora cada N velas',1,1000,1],
 ['lab_future_horizon_bars','Horizonte futuro',12,50000,1],
 ['lab_explore_rate','Exploración IA',0,1,.01],
 ['lab_max_research_bars','Histórico visible máximo',100,500000,1],
 ['lab_holdout_fraction','Holdout final',.05,.4,.01]
];
async function loadLaboratoryConfig(){
 try{
  // La interfaz antigua no incluye Temporalidad ni familias. Si el servidor
  // y el JavaScript no coinciden, mostrar un error explícito antes de guardar.
  const revision=await api('ui-version');
  if(revision.ui_revision!==UI_REVISION){
    $('labUiRevision').textContent='ERROR: interfaz '+UI_REVISION+' y servidor '+revision.ui_revision+' no coinciden. Cierra los procesos antiguos y recarga.';
    $('labSave').disabled=true;
    return;
  }
  $('labUiRevision').textContent=`Interfaz ${UI_REVISION} · Servidor ${revision.ui_revision} · Instalación ${revision.installation_id}`;
  const d=await api('laboratory/config');
  $('labFields').innerHTML=labFieldSpec.map(([key,label,min,max,step])=>key==='interval'
    ?`<label>${escapeHTML(label)}<select id="lcfg-interval">${['5m','15m','30m','1h','4h','8h','1d','1w'].map(v=>`<option value="${v}" ${d.interval===v?'selected':''}>${({"5m":"5M","15m":"15M","30m":"30M","1h":"1H","4h":"4H","8h":"8H","1d":"1D","1w":"1S"})[v]}</option>`).join('')}</select></label>`
    :`<label>${escapeHTML(label)}<input id="lcfg-${key}" type="number" step="${step}" min="${min}" max="${max}" value="${d[key]}"></label>`).join('');
  if(!['lcfg-interval','lcfg-lab_neural_fraction','lcfg-lab_symbolic_fraction'].every(id=>$(id))){
    throw new Error('Faltan los nuevos campos. El formulario se ha cargado parcialmente.');
  }
  const ppo=Number(d.lab_neural_fraction||0), sym=Number(d.lab_symbolic_fraction||0);
  $('labLocked').textContent=d.locked?'Configuración bloqueada por datos o rondas ya existentes':`PPO ${Math.round(ppo*100)} % · Paramétricos ${Math.round(Math.max(0,1-ppo-sym)*100)} % · Inventados ${Math.round(sym*100)} %`;
  const preset={
   '5m':[200000,50000,2000,2000,8,2000,2000,200000],
   '15m':[60000,20000,1800,1800,8,1500,1000,60000],
   '30m':[30000,10000,1000,1000,6,1000,800,30000],
   '1h':[15000,5000,800,800,5,600,400,15000],
   '4h':[6000,1800,400,400,4,200,200,6000],
   '8h':[4000,1100,300,300,4,100,120,4000],
   '1d':[1400,500,120,120,4,50,50,1400],
   '1w':[156,112,32,24,2,16,12,156]
  };
  $('lcfg-interval').onchange=e=>{
    if(d.locked)return;
    const keys=['lab_universe_bars','lab_warmup_bars','train_bars','oos_bars','robust_blocks','robust_block_bars','lab_future_horizon_bars','lab_max_research_bars'];
    keys.forEach((key,i)=>{$('lcfg-'+key).value=preset[e.target.value][i]});
    notify('Valores iniciales orientativos para '+e.target.value+'. Comprueba la disponibilidad real en Binance.');
  };
  $('labSave').disabled=d.locked;
  $('labFields').querySelectorAll('input,select').forEach(input=>input.disabled=d.locked);
  if(!d.locked){
   const updateMix=()=>{
    const ppo=Number($('lcfg-lab_neural_fraction').value),sym=Number($('lcfg-lab_symbolic_fraction').value);
    $('labLocked').textContent=ppo+sym>1.000000001?'ERROR: PPO + inventados supera 100 %':
      `PPO ${Math.round(ppo*100)} % · Paramétricos ${Math.round(Math.max(0,1-ppo-sym)*100)} % · Inventados ${Math.round(sym*100)} %`;
   };
   $('lcfg-lab_neural_fraction').addEventListener('input',updateMix);
   $('lcfg-lab_symbolic_fraction').addEventListener('input',updateMix);
  }
 }catch(e){$('labUiRevision').textContent='ERROR de configuración: '+e.message;notify(e.message)}
}
async function saveLaboratoryConfig(){
 const d={};for(const [key] of labFieldSpec){const el=$('lcfg-'+key);d[key]=key==='interval'?el.value:Number(el.value)}
 if(d.lab_neural_fraction+d.lab_symbolic_fraction>1.00000001){notify('La suma de PPO e indicadores inventados no puede superar el 100 %');return;}
 try{const r=await api('laboratory/config','POST',d);notify(r.message);await loadLaboratoryConfig()}catch(e){notify(e.message)}
}
async function refreshLaboratory(){
 if(!$('labStats'))return;
 try{
  const d=await api('laboratory/status'),e=d.evaluator||{};
  const processed=d.bars_processed||0,total=d.total_replay||0;
  $('labPhase').textContent=d.virtual_ts?'Reproducción virtual · '+tm(d.virtual_ts):'Antes del reloj virtual';
  $('labStats').innerHTML=[
  ['Histórico descargado',fmt(d.downloaded,0)+' / '+fmt(d.universe_requested,0)+' velas'],
  ['Progreso',fmt(processed,0)+' / '+fmt(total,0)+' ('+fmt(total?100*processed/total:0,1)+' %)'],
  ['Reloj virtual',tm(d.virtual_ts)],
  ['Predicciones',fmt(e.candidates||0,0)],
  ['Resueltas',fmt(e.resolved||0,0)],
  ['Aún pendientes',fmt(e.pending||0,0)],
  ['Evaluadora',e.trained?'MODELO APRENDIDO ('+fmt(e.labels||0,0)+' etiquetas)':'EXPLORACIÓN INICIAL'],
  ['Instantes distintos',fmt(e.epochs||0,0)],
  ['TOP / SHADOW',d.top+' / '+d.shadow],
  ['Progenitores',fmt(d.families||0,0)],
  ['Temporalidad',String(d.interval||'5m').toUpperCase()],
  ['PPO / Paramétrico / Inventado',fmt(100*(d.neural_fraction??1),0)+'% / '+fmt(100*(d.parametric_fraction??0),0)+'% / '+fmt(100*(d.symbolic_fraction??0),0)+'%']
  ].map(([k,v])=>`<div><span>${escapeHTML(k)}</span><strong>${escapeHTML(v)}</strong></div>`).join('');
  if($('labQuality')){
    const q=d.diagnostics||{},a=q.v56_selected||{},b=q.v55_legacy_approved||{};
    $('labQuality').innerHTML=[
      ['Error predicción neta',q.forecast_mae_net==null?'Sin etiquetas':fmt(q.forecast_mae_net,4)+' USDC MAE'],
      ['Brier de éxito',q.brier_success==null?'Sin etiquetas':fmt(q.brier_success,4)],
      ['Seleccionadas IA: neto posterior',a.mean_future_net==null?'—':sign(a.mean_future_net,4)+' ('+a.n+')'],
      ['V5.5: neto posterior',b.mean_future_net==null?'—':sign(b.mean_future_net,4)+' ('+b.n+')'],
      ['Rescates acertados',fmt(q.recovered_good||0,0)],
      ['Holdout final (inicio)',tm(d.holdout_start_ts)],
      ['Holdout beneficio neto',(d.holdout?.net_usdc==null?'—':sign(d.holdout.net_usdc,4))],
      ['Holdout DD',(d.holdout?.drawdown==null?'—':fmt(100*d.holdout.drawdown,2)+' %')]
    ].map(([k,v])=>`<div><span>${escapeHTML(k)}</span><strong>${v}</strong></div>`).join('');
  }
  if($('labResearchDiagnostics')){
    try{
      const m=await api('laboratory/diagnostics'),sel=m.selection||{},gen=m.generator||{};
      const cell=x=>x==null?'—':sign(x,4);
      const policy=(label,x)=>`<tr><td>${label}</td><td>${x?.n??0}</td><td>${cell(x?.mean_net)}</td><td>${x?.success_rate==null?'—':fmt(100*x.success_rate,1)+'%'}</td></tr>`;
      let html='<div class="diagnostic-grid">';
      html+=`<div><h4>IA vs exploración aleatoria</h4><table><thead><tr><th>Grupo</th><th>N</th><th>Neto medio</th><th>Éxito</th></tr></thead><tbody>${policy('IA aprendida',sel.aprendida)}${policy('Aleatoria',sel.exploracion_aleatoria)}${policy('Exploración inicial',sel.exploracion_inicial)}</tbody></table></div>`;
      html+=`<div><h4>Calidad de candidatos</h4><table><thead><tr><th>Familia</th><th>N</th><th>Neto medio</th><th>% positivo</th></tr></thead><tbody>${Object.entries(gen.by_family||{}).map(([k,v])=>`<tr><td>${escapeHTML(k)}</td><td>${v.n}</td><td>${cell(v.mean_net)}</td><td>${v.positive_rate==null?'—':fmt(v.positive_rate*100,1)+'%'}</td></tr>`).join('')}</tbody></table></div>`;
      html+=`<div><h4>Ranking predictivo</h4><table><thead><tr><th>Quintil</th><th>Predicho</th><th>Real</th><th>N</th></tr></thead><tbody>${(m.predictive_ranking||[]).map(q=>`<tr><td>${q.quantile}/5</td><td>${cell(q.predicted_net)}</td><td>${cell(q.mean_net)}</td><td>${q.n}</td></tr>`).join('')||'<tr><td colspan="4">Sin evidencia suficiente</td></tr>'}</tbody></table></div>`;
      html+=`<div><h4>Resultado por fecha de decisión</h4><table><thead><tr><th>Desde</th><th>Hasta</th><th>Neto medio</th><th>N</th></tr></thead><tbody>${(m.chronological||[]).map(q=>`<tr><td>${tm(q.from_ts)}</td><td>${tm(q.to_ts)}</td><td>${cell(q.mean_net)}</td><td>${q.n}</td></tr>`).join('')||'<tr><td colspan="4">Sin etiquetas aprendidas</td></tr>'}</tbody></table></div>`;
      html+='</div><p class="tiny">Grupos descriptivos con horizontes solapados. El holdout y A/B siguen siendo la validación.</p>';
      $('labResearchDiagnostics').innerHTML=html;
    }catch(e){$('labResearchDiagnostics').textContent=e.message;}
  }
  const r=await api('laboratory/predictions?limit=40');
  const head='<table><thead><tr><th>Modelo</th><th>Decisión</th><th>Pronóstico neto</th><th>Prob. éxito</th><th>Neto futuro</th><th>DD futuro</th><th>Estado</th><th>Fecha decisión</th></tr></thead><tbody>';
  $('labPredictions').innerHTML=head+(r.rows.length?r.rows.map(x=>`<tr><td>#${x.model_id}</td><td>${x.selected?'OBSERVAR':'NO PRIORIZAR'} · ${escapeHTML(x.selection_reason)}</td><td>${sign(x.forecast.net,3)}</td><td>${x.forecast.success_probability==null?'—':fmt(100*x.forecast.success_probability,1)+'%'}</td><td>${sign(x.actual_net,3)}</td><td>${x.actual_dd==null?'—':fmt(100*x.actual_dd,2)+'%'}</td><td>${escapeHTML(x.resolution)}</td><td>${tm(x.decision_ts)}</td></tr>`).join(''):'<tr><td colspan="8">Sin predicciones</td></tr>')+'</tbody></table>';
 }catch(e){$('labStats').innerHTML='<div class="empty">'+escapeHTML(e.message)+'</div>'}
}
function setupSystem(cfg){$('direction').value=cfg.direction;$('direction').disabled=cfg.direction_locked;$('saveDirection').disabled=cfg.direction_locked;$('directionHelp').textContent=cfg.direction_locked?'Dirección bloqueada: motor activo o liga con historial.':'Selecciona y guarda antes de iniciar desde cero.';$('settings').innerHTML=Object.entries(cfg).filter(([k])=>k!=='direction'&&k!=='direction_locked').map(([k,v])=>`<div><span>${escapeHTML(k.replaceAll('_',' ').toUpperCase())}</span>${escapeHTML(String(v))}</div>`).join('');const tables=['models','rounds','trades','shadow_trades','historical_trades','global_equity','portfolio_events','membership_events','manager_samples','manager_weights','manager_scores','counterfactuals','counterfactual_weights','cf_horizon_results','cf_horizon_weights','robustness_summary','robustness_segments','positions','shadow_positions','selection_correlations','manager_portfolio_decisions','candidate_pool','candidate_reviews','evaluator_predictions','lineage_v56','decisions','events'];$('exports').innerHTML=`<a class="btn" href="/api/backup?mode=${state.mode}">Copia completa (incluye LAB si aplica)</a>`+tables.map(t=>`<a class="btn" href="/api/export/${t}?mode=${state.mode}">${t}.csv</a>`).join('');}
async function loadSystem(){const mode=state.mode;const cfg=await api('config?'+query({mode}));if(mode===state.mode)setupSystem(cfg);}
async function saveDirection(){const mode=state.mode;const direction=$('direction').value;$('saveDirection').disabled=true;try{const d=await api('config/direction','POST',{mode,direction});notify(d.message);await loadSystem();}catch(e){notify(e.message);try{await loadSystem()}catch(_){}}}
async function refresh(){if(state.loading)return;state.loading=true;try{const d=await api('snapshot?mode='+state.mode);updateSnapshot(d);if(d.worker?.process_alive||d.rounds>0||d.models>0){$('direction').disabled=true;$('saveDirection').disabled=true;}if(state.view==='correlation')await fetchCorrelation();else if(state.view==='laboratory')await refreshLaboratory();else if(state.view!=='overview'&&state.view!=='system')await refreshTables();}catch(e){notify(e.message)}finally{state.loading=false;}}
async function commandAction(uri,body){try{const d=await api(uri,'POST',body);notify(d.message||'Comando procesado');setTimeout(refresh,900)}catch(e){notify(e.message);}}
const NAV_PREF='neural_league_sidebar_collapsed';
function isNarrow(){return window.matchMedia('(max-width:900px)').matches;}
function syncSidebar(){
 const root=$('appLayout'),toggle=$('sidebarToggle');
 if(isNarrow()){
   root.classList.remove('sidebar-collapsed');
   const open=root.classList.contains('sidebar-open');
   toggle.setAttribute('aria-expanded',String(open));
   toggle.title=open?'Cerrar menú':'Abrir menú';toggle.setAttribute('aria-label',toggle.title);
 }else{
   root.classList.remove('sidebar-open');
   root.classList.toggle('sidebar-collapsed',localStorage.getItem(NAV_PREF)==='1');
   const expanded=!root.classList.contains('sidebar-collapsed');
   toggle.setAttribute('aria-expanded',String(expanded));
   toggle.title=expanded?'Contraer menú':'Expandir menú';toggle.setAttribute('aria-label',toggle.title);
 }
}
function toggleSidebar(){
 if(isNarrow())$('appLayout').classList.toggle('sidebar-open');
 else localStorage.setItem(NAV_PREF,$('appLayout').classList.contains('sidebar-collapsed')?'0':'1');
 syncSidebar();
}
let errorCheckAt=0,errorKey='';
async function updateErrorPanel(worker){
 const panel=$('errorPanel');
 const isError=worker?.mode===state.mode&&worker.stage==='ERROR';
 panel.classList.toggle('hidden',!isError);
 if(!isError){errorKey='';return;}
 const key=worker.mode+'|'+worker.heartbeat_ms;
 if(errorKey===key&&Date.now()-errorCheckAt<15000)return;
 errorKey=key;errorCheckAt=Date.now();
 try{
  const info=await api('last-error?'+query({mode:state.mode}));
  if(errorKey===key)$('errorLog').textContent=info.error||'Sin detalle en el registro. Consulta logs/worker_console.log';
 }catch(e){$('errorLog').textContent=e.message;}
}
window.addEventListener('DOMContentLoaded',()=>{ syncSidebar();$('sidebarToggle').onclick=toggleSidebar;$('sidebarBackdrop').onclick=()=>{$('appLayout').classList.remove('sidebar-open');syncSidebar();};window.addEventListener('resize',syncSidebar);$('mode').value=state.mode;document.querySelectorAll('[data-view]').forEach(b=>b.onclick=()=>{view(b.dataset.view);if(isNarrow()){$('appLayout').classList.remove('sidebar-open');syncSidebar();}});document.querySelectorAll('[data-linkview]').forEach(b=>b.onclick=e=>{e.preventDefault();view(b.dataset.linkview)});$('mode').onchange=async e=>{state.mode=e.target.value;localStorage.setItem('nl_v5_mode',state.mode);for(const st of Object.values(listState)){st.offset=0;}await refresh();try{await loadSystem()}catch(_){} };$('saveDirection').onclick=saveDirection;$('labSave').onclick=saveLaboratoryConfig;$('labReload').onclick=loadLaboratoryConfig;$('labReset').onclick=async()=>{if(!confirm('Eliminar SOLO las bases y el histórico del laboratorio. ¿Continuar?'))return;try{const d=await api('laboratory/reset','POST',{confirmation:'BORRAR_LABORATORIO'});notify(d.message);await loadLaboratoryConfig();await refreshLaboratory()}catch(e){notify(e.message)}};$('start').onclick=()=>commandAction('start',{mode:state.mode});$('stop').onclick=()=>commandAction('stop');$('newRound').onclick=()=>commandAction('train-now');document.addEventListener('click',e=>{const b=e.target.closest('[data-inspect]');if(b)showInspector(+b.dataset.inspect)});$('closeModal').onclick=()=>{$('modal').classList.add('hidden');modalCounter++};$('modal').onclick=e=>{if(e.target.id==='modal'){$('modal').classList.add('hidden');modalCounter++}};document.addEventListener('keydown',e=>{if(e.key==='Escape'){$('modal').classList.add('hidden');$('appLayout').classList.remove('sidebar-open');syncSidebar();modalCounter++}});$('stageTabs').querySelectorAll('button').forEach(b=>b.onclick=()=>showInspector(state.modalId,b.dataset.stage,true));loadSystem().catch(e=>notify(e.message));refresh();setInterval(refresh,5500);});
