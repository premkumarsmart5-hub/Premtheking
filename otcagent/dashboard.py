"""Phone-friendly animated web dashboard (standard library only - works in Termux).

Open http://127.0.0.1:8080 in your phone browser while a live command runs with --dashboard.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STATE = {"latest": None, "history": [], "best": None}
ON_SELECT = None  # set by the live command: fn(assets, expiry) -> (ok, message)
ROUTES = {}       # extra POST routes: path -> fn(body: dict) -> (ok, payload)
GET_ROUTES = {}   # extra GET routes: path -> fn() -> payload
LOCK = threading.Lock()

PAGE = r"""<!doctype html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name=theme-color content="#0b0e14">
<title>Forex Signal Agent</title>
<style>
:root{--bg:#0b0e14;--card:#141925;--card2:#1a2030;--line:#252c3d;--txt:#e9edf5;--mut:#8b95a8;
--call:#22c55e;--put:#ef4444;--warn:#f59e0b;--acc:#60a5fa}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--txt);font:15px/1.4 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;
min-height:100vh;padding:16px 16px 40px;overflow-x:hidden}
body:before{content:"";position:fixed;inset:-40%;z-index:-1;pointer-events:none;
background:radial-gradient(circle at 30% 20%,#1d4ed833,transparent 40%),radial-gradient(circle at 80% 70%,#7c3aed22,transparent 45%);
animation:drift 18s ease-in-out infinite alternate}
@keyframes drift{to{transform:translate(6%,4%) rotate(8deg)}}
.top{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:14px}
.brand{display:flex;align-items:center;gap:10px}
.logo{width:36px;height:36px;border-radius:11px;display:grid;place-items:center;font-weight:800;
background:linear-gradient(135deg,#3b82f6,#8b5cf6);box-shadow:0 6px 20px #3b82f655}
h1{font-size:17px;font-weight:700;letter-spacing:.2px}
.sub{color:var(--mut);font-size:12.5px}
.live{display:flex;align-items:center;gap:7px;font-size:12px;color:var(--mut);background:var(--card);
padding:6px 11px;border-radius:99px;border:1px solid var(--line)}
.dot{width:8px;height:8px;border-radius:50%;background:var(--call);box-shadow:0 0 0 0 #22c55e99;animation:ping 1.6s infinite}
.dot.off{background:var(--warn);box-shadow:none;animation:none}
@keyframes ping{0%{box-shadow:0 0 0 0 #22c55e88}70%{box-shadow:0 0 0 10px #22c55e00}100%{box-shadow:0 0 0 0 #22c55e00}}
.card{background:linear-gradient(180deg,var(--card),#121723);border:1px solid var(--line);border-radius:20px;
padding:16px;margin-bottom:12px;animation:rise .5s ease both}
@keyframes rise{from{opacity:0;transform:translateY(10px)}}
.hero{display:flex;align-items:center;justify-content:space-between;gap:12px}
.pair{font-size:22px;font-weight:800;letter-spacing:.5px}
.price{font-size:28px;font-weight:700;font-variant-numeric:tabular-nums;transition:color .4s}
.price.up{color:var(--call)}.price.dn{color:var(--put)}
.meta{color:var(--mut);font-size:12.5px;margin-top:2px}
.ring{position:relative;width:74px;height:74px;flex:none}
.ring svg{transform:rotate(-90deg)}
.ring .bg{stroke:var(--line)}.ring .fg{stroke:var(--acc);stroke-linecap:round;transition:stroke-dashoffset 1s linear}
.ring b{position:absolute;inset:0;display:grid;place-items:center;font-size:16px;font-variant-numeric:tabular-nums}
.ring small{position:absolute;bottom:-16px;left:0;right:0;text-align:center;color:var(--mut);font-size:10.5px}
.sig{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:10px}
.s{position:relative;overflow:hidden;border-radius:18px;padding:16px;text-align:center;background:var(--card2);
border:1px solid var(--line);transition:transform .3s}
.s .exp{color:var(--mut);font-size:12px;text-transform:uppercase;letter-spacing:1px}
.s .act{font-size:30px;font-weight:900;margin:6px 0 2px;letter-spacing:1px}
.s .why{color:var(--mut);font-size:12px;min-height:16px}
.s.CALL{border-color:#22c55e88;background:radial-gradient(circle at 50% 0,#22c55e33,var(--card2) 70%);animation:glowG 1.8s ease-in-out infinite}
.s.PUT{border-color:#ef444488;background:radial-gradient(circle at 50% 100%,#ef444433,var(--card2) 70%);animation:glowR 1.8s ease-in-out infinite}
.s.CALL .act{color:var(--call)}.s.PUT .act{color:var(--put)}.s.NO .act{color:#5d6679;font-size:19px;white-space:nowrap}
@keyframes glowG{50%{box-shadow:0 0 28px #22c55e55}}@keyframes glowR{50%{box-shadow:0 0 28px #ef444455}}
.arrow{display:inline-block;animation:bob 1s ease-in-out infinite}
.PUT .arrow{animation-name:bobd}
@keyframes bob{50%{transform:translateY(-5px)}}@keyframes bobd{50%{transform:translateY(5px)}}
.bar{height:6px;border-radius:9px;background:var(--line);overflow:hidden;margin-top:10px}
.bar i{display:block;height:100%;border-radius:9px;background:linear-gradient(90deg,#3b82f6,#a78bfa);
transition:width .8s cubic-bezier(.2,.8,.2,1)}
.flash{position:fixed;inset:0;pointer-events:none;opacity:0;z-index:9}
.flash.go{animation:flash 1.2s ease-out}
@keyframes flash{0%{opacity:.55}100%{opacity:0}}
.toast{position:fixed;left:50%;top:14px;transform:translate(-50%,-140%);z-index:10;padding:12px 18px;border-radius:14px;
font-weight:800;font-size:16px;box-shadow:0 12px 30px #0008;transition:transform .45s cubic-bezier(.2,.9,.2,1.2)}
.toast.show{transform:translate(-50%,0)}
h2{font-size:13px;color:var(--mut);font-weight:600;text-transform:uppercase;letter-spacing:1px;margin-bottom:10px}
.score{display:flex;align-items:center;gap:16px}
.big{font-size:30px;font-weight:800;font-variant-numeric:tabular-nums}
.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;flex:1}
.stat{background:var(--card2);border-radius:12px;padding:8px;text-align:center}
.stat b{display:block;font-size:18px;font-variant-numeric:tabular-nums}
.stat span{color:var(--mut);font-size:11px}
.g{color:var(--call)}.r{color:var(--put)}
.feed{display:flex;flex-direction:column;gap:8px}
.row{display:flex;align-items:center;justify-content:space-between;gap:8px;background:var(--card2);border-radius:12px;
padding:10px 12px;animation:slide .45s ease both;font-size:13.5px}
@keyframes slide{from{opacity:0;transform:translateX(-14px)}}
.badge{font-weight:800;font-size:12px;padding:4px 9px;border-radius:99px;white-space:nowrap;flex:none}
.badge.WIN{background:#22c55e22;color:var(--call)}.badge.LOSS{background:#ef444422;color:var(--put)}.badge.TIE{background:#f59e0b22;color:var(--warn)}
.chips{display:flex;flex-wrap:wrap;gap:6px}
.chip{font-size:12px;padding:5px 10px;border-radius:99px;background:var(--card2);border:1px solid var(--line);animation:pop .35s ease both}
.chip.b{color:var(--call);border-color:#22c55e55}.chip.s{color:var(--put);border-color:#ef444455}
@keyframes pop{from{opacity:0;transform:scale(.85)}}
.kv{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:10px}
.kv div{background:var(--card2);border-radius:12px;padding:8px 10px;font-size:12.5px}
.kv span{display:block;color:var(--mut);font-size:11px}
.closed{text-align:center;padding:30px 16px}
.moon{font-size:56px;display:inline-block;animation:float 4s ease-in-out infinite}
@keyframes float{50%{transform:translateY(-8px) rotate(-6deg)}}
.count{font-size:34px;font-weight:800;font-variant-numeric:tabular-nums;margin:10px 0 4px;
background:linear-gradient(90deg,#60a5fa,#a78bfa);-webkit-background-clip:text;background-clip:text;color:transparent}
.empty{color:var(--mut);font-size:13px;text-align:center;padding:8px}
.btn{background:var(--card2);border:1px solid var(--line);color:var(--txt);border-radius:99px;padding:6px 12px;font-size:12px}
.mw{display:flex;flex-direction:column;gap:6px}
.mwr{display:grid;grid-template-columns:1fr auto auto;align-items:center;gap:10px;background:var(--card2);border-radius:12px;padding:9px 12px;font-size:13.5px;transition:background .4s}
.mwr.CALL{background:#22c55e1f;box-shadow:inset 3px 0 0 var(--call)}.mwr.PUT{background:#ef44441f;box-shadow:inset 3px 0 0 var(--put)}
.mwr .px{font-variant-numeric:tabular-nums;color:var(--mut)}
.tag{font-size:10.5px;padding:2px 7px;border-radius:99px;margin-left:6px;vertical-align:middle}
.tag.t{background:#22c55e22;color:var(--call)}.tag.u{background:#f59e0b1f;color:var(--warn)}
.st{font-weight:800;font-size:12.5px;white-space:nowrap}
table.sc{width:100%;border-collapse:collapse;font-size:13px}
table.sc td{padding:7px 4px;border-bottom:1px solid var(--line)}table.sc td:not(:first-child){text-align:right;font-variant-numeric:tabular-nums}
.seg{display:inline-flex;background:var(--card2);border-radius:99px;padding:3px;margin-bottom:10px}
.seg button{background:none;border:0;color:var(--mut);padding:6px 12px;border-radius:99px;font-size:12.5px}
.seg button.on{background:linear-gradient(135deg,#3b82f6,#8b5cf6);color:#fff}
.exps{display:grid;grid-template-columns:repeat(5,1fr);gap:6px;margin-bottom:10px}
.ex{background:var(--card2);border:1px solid var(--line);border-radius:12px;padding:8px 2px;text-align:center;cursor:pointer;transition:transform .15s}
.ex:active{transform:scale(.95)}.ex b{display:block;font-size:15px}.ex span{font-size:10.5px;color:var(--mut)}
.ex.good{border-color:#22c55e88}.ex.good span{color:var(--call)}
.ex.on{background:linear-gradient(180deg,#3b82f633,var(--card2));border-color:#60a5fa}
.br{display:grid;grid-template-columns:1.2fr .8fr .8fr .8fr auto;gap:6px;align-items:center;padding:8px 4px;border-bottom:1px solid var(--line);font-size:13px;animation:slide .35s ease both}
.br .n{font-variant-numeric:tabular-nums;text-align:right}
.use{background:var(--card2);border:1px solid var(--line);color:var(--txt);border-radius:99px;padding:5px 10px;font-size:12px}
.use.rec{background:linear-gradient(135deg,#16a34a,#22c55e);border:0;color:#fff;font-weight:700}
.use.cur{background:none;border-color:#60a5fa;color:#60a5fa}
.livesel{font-size:12.5px;color:var(--mut);margin-bottom:8px}.livesel b{color:var(--txt)}
.now{border-radius:16px;padding:14px;margin-bottom:12px;background:linear-gradient(135deg,#1e3a8a55,#4c1d9555);border:1px solid #60a5fa55;animation:rise .5s ease both}
.now .lbl{font-size:11px;color:#93c5fd;text-transform:uppercase;letter-spacing:1px}
.now .big2{font-size:26px;font-weight:900;margin:4px 0;display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.now .big2 .x{font-size:15px;color:#c4b5fd;font-weight:700}
.now.none{background:var(--card2);border-color:var(--line)}
.sesr{display:grid;grid-template-columns:1.1fr 1fr 1.1fr;gap:6px;align-items:center;padding:8px 4px;border-bottom:1px solid var(--line);font-size:13px}
.sesr.cur{background:#3b82f61a;border-radius:10px}
.ot{background:var(--card2);border-radius:14px;padding:12px;animation:slide .4s ease both}
.ot .l1{display:flex;justify-content:space-between;align-items:center;gap:8px}
.ot .cd{font-size:20px;font-weight:800;font-variant-numeric:tabular-nums}
.ot .st2{font-size:12px;font-weight:700;padding:3px 8px;border-radius:99px;white-space:nowrap;flex:none}
.ot .st2.w{background:#22c55e22;color:var(--call)}.ot .st2.l{background:#ef444422;color:var(--put)}.ot .st2.e{background:#f59e0b22;color:var(--warn)}
.bgrp{margin:10px 0 4px;font-size:11.5px;color:var(--mut)}
.pick{display:flex;flex-wrap:wrap;gap:6px}
.pk{font-size:12.5px;padding:6px 11px;border-radius:99px;background:var(--card2);border:1px solid var(--line);color:var(--txt);cursor:pointer;user-select:none;transition:all .15s}
.pk.on{background:linear-gradient(135deg,#2563eb,#7c3aed);border-color:transparent;color:#fff;box-shadow:0 4px 14px #4f46e555}
.row2{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-top:12px}
.stp{display:inline-flex;align-items:center;gap:6px;background:var(--card2);border-radius:99px;padding:2px 6px}
.stp button{background:none;border:0;color:var(--txt);font-size:18px;width:26px}
.bigbtn{flex:1;border:0;border-radius:14px;padding:12px;font-weight:800;font-size:14px;color:#fff;background:linear-gradient(135deg,#2563eb,#7c3aed)}
.bigbtn.g{background:linear-gradient(135deg,#16a34a,#22c55e)}.bigbtn.s{background:var(--card2);color:var(--mut);border:1px solid var(--line);flex:none;padding:12px 14px}
.tot{display:grid;grid-template-columns:repeat(4,1fr);gap:6px;margin:12px 0 6px}
.tot div{background:var(--card2);border-radius:12px;padding:8px 4px;text-align:center}.tot b{display:block;font-size:17px}.tot span{font-size:10.5px;color:var(--mut)}
.grps{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:12px}
.grp{background:var(--card2);border:1px solid var(--line);border-radius:16px;padding:14px 10px;text-align:center;cursor:pointer;transition:all .2s;user-select:none}
.grp .gi{font-size:26px}.grp b{display:block;font-size:14px;margin-top:4px}.grp span{font-size:11px;color:var(--mut)}
.grp.on{background:linear-gradient(135deg,#1d4ed8,#6d28d9);border-color:transparent;box-shadow:0 6px 20px #4f46e566;transform:translateY(-2px)}
.grp.on span{color:#dbeafe}
.adv{margin-top:14px}.adv summary{color:var(--mut);font-size:12.5px;cursor:pointer}
.foot{color:#f59e0bcc;font-size:12px;text-align:center;margin-top:8px}
.hidden{display:none}
</style></head><body>
<div class=flash id=flash></div><div class=toast id=toast></div>
<div class=top>
  <div class=brand><div class=logo>FX</div><div><h1>Forex Signal Agent</h1><div class=sub id=sub>connecting…</div></div></div>
  <div class=live><span class="dot off" id=dot></span><span id=livetxt>waiting</span></div>
</div>

<div id=closedView class="card closed hidden">
  <div class=moon id=closedIcon>🌙</div>
  <h2 style="margin-top:12px" id=closedTitle>Market closed</h2>
  <div class="sub hidden" id=offlineMsg style="margin-top:8px">No internet or IQ Option not reachable. The agent keeps running and reconnects by itself - check your Wi-Fi / mobile data.</div>
  <div class=count id=reopen>--:--:--</div>
  <div class=sub id=reopenAt>until real forex reopens</div>
  <div class=sub style="margin-top:10px" id=bestHours>Signals start automatically.</div>
</div>

<div id=liveView class=hidden>
  <div class=card>
    <div class=hero>
      <div><div class=pair id=pair>—</div><div class=price id=price>—</div><div class=meta id=meta></div></div>
      <div class=ring><svg width=74 height=74><circle class=bg cx=37 cy=37 r=31 fill=none stroke-width=7 />
        <circle class=fg id=arc cx=37 cy=37 r=31 fill=none stroke-width=7 stroke-dasharray=194.8 stroke-dashoffset=0 /></svg>
        <b id=secs>--</b><small>next candle</small></div>
    </div>
  </div>
  <div class=card><h2>Signal</h2><div class=sig id=sig></div></div>
  <div class="card hidden" id=openCard><h2>Open trades</h2><div class=feed id=openList></div></div>
  <div class="card hidden" id=mwCard><h2>Market watch</h2><div class=mw id=mw></div></div>

  <div class=card><h2>Live score <button class=btn id=snd style="float:right">🔔 enable sound</button></h2>
    <div id=score class=empty>No finished signals yet — every signal is scored automatically at expiry.</div></div>
  <div class=card><h2>Recent results</h2><div class=feed id=feed><div class=empty>Results appear here.</div></div></div>
  <div class=card id=anCard><h2>Analysis</h2><div class=chips id=chips></div><div class=kv id=kv></div></div>
</div>
<div class="card hidden" id=bestCard><h2>Best pair &amp; expiry</h2>
    <div class=livesel id=livesel></div>
    <div id=bnow></div>
    <h2 style="margin-top:4px">Best by session <span class=sub style="text-transform:none;letter-spacing:0">(your local time)</span></h2>
    <div id=bses style="margin-bottom:14px"></div>
    <h2>Rank pairs by expiry</h2>
    <div class=seg><button id=bmAll class=on>All day</button><button id=bmSes>This session</button></div>
    <div class=exps id=exps></div><div id=blist></div><div class=sub id=bnote style="margin-top:8px"></div></div>
<div class="card" id=bldCard><h2>Find the best signals</h2>
  <div class=sub>Choose what to search. Leave everything off to keep the normal rule running.</div>
  <div class=grps id=grps>
    <div class=grp data-g=patterns><div class=gi>🕯</div><b>Patterns</b><span>candlestick groups</span></div>
    <div class=grp data-g=triggers><div class=gi>⚡</div><b>Indicator triggers</b><span>RSI, MACD, Bollinger…</span></div>
    <div class=grp data-g=states><div class=gi>📊</div><b>Indicator states</b><span>trend, SAR, Ichimoku…</span></div>
    <div class=grp data-g=rules><div class=gi>📐</div><b>Rules</b><span>fade, breakout, channel…</span></div>
  </div>
  <button class=bigbtn id=bFind style="width:100%;margin-top:12px">🔎 Find best combinations</button>
  <div class=sub style="margin-top:6px;text-align:center">Searches every expiry (2, 3, 5, 10, 15 min) and every pair, ranked best first.</div>
  <div id=findOut></div>
  <div class=row2><button class="bigbtn s" id=bBack style="flex:1">↩ Back to normal rule</button></div>
  <details class=adv><summary>Advanced: pick individual analyses</summary>
  <div id=bldGroups><div class=empty>Loading analyses…</div></div>
  <div class=bgrp>How to combine</div>
  <div class=row2 style="margin-top:0"><div class=seg style="margin:0"><button id=mAny class=on>Any</button><button id=mMin>At least</button><button id=mAll>All</button></div>
    <span class=stp id=nBox><button id=nDn>−</button><b id=nVal>2</b><button id=nUp>+</button></span></div>
  <div class=bgrp>Filters</div><div class=pick id=bldFilters></div>
  <div class=bgrp>Sessions (none selected = all day)</div><div class=pick id=bldSes></div>
  <div class=bgrp>Expiry</div><div class=pick id=bldExp></div>
  <div class=row2><button class=bigbtn id=bTest>Backtest</button><button class="bigbtn g" id=bUse>Use live</button></div>
  <div id=bldOut></div></details></div>
<div class=foot>Demo account only · signals are probabilities, not guarantees</div>

<script>
const $=id=>document.getElementById(id);
let lastKey="",lastPrice=null,lastRes="",tf=1,sound=false,actx=null;
$('snd').onclick=()=>{sound=!sound;$('snd').textContent=sound?'🔔 sound on':'🔕 sound off';
  if(sound&&!actx){try{actx=new (window.AudioContext||window.webkitAudioContext)();}catch(e){}}};
function beep(up){if(!sound||!actx)return;const o=actx.createOscillator(),g=actx.createGain();
  o.frequency.value=up?880:440;o.connect(g);g.connect(actx.destination);g.gain.setValueAtTime(.25,actx.currentTime);
  g.gain.exponentialRampToValueAtTime(.001,actx.currentTime+.6);o.start();o.stop(actx.currentTime+.6);}
function alertSig(a,exp,asset){const up=a==='CALL';const f=$('flash');f.style.background=up?'#22c55e':'#ef4444';
  f.classList.remove('go');void f.offsetWidth;f.classList.add('go');
  const t=$('toast');t.textContent=(asset?asset+' ':'')+(up?'▲ CALL ':'▼ PUT ')+exp+' — place it on your demo';
  t.style.background=up?'#16a34a':'#dc2626';t.classList.add('show');setTimeout(()=>t.classList.remove('show'),4500);
  if(navigator.vibrate)navigator.vibrate([200,80,200]);beep(up);}
let OPEN=[],PX={};
function renderOpen(){const c=$('openCard');if(!OPEN.length){c.classList.add('hidden');return;}c.classList.remove('hidden');
  const now=Date.now();$('openList').innerHTML=OPEN.map(o=>{const end=Date.parse(o.expires_at),st=Date.parse(o.entry_at);
    const left=Math.max(0,Math.round((end-now)/1000)),pct=Math.min(100,Math.max(0,100*(now-st)/(end-st)));
    const px=PX[o.asset],up=o.action==='CALL';let stt='<span class="st2 e">waiting</span>';
    if(px!==undefined&&now>=st){const d=px-o.entry;stt=d===0?'<span class="st2 e">level</span>':((d>0)===up?'<span class="st2 w">winning now</span>':'<span class="st2 l">losing now</span>');}
    return `<div class=ot><div class=l1><span><b>${esc(o.asset)}</b> <b class=${up?'g':'r'}>${up?'▲':'▼'} ${o.action}</b>
      <span class=sub> · ${o.expiry}m · entry ${o.entry.toFixed(5)}${px!==undefined?' · now '+px.toFixed(5):''}</span></span>${stt}</div>
      <div class=l1 style="margin-top:6px"><span class=sub>${left>0?'expires in':'checking result…'}</span>
      <span class=cd>${String(Math.floor(left/60)).padStart(2,'0')}:${String(left%60).padStart(2,'0')}</span></div>
      <div class=bar><i style="width:${pct}%"></i></div></div>`;}).join('');}
function tick(){renderOpen();const now=Date.now()/1000,p=tf*60,left=Math.ceil(p-(now%p));
  $('secs').textContent=left;$('arc').style.strokeDashoffset=194.8*(1-left/p);
  const d=new Date(),day=d.getUTCDay(),h=d.getUTCHours();
  let open=new Date(Date.UTC(d.getUTCFullYear(),d.getUTCMonth(),d.getUTCDate(),22,0,0));
  const add=day===0?(h>=22?7:0):(7-day);open.setUTCDate(open.getUTCDate()+add);
  let s=Math.max(0,(open-d)/1000|0);const hh=s/3600|0,mm=(s%3600)/60|0,ss=s%60;
  $('reopen').textContent=(hh>=24?Math.floor(hh/24)+'d ':'')+String(hh%24).padStart(2,'0')+':'+String(mm).padStart(2,'0')+':'+String(ss).padStart(2,'0');}
setInterval(tick,1000);tick();
(function(){const o=new Date();const day=o.getUTCDay();const add=(7-day)%7;o.setUTCDate(o.getUTCDate()+add);o.setUTCHours(22,0,0,0);
  const f=d=>d.toLocaleString([],{weekday:'long',hour:'numeric',minute:'2-digit'});
  const t=h=>{const d=new Date();d.setUTCHours(h,0,0,0);return d.toLocaleTimeString([],{hour:'numeric',minute:'2-digit'});};
  $('reopenAt').textContent='until real forex reopens: '+f(o)+' your time (Sunday 22:00 UTC)';
  $('bestHours').textContent='Signals start automatically. Busiest hours (London–New York overlap): '+t(12)+' – '+t(16)+' your time.';})();
function esc(x){return String(x).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));}
function render(d){
  if(!d){$('sub').textContent='waiting for the first candle…';return;}
  if(d.status&&!d.signals){$('closedView').classList.remove('hidden');$('liveView').classList.add('hidden');
    $('dot').className='dot off';$('livetxt').textContent=d.offline?'offline':'closed';$('sub').textContent=d.status.split('(')[0];
    $('closedTitle').textContent=d.offline?'Connection lost':'Market closed';
    $('closedIcon').textContent=d.offline?'📡':'🌙';
    ['reopen','reopenAt','bestHours'].forEach(i=>$(i).classList.toggle('hidden',!!d.offline));
    $('offlineMsg').classList.toggle('hidden',!d.offline);return;}
  $('closedView').classList.add('hidden');$('liveView').classList.remove('hidden');
  if(d.selection){const ns={assets:d.selection.assets,expiry:d.selection.expiry};
    if(!sel||JSON.stringify(ns)!==JSON.stringify(sel)){sel=ns;renderBest();}}
  $('dot').className='dot';$('livetxt').textContent='LIVE';tf=d.tf||1;
  $('pair').textContent=d.asset;const pe=$('price');pe.textContent=d.price.toFixed(5);
  if(lastPrice!==null){pe.className='price '+(d.price>lastPrice?'up':d.price<lastPrice?'dn':'');}lastPrice=d.price;
  const ind=d.indicators||{};
  $('sub').textContent='candle '+d.candle_time.slice(11,16)+' UTC'+(ind.session?' · '+ind.session:'');
  $('meta').textContent=[ind.regime,ind['higher TF']?'HTF '+ind['higher TF']:'',ind.strategy?'rule: '+ind.strategy:''].filter(Boolean).join(' · ');
  let h='';for(const[k,v]of Object.entries(d.signals||{})){const c=v.action==='NO TRADE'?'NO':v.action;
    const arrow=c==='CALL'?'<span class=arrow>▲</span> ':c==='PUT'?'<span class=arrow>▼</span> ':'';
    const conf=v.confidence?Math.round(v.confidence*100):0;
    h+=`<div class="s ${c}"><div class=exp>${esc(k)} expiry</div><div class=act>${arrow}${c==='NO'?'NO TRADE':c}</div>
      <div class=why>${esc(v.reason||'')}</div>${v.confidence&&v.confidence<1?`<div class=bar><i style="width:${conf}%"></i></div>
      <div class=why style="margin-top:4px">AI lean ${esc(v.lean)} ${conf}%</div>`:''}</div>`;
    const key=d.candle_time+k+v.action;if((c==='CALL'||c==='PUT')&&key!==lastKey){lastKey=key;alertSig(c,k,d.pairs?d.asset:'');}}
  $('sig').innerHTML=h;
  const ver=new Set(d.verified||[]);
  if(d.pairs&&d.pairs.length>1){$('mwCard').classList.remove('hidden');
    $('mw').innerHTML=d.pairs.map(p=>{const a=p.action==='NO TRADE'?'':p.action;
      const st=p.action==='CALL'?'<span class="st g">▲ CALL</span>':p.action==='PUT'?'<span class="st r">▼ PUT</span>':
        p.action==='CLOSED'?'<span class=st style="color:var(--mut)">closed</span>':'<span class=st style="color:#5d6679">waiting</span>';
      return `<div class="mwr ${a}"><span><b>${esc(p.asset)}</b><span class="tag ${p.verified?'t':'u'}">${p.verified?'✓ '+esc(p.tested||'tested'):'unverified'}</span></span>
        <span class=px>${p.price?p.price.toFixed(5):'—'}</span>${st}</div>`;}).join('');}
  OPEN=d.open||[];PX={};(d.pairs||[]).forEach(p=>{if(p.price)PX[p.asset]=p.price;});if(d.asset&&d.price)PX[d.asset]=d.price;renderOpen();
  const sc=d.score||{};const tags=Object.keys(sc);
  if(tags.length>2){$('score').className='';
    const tot=tags.reduce((o,t)=>{o.w+=sc[t].wins;o.l+=sc[t].losses;o.p+=sc[t].profit;return o},{w:0,l:0,p:0});
    const rows=tags.map(t=>{const s=sc[t],pair=t.split(' ').pop(),wr=Math.round(s.win_rate*100);
      return {pair,s,wr,v:ver.has(pair)}}).sort((x,y)=>(y.v-x.v)||((y.s.wins+y.s.losses)-(x.s.wins+x.s.losses)));
    $('score').innerHTML=`<table class=sc><tr style="color:var(--mut)"><td>pair</td><td>W-L</td><td>win %</td><td>stakes</td></tr>`+
      rows.map(o=>`<tr><td><b>${esc(o.pair)}</b><span class="tag ${o.v?'t':'u'}">${o.v?'✓':'?'}</span></td><td>${o.s.wins}-${o.s.losses}</td>
      <td class=${o.s.win_rate>=0.556?'g':o.s.win_rate<0.5?'r':''}>${o.wr}%</td><td class=${o.s.profit>=0?'g':'r'}>${o.s.profit>=0?'+':''}${o.s.profit.toFixed(2)}</td></tr>`).join('')+
      `<tr><td><b>all pairs</b></td><td>${tot.w}-${tot.l}</td><td>${tot.w+tot.l?Math.round(100*tot.w/(tot.w+tot.l)):0}%</td>
      <td class=${tot.p>=0?'g':'r'}>${tot.p>=0?'+':''}${tot.p.toFixed(2)}</td></tr></table>
      <div class=sub style="margin-top:8px">break-even 55.6% · ✓ = passed the backtest · ? = unverified${d.pending?` · ${d.pending} open`:''}</div>`;}
  else if(tags.length){$('score').className='';$('score').innerHTML=tags.map(t=>{const s=sc[t],wr=Math.round(s.win_rate*100);
    const col=s.win_rate>=0.556?'g':s.win_rate<0.5?'r':'';
    return `<div class=score style="margin-bottom:10px"><div class=ring style="width:74px;height:74px"><svg width=74 height=74>
      <circle class=bg cx=37 cy=37 r=31 fill=none stroke-width=7 /><circle cx=37 cy=37 r=31 fill=none stroke-width=7
      stroke="${s.win_rate>=0.556?'#22c55e':s.win_rate<0.5?'#ef4444':'#f59e0b'}" stroke-linecap=round stroke-dasharray=194.8
      stroke-dashoffset="${194.8*(1-s.win_rate)}" style="transition:stroke-dashoffset 1s"/></svg><b class=${col}>${wr}%</b></div>
      <div class=stats><div class=stat><b class=g>${s.wins}</b><span>wins</span></div><div class=stat><b class=r>${s.losses}</b><span>losses</span></div>
      <div class=stat><b class=${s.profit>=0?'g':'r'}>${s.profit>=0?'+':''}${s.profit.toFixed(2)}</b><span>stakes</span></div></div></div>
      <div class=sub>${esc(t)} · break-even 55.6% · ${s.wins+s.losses} scored${d.pending?` · ${d.pending} open`:''}</div>`}).join('');}
  const res=d.results||[];if(res.length){const k=JSON.stringify(res[0]);if(k!==lastRes){lastRes=k;
    $('feed').innerHTML=res.map(r=>`<div class=row><span>${r.asset&&d.pairs?`<b>${esc(r.asset)}</b> `:''}<b class=${r.action==='CALL'?'g':'r'}>${r.action==='CALL'?'▲':'▼'} ${r.action}</b>
      <span class=sub> ${esc(r.time.slice(11,16))} · ${r.expiry}m · ${r.entry.toFixed(5)}→${r.close.toFixed(5)}</span></span>
      <span class="badge ${r.result}">${r.result==='WIN'?'✔ WIN':r.result==='LOSS'?'✘ LOSS':'= TIE'}</span></div>`).join('');}}
  const chips=[];(d.patterns||[]).forEach(p=>chips.push(`<span class="chip ${/bull/.test(p)?'b':/bear/.test(p)?'s':''}">◆ ${esc(p)}</span>`));
  if(ind.bullish&&ind.bullish!=='-')ind.bullish.split(', ').forEach(x=>chips.push(`<span class="chip b">▲ ${esc(x)}</span>`));
  if(ind.bearish&&ind.bearish!=='-')ind.bearish.split(', ').forEach(x=>chips.push(`<span class="chip s">▼ ${esc(x)}</span>`));
  $('chips').innerHTML=chips.join('')||'<div class=empty>No patterns or indicator signals on this candle.</div>';
  const kv=[['RSI 14',ind.RSI14],['ADX',ind.ADX],['Trend votes',ind['trend votes']],['Reversal votes',ind['reversal votes']]].filter(x=>x[1]!==undefined);
  $('kv').innerHTML=kv.map(([k,v])=>`<div><span>${k}</span>${esc(v)}</div>`).join('');
  $('anCard').classList.toggle('hidden',!chips.length&&!kv.length);}
let best=null,bmode='all',bexp=null,sel=null;
$('bmAll').onclick=()=>{bmode='all';$('bmAll').className='on';$('bmSes').className='';renderBest();};
$('bmSes').onclick=()=>{bmode='session';$('bmSes').className='on';$('bmAll').className='';renderBest();};
function note(msg,good){const t=$('toast');t.textContent=msg;t.style.background=good?'#2563eb':'#b45309';
  t.classList.add('show');setTimeout(()=>t.classList.remove('show'),3500);}
async function choose(assets,exp,warn){if(warn&&!confirm(warn))return;
  try{const r=await fetch('/api/select',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({assets,expiry:exp})});const j=await r.json();note(j.message,j.ok);
    if(j.ok){sel={assets,expiry:exp};renderBest();}}catch(e){note('agent not reachable',false);}}
const SES=[['Asia / late',21,7,'Asia'],['London',7,12,'London'],['London-New York overlap',12,16,'London–NY overlap'],['New York',16,21,'New York']];
function sessNow(){const h=new Date().getUTCHours()+new Date().getUTCMinutes()/60;
  for(const s of SES){if(s[1]<s[2]?(h>=s[1]&&h<s[2]):(h>=s[1]||h<s[2]))return s;}return SES[0];}
function lt(hUTC){const d=new Date();d.setUTCHours(hUTC,0,0,0);return d.toLocaleTimeString([],{hour:'numeric',minute:'2-digit'});}
function minsTo(hUTC){const n=new Date(),d=new Date(n);d.setUTCHours(hUTC,0,0,0);if(d<=n)d.setUTCDate(d.getUTCDate()+1);return Math.round((d-n)/60000);}
function fmtM(m){return m>=60?Math.floor(m/60)+'h '+(m%60)+'m':m+'m';}
function bestIn(m){let b=null;for(const e of best.expiries){for(const r of (m[e]||[])){if(r.recommended&&(!b||r.wilson_low>b.wilson_low))b={...r,expiry:e};}}return b;}
function renderNow(){if(!best||!best.sessions)return;const cur=sessNow(),m=best.sessions[cur[0]]||{},b=bestIn(m);
  if(b){$('bnow').innerHTML=`<div class=now><div class=lbl>Right now · ${cur[3]} · ends in ${fmtM(minsTo(cur[2]))}</div>
    <div class=big2>${esc(b.pair)} <span class=x>${b.expiry} min expiry</span>
    <button class="use rec" id=useNow>Use</button></div>
    <div class=sub>${(b.win_rate*100).toFixed(1)}% win · final exam ${(b.exam_win_rate*100).toFixed(1)}% · ${b.trades} trades in this session · about ${b.per_day} signals/day</div>
    <div class=sub style="margin-top:4px">Open <b>${esc(b.pair)}</b> (not OTC) in IQ Option, set <b>${b.expiry} min</b>, and trade only when the signal fires.</div></div>`;
    $('useNow').onclick=()=>choose([b.pair],+b.expiry,null);}
  else{let nx=null;for(let k=1;k<=4&&!nx;k++){const s=SES[(SES.indexOf(cur)+k)%4],bb=bestIn(best.sessions[s[0]]||{});if(bb)nx={s,bb};}
    $('bnow').innerHTML=`<div class="now none"><div class=lbl>Right now · ${cur[3]}</div>
    <div class=big2 style="font-size:19px">No pair passed in this session</div>
    <div class=sub>${nx?`Next good time: <b>${nx.s[3]}</b> from <b>${lt(nx.s[1])}</b> (in ${fmtM(minsTo(nx.s[1]))}) — ${esc(nx.bb.pair)} ${nx.bb.expiry} min`:'No session has a passing pair. Nothing is recommended.'}</div></div>`;}
  $('bses').innerHTML=SES.map(s=>{const bb=bestIn(best.sessions[s[0]]||{});
    return `<div class="sesr ${s===cur?'cur':''}"><span><b>${s[3]}</b>${s===cur?' <span class="tag t">now</span>':''}</span>
      <span class=sub>${lt(s[1])} – ${lt(s[2])}</span>
      <span style="text-align:right">${bb?`<b class=g>✓ ${esc(bb.pair)}</b> <span class=sub>${bb.expiry}m · ${(bb.win_rate*100).toFixed(0)}%</span>`:'<span class=sub>none</span>'}</span></div>`;}).join('');}
setInterval(renderNow,30000);
function renderBest(){if(!best){return;}$('bestCard').classList.remove('hidden');renderNow();
  if(best.error){$('exps').innerHTML='';$('blist').innerHTML=`<div class=empty>${esc(best.error)}</div>`;return;}
  const SN={'Asia / late':'Asia','London':'London','London-New York overlap':'Overlap','New York':'New York'};
  $('bmSes').textContent='This session ('+sessNow()[3].split('–')[0].replace(' overlap','')+')';
  const m=bmode==='all'?best.all:(best.sessions?best.sessions[sessNow()[0]]:best.session_rank);
  if(bexp===null){bexp=(sel&&sel.expiry)||best.expiries.find(e=>(m[e]||[])[0]&&m[e][0].recommended)||best.expiries[0];}
  $('livesel').innerHTML=sel?`Live now: <b>${sel.assets.map(esc).join(', ')}</b> · <b>${sel.expiry} min</b>`:'';
  $('exps').innerHTML=best.expiries.map(e=>{const t=(m[e]||[])[0],ok=t&&t.recommended;
    return `<div class="ex ${ok?'good':''} ${e==bexp?'on':''}" data-e=${e}><b>${e}m</b><span>${ok?'✓ '+esc(t.pair):'none'}</span></div>`}).join('');
  document.querySelectorAll('.ex').forEach(x=>x.onclick=()=>{bexp=+x.dataset.e;renderBest();});
  const rows=(m[bexp]||[]).slice(0,12),recs=rows.filter(r=>r.recommended).map(r=>r.pair);
  const cur=p=>sel&&sel.expiry==bexp&&sel.assets.includes(p);
  $('blist').innerHTML=`<div class=br style="color:var(--mut);font-size:11px;animation:none"><span>pair</span><span class=n>win%</span><span class=n>safe%</span><span class=n>exam%</span><span></span></div>`+
    rows.map(r=>`<div class=br><span><b>${esc(r.pair)}</b>${r.recommended?' <span class="tag t">✓</span>':''}<br><span class=sub>${r.trades} trades</span></span>
      <span class=n>${(r.win_rate*100).toFixed(1)}</span><span class="n ${r.wilson_low>best.breakeven?'g':''}">${(r.wilson_low*100).toFixed(1)}</span>
      <span class="n ${r.exam_win_rate>best.breakeven?'g':'r'}">${(r.exam_win_rate*100).toFixed(1)}</span>
      <button class="use ${cur(r.pair)?'cur':r.recommended?'rec':''}" data-p="${esc(r.pair)}" data-ok=${r.recommended?1:0}>${cur(r.pair)?'live':'Use'}</button></div>`).join('')+
    (recs.length>1?`<div style="margin-top:10px;text-align:right"><button class="use rec" id=useAll>Use all ✓ (${recs.length})</button></div>`:'');
  document.querySelectorAll('#blist .use[data-p]').forEach(b=>b.onclick=()=>choose([b.dataset.p],bexp,
    b.dataset.ok==='1'?null:`${b.dataset.p} did NOT pass the backtest for ${bexp} min. Use it anyway (comparison only)?`));
  if($('useAll'))$('useAll').onclick=()=>choose(recs,bexp,null);
  $('bnote').textContent=(recs.length?`✓ = passed (safe% and exam% above ${(best.breakeven*100).toFixed(1)}%).`:
    `No pair passed for ${bexp} min${bmode==='session'?' in this session':''} - nothing recommended.`)+` Updated ${best.computed_at||''}.`;}
async function loadBest(){try{const r=await fetch('/api/best',{cache:'no-store'});const b=await r.json();if(b){best=b;renderBest();}}catch(e){}}
loadBest();setInterval(loadBest,60000);
const B={c:new Set(),mode:'any',min:2,f:new Set(),ses:new Set(),exp:2,last:null};
let G=new Set();try{G=new Set(JSON.parse(localStorage.getItem('fxGroups')||'[]'));}catch(e){}
function renderGroups(){document.querySelectorAll('.grp').forEach(el=>{el.classList.toggle('on',G.has(el.dataset.g));
  el.onclick=()=>{G.has(el.dataset.g)?G.delete(el.dataset.g):G.add(el.dataset.g);try{localStorage.setItem('fxGroups',JSON.stringify([...G]));}catch(e){}renderGroups();};});
  $('bFind').textContent=G.size?`🔎 Find best combinations (${G.size} group${G.size>1?'s':''})`:'Select a group above to search';}
renderGroups();
try{const sv=JSON.parse(localStorage.getItem('fxBuilder')||'null');if(sv){B.c=new Set(sv.c);B.mode=sv.mode;B.min=sv.min;B.f=new Set(sv.f);B.ses=new Set(sv.ses);B.exp=sv.exp;}}catch(e){}
function saveB(){try{localStorage.setItem('fxBuilder',JSON.stringify({c:[...B.c],mode:B.mode,min:B.min,f:[...B.f],ses:[...B.ses],exp:B.exp}));}catch(e){}}
function spec(){return {components:[...B.c],mode:B.mode,min:B.min,filters:[...B.f],sessions:[...B.ses]};}
function chip(id,label,on,hint){return `<span class="pk ${on?'on':''}" data-id="${esc(id)}" title="${esc(hint||'')}">${esc(label)}</span>`;}
function bindPick(box,set,single){box.querySelectorAll('.pk').forEach(el=>el.onclick=()=>{const id=el.dataset.id;
  if(single){B.exp=+id;}else{set.has(id)?set.delete(id):set.add(id);}saveB();renderBuilder();});}
let CAT=null;
function renderBuilder(){if(!CAT)return;
  $('bldGroups').innerHTML=CAT.groups.map(g=>`<div class=bgrp>${esc(g.group)}</div><div class=pick>${g.items.map(i=>chip(i.id,i.label,B.c.has(i.id),i.hint)).join('')}</div>`).join('')
    +`<div class=sub style="margin-top:6px">${B.c.size} selected</div>`;
  bindPick($('bldGroups'),B.c);
  $('bldFilters').innerHTML=CAT.filters.map(f=>chip(f.id,f.label,B.f.has(f.id))).join('');bindPick($('bldFilters'),B.f);
  const SN={'Asia / late':'Asia','London':'London','London-New York overlap':'Overlap','New York':'New York'};
  $('bldSes').innerHTML=CAT.sessions.map(x=>chip(x,SN[x]||x,B.ses.has(x))).join('');bindPick($('bldSes'),B.ses);
  $('bldExp').innerHTML=[2,3,5,10,15].map(e=>chip(String(e),e+' min',B.exp===e)).join('');bindPick($('bldExp'),null,true);
  ['mAny','mMin','mAll'].forEach(i=>$(i).className='');$({any:'mAny',min:'mMin',all:'mAll'}[B.mode]).className='on';
  $('nBox').style.display=B.mode==='min'?'inline-flex':'none';$('nVal').textContent=B.min;}
$('mAny').onclick=()=>{B.mode='any';saveB();renderBuilder();};$('mMin').onclick=()=>{B.mode='min';saveB();renderBuilder();};
$('mAll').onclick=()=>{B.mode='all';saveB();renderBuilder();};
$('nDn').onclick=()=>{B.min=Math.max(1,B.min-1);saveB();renderBuilder();};$('nUp').onclick=()=>{B.min=Math.min(10,B.min+1);saveB();renderBuilder();};
async function post(url,body){const r=await fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  let j={};try{j=await r.json();}catch(e){}return [r.ok,j];}
$('bTest').onclick=async()=>{$('bldOut').innerHTML='<div class=empty>Backtesting on all pairs…</div>';
  const [ok,j]=await post('/api/builder/test',{spec:spec(),expiry:B.exp});
  if(!ok){$('bldOut').innerHTML=`<div class=empty>${esc(j.message||'failed')}</div>`;return;}B.last=j;const t=j.total,be=j.breakeven;
  const c=v=>v>be?'g':'r';
  $('bldOut').innerHTML=`<div class=tot><div><b>${t.per_day}</b><span>signals/day, all pairs</span></div><div><b class=${c(t.win_rate)}>${(t.win_rate*100).toFixed(1)}%</b><span>win (all pairs)</span></div>
    <div><b class=${c(t.wilson_low)}>${(t.wilson_low*100).toFixed(1)}%</b><span>safe</span></div><div><b class=${c(t.exam_win_rate)}>${(t.exam_win_rate*100).toFixed(1)}%</b><span>final exam</span></div></div>
    <div class=sub>Break-even ${(be*100).toFixed(1)}% · ${t.trades} trades in the history · ${t.profit_per_trade>=0?'+':''}${t.profit_per_trade.toFixed(3)} stakes per trade</div>
    <div class=br style="color:var(--mut);font-size:11px;animation:none;margin-top:8px"><span>pair</span><span class=n>win%</span><span class=n>safe%</span><span class=n>exam%</span><span class=n>/day</span></div>`+
    j.rows.map(r=>`<div class=br><span><b>${esc(r.pair)}</b>${r.recommended?' <span class="tag t">✓</span>':''}<br><span class=sub>${r.trades} trades</span></span>
      <span class=n>${(r.win_rate*100).toFixed(1)}</span><span class="n ${r.wilson_low>be?'g':''}">${(r.wilson_low*100).toFixed(1)}</span>
      <span class="n ${c(r.exam_win_rate)}">${(r.exam_win_rate*100).toFixed(1)}</span><span class=n>${r.per_day}</span></div>`).join('')+
    `<div class=sub style="margin-top:8px">${j.rows.some(r=>r.recommended)?'✓ pairs beat break-even on safe% AND final exam. "Use live" runs on them.':
     'No pair passed - more signals here would mostly lose. Try fewer / stricter analyses or another expiry.'} Trying many combinations can find a lucky one, so judge it on the live score.</div>`;};
$('bUse').onclick=async()=>{let assets=(B.last&&B.last.expiry===B.exp)?B.last.rows.filter(r=>r.recommended).map(r=>r.pair):[];
  if(!assets.length){if(!confirm('No pair passed the backtest for this combination. Run it live on EURGBP anyway (comparison only)?'))return;assets=['EURGBP'];}
  const [ok,j]=await post('/api/builder/use',{spec:spec(),expiry:B.exp,assets});note(j.message||'failed',ok);};
function labelOf(id){if(!CAT)return id;for(const g of CAT.groups)for(const i of g.items)if(i.id===id)return i.label;return id;}
function renderFind(j){const box=$('findOut');
  if(j.running){box.innerHTML=`<div class=empty>Searching… ${Math.round(j.progress*100)}% (about a minute on a phone)</div>`;return;}
  if(j.error){box.innerHTML=`<div class=empty>${esc(j.error)}</div>`;return;}
  if(!j.results)return;const res=j.results;
  if(!res.length){box.innerHTML='<div class=empty>No combination beat break-even even on the search data. Nothing to recommend.</div>';return;}
  const conf=res.filter(r=>r.confirmed);
  box.innerHTML=`<div class=sub style="margin:10px 0">${conf.length?`${conf.length} combination(s) ✓ confirmed on the newest 30% of candles (never used in the search).`:
    'None confirmed: everything that looked good in the search failed on newer candles - probably luck. Nothing is recommended.'}</div>`+
    res.slice(0,12).map((r,i)=>`<div class=ot style="margin-bottom:8px"><div class=l1><span><b style="color:var(--acc)">#${i+1}</b> <b>${esc(r.pair)}</b> · <b>${r.expiry} min</b> ·
      <span class=sub>${r.mode==='all'?'all agree':r.mode==='min'?'2+ agree':'any'}${r.filters.length?' · HTF trend':''}</span></span>
      ${r.confirmed?'<span class="st2 w">✓ confirmed</span>':'<span class="st2 l">failed check</span>'}</div>
      <div class=pick style="margin:8px 0">${r.components.map(c=>`<span class=pk>${esc(labelOf(c))}</span>`).join('')}</div>
      <div class=sub>search ${(r.search_win_rate*100).toFixed(1)}% · ${r.per_day}/day · check ${(r.check_win_rate*100).toFixed(1)}% on ${r.check_trades} trades</div>
      <div class=row2 style="margin-top:8px"><button class="use" data-i=${i} data-a=load>Load</button>${r.confirmed?`<button class="use rec" data-i=${i} data-a=use>Use live</button>`:''}</div></div>`).join('');
  box.querySelectorAll('button[data-i]').forEach(b=>b.onclick=async()=>{const r=res[+b.dataset.i];
    B.c=new Set(r.components);B.mode=r.mode;B.min=r.min||2;B.f=new Set(r.filters);B.ses=new Set();B.exp=r.expiry;saveB();renderBuilder();
    if(b.dataset.a==='use'){const [ok,jj]=await post('/api/builder/use',{spec:spec(),expiry:r.expiry,assets:[r.pair]});note(jj.message||'failed',ok);}
    else note('Loaded into the builder - tap Backtest or Use live',true);});}
let findTimer=null;
async function pollFind(){try{const r=await fetch('/api/builder/search',{cache:'no-store'});const j=await r.json();renderFind(j);
  if(j.running){findTimer=setTimeout(pollFind,1500);}}catch(e){}}
$('bFind').onclick=async()=>{if(!G.size){note('Select Patterns, Indicator triggers, Indicator states or Rules first',false);return;}
  const [ok,j]=await post('/api/builder/search',{groups:[...G]});if(!ok){note(j.message||'failed',false);return;}
  $('findOut').innerHTML='<div class=empty>Searching…</div>';clearTimeout(findTimer);setTimeout(pollFind,800);};
setTimeout(pollFind,1500);
$('bBack').onclick=async()=>{const [ok,j]=await post('/api/builder/reset',{});note(j.message||'failed',ok);};
fetch('/api/builder/catalogue').then(r=>r.ok?r.json():null).then(c=>{if(c){CAT=c;renderBuilder();}else $('bldCard').classList.add('hidden');}).catch(()=>$('bldCard').classList.add('hidden'));
async function poll(){try{const r=await fetch('/api/latest',{cache:'no-store'});render(await r.json());}
  catch(e){$('dot').className='dot off';$('livetxt').textContent='offline';$('sub').textContent='agent not running? start it in Termux';}}
poll();setInterval(poll,2000);
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype):
        b = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        with LOCK:
            if self.path == "/api/latest":
                return self._send(200, json.dumps(STATE["latest"]), "application/json")
            if self.path in GET_ROUTES:
                pass
            elif self.path == "/api/best":
                return self._send(200, json.dumps(STATE["best"]), "application/json")
            if self.path == "/api/history":
                return self._send(200, json.dumps(STATE["history"][-100:]), "application/json")
        if self.path in GET_ROUTES:
            try:
                return self._send(200, json.dumps(GET_ROUTES[self.path]()), "application/json")
            except Exception as e:  # noqa: BLE001
                return self._send(500, json.dumps({"error": str(e)}), "application/json")
        if self.path in ("/", "/index.html"):
            return self._send(200, PAGE, "text/html; charset=utf-8")
        self._send(404, "not found", "text/plain")

    def do_POST(self):
        if self.path in ROUTES:
            try:
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(min(n, 20000)) or b"{}")
                ok, payload = ROUTES[self.path](body)
            except Exception as e:  # noqa: BLE001
                ok, payload = False, {"message": f"error: {e}"}
            return self._send(200 if ok else 400, json.dumps(payload), "application/json")
        if self.path != "/api/select" or ON_SELECT is None:
            return self._send(404, json.dumps({"ok": False, "message": "not available"}), "application/json")
        try:
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(min(n, 10000)) or b"{}")
            assets = body.get("assets") or []
            if isinstance(assets, str):
                assets = [assets]
            ok, msg = ON_SELECT([str(x) for x in assets][:12], int(body.get("expiry", 0)))
        except Exception as e:  # noqa: BLE001
            ok, msg = False, f"bad request: {e}"
        self._send(200 if ok else 400, json.dumps({"ok": ok, "message": msg}), "application/json")


def set_best(best):
    with LOCK:
        STATE["best"] = best


def publish(signal: dict):
    with LOCK:
        STATE["latest"] = signal
        STATE["history"].append(signal)
        STATE["history"] = STATE["history"][-500:]


def serve(host="127.0.0.1", port=8080):
    srv = ThreadingHTTPServer((host, port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"Dashboard: http://{host}:{port}")
    return srv
