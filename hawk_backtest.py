#!/usr/bin/env python3
"""
HAWK v16.1 — Slight loss reduction (earlier adaptive SL, tighter trailing)
"""
import json, time, os, sys
from datetime import datetime
from collections import Counter, defaultdict, deque

_SIM_CLOCK = [0.0]
def _sim_monotonic(): return _SIM_CLOCK[0]
import hawk_engine as _he; _he.time.monotonic = _sim_monotonic
try: from hawk_engine import NiftyEngine
except ImportError: print("FATAL: hawk_engine.py not found."); sys.exit(1)

DATA_FILE = "hawk_hf_data_10days.jsonl"
START_CAP = 100_000.0
SL_PTS = 6.0
SL_TIGHT = 2.0                    # tightened SL from 5 -> 4
STALL_CHECK_TICKS = 30            # 45 -> 30 ticks (~10 sec)
STALL_MIN_MOVE = 3.0              # 2.0 -> 1.5 pts
MIN_PREM = 50.0; MAX_PREM = 280.0

# v16.1: New trail stages (earlier, lighter)
TRAIL_T1 = 3.0;  TRAIL_L1 = 0.55   # 5->4, 60%->55%
TRAIL_T2 = 8.0;  TRAIL_L2 = 0.70   # 10->8, 75%->70%
TRAIL_T3 = 15.0; TRAIL_L3 = 0.85   # 18->15, 85% unchanged
TRAIL_T4 = 25.0; TRAIL_L4 = 0.70   # runner same

CONV_MIN = 0.55; PERSIST = 2
LOSS_COOL = 60; WIN_COOL = 20; EXEC_SLIP = 1.0

class _SD:
    def __init__(s,d): s.oi=float(d.get("oi",0)); s.ltp=float(d.get("ltp",0))
class _MS:
    def __init__(s,sd,right):
        s._s={}
        for k,v in sd.items():
            p=k.strip("[]").replace("'","").replace('"','').split(",")
            if len(p)==2:
                st=float(p[0].strip()); r=p[1].strip()
                if r==right: s._s[st]=_SD(v)
    def __iter__(s): return iter(s._s)
    def items(s): return s._s.items()
    def get(s,k,d=None): return s._s.get(float(k))
    def __bool__(s): return len(s._s)>0
class Snap:
    def __init__(s,d):
        s.spot=float(d.get("spot",0)); s.atm_strike=float(d.get("atm",0))
        s.atm_ce_ltp=float(d.get("ce_ltp",float('nan'))); s.atm_pe_ltp=float(d.get("pe_ltp",float('nan')))
        s.total_call_oi=float(d.get("total_ce_oi",0)); s.total_put_oi=float(d.get("total_pe_oi",0))
        s.is_clean=bool(d.get("is_clean",True))
        sd=d.get("strikes",{}); s.call_strikes=_MS(sd,"call"); s.put_strikes=_MS(sd,"put")

class Brain:
    def __init__(s): s.L={"ts":{}}
    def evaluate(s,r,dt):
        if not r or not r.entry_allowed: return r
        slot=f"{dt.hour:02d}:{(dt.minute//15)*15:02d}"; pen=0
        sl=s.L.get("ts",{}).get(slot)
        if sl:
            tot=sl["w"]+sl["l"]
            if tot>=12:
                wr=sl["w"]/tot
                if wr<0.30: pen=0.06
                elif wr<0.40: pen=0.03
        r.score=max(r.score-pen,0)
        cf=CONV_MIN
        vr=getattr(r,'vix_regime','MID')
        if vr=='HIGH': cf=max(cf,0.63)
        elif vr=='EXTREME': cf=max(cf   ,0.70)
        if r.score<cf: r.entry_allowed=False
        return r
    def record(s,t):
        edt=datetime.strptime(t['et'],'%Y-%m-%d %H:%M:%S')
        slot=f"{edt.hour:02d}:{(edt.minute//15)*15:02d}"
        sl=s.L.setdefault("ts",{}).setdefault(slot,{"w":0,"l":0})
        if t['pnl']>=0: sl["w"]+=1
        else: sl["l"]+=1

class PremTracker:
    def __init__(s): s.ce=deque(maxlen=15); s.pe=deque(maxlen=15)
    def update(s,c,p):
        if c>0: s.ce.append(c)
        if p>0: s.pe.append(p)
    def rising(s,d,n=3):
        h=list(s.ce) if d=='CE' else list(s.pe)
        if len(h)<n+1: return True
        return h[-1]>h[-(n+1)]
    def not_fading(s,d,n=10,mx=0.02):
        h=list(s.ce) if d=='CE' else list(s.pe)
        if len(h)<n: return True
        pk=max(h[-n:]); return (pk-h[-1])/pk<=mx if pk>0 else True
    def reset(s): s.ce.clear(); s.pe.clear()

def stream(fp):
    with open(fp) as f:
        for line in f:
            line=line.strip()
            if not line: continue
            try:
                o=json.loads(line)
                if o.get("_type")=="metadata": continue
                yield o
            except: continue

def run_backtest():
    print("="*70)
    print("  HAWK v16.1 — Slight loss reduction")
    print(f"  SL:{SL_PTS} (tighten to {SL_TIGHT} if stalled)")
    print(f"  Prem:{MIN_PREM}-{MAX_PREM} | Trail: @{TRAIL_T1}→{TRAIL_L1:.0%} @{TRAIL_T2}→{TRAIL_L2:.0%} @{TRAIL_T3}→{TRAIL_L3:.0%} @{TRAIL_T4}→{TRAIL_L4:.0%}")
    print("="*70)
    if not os.path.exists(DATA_FILE): print(f"FATAL: {DATA_FILE} not found!"); return

    eng=NiftyEngine(); brn=Brain(); cap=START_CAP; prem=PremTracker()
    trade=None; hist=[]; day=""; day_n=0; dpnl=0.0
    nxt=0.0; ct_ce=0; ct_pe=0; csl={"CE":0,"PE":0}
    ticks=0; last=None; t0=time.time(); trade_ticks=0

    for raw in stream(DATA_FILE):
        ticks+=1; last=raw; ts=raw["ts"]; dt=datetime.fromtimestamp(ts)
        ht=dt.strftime('%Y-%m-%d %H:%M:%S'); ds=ht[:10]; _SIM_CLOCK[0]=float(ts)
        ce=raw['ce_ltp']; pe=raw['pe_ltp']
        prem.update(ce,pe)

        if ds!=day:
            if day:
                eng.reset_session(); prem.reset()
                if trade:
                    ltp=ce if trade['dir']=='CE' else pe
                    _close(trade,ltp,ht,"EOD CLOSE"); hist.append(trade); brn.record(trade)
                    cap+=trade['pc']; dpnl+=trade['pnl']; trade=None
                print(f"   > {day} | {dpnl:+.1f}pts | {day_n}T")
            day=ds; day_n=0; dpnl=0; nxt=0; ct_ce=0; ct_pe=0; csl={"CE":0,"PE":0}
            print(f"  {day}...")

        sn=Snap(raw); fp=float(raw.get("futures",sn.spot))
        toi=sn.total_call_oi+sn.total_put_oi; vix=float(raw.get("vix",0))
        res=eng.update(sn,fp,futures_oi=toi,vix_value=vix)
        res=brn.evaluate(res,dt)
        cm=dt.hour*60+dt.minute; safe=(9*60+20)<=cm<(15*60+15)

        if trade:
            trade_ticks+=1
            ltp=ce if trade['dir']=='CE' else pe
            if ltp>trade['pk']: trade['pk']=ltp
            pp=trade['pk']-trade['ep']

            # Adaptive SL: tighten if stalled (new parameters)
            if trade_ticks==STALL_CHECK_TICKS and pp<STALL_MIN_MOVE and not trade.get('sl_adapted'):
                trade['sl']=trade['ep']-SL_TIGHT
                trade['sl_adapted']=True

            # Trail: new stages
            tsl=trade['tsl']
            if pp>=TRAIL_T4:   tsl=max(tsl, trade['ep']+pp*TRAIL_L4)
            elif pp>=TRAIL_T3: tsl=max(tsl, trade['ep']+pp*TRAIL_L3)
            elif pp>=TRAIL_T2: tsl=max(tsl, trade['ep']+pp*TRAIL_L2)
            elif pp>=TRAIL_T1: tsl=max(tsl, trade['ep']+pp*TRAIL_L1)
            trade['tsl']=tsl
            esl=max(trade['sl'], tsl)

            reason=None; fp_=ltp
            if cm>=(15*60+25): reason="EOD CLOSE"
            elif ltp<=esl:
                if tsl>trade['sl']: reason="TRAIL SL"; fp_=max(ltp,tsl-EXEC_SLIP)
                else: reason="SL HIT"; fp_=max(ltp,trade['sl']-EXEC_SLIP)

            if reason:
                _close(trade,fp_,ht,reason); hist.append(trade); brn.record(trade)
                cap+=trade['pc']; dpnl+=trade['pnl']
                loss=trade['pnl']<0
                if loss:
                    csl[trade['dir']]=min(csl.get(trade['dir'],0)+1,3)
                    csl["PE" if trade['dir']=="CE" else "CE"]=0; nxt=ts+LOSS_COOL
                else: csl[trade['dir']]=0; nxt=ts+WIN_COOL
                eng.reset_after_exit(reason); trade=None; trade_ticks=0

        elif safe and ts>=nxt:
            if res and res.entry_allowed:
                d=res.direction; conv=res.score
                mc=CONV_MIN; cs=csl.get(d,0)
                if cs>=2: mc+=0.06
                elif cs>=1: mc+=0.03
                if conv>=mc:
                    ok=True
                    if res.vote_detail:
                        for v in res.vote_detail:
                            if "PREM_VEL:" in str(v) and f"PREM_VEL:{d}" not in str(v): ok=False; break
                    if ok and not prem.rising(d,3): ok=False
                    if ok and not prem.not_fading(d,10,0.02): ok=False
                    if ok:
                        if d=='CE': ct_ce+=1; ct_pe=0
                        else: ct_pe+=1; ct_ce=0
                    else: ct_ce=0; ct_pe=0
                else: ct_ce=0; ct_pe=0
            else: ct_ce=0; ct_pe=0

            if ct_ce>=PERSIST or ct_pe>=PERSIST:
                td='CE' if ct_ce>=PERSIST else 'PE'
                ltp=ce if td=='CE' else pe
                if MIN_PREM<=ltp<=MAX_PREM:
                    vr=getattr(res,'vix_regime','MID') if res else 'MID'
                    trade={
                        'dir':td, 'ep':ltp, 'pk':ltp, 'sl':ltp-SL_PTS,
                        'tsl':ltp-SL_PTS, 'et':ht, 'ets':ts, 'ecap':cap,
                        'conv':res.score if res else 0, 'sl_adapted':False,
                        'xp':None, 'xt':None, 'pnl':None, 'pp':None, 'pc':0, 'reason':None,
                        'prob':getattr(res,'probability',0) if res else 0,
                        'vr':vr, 'dt':raw.get('_day_type','?')
                    }
                    day_n+=1; nxt=ts+WIN_COOL; ct_ce=0; ct_pe=0; trade_ticks=0

    if trade and last:
        ltp=last['ce_ltp'] if trade['dir']=='CE' else last['pe_ltp']
        _close(trade,ltp,datetime.fromtimestamp(last['ts']).strftime('%Y-%m-%d %H:%M:%S'),"EOD CLOSE")
        hist.append(trade); brn.record(trade); cap+=trade['pc']; dpnl+=trade['pnl']
        print(f"   > {day} | {dpnl:+.1f}pts | {day_n}T")

    _report(hist,ticks,time.time()-t0,cap)
    out=[]
    for t in hist:
        out.append({'dir':t['dir'],'entry_price':t['ep'],'peak_price':t['pk'],
            'sl_pts':SL_PTS,'entry_time':t['et'],'exit_time':t['xt'],
            'exit_price':t['xp'],'pnl':t['pnl'],'pnl_pct':t.get('pp',0),
            'pnl_cash':t['pc'],'reason':t['reason'],'peak_pts':t['pk']-t['ep'],
            'conviction':t['conv'],'probability':t.get('prob',0),
            'vix_regime':t.get('vr','?'),'entry_capital':t['ecap'],
            '_day_type':t.get('dt','?'),'sl_adapted':t.get('sl_adapted',False)})
    with open("hawk_backtest_v16_1_results.json","w") as f: json.dump(out,f,indent=2,default=str)
    print(f"\n  Saved hawk_backtest_v16_1_results.json"); print("="*70)

def _close(t,xp,xt,reason):
    t['xp']=xp; t['pnl']=xp-t['ep']
    t['pp']=(xp/t['ep'])-1 if t['ep']>0 else 0
    t['reason']=reason; t['xt']=xt; t['pc']=t['ecap']*t['pp']

def _report(trades,ticks,el,fcap):
    print("\n"+"="*70); print("  HAWK v16.1 RESULTS"); print("="*70)
    n=len(trades)
    if n==0: print("  No trades."); return
    w=sum(1 for t in trades if t['pnl']>0); l=n-w; wr=w/n*100
    tp=sum(t['pnl'] for t in trades)
    aw=sum(t['pnl'] for t in trades if t['pnl']>0)/w if w else 0
    al=sum(t['pnl'] for t in trades if t['pnl']<=0)/l if l else 0
    gp=sum(t['pnl'] for t in trades if t['pnl']>0)
    gl=abs(sum(t['pnl'] for t in trades if t['pnl']<0))
    pf=gp/gl if gl>0 else float('inf'); ex=tp/n
    c=START_CAP; pk=c; dd=0
    for t in trades: c+=c*(t.get('pp',0) or 0); pk=max(pk,c); d=(c-pk)/pk if pk>0 else 0; dd=min(dd,d)
    mc=0; cc=0
    for t in trades:
        if t['pnl']<=0: cc+=1
        else: cc=0
        mc=max(mc,cc)
    ps=sum(max(t['pk']-t['ep'],0) for t in trades); capr=tp/ps*100 if ps>0 else 0
    print(f"  Ticks: {ticks:,} | Trades: {n} | {w}W/{l}L WR={wr:.1f}%")
    print(f"  PnL: {tp:+.1f} | AvgW: {aw:+.1f} | AvgL: {al:+.1f} | PF: {pf:.2f} | Exp: {ex:+.1f}")
    print(f"  DD: {dd:.1%} | ConsecL: {mc} | Capture: {capr:.0f}%")
    print(f"  Capital: {START_CAP:,.0f} -> {fcap:,.0f} ({(fcap/START_CAP-1)*100:+.1f}%)")
    print()
    rs=Counter(t['reason'] for t in trades)
    for r,cnt in rs.most_common():
        s=[t for t in trades if t['reason']==r]
        a=sum(t['pnl'] for t in s)/len(s); tot=sum(t['pnl'] for t in s)
        print(f"  {r:18s}: {cnt:3d} WR={sum(1 for t in s if t['pnl']>0)/len(s)*100:.0f}% avg={a:+.1f} tot={tot:+.1f}")
    print()
    dy=defaultdict(list)
    for t in trades: dy[t['et'][:10]].append(t)
    for d in sorted(dy):
        tl=dy[d]; print(f"  {d}: {len(tl):2d}T {sum(1 for t in tl if t['pnl']>0):2d}W {sum(t['pnl'] for t in tl):+.1f}")
    print()
    adapted=sum(1 for t in trades if t.get('sl_adapted'))
    print(f"  Adaptive SL tightened: {adapted}/{n}")
    adapted_sl=[t for t in trades if t.get('sl_adapted') and t['reason']=='SL HIT']
    if adapted_sl: print(f"    Saved avg: {8.8-abs(sum(t['pnl'] for t in adapted_sl)/len(adapted_sl)):.1f}pts per adapted SL")
    print()
    vg=defaultdict(list)
    for t in trades: vg[t.get('vr','?')].append(t)
    for v in sorted(vg):
        tl=vg[v]; print(f"  {v:8s}: {len(tl):2d}T WR={sum(1 for t in tl if t['pnl']>0)/len(tl)*100:.0f}% pnl={sum(t['pnl'] for t in tl):+.0f}")
    print()
    for lo,hi,lb in [(0,3,'<3'),(3,6,'3-6'),(6,10,'6-10'),(10,20,'10-20'),(20,999,'20+')]:
        sub=[t for t in trades if lo<=(t['pk']-t['ep'])<hi]
        if sub: print(f"  peak {lb:5s}: {len(sub):3d}T pnl={sum(t['pnl'] for t in sub):+.0f}")

if __name__=="__main__": run_backtest()