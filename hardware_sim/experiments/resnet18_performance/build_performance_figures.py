#!/usr/bin/env python3
"""Regenerate README SVG figures from committed CSVs; no simulations or dependencies."""
import csv
from pathlib import Path
from html import escape

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'figures'
OUT.mkdir(exist_ok=True)

def read(path):
    with (ROOT / path).open(newline='') as f:
        return list(csv.DictReader(f))

perf = {r['scenario']: r for r in read('performance_comparison.csv')}
sram = {int(r['sram_kib_per_operand']): r for r in read('sram_sweep/sram_comparison.csv')}
prof = {r['scenario'].replace('_lora', '+lora'): r for r in read('gpu/a100/forward_profile/operator_summary.csv')}
# Use archived comparison CSVs for prefetch-inclusive timing.
sim = {64: {r['scenario']: r for r in read('scalesim/comparison.csv')},
       128: {r['scenario']: r for r in read('sram_sweep/runs/128k/comparison.csv')}}
CASES = ['original', 'clustered', 'clustered+lora']
LABELS = ['Original', 'Clustered', 'Clustered + LoRA']
GPU = '#334155'; SIM64 = '#91a5bf'; SIM128 = '#087f8c'; STALL = '#c46b36'; OTHER = '#8a9bb0'; TEXT = '#172b43'; MUTED = '#52677e'; GRID = '#e3e9f0'
FREQ = 1.41  # illustrative reference, NOT measured GPU clock or verified chip Fmax

def num(r, k): return float(r[k])
def t(x,y,s,size=15,fill=TEXT,weight='400',anchor='start'):
    return f'<text x="{x}" y="{y}" font-family="Arial,Helvetica,sans-serif" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{escape(str(s))}</text>'
def rect(x,y,w,h,c,rx=4): return f'<rect x="{x}" y="{y}" width="{max(0,w)}" height="{h}" rx="{rx}" fill="{c}"/>'
def line(x1,y1,x2,y2,c=GRID): return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}"/>'
def start(title,subtitle,h):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 {h}" width="1000" height="{h}" role="img">',f'<title>{escape(title)}</title>',rect(0,0,1000,h,'#ffffff',12),t(34,42,title,25,weight='700'),t(34,70,subtitle,15,MUTED)]
def legend(parts,y):
    items=[]; x=34
    for label,color in parts:
        items.extend([rect(x,y-12,13,13,color,2),t(x+21,y,label,14,MUTED)])
        x+=len(label)*7.7+45
    return items

def save(name,els):
    (OUT/name).write_text('\n'.join(els+['</svg>'])+'\n')

def grid(els,x,y0,y1,w,m,ticks,fmt):
    for tick in ticks:
        xx=x+w*tick/m
        els.extend([line(xx,y0,xx,y1),t(xx,y1+22,fmt(tick),13,MUTED,anchor='middle')])

# Figure 1: three scenarios, three platforms; simulator is prefetch inclusive.
e=start('Inference timing: measured vs conditional','Batch 1 · FP32 GPU · simulator time assumes 1.41 GHz; prefetch-inclusive GEMM sum',504)
x=240; w=655; scale=5
for i,(case,label) in enumerate(zip(CASES,LABELS)):
    y=110+i*112
    e.append(t(34,y+45,label,16,weight='700'))
    key='original' if case=='clustered' else case
    vals=[num(perf[case],'gpu_mean_latency_ms'),num(sim[64][key],'serial_sum_prefetch_inclusive_cycles')/(FREQ*1e6),num(sim[128][key],'serial_sum_prefetch_inclusive_cycles')/(FREQ*1e6)]
    for j,(v,c) in enumerate(zip(vals,[GPU,SIM64,SIM128])):
        yy=y+j*27; bw=w*v/scale
        e.extend([rect(x,yy,bw,20,c,3),t(x+bw+10,yy+15,f'{v:.3f} ms',14,weight='700')])
e+=legend([('A100 measured',GPU),('64 KiB estimate',SIM64),('128 KiB estimate',SIM128)],466)
e.append(t(34,489,'Different execution scopes: complete GPU forward pass vs serial simulator GEMMs.',14,MUTED))
save('latency.svg',e)

# Figure 2: baseline cycles decomposed, with absolute counts and percentages.
e=start('SRAM sensitivity: original model','64 × 64 WS · USER BW160 · configured capacity per operand',350)
x=195; w=680; scale=6.0
grid(e,x,100,240,w,scale,[0,1,2,3,4,5,6],lambda v:f'{v}M')
for i,n in enumerate([64,128]):
    r=sram[n]; y=116+i*77
    compute=num(r,'baseline_nonstall_cycles')/1e6; stall=num(r,'baseline_stall_cycles')/1e6
    a=w*compute/scale;b=w*stall/scale
    e.extend([t(34,y+24,f'{n} KiB',17,weight='700'),rect(x,y,a,36,SIM128,0),rect(x+a,y,b,36,STALL,0),t(x+a+b+10,y+24,f'{compute+stall:.3f}M',15,weight='700'),t(x+a+b-10,y+24,f'{100*stall/(stall+compute):.1f}% stalls',14,'#ffffff','700','end')])
e+=legend([('Nonstall cycles: 602,581 in both',SIM128),('Stall cycles',STALL)],301)
e.append(t(34,329,'Doubling SRAM reduced baseline cycles by 42.1%; LoRA added 159,361 cycles at both capacities.',14,MUTED))
save('sram_sensitivity.svg',e)

# Figure 3: GPU operator duration and kernel counts.
e=start('A100 operator-level profiling','19 steady-state profiled forwards per scenario · summed CUDA kernel durations',395)
x=240; w=600; scale=2.3
grid(e,x,100,270,w,scale,[0,.5,1,1.5,2],lambda v:f'{v:g} ms')
for i,(case,label) in enumerate(zip(CASES,LABELS)):
    r=prof[case]; y=112+i*54; a=num(r,'gemm_operator_cuda_ms'); b=num(r,'non_gemm_cuda_ms'); aw=w*a/scale; bw=w*b/scale
    e.extend([t(34,y+22,label,16,weight='700'),rect(x,y,aw,32,SIM128,0),rect(x+aw,y,bw,32,OTHER,0),t(x+aw+bw+10,y+14,f'{a+b:.3f} ms',14,weight='700'),t(x+aw+bw+10,y+30,f'{int(num(r,"total_kernels"))} kernels',13,MUTED)])
e+=legend([('Conv / Linear kernels',SIM128),('Other kernels',OTHER)],334)
e.append(t(34,361,'About 90% of summed kernel duration is attributed to convolution and linear operators.',14,MUTED))
e.append(t(34,381,'Profiling perturbs timing; kernel durations are not complete inference latency.',14,MUTED))
save('operator_breakdown.svg',e)

# Figure 4: theoretical encoded storage.
e=start('Analytical weight representation size','FP32 dense weights vs uint8 cluster indices + FP32 codebooks and adapters',330)
x=240; w=630; scale=45
for i,(case,label) in enumerate(zip(CASES,LABELS)):
    v=num(perf[case],'analytical_weight_storage_MiB'); y=105+i*61; bw=w*v/scale
    e.extend([t(34,y+23,label,16,weight='700'),rect(x,y,bw,34,[GPU,SIM64,SIM128][i]),t(x+bw+10,y+23,f'{v:.2f} MiB',15,weight='700')])
e.append(t(34,305,'Encoded representation only; GPU weights are reconstructed before timing, so allocation is not reduced.',14,MUTED))
save('weight_storage.svg',e)
print('Generated:', ', '.join(str(p.relative_to(ROOT)) for p in sorted(OUT.glob('*.svg'))))
