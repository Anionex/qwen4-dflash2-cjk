"""Render the numerical comparison as SVG with an optional local PNG preview."""
import json
import sys
import shutil
import subprocess
from pathlib import Path
from xml.sax.saxutils import escape

DARK='#172f3f'
BLUE='#285fa2'
TEAL='#007265'
MUTED='#506371'
LIGHT='#d8e2e5'

def chart(m):
    v=['<svg xmlns="http://www.w3.org/2000/svg" width="1360" height="668" viewBox="0 0 1360 668" role="img">',
       '<title>首位命中差及教师高置信度下的中英文对比</title>', '<rect width="1360" height="668" fill="#fcfdfb"/>']
    def text(x,y,t,size=17,weight=400,fill=DARK,align='start'):
        v.append(f'<text x="{x}" y="{y}" font-family="Helvetica Neue, Hiragino Sans GB, Noto Sans CJK SC, sans-serif" font-size="{size}" font-weight="{weight}" text-anchor="{align}" fill="{fill}">{escape(t)}</text>')
    def line(x1,y1,x2,y2,color=LIGHT,w=1):
        v.append(f'<path d="M{x1} {y1}L{x2} {y2}" stroke="{color}" stroke-width="{w}"/>')
    def point(x,y,r,color):
        v.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}"/>')
    text(42,55,'教师置信度相近时，中文草稿的首位命中率仍较低',32,700)
    text(42,94,'Qwen4-35B-A3B NVFP4   /   IncoAI DFlash2      ·      48 对场景      ·      改写与续写      ·      提示及上文中未出现过的文字 token',18,400,MUTED)
    line(42,119,1318,119,DARK,1.5)
    text(42,163,'英文命中率减去中文命中率',22,700)
    text(42,193,'单位为百分点，横线表示按场景重采样的 95% 区间',16,400,MUTED)
    x=lambda n:235+n*13.5
    for t in [0,5,10,15,20,25]:
        line(x(t),230,x(t),533,DARK if t==0 else LIGHT)
        text(x(t),222,str(t),14,400,MUTED,'middle')
    p=m['paired'];a=m['adjusted']
    data=[('原始差距',p['primary']['hit']['output_gap']),('按最高概率分组',a['pmax']['residual']),
          ('按前两名分差分组',a['margin']['residual']),('按熵分组',a['entropy']['residual']),
          ('同场景三项近邻配对',m['same_scene']['metrics']['hit']['output_gap']),
          ('仅教师最高概率 ≥ 99%',p['very_confident']['hit']['output_gap'])]
    for i,(name,col) in enumerate(data):
        y=251+i*52
        color=TEAL if i==1 else DARK
        est=col['estimate']*100
        lo,hi=[z*100 for z in col['ci95']]
        text(42,y+6,name,16,600 if i==1 else 400,color)
        line(x(lo),y,x(hi),y,color,2.5)
        for z in [lo,hi]:line(x(z),y-5,x(z),y+5,color,2)
        point(x(est),y,6,color)
        text(640,y+6,f'{est:.1f}',18,700,color,'end')
    line(678,146,678,556,LIGHT,1.5)
    text(714,163,'仅看教师最高概率 ≥ 99% 的位置',22,700)
    y0=189
    for j,(l,lab,color) in enumerate([('zh','中文',TEAL),('en','英文',BLUE)]):
        x0=720+185*j
        point(x0,y0,5,color)
        n=m['subgroups']['very_confident'][l]['n']
        text(x0+13,y0+6,f'{lab}   {n:,} 处',16,500,color)
    scale=lambda a:920+359*a
    for u in [0,.25,.5,.75,1]:
        text(scale(u),228,str(int(u*100))+'%',14,400,MUTED,'middle')
        line(scale(u),236,scale(u),542)
    for i,(label,key) in enumerate([('教师最高概率','pmax'),('草稿首位命中率','hit'),('教师 token 入围率','covered'),('全词表概率重合度','overlap')]):
        y=266+79*i
        text(714,y+4,label,17,500)
        for j,(l,color) in enumerate([('zh',TEAL),('en',BLUE)]):
            value=p['very_confident'][key][l]['estimate']
            yy=y-11+22*j
            line(920,yy,scale(value),yy,color,12)
            text(scale(value)-6,yy+5,f'{value*100:.2f}%' if key=='pmax' else f'{value*100:.1f}%',13,700,'white','end')
    line(42,569,1318,569,LIGHT,1.5)
    text(42,604,'每种输入语言与任务等权。重合度为教师与选择器介入前草稿的全词表概率逐项取小后求和，温度取 1。',16,400,MUTED)
    text(42,633,'实际生成采用贪心验证。分层和近邻配对衡量相关差异，不能单独识别因果效应。',16,400,MUTED)
    return '\n'.join(v+['</svg>'])

if __name__=='__main__':
    p=Path(sys.argv[1])
    path=p.parent/'comparison.svg'
    path.write_text(chart(json.loads(p.read_text())['main']))
    if shutil.which('rsvg-convert'):
        subprocess.run(['rsvg-convert','-w','1632','-o',str(path.with_suffix('.png')),str(path)],timeout=30,check=True)
