import pandas as pd
import dash
from dash import dcc, html
from dash.dependencies import Input, Output, State
import plotly.express as px
import plotly.graph_objects as go

# ------------------------------------------------------------------ data
spacex_df = pd.read_csv("spacex_launch_dash.csv")
spacex_df['Outcome'] = spacex_df['class'].map({1: 'Success', 0: 'Failure'})
min_payload = spacex_df['Payload Mass (kg)'].min()
max_payload = spacex_df['Payload Mass (kg)'].max()
SITES = sorted(spacex_df['Launch Site'].unique())
BOOSTERS = sorted(spacex_df['Booster Version Category'].unique())
N = len(spacex_df)

# site coordinates: notebook 06 (Folium)
COORDS = {'CCAFS LC-40': (28.5623, -80.5774), 'CCAFS SLC-40': (28.5632, -80.5768),
          'KSC LC-39A': (28.5733, -80.6469), 'VAFB SLC-4E': (34.6328, -120.6107)}
# tuned classifiers: notebook 08 (10-fold GridSearchCV accuracy, accuracy on 18 held-out launches)
MODELS = [('Logistic Regression', 84.6, 83.3, 'C 0.01 · lbfgs'),
          ('SVM', 84.8, 83.3, 'sigmoid kernel · C 1 · gamma 0.032'),
          ('Decision Tree', 87.7, 83.3, 'gini · depth 2 · min leaf 2 · min split 10'),
          ('KNN', 84.8, 83.3, '10 neighbours · Manhattan distance')]


# ------------------------------------------------------------------ chart helpers
# Palette names (INK, SUB, BGC, GOOD, BAD, GRID, WALL, WALLGRID, ACCENT, DISPLAY, MONO, ...) come from each page.
def style_fig(fig, title, height=470):
    fig.update_layout(
        title=dict(text=title, x=0.02, xanchor='left', y=0.96, font=dict(family=DISPLAY, size=22, color=INK)),
        height=height, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family=MONO, size=11, color=SUB), margin=dict(l=40, r=20, t=84, b=40),
        legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(size=11)),
        hoverlabel=dict(bgcolor=BGC, bordercolor=ACCENT, font=dict(family=MONO, size=12, color=INK)),
        transition=dict(duration=500, easing='cubic-in-out'))
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    return fig


def in_range(rng):
    col = spacex_df['Payload Mass (kg)']
    return spacex_df[(col >= rng[0]) & (col <= rng[1])]


def scene_axis(label=None, **kw):
    # 3D axis walls must be opaque: Plotly ignores alpha on them
    ax = dict(backgroundcolor=WALL, showbackground=True, showgrid=True, gridcolor=WALLGRID,
              zerolinecolor=WALLGRID, linecolor=WALLGRID, tickfont=dict(family=MONO, size=10, color=SUB))
    ax['title'] = dict(font=dict(family=MONO, size=11, color=ACCENT))
    if label:
        ax['title']['text'] = label
    ax.update(kw)
    return ax


def scene(xa, ya, za, aspect, eye):
    return dict(xaxis=xa, yaxis=ya, zaxis=za, bgcolor='rgba(0,0,0,0)', aspectmode='manual',
                aspectratio=aspect, camera=dict(eye=eye))


# Optional glow treatments a page can switch on: lime edges on bars, halos on points, orbit rings
EDGE_COLOR = HALO_COLOR = ORBIT_COLOR = None
LIGHT = dict(ambient=0.55, diffuse=0.9, specular=0.7, roughness=0.35, fresnel=0.4)

CUBE_I = [0, 0, 4, 4, 0, 0, 1, 1, 2, 2, 3, 3]
CUBE_J = [1, 2, 5, 6, 1, 5, 2, 6, 3, 7, 0, 4]
CUBE_K = [2, 3, 6, 7, 5, 4, 6, 5, 7, 6, 4, 7]


def bar_mesh(x, y, z0, z1, color, text, opacity=1.0, w=0.36):
    return go.Mesh3d(
        x=[x - w, x + w, x + w, x - w] * 2, y=[y - w, y - w, y + w, y + w] * 2, z=[z0] * 4 + [z1] * 4,
        i=CUBE_I, j=CUBE_J, k=CUBE_K, color=color, opacity=opacity, flatshading=True,
        lighting=LIGHT,
        lightposition=dict(x=0, y=0, z=400), hovertext=text, hoverinfo='text', showlegend=False)


def bar_edges(x, y, z0, z1, color, w=0.36):
    c = [(x - w, y - w), (x + w, y - w), (x + w, y + w), (x - w, y + w)]
    xs, ys, zs = [], [], []
    for z in (z0, z1):
        for a, b in c + [c[0]]:
            xs.append(a); ys.append(b); zs.append(z)
        xs.append(None); ys.append(None); zs.append(None)
    for a, b in c:
        xs += [a, a, None]; ys += [b, b, None]; zs += [z0, z1, None]
    return go.Scatter3d(x=xs, y=ys, z=zs, mode='lines', line=dict(color=color, width=2), opacity=0.9,
                        hoverinfo='skip', showlegend=False)


def orbit_traces(cx, cy, rx, ry, z, color):
    import math
    t = [i / 96 * 2 * math.pi for i in range(97)]
    dots = [0.4, 2.3, 4.4]
    return [go.Scatter3d(x=[cx + rx * math.cos(a) for a in t], y=[cy + ry * math.sin(a) for a in t], z=[z] * 97,
                         mode='lines', line=dict(color=color, width=2), opacity=0.45, hoverinfo='skip', showlegend=False),
            go.Scatter3d(x=[cx + rx * math.cos(a) for a in dots], y=[cy + ry * math.sin(a) for a in dots], z=[z] * 3,
                         mode='markers', marker=dict(size=4, color=color), hoverinfo='skip', showlegend=False)]


def legend_dots(fig, items):
    for name, color in items:
        fig.add_trace(go.Scatter3d(x=[None], y=[None], z=[None], mode='markers', name=name,
                                   marker=dict(size=7, color=color)))


def models_fig(title='Tuned classifiers in 3D (accuracy axis starts at 75%)'):
    fig = go.Figure()
    for xi, (name, cv, test, _) in enumerate(MODELS):
        fig.add_trace(bar_mesh(xi, 0, 75, cv, GOOD, f'{name}<br>10-fold CV accuracy: {cv:.1f}%', w=0.3))
        fig.add_trace(bar_mesh(xi, 1, 75, test, BAD, f'{name}<br>Test accuracy: {test:.1f}%', w=0.3))
        if EDGE_COLOR:
            fig.add_trace(bar_edges(xi, 0, 75, cv, EDGE_COLOR, 0.3))
            fig.add_trace(bar_edges(xi, 1, 75, test, EDGE_COLOR, 0.3))
    if ORBIT_COLOR:
        for tr in orbit_traces(1.5, 0.5, 3.4, 1.7, 75, ORBIT_COLOR):
            fig.add_trace(tr)
    legend_dots(fig, [('10-fold CV', GOOD), ('Test (18 launches)', BAD)])
    fig.update_layout(scene=scene(
        scene_axis('Model', tickvals=list(range(4)), ticktext=[m[0] for m in MODELS], range=[-0.6, 3.6]),
        scene_axis(tickvals=[0, 1], ticktext=['CV', 'Test'], range=[-0.8, 1.8]),
        scene_axis('Accuracy %', range=[75, 90]),
        dict(x=1.6, y=0.9, z=0.8), dict(x=1.6, y=-1.9, z=1.0)))
    style_fig(fig, title, height=620)
    fig.update_layout(margin=dict(l=0, r=0, t=84, b=0))
    return fig


def site_stats(sites):
    d = spacex_df[spacex_df['Launch Site'].isin(sites)]
    return len(d), int(d['class'].sum())


import json

# ------------------------------------------------------------------ palette (KAI MORENO: dark 3D portfolio)
BG0, GRAPHITE, CHROME, FG, LIME = '#050505', '#1A1A1A', '#C9CDD2', '#EDEFF2', '#C6FF3D'
INK, SUB, BGC, ACCENT = FG, '#9A9EA3', BG0, LIME
GOOD, BAD, PIE_TEXT = LIME, CHROME, BG0
GRID = 'rgba(237,239,242,0.10)'
WALL, WALLGRID = '#0D0D0D', '#3A3D40'
DISPLAY = "Syne, Inter, system-ui, sans-serif"
MONO = "IBM Plex Mono, ui-monospace, SF Mono, Menlo, monospace"
EDGE_COLOR = HALO_COLOR = ORBIT_COLOR = LIME
LIGHT = dict(ambient=0.35, diffuse=0.8, specular=1.5, roughness=0.12, fresnel=0.8)
SITE_COLORS = [LIME, CHROME, '#6B7075', FG]
BOOSTER_COLORS = [LIME, CHROME, '#6B7075', '#8FB82A', FG]

# ------------------------------------------------------------------ page shell
app = dash.Dash(__name__)
app.title = 'LANDING LAB — Falcon 9 Landing Prediction'

app.index_string = r"""<!DOCTYPE html>
<html lang="en">
<head>
{%metas%}
<meta name="description" content="Falcon 9 landing analytics: SQL, maps, four tuned classifiers, an interactive 3D dashboard and a landing estimator.">
<meta name="theme-color" content="#050505">
<meta property="og:title" content="LANDING LAB — Falcon 9 Landing Prediction">
<meta property="og:description" content="Read the landing before it lands: launch data, tuned models and a live 3D dashboard.">
<title>{%title%}</title>
{%favicon%}
{%css%}
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Syne:wght@500;700;800&family=Inter:wght@400;500&family=IBM+Plex+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
:root{
  --bg:#050505;--graphite:#1A1A1A;--chrome:#C9CDD2;--fg:#EDEFF2;--accent:#C6FF3D;--pill-bg:#C6FF3D;--pill-fg:#050505;
  --font-display:'Syne','Inter',system-ui,sans-serif;--font-text:'Inter',system-ui,sans-serif;--font-mono:'IBM Plex Mono',ui-monospace,'SF Mono',Menlo,monospace;
  --hair:rgba(237,239,242,.14);--soft:rgba(237,239,242,.72);--panel:rgba(26,26,26,.55);
  --Dash-Text-Primary:#EDEFF2;--Dash-Text-Strong:#EDEFF2;--Dash-Text-Weak:#9A9EA3;--Dash-Fill-Inverse-Strong:#050505;
  --Dash-Fill-Interactive-Strong:#C6FF3D;--Dash-Fill-Interactive-Weak:rgba(198,255,61,.15);--Dash-Fill-Disabled:rgba(237,239,242,.15);
  --Dash-Fill-Primary-Hover:rgba(198,255,61,.12);--Dash-Fill-Primary-Active:rgba(198,255,61,.2);
  --Dash-Stroke-Strong:rgba(237,239,242,.35);--Dash-Stroke-Weak:rgba(237,239,242,.12);--Dash-Shading-Weak:rgba(198,255,61,.35);--Dash-Shading-Strong:rgba(0,0,0,.6);
}
*{box-sizing:border-box}
html{background:var(--bg);scroll-behavior:smooth;scroll-padding-top:80px}
body{margin:0;color:var(--fg);font:400 16px/1.6 var(--font-text);overflow-x:hidden}
#react-entry-point{position:relative}
.wrap{max-width:1280px;margin:0 auto;padding:0 clamp(20px,4vw,48px)}
a{color:inherit}
.skip{position:absolute;left:-999px;top:8px;background:var(--accent);color:var(--bg);padding:10px 16px;z-index:50}
.skip:focus{left:8px}
:focus-visible{outline:2px solid var(--accent);outline-offset:3px}
.kick{font:500 12px var(--font-mono);letter-spacing:.14em;text-transform:uppercase;color:var(--accent)}
.mono{font:400 12px var(--font-mono);letter-spacing:.1em;text-transform:uppercase;color:var(--soft)}
h1,h2,h3{font-family:var(--font-display);font-weight:800;margin:0;letter-spacing:-.03em}
h1{font-size:clamp(46px,8.4vw,120px);line-height:.95}
h2{font-size:clamp(34px,5vw,72px);line-height:1;margin:16px 0 20px;max-width:900px}
.acc{color:var(--accent)}
.lede{max-width:540px;font-size:18px;color:var(--soft);margin:0}
.pill{display:inline-flex;align-items:center;min-height:44px;padding:0 26px;border-radius:999px;background:var(--pill-bg);color:var(--pill-fg);border:1px solid var(--pill-bg);font:500 14px var(--font-text);text-decoration:none;cursor:pointer;transition:transform .2s,background .2s,color .2s}
.pill:hover{transform:translateY(-2px)}.pill:active{transform:none}
.pill.ghost{background:transparent;color:var(--fg);border-color:var(--hair)}
.pill.ghost:hover{border-color:var(--accent);color:var(--accent)}

/* header */
.top{position:fixed;top:0;left:0;right:0;z-index:20;padding-bottom:22px;background:linear-gradient(var(--bg) 60%,rgba(5,5,5,0))}
.top .wrap{display:flex;justify-content:space-between;align-items:center;height:72px;gap:20px}
.brand{font:800 18px var(--font-display);letter-spacing:.06em}
.top nav{display:flex;gap:28px}
.top nav a{font:400 12px var(--font-mono);letter-spacing:.12em;text-transform:uppercase;text-decoration:none;color:var(--soft);padding:12px 0}
.top nav a:hover{color:var(--accent)}
.live{display:flex;align-items:center;gap:8px;font:400 12px var(--font-mono);letter-spacing:.1em;text-transform:uppercase;color:var(--soft)}
.live::before{content:'';width:8px;height:8px;border-radius:50%;background:var(--accent)}

/* hero */
.hero{position:relative;min-height:100dvh;display:flex;flex-direction:column;justify-content:center;padding-top:80px;overflow:hidden}
#hero3d{position:absolute;inset:0;width:100%;height:100%;z-index:0}
.hero .wrap{position:relative;z-index:1;width:100%;padding-bottom:116px}
.hero .info{display:flex;flex-wrap:wrap;gap:6px 28px;margin-bottom:26px}
.hero .lede{margin:26px 0 30px}
.metrics{display:grid;grid-template-columns:repeat(4,max-content);gap:12px clamp(24px,5vw,64px);margin-top:44px}
.metrics b{display:block;font:800 clamp(30px,4vw,48px)/1 var(--font-display);letter-spacing:-.03em}
.hero-foot{position:absolute;z-index:1;bottom:22px;left:0;right:0}
@media (max-height:780px){.hero-foot{display:none}}
.hero-foot .wrap{display:flex;justify-content:space-between}

/* sections */
section.wrap{padding-top:clamp(70px,10vw,130px);padding-bottom:10px}
.svcs{display:grid;grid-template-columns:repeat(3,1fr);gap:28px;margin-top:20px}
.svc{padding:0 0 10px}
.objc{display:block;width:100%;height:280px}
.smeta{display:flex;justify-content:space-between;border-top:1px solid var(--hair);padding-top:14px;margin-top:6px}
.smeta .acc{font-weight:500}
.svc h3{font-size:clamp(24px,2.4vw,32px);margin:14px 0 10px;transition:color .25s}
.svc.on h3{color:var(--accent)}
.svc p{color:var(--soft);margin:0 0 14px;font-size:15px}
.svc ul{margin:0;padding:0;list-style:none;font:400 13px var(--font-mono);color:var(--soft)}
.svc li{padding:8px 0;border-top:1px solid var(--hair)}
.band{position:relative;height:clamp(460px,78vh,760px);margin-top:90px;overflow:hidden}
#band3d{position:absolute;inset:0;width:100%;height:100%}
.bandtxt{position:relative;z-index:1;padding-top:clamp(40px,8vh,90px)}
.bandtxt h2{max-width:560px}
#ptr{color:var(--accent)}
.about{display:grid;grid-template-columns:1.2fr 1fr;gap:clamp(24px,5vw,72px);margin-top:20px;align-items:start}
.meta{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin:0}
.meta dt{font:400 11px var(--font-mono);letter-spacing:.12em;text-transform:uppercase;color:var(--soft)}
.meta dd{margin:4px 0 0;font-size:15px}
.logos{display:flex;flex-wrap:wrap;gap:12px 36px;margin-top:48px;padding-top:28px;border-top:1px solid var(--hair);font:800 22px var(--font-display);letter-spacing:.02em;color:var(--chrome)}
.index{margin-top:30px;border-top:1px solid var(--hair)}
.row{display:grid;grid-template-columns:70px 1fr 240px 60px;gap:16px;align-items:center;width:100%;padding:34px 0;background:none;border:0;border-bottom:1px solid var(--hair);color:var(--fg);text-align:left;cursor:pointer;font:400 14px var(--font-text);transition:opacity .25s,color .25s}
.index:has(.row:hover) .row:not(:hover){opacity:.28}
.row:hover{color:var(--accent)}
.row .t{font:800 clamp(28px,4.4vw,64px)/1 var(--font-display);letter-spacing:-.03em}
.row .arrow{display:grid;place-items:center;width:54px;height:54px;border-radius:50%;border:1px solid var(--hair);font-size:20px;transition:background .25s,color .25s}
.row:hover .arrow{background:var(--accent);color:var(--bg);border-color:var(--accent)}
dialog{width:min(920px,calc(100vw - 24px));max-height:92dvh;overflow:auto;background:var(--graphite);color:var(--fg);border:1px solid var(--hair);padding:clamp(22px,4vw,48px)}
dialog::backdrop{background:rgba(5,5,5,.82)}
dialog h2{margin:10px 0 8px;font-size:clamp(30px,4.4vw,56px)}
.x{float:right;min-height:44px;min-width:44px;background:none;border:1px solid var(--hair);color:var(--fg);font:500 13px var(--font-mono);cursor:pointer;border-radius:999px;padding:0 18px}
.x:hover{border-color:var(--accent);color:var(--accent)}
.dmeta{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin:22px 0;padding:16px 0;border-top:1px solid var(--hair);border-bottom:1px solid var(--hair)}
dialog p{color:var(--soft);max-width:680px}
.chaps{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:24px 0}
.chaps div{padding:16px;border:1px solid var(--hair);font-size:14px}
.chaps b{display:block;font:400 11px var(--font-mono);letter-spacing:.12em;color:var(--accent);margin-bottom:6px}
.dstats{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}
.dstats b{display:block;font:800 clamp(28px,4vw,44px)/1.1 var(--font-display);color:var(--accent)}
.take{margin-top:24px;padding-left:16px;border-left:2px solid var(--accent);color:var(--fg)}

/* cursor, edge glow, work preview, giant wordmark */
body.has-cur,body.has-cur *{cursor:none!important}
.cur{position:fixed;left:0;top:0;z-index:100;pointer-events:none;mix-blend-mode:difference;opacity:0}.cur.on{opacity:1}
.cur i{position:absolute;left:-4px;top:-4px;width:8px;height:8px;border-radius:50%;background:#fff}
.cur b{position:absolute;left:-18px;top:-18px;width:36px;height:36px;border-radius:50%;border:1px solid #fff}
.cur.big b{background:#fff}
.edge{position:fixed;left:0;right:0;height:2px;z-index:30;pointer-events:none;background:linear-gradient(90deg,transparent,var(--accent),transparent);box-shadow:0 0 28px 4px rgba(198,255,61,.35)}
.edge.t{top:0}.edge.b{bottom:0}
.peek{position:fixed;left:0;top:0;width:420px;height:280px;z-index:40;pointer-events:none;border:1px solid var(--accent);background:var(--bg);opacity:0;transition:opacity .2s}
.peek.on{opacity:1}.peek canvas{display:block;width:100%;height:100%}
.cwrap{position:relative;overflow:hidden}
#contact3d{position:absolute;inset:0;width:100%;height:100%;z-index:0}
.cwrap .wrap{position:relative;z-index:1}
.giant{font:800 clamp(56px,15.4vw,250px)/.88 var(--font-display);letter-spacing:-.045em;text-align:center;white-space:nowrap;overflow:hidden;margin:70px 0 0;background:linear-gradient(#EDEFF2 10%,#6b6e72 65%,rgba(5,5,5,.2));-webkit-background-clip:text;background-clip:text;color:transparent;user-select:none}

/* lab */
.controls{display:grid;grid-template-columns:minmax(240px,1fr) 2fr;gap:40px;margin-top:30px;padding:24px;border:1px solid var(--hair);background:var(--panel)}
.field-label{display:flex;justify-content:space-between;font:500 12px var(--font-mono);letter-spacing:.12em;text-transform:uppercase;color:var(--accent);margin-bottom:14px}
.readout{color:var(--fg)}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:1px;margin-top:24px;background:var(--hair);border:1px solid var(--hair)}
.kpi{background:var(--bg);padding:20px 22px}
.kpi-label{display:block;font:400 11px var(--font-mono);letter-spacing:.12em;text-transform:uppercase;color:var(--soft)}
.kpi-value{display:block;font:800 44px/1.1 var(--font-display);letter-spacing:-.03em}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-top:20px}
.panel{border:1px solid var(--hair);background:var(--panel);padding:16px}

/* contact */
.contact{text-align:left}
.addr{display:inline-block;margin:18px 0 6px;padding:14px 18px;border:1px solid var(--hair);background:var(--panel);color:var(--fg);font:400 14px var(--font-mono);cursor:pointer;border-radius:0;max-width:100%;overflow-wrap:anywhere;text-align:left}
.addr:hover{border-color:var(--accent);color:var(--accent)}
.copied{display:block;min-height:22px;font:400 12px var(--font-mono);color:var(--accent)}
.form{display:grid;grid-template-columns:repeat(3,1fr);gap:24px;margin-top:30px;padding:26px;border:1px solid var(--hair);background:var(--panel)}
.in{width:100%;min-height:44px;background:var(--bg);border:1px solid var(--hair);color:var(--fg);padding:10px 12px;font:400 15px var(--font-mono);border-radius:0}
.res{margin-top:26px;min-height:110px}
.big{font:800 clamp(64px,10vw,110px)/1 var(--font-display);letter-spacing:-.05em;color:var(--accent)}
.res-text{max-width:620px;color:var(--soft);margin:6px 0 0}
.hint{color:var(--soft);font:13px var(--font-mono)}.err{color:var(--accent);font:500 14px var(--font-mono)}
.foot{margin-top:100px;padding:36px 0 52px;border-top:1px solid var(--hair);display:flex;justify-content:space-between;flex-wrap:wrap;gap:12px}

.js .rv{opacity:0;transform:translateY(18px);transition:opacity .6s ease-out,transform .6s ease-out}
.js .rv.in{opacity:1;transform:none}

/* Dash controls: Dash 2.x/3.x and 3.3+/4 class names */
.Select-control,.Select-menu-outer{background:var(--bg)!important;border:1px solid var(--hair)!important;border-radius:0!important;color:var(--fg)!important}
.Select-value-label,.Select-placeholder,.Select-input>input{color:var(--fg)!important;font-family:var(--font-mono)}
.Select-option{background:var(--bg)!important;color:var(--soft)!important;font-family:var(--font-mono)}
.Select-option.is-focused,.Select-option.is-selected{background:rgba(198,255,61,.14)!important;color:var(--fg)!important}
.dash-dropdown{border:1px solid var(--hair);border-radius:0;font-family:var(--font-mono);min-height:44px}
.dash-dropdown-content{border-radius:0;background:var(--bg);font-family:var(--font-mono)}
.rc-slider-rail{background:var(--hair)}.rc-slider-track{background:var(--accent)}
.rc-slider-handle{background:var(--bg);border:2px solid var(--accent);opacity:1;box-shadow:0 0 16px rgba(198,255,61,.5)}
.rc-slider-dot{background:var(--bg);border-color:var(--hair)}.rc-slider-dot-active{border-color:var(--accent)}
.rc-slider-mark-text,.dash-slider-mark{color:var(--soft);font-family:var(--font-mono);font-size:11px}
.dash-slider-thumb{box-shadow:0 0 16px rgba(198,255,61,.5)}

@media (max-width:1000px){
  .svcs,.about,.controls,.grid,.form,.dmeta,.chaps,.dstats{grid-template-columns:1fr}
  .kpis{grid-template-columns:1fr 1fr}.metrics{grid-template-columns:1fr 1fr}
  .row{grid-template-columns:44px 1fr 54px}.row .c3{display:none}
  .objc{height:240px}
  .top nav,.live{display:none}.hero-foot{display:none}
}
@media (prefers-reduced-motion:reduce){.js .rv{opacity:1;transform:none;transition:none}.pill,.row{transition:none}html{scroll-behavior:auto}}
</style>
</head>
<body>
{%app_entry%}
<footer>{%config%}{%scripts%}{%renderer%}</footer>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script>
(function boot(){
  /* Dash builds the page after this script runs: wait for it */
  if(!document.getElementById('pred-btn')){setTimeout(boot,60);return;}
  document.documentElement.classList.add('js');
  var reduce=matchMedia('(prefers-reduced-motion: reduce)').matches,small=innerWidth<700,fine=matchMedia('(pointer:fine)').matches;
  function clamp(v,a,b){return Math.max(a,Math.min(b,v));}
  function sg(v){return (v>=0?'+':'-')+Math.abs(v).toFixed(2);}
  var mx=0,my=0,act=-1,PEEK=__PEEK__;
  addEventListener('pointermove',function(e){mx=e.clientX/innerWidth-.5;my=e.clientY/innerHeight-.5;
    var p=document.getElementById('ptr');if(p)p.textContent='PTR '+sg(mx*2)+' '+sg(my*2);});

  /* ---------------- shared 3D kit: chrome, lime rim light, glow, orbit rings, dissolving debris ---------------- */
  function studio(){
    var c=document.createElement('canvas');c.width=1024;c.height=512;var g=c.getContext('2d'),gr=g.createLinearGradient(0,0,0,512);
    gr.addColorStop(0,'#f2f4f7');gr.addColorStop(.38,'#7b8087');gr.addColorStop(.5,'#101214');gr.addColorStop(1,'#34373c');
    g.fillStyle=gr;g.fillRect(0,0,1024,512);g.fillStyle='#fff';
    [[40,60,60,180],[240,40,30,240],[420,80,130,26],[620,50,24,230],[760,70,80,200],[930,50,36,220]].forEach(function(r){g.fillRect(r[0],r[1],r[2],r[3]);});
    g.fillStyle='#c6ff3d';g.fillRect(330,150,16,180);g.fillRect(860,180,12,150);g.fillRect(150,300,200,10);
    var t=new THREE.CanvasTexture(c);t.mapping=THREE.EquirectangularReflectionMapping;return t;
  }
  function chrome(){return new THREE.MeshStandardMaterial({color:0xdfe3e8,metalness:1,roughness:.1,envMapIntensity:1.25});}
  function dark(){return new THREE.MeshStandardMaterial({color:0x14161a,metalness:.7,roughness:.34,envMapIntensity:.8});}
  function rimMat(c,k){return new THREE.ShaderMaterial({transparent:true,blending:THREE.AdditiveBlending,depthWrite:false,uniforms:{uC:{value:new THREE.Color(c)},uK:{value:k||1}},
    vertexShader:'varying vec3 vN,vV;void main(){vN=normalize(normalMatrix*normal);vec4 mv=modelViewMatrix*vec4(position,1.);vV=normalize(-mv.xyz);gl_Position=projectionMatrix*mv;}',
    fragmentShader:'uniform vec3 uC;uniform float uK;varying vec3 vN,vV;void main(){float f=pow(1.-abs(dot(vN,vV)),2.2);gl_FragColor=vec4(uC*f*uK,f*uK);}'});}
  function glow(rgb,size,op){
    var c=document.createElement('canvas');c.width=c.height=128;var g=c.getContext('2d'),gr=g.createRadialGradient(64,64,0,64,64,64);
    gr.addColorStop(0,'rgba('+rgb+',.7)');gr.addColorStop(1,'rgba('+rgb+',0)');g.fillStyle=gr;g.fillRect(0,0,128,128);
    var s=new THREE.Sprite(new THREE.SpriteMaterial({map:new THREE.CanvasTexture(c),blending:THREE.AdditiveBlending,transparent:true,opacity:op,depthWrite:false}));s.scale.set(size,size,1);return s;
  }
  function ring(rx,rz,tx,tz,col,dots){
    var g=new THREE.Group(),pts=[];for(var i=0;i<=128;i++){var a=i/128*6.2832;pts.push(new THREE.Vector3(Math.cos(a)*rx,0,Math.sin(a)*rz));}
    g.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts),new THREE.LineBasicMaterial({color:col,transparent:true,opacity:.6})));
    g.rotation.x=tx;g.rotation.z=tz;var ds=[];
    for(var k=0;k<dots;k++){var d=new THREE.Mesh(new THREE.SphereGeometry(.04,10,10),new THREE.MeshBasicMaterial({color:k%2?0xffffff:0xc6ff3d}));d.ph=Math.random()*6.28;d.sp=.3+Math.random()*.5;g.add(d);ds.push(d);}
    g.tick=function(t){ds.forEach(function(d){var a=d.ph+t*.001*d.sp;d.position.set(Math.cos(a)*rx,0,Math.sin(a)*rz);});};return g;
  }
  function debris(geo,n,dir,spread,col,size){
    var pa=geo.attributes.position,na=geo.attributes.normal,pos=new Float32Array(n*3),k=0,tries=0;
    while(k<n&&tries<n*40){tries++;var i=Math.floor(Math.random()*pa.count),d=na.getX(i)*dir.x+na.getY(i)*dir.y+na.getZ(i)*dir.z;if(d<.15)continue;
      var s=Math.pow(Math.random(),2.2)*spread*(.3+d);
      pos[k*3]=pa.getX(i)+dir.x*s+(Math.random()-.5)*.12;pos[k*3+1]=pa.getY(i)+dir.y*s+(Math.random()-.5)*.12;pos[k*3+2]=pa.getZ(i)+dir.z*s+(Math.random()-.5)*.12;k++;}
    var g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.BufferAttribute(pos.subarray(0,k*3),3));
    return new THREE.Points(g,new THREE.PointsMaterial({color:col,size:size,transparent:true,opacity:.85,depthWrite:false}));
  }
  var PT=null;
  function ptex(){
    if(PT)return PT;var c=document.createElement('canvas');c.width=1024;c.height=512;var g=c.getContext('2d');g.fillStyle='#16181b';g.fillRect(0,0,1024,512);
    for(var i=0;i<900;i++){g.fillStyle='rgba('+(60+Math.random()*60|0)+','+(64+Math.random()*60|0)+','+(70+Math.random()*60|0)+','+(Math.random()*.12)+')';g.beginPath();g.arc(Math.random()*1024,Math.random()*512,Math.random()*30+2,0,6.283);g.fill();}
    g.strokeStyle='rgba(198,255,61,.3)';g.lineWidth=1;
    for(var k=0;k<30;k++){g.beginPath();var y=Math.random()*512,a=Math.random()*40+10,f=Math.random()*.03+.005;for(var x=0;x<=1024;x+=8){var yy=y+Math.sin(x*f+k)*a;x?g.lineTo(x,yy):g.moveTo(x,yy);}g.stroke();}
    PT=new THREE.CanvasTexture(c);PT.wrapS=THREE.RepeatWrapping;return PT;
  }
  function planet(r){
    var g=new THREE.Group(),t=ptex(),m=new THREE.Mesh(new THREE.SphereGeometry(r,72,52),new THREE.MeshStandardMaterial({map:t,bumpMap:t,bumpScale:2,metalness:.85,roughness:.42,envMapIntensity:.9}));
    g.add(m);var at=new THREE.Mesh(new THREE.SphereGeometry(r*1.05,72,52),rimMat(0xc6ff3d,1.35));g.add(at);g.surf=m;return g;
  }
  /* a full-length first stage: engines, skirt, stage one, interstage, stage two, ogive fairing, grid fins, four legs */
  function rocket(o){
    o=o||{};var g=new THREE.Group(),R=.3,m=chrome(),d=dark(),legs=[];
    function cyl(rt,rb,h,y,mat,seg){var c=new THREE.Mesh(new THREE.CylinderGeometry(rt,rb,h,seg||40),mat);c.position.y=y;g.add(c);return c;}
    var s1=cyl(R,R,3.8,2.55,m);cyl(R,R,.28,4.59,d);var s2=cyl(R,R,1.3,5.38,m);cyl(R*.97,R*.97,.3,.5,d,32);
    var op=[];for(var i=0;i<=14;i++){var t=i/14;op.push(new THREE.Vector2(R*Math.pow(1-t*t,.6),t*1.25));}
    var fa=new THREE.Mesh(new THREE.LatheGeometry(op,40),m);fa.position.y=6.03;g.add(fa);
    [1.1,2.2,3.3].forEach(function(y){var r=new THREE.Mesh(new THREE.TorusGeometry(R+.002,.006,6,40),d);r.rotation.x=Math.PI/2;r.position.y=.65+y;g.add(r);});
    for(var e=0;e<9;e++){var ea=e?(e-1)/8*6.2832:0,er=e?.15:0,b=new THREE.Mesh(new THREE.CylinderGeometry(.03,.065,.26,12),d);b.position.set(Math.cos(ea)*er,.17,Math.sin(ea)*er);g.add(b);}
    for(var f=0;f<4;f++){var fa2=f*1.5708+.785,fin=new THREE.Mesh(new THREE.BoxGeometry(.2,.02,.15),d);fin.position.set(Math.cos(fa2)*(R+.1),4.4,Math.sin(fa2)*(R+.1));fin.rotation.y=-fa2;g.add(fin);}
    for(var l=0;l<4;l++){var la=l*1.5708,piv=new THREE.Group();piv.position.set(Math.cos(la)*R,1.45,Math.sin(la)*R);piv.rotation.y=-la;
      var arm=new THREE.Group(),lm=new THREE.Mesh(new THREE.BoxGeometry(.045,1.7,.045),m);lm.position.y=-.85;arm.add(lm);
      var ft=new THREE.Mesh(new THREE.BoxGeometry(.2,.04,.2),d);ft.position.y=-1.7;arm.add(ft);arm.rotation.z=(o.legs===false?0:.62);piv.add(arm);g.add(piv);legs.push(arm);}
    [[s1,1],[s2,1],[fa,1]].forEach(function(p){var sh=new THREE.Mesh(p[0].geometry,rimMat(0xc6ff3d,1.4));sh.position.copy(p[0].position);sh.scale.setScalar(1.02);g.add(sh);});
    if(o.flame){
      var fl=new THREE.Mesh(new THREE.ConeGeometry(.24,2.4,24,1,true),new THREE.MeshBasicMaterial({color:0xc6ff3d,transparent:true,opacity:.55,blending:THREE.AdditiveBlending,depthWrite:false,side:THREE.DoubleSide}));
      fl.geometry.translate(0,1.2,0);fl.rotation.x=Math.PI;g.add(fl);
      var fc=new THREE.Mesh(new THREE.ConeGeometry(.12,1.5,16,1,true),new THREE.MeshBasicMaterial({color:0xffffff,transparent:true,opacity:.7,blending:THREE.AdditiveBlending,depthWrite:false,side:THREE.DoubleSide}));
      fc.geometry.translate(0,.75,0);fc.rotation.x=Math.PI;g.add(fc);g.flame=[fl,fc];
    }
    return g;
  }
  /* the three layer objects: rounded chrome cube, chrome sphere, chrome knot, each with lime rim, dissolving debris and orbit rings */
  function makeLayer(kind){
    var root=new THREE.Group(),body=new THREE.Group(),geo;
    if(kind==='cube'){geo=new THREE.SphereGeometry(1,96,64);var p=geo.attributes.position;
      for(var i=0;i<p.count;i++){var x=p.getX(i),y=p.getY(i),z=p.getZ(i),e=.36;
        p.setXYZ(i,Math.sign(x)*Math.pow(Math.abs(x),e)*1.25,Math.sign(y)*Math.pow(Math.abs(y),e)*1.25,Math.sign(z)*Math.pow(Math.abs(z),e)*1.25);}
      geo.computeVertexNormals();}
    else if(kind==='sphere')geo=new THREE.SphereGeometry(1.25,64,48);else geo=new THREE.TorusKnotGeometry(.95,.3,220,28,2,3);
    body.add(new THREE.Mesh(geo,chrome()));var rs=new THREE.Mesh(geo,rimMat(0xc6ff3d,1.7));rs.scale.setScalar(1.03);body.add(rs);
    var dir=new THREE.Vector3(.85,-.1,.5).normalize();
    body.add(debris(geo,small?500:1500,dir,1.05,0x9aa0a6,.03));body.add(debris(geo,small?120:340,dir,.7,0xc6ff3d,.026));
    root.add(body);var gl=glow('198,255,61',5,.3);gl.position.z=-2;root.add(gl);
    var r1=ring(2.3,1.5,.5,.2,0xc6ff3d,2),r2=ring(2.8,1.9,-.35,-.25,0xcfd3d8,2);root.add(r1);root.add(r2);var s=1;
    return {root:root,tick:function(t,hot){s+=((hot?1.1:1)-s)*.08;body.scale.setScalar(s);body.rotation.y+=hot?.018:.006;body.rotation.x=.25+Math.sin(t*.0006)*.1+(hot?my*.5:0);r1.tick(t);r2.tick(t);}};
  }
  function stage(cv,fov,z){
    var R=new THREE.WebGLRenderer({canvas:cv,alpha:true,antialias:true}),S=new THREE.Scene(),C=new THREE.PerspectiveCamera(fov,1,.1,200);
    R.setPixelRatio(Math.min(devicePixelRatio,small?1:1.5));C.position.set(0,0,z);S.environment=studio();
    var dl=new THREE.DirectionalLight(0xffffff,1.1);dl.position.set(3,4,5);S.add(dl);S.add(new THREE.AmbientLight(0xffffff,.25));
    var rim=new THREE.PointLight(0xc6ff3d,2.6,40);rim.position.set(-5,2,-3);S.add(rim);var rim2=new THREE.PointLight(0xedeff2,1.1,40);rim2.position.set(5,-2,-4);S.add(rim2);
    var st={cv:cv,R:R,S:S,C:C,vis:reduce};
    st.fit=function(){var w=cv.clientWidth,h=cv.clientHeight;if(!w||!h)return;R.setSize(w,h,false);C.aspect=w/h;C.updateProjectionMatrix();};
    addEventListener('resize',st.fit);st.fit();return st;
  }
  var scenes=[];
  function reg(st,upd){st.upd=upd;scenes.push(st);if(!reduce)new IntersectionObserver(function(e){st.vis=e[0].isIntersecting;st.fit();}).observe(st.cv);}

  /* ---------------- hero: a landing burn over a chrome planet ---------------- */
  var hc=document.getElementById('hero3d');
  if(window.THREE&&hc){
    var H=stage(hc,34,11),big=innerWidth>1000,rkw=new THREE.Group(),rk=rocket({flame:true,legs:true});
    rk.position.y=-3.65;rkw.add(rk);rkw.scale.setScalar(.56);rkw.position.set(big?3.3:0,.25,0);rkw.rotation.z=-.16;H.S.add(rkw);
    var pl=planet(5.6);pl.position.set(big?6:3,-7.2,-6.5);H.S.add(pl);
    var pd=new THREE.Vector3(-.5,.8,.3).normalize();pl.add(debris(pl.surf.geometry,small?600:2200,pd,1.6,0x9aa0a6,.035));
    var hr=ring(8.4,3.4,.9,.15,0xc6ff3d,3),hr2=ring(10.4,4.2,.6,-.2,0xcfd3d8,2);hr.position.copy(pl.position);hr2.position.copy(pl.position);H.S.add(hr);H.S.add(hr2);
    var gl=glow('198,255,61',8,.22);gl.position.set(big?3.3:0,.4,-2);H.S.add(gl);
    var NE=small?1200:3200,ND=small?400:1200,pe=new Float32Array(NE*3),pdust=new Float32Array(ND*3),sp=[];
    function spawn(i){var r=Math.random()*.25;pe[i*3]=Math.cos(i)*r;pe[i*3+1]=-3.75-Math.random()*.1;pe[i*3+2]=Math.sin(i)*r;sp[i]=.03+Math.random()*.07;}
    for(var i=0;i<NE;i++){spawn(i);pe[i*3+1]=-3.75-Math.random()*6;}
    for(var j=0;j<ND;j++){pdust[j*3]=(Math.random()-.5)*18;pdust[j*3+1]=(Math.random()-.5)*10;pdust[j*3+2]=(Math.random()-.5)*8;}
    var ge=new THREE.BufferGeometry();ge.setAttribute('position',new THREE.BufferAttribute(pe,3));
    var gd=new THREE.BufferGeometry();gd.setAttribute('position',new THREE.BufferAttribute(pdust,3));
    rkw.add(new THREE.Points(ge,new THREE.PointsMaterial({color:0xc6ff3d,size:.04,transparent:true,opacity:.85,depthWrite:false})));
    var du=new THREE.Points(gd,new THREE.PointsMaterial({color:0xedeff2,size:.022,transparent:true,opacity:.45,depthWrite:false}));H.S.add(du);
    reg(H,function(t){
      rk.rotation.y+=.0045;rkw.rotation.x+=((my*.2)-rkw.rotation.x)*.05;rkw.rotation.z+=((-.16-mx*.12)-rkw.rotation.z)*.05;
      rk.flame[0].scale.set(1,1+.1*Math.sin(t*.03)+Math.random()*.06,1);rk.flame[1].scale.y=1+.15*Math.sin(t*.045);
      var a=ge.attributes.position.array;for(var i=0;i<NE;i++){a[i*3+1]-=sp[i];a[i*3]*=1.004;a[i*3+2]*=1.004;if(a[i*3+1]<-9.5)spawn(i);}
      ge.attributes.position.needsUpdate=true;du.rotation.y=t*.00005+mx*.3;du.rotation.x=my*.2;pl.surf.rotation.y+=.0006;hr.tick(t);hr2.tick(t);
    });
  }

  /* ---------------- the three layers: one object per card ---------------- */
  document.querySelectorAll('.objc').forEach(function(cv,i){
    if(!window.THREE)return;var st=stage(cv,30,7.2),L=makeLayer(cv.getAttribute('data-kind'));st.S.add(L.root);
    reg(st,function(t){L.tick(t,act===i);});
  });
  document.querySelectorAll('.svc').forEach(function(c,i){
    c.addEventListener('mouseenter',function(){act=i;});c.addEventListener('mouseleave',function(){act=-1;});
    c.addEventListener('focusin',function(){act=i;});c.addEventListener('focusout',function(){act=-1;});
  });

  /* ---------------- band: a big chrome planet, dissolving, with a rocket in orbit ---------------- */
  var bc=document.getElementById('band3d');
  if(window.THREE&&bc){
    var B=stage(bc,32,13),bp=planet(3.3),bx=innerWidth>1000?3.6:0;bp.position.set(bx,0,0);B.S.add(bp);
    var bd=new THREE.Vector3(.9,.25,.35).normalize();bp.add(debris(bp.surf.geometry,small?900:3200,bd,2.3,0x9aa0a6,.04));bp.add(debris(bp.surf.geometry,small?200:600,bd,1.6,0xc6ff3d,.03));
    var br1=ring(5.6,5.0,1.15,.1,0xc6ff3d,3),br2=ring(7.2,6.2,-.5,.35,0xcfd3d8,2);[br1,br2].forEach(function(r){r.position.copy(bp.position);B.S.add(r);});
    var bg=glow('198,255,61',9,.14);bg.position.set(bx,0,-3);B.S.add(bg);
    var mh=new THREE.Group(),mr=rocket({legs:false});mr.position.y=-3.65;mh.add(mr);mh.scale.setScalar(.15);br1.add(mh);
    var moon=new THREE.Mesh(new THREE.SphereGeometry(.34,32,24),chrome());br2.add(moon);
    var qq=new THREE.Quaternion(),up=new THREE.Vector3(0,1,0),tv=new THREE.Vector3();
    reg(B,function(t){
      bp.surf.rotation.y+=.0015;br1.tick(t);br2.tick(t);
      var a=t*.0004;mh.position.set(Math.cos(a)*5.6,0,Math.sin(a)*5.0);tv.set(-Math.sin(a)*5.6,0,Math.cos(a)*5.0).normalize();mh.quaternion.setFromUnitVectors(up,tv);
      var a2=t*.0003+2;moon.position.set(Math.cos(a2)*7.2,0,Math.sin(a2)*6.2);
    });
  }

  /* ---------------- contact: a landed first stage on the planet's limb, chrome droplets rising ---------------- */
  var kc=document.getElementById('contact3d');
  if(window.THREE&&kc){
    var K=stage(kc,32,12),kx=innerWidth>1000?4.2:0,cp=planet(15);cp.position.set(kx*.4,-18,-2);K.S.add(cp);
    var kh=new THREE.Group(),kr=rocket({legs:true});kh.add(kr);kh.scale.setScalar(.62);kh.position.set(kx,-3,0);K.S.add(kh);
    var kg=glow('198,255,61',10,.22);kg.position.set(kx,0,-3);K.S.add(kg);
    var NB=small?30:70,im=new THREE.InstancedMesh(new THREE.SphereGeometry(1,16,12),chrome(),NB),dm=new THREE.Object3D(),bs=[];
    function bub(i){bs[i]={x:kx+(Math.random()-.5)*3,y:-1.5+Math.random()*.4,z:(Math.random()-.5)*2,s:.03+Math.pow(Math.random(),3)*.12,vx:(Math.random()-.5)*.004,vy:.004+Math.random()*.01};}
    for(var bi=0;bi<NB;bi++){bub(bi);bs[bi].y+=Math.random()*5;}
    K.S.add(im);
    reg(K,function(t){
      kr.rotation.y=reduce?.6:t*.0003+mx*.6;
      for(var i=0;i<NB;i++){var b=bs[i];b.x+=b.vx;b.y+=b.vy;if(b.y>3.6)bub(i);dm.position.set(b.x,b.y,b.z);dm.scale.setScalar(b.s);dm.updateMatrix();im.setMatrixAt(i,dm.matrix);}
      im.instanceMatrix.needsUpdate=true;
    });
  }
  (function loop(t){scenes.forEach(function(s){if(s.vis&&!document.hidden){s.upd(t);s.R.render(s.S,s.C);}});if(!reduce)requestAnimationFrame(loop);})(0);

  /* ---------------- UI ---------------- */
  var ck=document.getElementById('clock');
  if(ck)setInterval(function(){ck.textContent=new Date().toISOString().substr(11,8)+' UTC';},1000);

  /* case studies: native <dialog> traps focus, closes on Escape, returns focus */
  document.addEventListener('click',function(e){
    var b=e.target.closest&&e.target.closest('[data-case]');
    if(b){var d=document.getElementById(b.getAttribute('data-case'));
      if(d&&d.showModal){d.showModal();document.body.classList.remove('has-cur');d.addEventListener('close',function(){if(document.querySelector('.cur'))document.body.classList.add('has-cur');},{once:true});}return;}
    var x=e.target.closest&&e.target.closest('[data-close]');if(x){x.closest('dialog').close();return;}
    if(e.target.tagName==='DIALOG')e.target.close();
  });
  document.addEventListener('click',function(e){
    var b=e.target.closest&&e.target.closest('#copy');if(!b)return;
    var t=b.getAttribute('data-copy'),note=document.getElementById('copied');
    var done=function(){note.textContent='Copied to clipboard';setTimeout(function(){note.textContent='';},2200);};
    if(navigator.clipboard)navigator.clipboard.writeText(t).then(done,done);
    else{var a=document.createElement('textarea');a.value=t;document.body.appendChild(a);a.select();document.execCommand('copy');a.remove();done();}
  });

  var io=new IntersectionObserver(function(es){es.forEach(function(e){if(e.isIntersecting){e.target.classList.add('in');io.unobserve(e.target);}});},{threshold:.15});
  document.querySelectorAll('.rv').forEach(function(el){io.observe(el);});
  if(reduce)return;

  /* headings decode as they enter the view */
  var CH='!<>-_/[]{}=+*^?#%$@';
  var scr=function(el){
    var w=document.createTreeWalker(el,NodeFilter.SHOW_TEXT),nodes=[],txt=[],total=0,n;
    while(n=w.nextNode()){nodes.push(n);txt.push(n.nodeValue);total+=n.nodeValue.length;}
    el.setAttribute('aria-label',txt.join(''));var t0=performance.now(),dur=Math.min(1400,500+total*28);
    (function step(t){var k=clamp((t-t0)/dur,0,1),done=Math.floor(k*total),c=0;
      nodes.forEach(function(nd,i){var s=txt[i],o='';for(var j=0;j<s.length;j++){o+=(c<done||s[j]===' ')?s[j]:CH[Math.floor(Math.random()*CH.length)];c++;}nd.nodeValue=o;});
      if(k<1)requestAnimationFrame(step);})(t0);
  };
  var so=new IntersectionObserver(function(es){es.forEach(function(e){if(e.isIntersecting){scr(e.target);so.unobserve(e.target);}});},{threshold:.5});
  document.querySelectorAll('main h2').forEach(function(h){so.observe(h);});

  /* custom cursor: dot, trailing ring, a big disc over the work rows */
  if(fine){
    var cu=document.createElement('div');cu.className='cur';cu.innerHTML='<i></i><b></b>';document.body.appendChild(cu);document.body.classList.add('has-cur');
    var cx=0,cy=0,rx=0,ry=0,hov=false,onrow=false,dt=cu.firstChild,rr=cu.lastChild;
    addEventListener('pointermove',function(e){cx=e.clientX;cy=e.clientY;cu.classList.add('on');});
    document.addEventListener('mouseover',function(e){var t=e.target.closest?e.target:null;hov=!!(t&&t.closest('a,button,input,label,.svc'));onrow=!!(t&&t.closest('.row'));cu.classList.toggle('big',onrow);});
    (function mv(){rx+=(cx-rx)*.18;ry+=(cy-ry)*.18;dt.style.transform='translate3d('+cx+'px,'+cy+'px,0)';
      rr.style.transform='translate3d('+rx+'px,'+ry+'px,0) scale('+(onrow?3.4:hov?1.9:1)+')';requestAnimationFrame(mv);})();
  }

  /* hero numbers count up */
  document.querySelectorAll('.metrics b').forEach(function(el){
    var m=el.textContent.match(/^([\d.]+)(.*)$/);if(!m)return;
    var end=parseFloat(m[1]),dec=(m[1].split('.')[1]||'').length,t0=performance.now()+400;
    (function st(t){var k=clamp((t-t0)/1400,0,1);k=1-Math.pow(1-k,3);el.textContent=(end*k).toFixed(dec)+m[2];if(k<1)requestAnimationFrame(st);})(performance.now());});

  /* work index: a glitching preview card follows the cursor */
  var pk=document.getElementById('peek');
  if(pk&&fine){
    var pc=pk.firstChild,pg=pc.getContext('2d');pc.width=840;pc.height=560;
    var oc=document.createElement('canvas');oc.width=420;oc.height=280;var og=oc.getContext('2d');
    var tc=document.createElement('canvas');tc.width=420;tc.height=280;var tg=tc.getContext('2d');
    var LB=['01 / EXPLORATION','02 / GEOSPATIAL','03 / PREDICTION'];
    var art=function(i){
      og.fillStyle='#050505';og.fillRect(0,0,420,280);og.fillStyle='rgba(198,255,61,.1)';og.beginPath();og.arc(290,120,120,0,6.283);og.fill();
      og.strokeStyle='rgba(237,239,242,.12)';og.lineWidth=1;for(var g=40;g<420;g+=40){og.beginPath();og.moveTo(g,0);og.lineTo(g,280);og.stroke();}
      if(i==1){var la=PEEK.coords.map(function(c){return c[0];}),lo=PEEK.coords.map(function(c){return c[1];}),a0=Math.min.apply(0,la),a1=Math.max.apply(0,la),o0=Math.min.apply(0,lo),o1=Math.max.apply(0,lo);
        PEEK.coords.forEach(function(c){var x=70+(c[1]-o0)/(o1-o0)*280,y=210-(c[0]-a0)/(a1-a0)*130;
          og.fillStyle='#C6FF3D';og.beginPath();og.arc(x,y,8,0,6.283);og.fill();og.strokeStyle='rgba(198,255,61,.5)';og.beginPath();og.arc(x,y,20,0,6.283);og.stroke();});}
      else{var v=i==0?PEEK.rates:PEEK.models,lo2=i==0?0:75,hi=i==0?100:90,best=v.indexOf(Math.max.apply(0,v));
        v.forEach(function(x,k){var h=(x-lo2)/(hi-lo2)*170,bx=54+k*84;og.fillStyle=k==best?'#C6FF3D':'#C9CDD2';og.fillRect(bx,230-h,52,h);});}
    };
    var tint=function(col){tg.globalCompositeOperation='source-over';tg.clearRect(0,0,420,280);tg.drawImage(oc,0,0);tg.globalCompositeOperation='multiply';tg.fillStyle=col;tg.fillRect(0,0,420,280);};
    var draw=function(i){
      art(i);pg.setTransform(2,0,0,2,0,0);pg.globalCompositeOperation='source-over';pg.fillStyle='#050505';pg.fillRect(0,0,420,280);
      pg.globalCompositeOperation='lighter';pg.globalAlpha=.85;
      tint('#ff2b2b');pg.drawImage(tc,-4,0);tint('#2bffff');pg.drawImage(tc,4,0);tint('#ffffff');pg.drawImage(tc,0,0);
      pg.globalAlpha=1;pg.globalCompositeOperation='source-over';pg.fillStyle='rgba(0,0,0,.24)';for(var y=0;y<280;y+=3)pg.fillRect(0,y,420,1);
      pg.fillStyle='#C6FF3D';pg.font='500 12px monospace';pg.fillText(LB[i],14,266);
    };
    document.querySelectorAll('.row[data-case]').forEach(function(r,i){
      r.addEventListener('mouseenter',function(){draw(i);pk.classList.add('on');});r.addEventListener('mouseleave',function(){pk.classList.remove('on');});});
    addEventListener('pointermove',function(e){pk.style.transform='translate3d('+Math.min(e.clientX+80,innerWidth-450)+'px,'+(e.clientY-150)+'px,0)';});
  }

  /* slow orbit of the 3D charts: only the ones on screen, about 14 times a second */
  var IDS=['telemetry-3d-chart','towers-3d-chart','models-3d-chart'],seen={},lastO=0;
  IDS.forEach(function(id){var el=document.getElementById(id);if(el)new IntersectionObserver(function(e){seen[id]=e[0].isIntersecting;}).observe(el);});
  (function orb(t){
    if(t-lastO>70&&window.Plotly){lastO=t;IDS.forEach(function(id){if(!seen[id])return;
      try{var box=document.getElementById(id);if(box.matches(':hover'))return;
        var gd=box.querySelector('.js-plotly-plot'),eye=gd&&gd._fullLayout&&gd._fullLayout.scene&&gd._fullLayout.scene.camera.eye;if(!eye)return;
        var a=Math.atan2(eye.y,eye.x)+.01,r=Math.hypot(eye.x,eye.y);Plotly.relayout(gd,{'scene.camera.eye':{x:r*Math.cos(a),y:r*Math.sin(a),z:eye.z}});}catch(err){}});}
    requestAnimationFrame(orb);
  })(0);
})();
</script>
</body>
</html>"""

# ------------------------------------------------------------------ content
REPO = 'https://github.com/chrisantonyshijods/SpaceX-Falcon9-Landing-Prediction'
WINS = int(spacex_df['class'].sum())
RATES = {s: site_stats([s])[1] / site_stats([s])[0] * 100 for s in SITES}
BEST, WORST = max(RATES, key=RATES.get), min(RATES, key=RATES.get)
PEEK_JSON = json.dumps({'names': SITES, 'rates': [RATES[s] for s in SITES], 'coords': [list(COORDS[s]) for s in SITES],
                        'models': [m[1] for m in MODELS]})
app.index_string = app.index_string.replace('__PEEK__', PEEK_JSON)

CASES = [
    dict(id='case1', num='01', title='The landing record', kind='Exploration · SQL', nb='Notebooks 04, 05',
         stack='SQLite, Matplotlib, Seaborn',
         summary='Which launches land, and what do they have in common?',
         paras=["The SQL notebook answers in plain queries: unique launch sites, payload totals and averages, the first ground-pad landing, "
                "boosters that landed on a drone ship with mid-range payloads, and ranked landing outcomes.",
                "In the outcome ranking (June 2010 to March 2017), 'no attempt' leads with 10, drone-ship landings split five successes against five failures, and three "
                "ground-pad landings succeeded. Visual EDA then checks payload, orbit and launch site against outcome, and one-hot encodes the "
                "categorical columns for modelling."],
         chaps=[('Query the table', 'SQLite queries over the Falcon 9 launch table.'),
                ('Plot the relationships', 'Payload, orbit and site against landing outcome.'),
                ('Encode the features', 'One-hot columns ready for the classifiers.')],
         stats=[('99 / 101', 'missions ended in success'), ('22 Dec 2015', 'first ground-pad landing'), ('2,928 kg', 'average payload on F9 v1.1')],
         take=f'A mission can succeed without the booster landing: 99 of 101 missions succeeded, but {WINS} of the {N} dashboard launches landed.'),
    dict(id='case2', num='02', title='Four pads on a map', kind='Geospatial · Folium', nb='Notebook 06',
         stack='Folium, Pandas',
         summary='Where do the launches happen, and what sits around them?',
         paras=["The Folium notebook places the four launch sites on an interactive map, marks every launch green for a landing and red for a "
                "failure, and measures how close each site is to coastline, railway, highway and city.",
                "CCAFS LC-40 and CCAFS SLC-40 share the Cape Canaveral coast, KSC LC-39A sits a few kilometres to the west on the same coast, "
                "and VAFB SLC-4E is on the California coast at 34.63° N, 120.61° W."],
         chaps=[('Place the sites', 'Four markers from the site coordinates.'),
                ('Colour the outcomes', 'Green for a landing, red for a failure.'),
                ('Measure the surroundings', 'Distances to coast, rail, road and city.')],
         stats=[('4', 'launch sites mapped'), (f'{N}', 'outcome markers'), (f'{RATES[BEST]:.0f}%', f'best landing rate, {BEST}')],
         take=f'Landing records differ by site: from {RATES[WORST]:.0f}% at {WORST} to {RATES[BEST]:.0f}% at {BEST}.'),
    dict(id='case3', num='03', title='Four models, one test set', kind='Prediction · scikit-learn', nb='Notebook 08',
         stack='scikit-learn, Pandas, NumPy',
         summary='Given a launch, will the first stage land?',
         paras=["Features were standardised and split 80/20 with a fixed seed, leaving 18 launches for testing. Each model got a 10-fold "
                "GridSearchCV: logistic regression over C, an SVM over kernel, C and gamma, a decision tree over criterion, depth and leaf sizes, "
                "and KNN over neighbours, distance and algorithm.",
                "The tuned decision tree is shallow: depth 2. It leads cross-validation, while every model lands on the same test score."],
         chaps=[('Scale and split', 'StandardScaler, then 80/20 with a fixed seed.'),
                ('Grid search', 'Ten folds for each of the four models.'),
                ('Score on held-out launches', '18 launches the search never saw.')],
         stats=[('87.7%', 'best CV accuracy, decision tree'), ('83.3%', 'test accuracy, all four models'), ('18', 'held-out launches')],
         take='All four tuned models score 83.3% on the same 18 launches, so the test set cannot separate them; cross-validation puts the decision tree ahead.')]


LAYERS3 = [
    ('01', '90 LAUNCHES', 'cube', 'Data pipeline', 'REST API and Wikipedia scraping, cleaned into one launch table with a landing label.',
     ['SpaceX REST API, static fallback', '29 Wikipedia tables parsed', 'Payload gaps filled, class label built']),
    ('02', '4 SITES', 'sphere', 'Exploration and maps', 'SQL, charts and Folium maps that show where and why landings succeed.',
     ['SQLite queries on 101 missions', 'Payload, orbit and site against outcome', 'Folium markers for 4 sites']),
    ('03', '87.7% CV', 'knot', 'Prediction and dashboard', 'Four tuned classifiers and the interactive 3D dashboard further down this page.',
     ['Logistic regression, SVM, tree, KNN', '10-fold grid search', 'Plotly Dash, this page'])]


def case_dialog(c):
    return html.Dialog(id=c['id'], **{'aria-labelledby': c['id'] + '-t'}, children=[
        html.Button('Close', className='x', **{'data-close': '1'}),
        html.Div(f"CASE {c['num']}", className='kick'),
        html.H2(c['title'], id=c['id'] + '-t'),
        html.P(c['summary'], style={'fontSize': '19px', 'color': 'var(--fg)'}),
        html.Div(className='dmeta', children=[html.Div([html.Div(k, className='mono'), html.Div(v)])
                                              for k, v in [('Type', c['kind']), ('Notebooks', c['nb']), ('Stack', c['stack'])]]),
        *[html.P(p) for p in c['paras']],
        html.Div([html.Div([html.B(f'CHAPTER {i + 1}'), html.Strong(t), html.Div(d, style={'color': 'var(--soft)'})])
                  for i, (t, d) in enumerate(c['chaps'])], className='chaps'),
        html.Div([html.Div([html.B(a), html.Span(b, className='mono')]) for a, b in c['stats']], className='dstats'),
        html.P([html.Strong('Takeaway  '), c['take']], className='take')])


def lab(text, *extra):
    return html.Div([text, *extra], className='field-label')


launch_sites = [{'label': 'All Sites', 'value': 'ALL'}] + [{'label': s, 'value': s} for s in SITES]

# ------------------------------------------------------------------ layout
app.layout = html.Div([
    html.A('Skip to content', href='#main', className='skip'),
    html.Div(className='edge t', **{'aria-hidden': 'true'}), html.Div(className='edge b', **{'aria-hidden': 'true'}),
    html.Div(id='peek', className='peek', children=html.Canvas(), **{'aria-hidden': 'true'}),
    html.Header(className='top', children=html.Div(className='wrap', children=[
        html.Div('LANDING LAB', className='brand'),
        html.Nav([html.A('Method', href='#method'), html.A('About', href='#about'), html.A('Work', href='#work'),
                  html.A('Lab', href='#lab'), html.A('Contact', href='#contact')], **{'aria-label': 'Primary'}),
        html.Div('Live data', className='live'),
        html.A('Estimate a landing', href='#contact', className='pill')])),

    html.Main(id='main', children=[
        html.Div(className='hero', children=[
            html.Canvas(id='hero3d', **{'aria-hidden': 'true'}),
            html.Div(className='wrap', children=[
                html.Div(className='info mono', children=[html.Span('Cape Canaveral'), html.Span(id='clock', children='UTC'),
                                                           html.Span('28.5623° N, 80.5774° W'), html.Span(id='ptr', children='PTR +0.00 +0.00')]),
                html.Div('Falcon 9 landing analytics · 90 launches · 4 models', className='kick'),
                html.H1(['Read the landing ', html.Br(), html.Span('before it lands.', className='acc')], style={'marginTop': '18px'}),
                html.P('Launch records, SQL, maps and four tuned classifiers for first-stage recovery. '
                       'One dataset, one dashboard, one question: will it stick?', className='lede'),
                html.Div([html.A('See the work', href='#work', className='pill'), ' ',
                          html.A('Estimate a landing', href='#contact', className='pill ghost')]),
                html.Div(className='metrics', children=[html.Div([html.B(a), html.Span(b, className='mono')])
                                                        for a, b in [('90', 'Launches wrangled'), ('4', 'Launch sites'),
                                                                     ('4', 'Models tuned'), ('87.7%', 'Best CV accuracy')]])]),
            html.Div(className='hero-foot', children=html.Div(className='wrap mono', children=[
                html.Span('OBJ_01 / FALCON9.CHROME'), html.Span('PARTICLES')]))]),

        html.Section(id='method', className='wrap', children=[
            html.Div('02 / METHOD', className='kick'),
            html.H2(['Three layers of ', html.Span('the work', className='acc')]),
            html.P('Move your cursor over the objects. Each one is a different layer of the project.', className='lede'),
            html.Div(className='svcs', children=[
                html.Article(className='svc rv', tabIndex=0, children=[
                    html.Canvas(className='objc', **{'data-kind': kind, 'aria-hidden': 'true'}),
                    html.Div([html.Span(num, className='acc'), html.Span(meta)], className='smeta mono'),
                    html.H3(title), html.P(desc), html.Ul([html.Li(x) for x in bullets])])
                for num, meta, kind, title, desc, bullets in LAYERS3])]),

        html.Div(className='band', children=[
            html.Canvas(id='band3d', **{'aria-hidden': 'true'}),
            html.Div(className='wrap bandtxt', children=[
                html.Div('OBJ_02 / PLANET.CHROME', className='mono'),
                html.H2(['Four pads, ', html.Span('one orbit.', className='acc')]),
                html.P('Every launch in the data left from the same thin strip of coast, between 28.56° N and 34.63° N.', className='lede')])]),

        html.Section(id='about', className='wrap', children=[
            html.Div('03 / ABOUT', className='kick'),
            html.H2(['Quietly obsessive about how ', html.Span('a landing is scored', className='acc')]),
            html.Div(className='about', children=[
                html.P('A landing is a yes or a no, but the evidence behind it is payload, orbit, site and booster generation. '
                       'This project keeps the two apart: tune on one split, score once on the other, and report both numbers.',
                       className='lede'),
                html.Dl(className='meta', children=[
                    html.Div([html.Dt('Launch sites'), html.Dd('CCAFS · KSC · VAFB')]),
                    html.Div([html.Dt('Best model'), html.Dd('Decision tree, 87.7% CV')]),
                    html.Div([html.Dt('Data'), html.Dd('SpaceX API, Wikipedia')]),
                    html.Div([html.Dt('Tools'), html.Dd('pandas, scikit-learn, SQLite, Folium, Plotly Dash')])])]),
            html.Div(className='logos', children=[html.Span(b) for b in ['v1.0', 'v1.1', 'FT', 'B4', 'B5']] +
                     [html.Span('booster generations in the data', className='mono', style={'alignSelf': 'center'})])]),

        html.Section(id='work', className='wrap', children=[
            html.Div('04 / WORK', className='kick'),
            html.H2(['Three ', html.Span('case studies', className='acc')]),
            html.P('Open a case for the question, the method and the numbers.', className='lede'),
            html.Div(className='index', children=[
                html.Button(className='row', **{'data-case': c['id']}, children=[
                    html.Span(c['num'], className='mono acc'), html.Span(c['title'], className='t'),
                    html.Span(c['kind'], className='c3 mono'), html.Span('↗', className='arrow')]) for c in CASES])]),

        html.Section(id='lab', className='wrap', children=[
            html.Div('05 / LAB', className='kick'),
            html.H2(['Filter it. Rotate it. ', html.Span('Break it.', className='acc')]),
            html.P('Pick a site and a payload range. The charts follow, and the 3D views drift until you grab them.', className='lede'),
            html.Div(className='controls', children=[
                html.Div([lab('Launch site'),
                          dcc.Dropdown(id='site-dropdown', options=launch_sites, value='ALL',
                                       placeholder='Select a Launch Site here', searchable=True, clearable=False)]),
                html.Div([lab('Payload range (Kg)', html.Span(id='range-readout', className='readout')),
                          dcc.RangeSlider(id='payload-slider', min=0, max=10000, step=1000,
                                          marks={0: '0', 2500: '2500', 5000: '5000', 7500: '7500', 10000: '10000'},
                                          value=[float(min_payload), float(max_payload)])])]),
            html.Div(id='kpi-row', className='kpis'),
            html.Div(className='grid', children=[
                html.Div(dcc.Graph(id='success-pie-chart'), className='panel'),
                html.Div(dcc.Graph(id='success-payload-scatter-chart'), className='panel')]),
            html.Div(dcc.Graph(id='telemetry-3d-chart', config={'displaylogo': False}), className='panel', style={'marginTop': '20px'}),
            html.Div(dcc.Graph(id='towers-3d-chart', config={'displaylogo': False}), className='panel', style={'marginTop': '20px'}),
            html.Div(dcc.Graph(figure=models_fig(), id='models-3d-chart', config={'displaylogo': False}), className='panel', style={'marginTop': '20px'})]),

        html.Div(className='cwrap', children=[html.Canvas(id='contact3d', **{'aria-hidden': 'true'}),
        html.Section(id='contact', className='wrap contact', children=[
            html.Div('06 / CONTACT', className='kick'),
            html.H2(['Got a launch that should ', html.Span('land?', className='acc')]),
            html.P('Tell the model what is flying. It answers instantly. The code and notebooks live on GitHub.', className='lede'),
            html.Button(REPO.replace('https://', ''), id='copy', className='addr', **{'data-copy': REPO}),
            html.Span('Click the address to copy it', className='mono'),
            html.Span(id='copied', className='copied', **{'aria-live': 'polite'}),
            html.Div(className='form', children=[
                html.Div([lab('Payload mass (kg)'),
                          dcc.Input(id='pred-payload', type='number', min=0, max=10000, value=3000, debounce=True, className='in'),
                          html.Div(id='pred-payload-msg', className='err', role='alert')]),
                html.Div([lab('Launch site'), dcc.Dropdown(id='pred-site', options=SITES, value=SITES[0], clearable=False)]),
                html.Div([lab('Booster version'), dcc.Dropdown(id='pred-booster', options=BOOSTERS, value=BOOSTERS[-1], clearable=False)])]),
            html.Div(html.Button('Estimate landing', id='pred-btn', n_clicks=0, className='pill'), style={'marginTop': '22px'}),
            html.Div(id='pred-result', className='res', **{'aria-live': 'polite'})])]),
    ]),

    *[case_dialog(c) for c in CASES],

    html.Div('LANDING LAB', className='giant', **{'aria-hidden': 'true'}),
    html.Footer(className='wrap foot', children=[
        html.A('Back to top ↑', href='#main', className='mono'),
        html.Span('Falcon 9 first-stage landing prediction. Data: spacex_launch_dash.csv', className='mono'),
        html.Span('Built with three.js, Plotly and Dash', className='mono')]),
])


# ------------------------------------------------------------------ shared callbacks
@app.callback(Output('kpi-row', 'children'), Input('site-dropdown', 'value'))
def update_kpis(entered_site):
    df = spacex_df if entered_site == 'ALL' else spacex_df[spacex_df['Launch Site'] == entered_site]
    n, wins = len(df), int(df['class'].sum())
    items = [('Launches', str(n)), ('Landings', str(wins)),
             ('Success rate', f'{wins / n * 100:.0f}%' if n else '-'),
             ('Heaviest payload (kg)', f"{df['Payload Mass (kg)'].max():,.0f}" if n else '-')]
    return [html.Div([html.Span(lab, className='kpi-label'), html.Span(val, className='kpi-value')], className='kpi')
            for lab, val in items]


@app.callback(Output('range-readout', 'children'), Input('payload-slider', 'value'))
def update_readout(payload_range):
    return f"{payload_range[0]:,.0f} - {payload_range[1]:,.0f} kg"


@app.callback(Output('success-pie-chart', 'figure'), Input('site-dropdown', 'value'))
def get_pie_chart(entered_site):
    if entered_site == 'ALL':
        fig = px.pie(spacex_df, values='class', names='Launch Site', hole=0.62, color_discrete_sequence=SITE_COLORS)
        big, small, title = str(int(spacex_df['class'].sum())), 'successful landings', 'Total Successful Launches by Site'
    else:
        df = spacex_df[spacex_df['Launch Site'] == entered_site]
        fig = px.pie(df, names='Outcome', hole=0.62, color='Outcome',
                     color_discrete_map={'Success': GOOD, 'Failure': BAD})
        big = f"{df['class'].mean() * 100:.0f}%" if len(df) else '-'
        small, title = 'success rate', f'Success vs Failure for {entered_site}'
    fig.update_traces(domain=dict(x=[0.12, 0.88], y=[0.12, 0.88]), textinfo='percent',
                      textfont=dict(family=MONO, size=12, color=PIE_TEXT), marker=dict(line=dict(color=BGC, width=3)))
    style_fig(fig, title)
    fig.update_layout(legend=dict(orientation='h', y=0.0, x=0.5, xanchor='center'), annotations=[
        dict(text=big, x=0.5, y=0.54, xref='paper', yref='paper', showarrow=False, font=dict(family=DISPLAY, size=54, color=INK)),
        dict(text=small.upper(), x=0.5, y=0.44, xref='paper', yref='paper', showarrow=False, font=dict(family=MONO, size=10, color=SUB))])
    return fig


@app.callback(Output('success-payload-scatter-chart', 'figure'),
              [Input('site-dropdown', 'value'), Input('payload-slider', 'value')])
def update_scatter_chart(entered_site, payload_range):
    filtered_df = in_range(payload_range)
    if entered_site == 'ALL':
        title = 'Payload vs Launch Outcome for All Sites'
    else:
        filtered_df = filtered_df[filtered_df['Launch Site'] == entered_site]
        title = f'Payload vs Launch Outcome for {entered_site}'
    fig = px.scatter(filtered_df, x='Payload Mass (kg)', y='class', color='Booster Version Category',
                     hover_data=['Launch Site'], category_orders={'Booster Version Category': BOOSTERS},
                     color_discrete_sequence=BOOSTER_COLORS)
    fig.update_traces(marker=dict(size=13, opacity=0.9, line=dict(width=1, color=BGC)))
    style_fig(fig, title)
    fig.update_yaxes(tickvals=[0, 1], ticktext=['Failure', 'Success'], range=[-0.4, 1.4], title=None)
    return fig


@app.callback(Output('telemetry-3d-chart', 'figure'),
              [Input('site-dropdown', 'value'), Input('payload-slider', 'value')])
def update_3d_chart(entered_site, payload_range):
    df = in_range(payload_range)
    if entered_site == 'ALL':
        ycol, order, title = 'Launch Site', SITES, 'Launch Telemetry in 3D'
    else:
        df = df[df['Launch Site'] == entered_site]
        ycol, order, title = 'Booster Version Category', BOOSTERS, f'Launch Telemetry in 3D: {entered_site}'
    # height = payload, so every launch is a rocket rising off the floor
    fig = px.scatter_3d(df, x='Flight Number', y=ycol, z='Payload Mass (kg)', color='Outcome',
                        color_discrete_map={'Success': GOOD, 'Failure': BAD},
                        category_orders={ycol: order, 'Outcome': ['Success', 'Failure']})
    fig.update_traces(marker=dict(size=6, opacity=1, line=dict(width=1.5, color=SUB)))
    if HALO_COLOR:
        fig.add_trace(go.Scatter3d(x=df['Flight Number'], y=df[ycol], z=df['Payload Mass (kg)'], mode='markers',
                                   marker=dict(size=15, color=HALO_COLOR, opacity=0.12), hoverinfo='skip', showlegend=False))
    for outcome, color in {'Success': GOOD, 'Failure': BAD}.items():
        d = df[df['Outcome'] == outcome]
        xs, ys, zs = [], [], []
        for f, y, p in zip(d['Flight Number'], d[ycol], d['Payload Mass (kg)']):
            xs += [f, f, None]; ys += [y, y, None]; zs += [0, p, None]
        fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, mode='lines', line=dict(color=color, width=3),
                                   opacity=0.6, hoverinfo='skip', showlegend=False))
    fig.update_layout(scene=scene(
        scene_axis(), scene_axis(type='category', categoryorder='array', categoryarray=order), scene_axis(),
        dict(x=1.7, y=1.1, z=0.9), dict(x=1.9, y=-1.7, z=0.9)))
    style_fig(fig, title, height=680)
    fig.update_layout(margin=dict(l=0, r=0, t=84, b=0))
    return fig


@app.callback(Output('towers-3d-chart', 'figure'),
              [Input('site-dropdown', 'value'), Input('payload-slider', 'value')])
def update_towers(entered_site, payload_range):
    df = in_range(payload_range)
    fig = go.Figure()
    for xi, site in enumerate(SITES):
        for yi, booster in enumerate(BOOSTERS):
            d = df[(df['Launch Site'] == site) & (df['Booster Version Category'] == booster)]
            if not len(d):
                continue
            wins = int(d['class'].sum())
            fails = len(d) - wins
            op = 1.0 if entered_site in ('ALL', site) else 0.18
            text = f'{site}<br>{booster}<br>{wins} landed / {fails} failed'
            if wins:
                fig.add_trace(bar_mesh(xi, yi, 0, wins, GOOD, text, op))
            if fails:
                fig.add_trace(bar_mesh(xi, yi, wins, wins + fails, BAD, text, min(op, 0.85)))
            if EDGE_COLOR and op == 1.0:
                fig.add_trace(bar_edges(xi, yi, 0, wins + fails, EDGE_COLOR))
    legend_dots(fig, [('Landed', GOOD), ('Failed', BAD)])
    if ORBIT_COLOR:
        for tr in orbit_traces((len(SITES) - 1) / 2, (len(BOOSTERS) - 1) / 2, len(SITES) * 0.8, len(BOOSTERS) * 0.75, 0, ORBIT_COLOR):
            fig.add_trace(tr)
    fig.update_layout(scene=scene(
        scene_axis('Launch site', tickvals=list(range(len(SITES))), ticktext=SITES, range=[-0.7, len(SITES) - 0.3]),
        scene_axis('Booster version', tickvals=list(range(len(BOOSTERS))), ticktext=BOOSTERS, range=[-0.7, len(BOOSTERS) - 0.3]),
        scene_axis('Launches'), dict(x=1.5, y=1.1, z=0.8), dict(x=1.8, y=-1.8, z=1.1)))
    style_fig(fig, 'Landing Towers: Site x Booster', height=680)
    fig.update_layout(margin=dict(l=0, r=0, t=84, b=0))
    return fig


@app.callback(Output('pred-result', 'children'), Input('pred-btn', 'n_clicks'),
              [State('pred-payload', 'value'), State('pred-site', 'value'), State('pred-booster', 'value')])
def predict(n_clicks, payload, site, booster):
    if not n_clicks:
        return html.Div('Enter a payload, pick a site and a booster, then press the button.', className='hint')
    if payload is None or not (0 <= payload <= 10000):
        return html.Div('Enter a payload between 0 and 10,000 kg.', className='err', role='alert')
    dist = ((spacex_df['Payload Mass (kg)'] - payload).abs() / 10000
            + 0.5 * (spacex_df['Launch Site'] != site) + 0.5 * (spacex_df['Booster Version Category'] != booster))
    near = spacex_df.loc[dist.nsmallest(7).index]
    landed = int(near['class'].sum())
    best = near.iloc[0]
    return html.Div([
        html.Span(f'{landed / 7 * 100:.0f}%', className='big'),
        html.P(f'{landed} of the 7 most similar launches landed. Closest match: flight {int(best["Flight Number"])} '
               f'({best["Launch Site"]}, {best["Booster Version Category"]}, {best["Payload Mass (kg)"]:,.0f} kg). '
               f'A nearest-neighbour lookup on the {N} dashboard launches, not the tuned notebook model.',
               className='res-text')])


# ------------------------------------------------------------------ page-specific callbacks
@app.callback(Output('pred-payload-msg', 'children'), Input('pred-payload', 'value'))
def check_payload(payload):
    # inline validation when the field loses focus (the input is debounced)
    if payload is None or not (0 <= payload <= 10000):
        return 'Enter a payload between 0 and 10,000 kg.'
    return ''


if __name__ == '__main__':
    app.run(debug=True)
