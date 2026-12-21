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

# ------------------------------------------------------------------ palette (CONTOUR: near-black, one orange accent)
BG0, FG0, ORANGE, GREY0 = '#0A0B0A', '#E9E9E4', '#FF5B1F', '#6B6B66'
INK, SUB, BGC, ACCENT = FG0, '#A9A9A3', BG0, ORANGE
GOOD, BAD, PIE_TEXT = FG0, ORANGE, BG0
GRID = 'rgba(233,233,228,0.10)'
WALL, WALLGRID = '#101110', '#4A4A46'
DISPLAY = "Inter Tight, system-ui, sans-serif"
MONO = "IBM Plex Mono, ui-monospace, Menlo, monospace"
SITE_COLORS = [ORANGE, FG0, GREY0, '#A9A9A3']
BOOSTER_COLORS = [ORANGE, FG0, GREY0, '#B33F14', '#A9A9A3']

LAYER_MASKS = {'rate': pd.Series(True, index=spacex_df.index),
               'heavy': spacex_df['Payload Mass (kg)'] >= 4000,
               'modern': spacex_df['Booster Version Category'].isin(['FT', 'B4', 'B5'])}
SITE_JSON = json.dumps([{'name': s, 'lat': COORDS[s][0], 'lon': COORDS[s][1],
                         'n': site_stats([s])[0], 'w': site_stats([s])[1]} for s in SITES])

# ------------------------------------------------------------------ page shell
app = dash.Dash(__name__)
app.title = 'Falcon 9 // Landing Atlas'

app.index_string = r"""<!DOCTYPE html>
<html lang="en">
<head>
{%metas%}
<meta name="description" content="Falcon 9 first-stage landings: a scroll-driven 3D terrain, launch-site ranking, interactive dashboard, tuned classifiers and a landing estimator.">
<meta name="theme-color" content="#0A0B0A">
<meta property="og:title" content="Falcon 9 // Landing Atlas">
<meta property="og:description" content="See the whole landing before the burn ends.">
<title>{%title%}</title>
{%favicon%}
{%css%}
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter+Tight:wght@400;500;600&family=Newsreader:ital,wght@1,400&family=IBM+Plex+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
:root{
  --bg:#0A0B0A;--fg:#E9E9E4;--acc:#FF5B1F;--grey:#6B6B66;--hair:rgba(233,233,228,.14);--soft:rgba(233,233,228,.72);--panel:rgba(10,11,10,.8);
  --sans:'Inter Tight',system-ui,sans-serif;--serif:'Newsreader',Georgia,serif;--mono:'IBM Plex Mono',ui-monospace,Menlo,monospace;
  --Dash-Text-Primary:#E9E9E4;--Dash-Text-Strong:#E9E9E4;--Dash-Text-Weak:#6B6B66;--Dash-Fill-Inverse-Strong:#0A0B0A;
  --Dash-Fill-Interactive-Strong:#FF5B1F;--Dash-Fill-Interactive-Weak:rgba(255,91,31,.15);--Dash-Fill-Disabled:rgba(233,233,228,.15);
  --Dash-Fill-Primary-Hover:rgba(255,91,31,.12);--Dash-Fill-Primary-Active:rgba(255,91,31,.2);
  --Dash-Stroke-Strong:rgba(233,233,228,.3);--Dash-Stroke-Weak:rgba(233,233,228,.1);--Dash-Shading-Weak:rgba(255,91,31,.4);--Dash-Shading-Strong:rgba(0,0,0,.6);
}
*{box-sizing:border-box}
html{background:var(--bg);scroll-behavior:smooth;scroll-padding-top:80px}
body{margin:0;color:var(--fg);font:400 16px/1.6 var(--sans);overflow-x:hidden}
#terrain{position:fixed;inset:0;width:100%;height:100%;z-index:0}
.shade{position:fixed;inset:0;z-index:1;pointer-events:none;background:radial-gradient(ellipse at 16% 40%,rgba(10,11,10,.9),transparent 62%),linear-gradient(rgba(10,11,10,.3),rgba(10,11,10,.3)),radial-gradient(ellipse at center,transparent 60%,rgba(0,0,0,.6))}
#react-entry-point{position:relative;z-index:2}
.skip{position:absolute;left:-999px;top:8px;background:var(--acc);color:var(--bg);padding:10px 16px;z-index:50}.skip:focus{left:8px}
:focus-visible{outline:2px solid var(--acc);outline-offset:3px}
.shell{max-width:1280px;margin:0 auto;padding:0 clamp(20px,4vw,40px)}
a{color:inherit}
.kick{font:500 12px var(--mono);letter-spacing:.16em;text-transform:uppercase;color:var(--acc)}
.mono{font:400 11px var(--mono);letter-spacing:.14em;text-transform:uppercase;color:var(--grey)}
.it{font-family:var(--serif);font-style:italic;font-weight:400;letter-spacing:-.02em}
.pill{display:inline-flex;align-items:center;gap:10px;min-height:44px;background:var(--fg);color:var(--bg);border-radius:999px;padding:0 26px;font:500 14px var(--sans);text-decoration:none;border:0;cursor:pointer;transition:transform .2s,background .2s}
.pill:hover{transform:translateY(-2px)}.pill.org{background:var(--acc);color:var(--bg)}
.link{font:500 14px var(--sans);text-decoration:none;color:var(--soft);padding:12px}

/* nav + HUD + pin */
.nav{position:fixed;top:0;left:0;right:0;z-index:8;display:flex;justify-content:space-between;align-items:center;padding:16px clamp(20px,4vw,40px) 30px;background:linear-gradient(var(--bg) 55%,rgba(10,11,10,0))}
.nav nav{display:flex;gap:32px;font:400 12px var(--mono);letter-spacing:.14em;text-transform:uppercase}
.nav nav a{text-decoration:none;color:var(--soft);padding:12px 0}.nav nav a:hover{color:var(--acc)}
.brand{font:600 15px var(--sans);letter-spacing:.2em}
.pin.dim .ptag{opacity:.1}
.hud{background:rgba(10,11,10,.72);padding:8px 12px;position:fixed;top:78px;right:clamp(20px,4vw,40px);z-index:6;display:grid;grid-template-columns:auto auto;gap:2px 16px;font:400 11px var(--mono);letter-spacing:.12em;text-transform:uppercase;color:var(--grey);pointer-events:none}
.hud b{color:var(--fg);font-weight:500;text-align:right}
.legend{display:flex;align-items:center;gap:10px}
.legend i{display:block;width:90px;height:4px;background:linear-gradient(90deg,#6B6B66,#E9E9E4 60%,#FF5B1F)}
.pin{position:fixed;left:0;top:0;z-index:5;pointer-events:none;will-change:transform}
.pin .pdot{position:absolute;left:-5px;top:-5px;width:10px;height:10px;border-radius:50%;background:var(--acc)}
.pin .ring{position:absolute;left:-18px;top:-18px;width:36px;height:36px;border-radius:50%;border:1px solid var(--acc);animation:ping 2.2s ease-out infinite}
@keyframes ping{from{transform:scale(.4);opacity:1}to{transform:scale(1.6);opacity:0}}
.ptag{position:absolute;left:26px;top:-34px;min-width:240px;padding:10px 14px;background:rgba(10,11,10,.88);border:1px solid var(--hair);display:grid;gap:2px}
.ptag b{font:500 15px var(--sans)}.ptag span{font:400 11px var(--mono);letter-spacing:.1em;color:var(--soft);white-space:nowrap}

/* hero */
.hero{min-height:100vh;display:flex;flex-direction:column;justify-content:center;position:relative;padding-top:70px}
h1{font:500 clamp(46px,8.6vw,128px)/.92 var(--sans);letter-spacing:-.045em;margin:26px 0}
.lede{max-width:520px;color:var(--soft);line-height:1.6;font-size:17px;margin:0 0 32px}
.cta{display:flex;align-items:center;flex-wrap:wrap;gap:8px}
.hero-foot{position:absolute;bottom:26px;left:0;right:0;display:flex;justify-content:space-between}

/* sections */
section{padding:clamp(90px,12vw,150px) 0 20px;position:relative}
h2{font:500 clamp(34px,5vw,70px)/.98 var(--sans);letter-spacing:-.04em;margin:18px 0 22px;max-width:900px}
.sec-lede{max-width:560px;color:var(--soft);margin:0}
.glass{background:var(--panel);border:1px solid var(--hair)}
.layers{margin-top:32px;display:grid;gap:10px;max-width:760px}
.sw{display:grid;grid-template-columns:1fr auto;gap:4px 24px;align-items:center;padding:18px 20px;background:var(--panel);border:1px solid var(--hair);cursor:pointer;transition:border-color .2s}
.sw:has(input:checked){border-color:rgba(255,91,31,.55)}
.sw input{position:absolute;opacity:0;pointer-events:none}
.sw:has(input:focus-visible){outline:2px solid var(--acc);outline-offset:3px}
.sw .st{display:grid;gap:4px}
.sw b{font:500 17px var(--sans)}.sw b::before{content:'';display:inline-block;width:7px;height:7px;border-radius:50%;background:var(--grey);margin-right:10px;vertical-align:middle}
.sw:has(input:checked) b::before{background:var(--acc)}
.sw small{font:400 11px var(--mono);letter-spacing:.14em;color:var(--grey);margin-left:10px}
.sw em{font-style:normal;color:var(--soft);font-size:14px}
.sw::after{content:'';grid-column:2;grid-row:1/3;width:44px;height:24px;border-radius:999px;background:radial-gradient(circle at 12px 50%,#fff 9px,transparent 10px),var(--hair)}
.sw:has(input:checked)::after{background:radial-gradient(circle at 32px 50%,#fff 9px,transparent 10px),var(--acc)}
.layers .dash-options-list-option{display:block;cursor:pointer}
.layers .dash-options-list-option-wrapper{position:absolute;opacity:0;width:1px;height:1px;pointer-events:none}
.layers .sw{display:grid;width:100%}
.layers label:has(input:checked) .sw{border-color:rgba(255,91,31,.55)}
.layers label:has(input:checked) .sw b::before{background:var(--acc)}
.layers label:has(input:checked) .sw::after{background:radial-gradient(circle at 32px 50%,#fff 9px,transparent 10px),var(--acc)}
.layers label:has(input:focus-visible) .sw{outline:2px solid var(--acc);outline-offset:3px}
.tablebox{overflow-x:auto;margin-top:28px}
.rank{width:100%;border-collapse:collapse;font:13px var(--mono);min-width:640px}
.rank th{color:var(--grey);text-align:left;font-weight:400;letter-spacing:.14em;text-transform:uppercase;font-size:11px;padding:14px 16px;border-bottom:1px solid var(--hair)}
.rank td{padding:18px 16px;border-bottom:1px solid var(--hair)}
.rank td:first-child{font:500 15px var(--sans)}
.rank tbody tr:first-child{background:rgba(255,91,31,.13);box-shadow:inset 2px 0 var(--acc)}
.rank tbody tr:hover{background:rgba(233,233,228,.05)}
.bar{height:3px;background:var(--hair);margin-top:8px;width:140px}
.bar i{display:block;height:100%;background:var(--fg)}
.rank tbody tr:first-child .bar i{background:var(--acc)}
.hint{padding:22px 16px;color:var(--grey);font:13px var(--mono)}

.card{position:relative;padding:26px;background:var(--panel);border:1px solid var(--hair)}
.controls{display:grid;grid-template-columns:minmax(260px,1fr) 2fr;gap:44px;margin-top:40px}
.field-label{display:flex;justify-content:space-between;font:11px var(--mono);letter-spacing:.16em;text-transform:uppercase;color:var(--acc);margin-bottom:16px}
.readout{color:var(--fg)}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:1px;margin-top:28px;background:var(--hair);border:1px solid var(--hair)}
.kpi{background:rgba(10,11,10,.82);padding:22px 24px}
.kpi-label{display:block;font:11px var(--mono);letter-spacing:.16em;text-transform:uppercase;color:var(--grey)}
.kpi-value{display:block;font:500 46px var(--sans);letter-spacing:-.04em;margin-top:6px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:28px;margin-top:28px}
.wide{margin-top:28px}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:1px;margin-top:28px;background:var(--hair);border:1px solid var(--hair)}
.stat{background:rgba(10,11,10,.82);padding:24px}
.stat b{display:block;font:500 clamp(38px,4.6vw,56px) var(--sans);letter-spacing:-.045em;color:var(--acc)}
.stat span{color:var(--soft);font-size:14px;line-height:1.5}
.facts{display:grid;grid-template-columns:repeat(2,1fr);gap:0 40px;margin:28px 0 0;padding:0;list-style:none}
.facts li{padding:16px 0;border-bottom:1px solid var(--hair);color:rgba(233,233,228,.82);font-size:15px}
.facts li b{font-family:var(--mono);font-weight:500;color:var(--fg);margin-right:10px}
.built{display:flex;flex-wrap:wrap;gap:10px 28px;margin-top:40px;font:14px var(--mono);letter-spacing:.1em;text-transform:uppercase;color:var(--grey)}
.form{display:grid;grid-template-columns:repeat(3,1fr);gap:24px;margin-top:34px;align-items:end}
.in{width:100%;min-height:44px;background:transparent;border:1px solid var(--hair);color:var(--fg);padding:10px 14px;font:15px var(--mono);border-radius:0}
.res{margin-top:28px;min-height:110px}
.big{font:500 clamp(64px,10vw,96px)/1 var(--sans);letter-spacing:-.05em;color:var(--acc)}
.res-text{max-width:620px;color:var(--soft);margin:6px 0 0}
.err{color:var(--acc);font:500 14px var(--mono)}
.foot{padding:90px 0 60px;display:flex;justify-content:space-between;flex-wrap:wrap;gap:12px}
.js .rv{opacity:0;transform:translateY(18px);transition:opacity .6s ease-out,transform .6s ease-out}
.js .rv.in{opacity:1;transform:none}

/* Dash controls: Dash 2.x/3.x and 3.3+/4 class names */
.Select-control,.Select-menu-outer{background:var(--bg)!important;border:1px solid var(--hair)!important;border-radius:0!important;color:var(--fg)!important}
.Select-value-label,.Select-placeholder,.Select-input>input{color:var(--fg)!important;font-family:var(--mono)}
.Select-option{background:var(--bg)!important;color:var(--grey)!important;font-family:var(--mono)}
.Select-option.is-focused,.Select-option.is-selected{background:rgba(255,91,31,.15)!important;color:var(--fg)!important}
.dash-dropdown{border:1px solid var(--hair);border-radius:0;font-family:var(--mono);min-height:44px}
.dash-dropdown-content{border-radius:0;background:var(--bg);font-family:var(--mono)}
.rc-slider-rail{background:var(--hair)}.rc-slider-track{background:var(--acc)}
.rc-slider-handle{background:var(--bg);border:2px solid var(--acc);opacity:1;box-shadow:0 0 16px rgba(255,91,31,.6)}
.rc-slider-dot{background:var(--bg);border-color:var(--hair)}.rc-slider-dot-active{border-color:var(--acc)}
.rc-slider-mark-text,.dash-slider-mark{color:var(--grey);font-family:var(--mono);font-size:11px}
.dash-slider-thumb{box-shadow:0 0 16px rgba(255,91,31,.6)}

@media (max-width:1000px){
  .grid,.controls,.form,.facts{grid-template-columns:1fr}
  .kpis,.stats{grid-template-columns:1fr 1fr}
  .nav nav,.hud{display:none}.hero-foot{flex-direction:column;gap:8px}.ptag{display:none}
}
@media (prefers-reduced-motion:reduce){.pin .ring{animation:none}.js .rv{opacity:1;transform:none;transition:none}.pill{transition:none}html{scroll-behavior:auto}}
</style>
</head>
<body>
<canvas id="terrain" aria-hidden="true"></canvas><div class="shade"></div>
{%app_entry%}
<footer>{%config%}{%scripts%}{%renderer%}</footer>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script>
(function boot(){
  /* Dash builds the page after this script runs: wait for it */
  if(!document.getElementById('pred-btn')){setTimeout(boot,60);return;}
  document.documentElement.classList.add('js');
  var reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  var SITES = __SITES__;
  function clamp(v,a,b){return Math.max(a,Math.min(b,v));}

  /* ---------- scroll-driven 3D terrain: baked once, drawn only when something changes ---------- */
  var cv = document.getElementById('terrain');
  if (window.THREE && cv) {
    var NZ = 256, nd = new Uint8Array(NZ*NZ), sd = 7;
    for (var i = 0; i < nd.length; i++) { sd = (sd*1664525 + 1013904223) >>> 0; nd[i] = sd >>> 24; }
    var PK = {x: 9, y: -5}, AMP = 15;
    function hv(x,y){return nd[((y&255)*256+(x&255))]/255;}
    function vn(x,y){var i=Math.floor(x),j=Math.floor(y),fx=x-i,fy=y-j;fx=fx*fx*(3-2*fx);fy=fy*fy*(3-2*fy);
      return (hv(i,j)*(1-fx)+hv(i+1,j)*fx)*(1-fy)+(hv(i,j+1)*(1-fx)+hv(i+1,j+1)*fx)*fy;}
    function fb(x,y){var a=.5,s=0;for(var q=0;q<5;q++){s+=a*vn(x,y);x=x*2.03+17.3;y=y*2.03+9.1;a*=.5;}return s;}
    function Hh(x,z){var dx=x-PK.x,dz=z-PK.y;return fb(x*.05,z*.05)*.85+Math.exp(-(dx*dx+dz*dz)/80)*.6;}

    var R = new THREE.WebGLRenderer({canvas: cv, antialias: false, alpha: true, powerPreference: 'high-performance'}), S = new THREE.Scene(), C = new THREE.PerspectiveCamera(42, 1, .5, 500);
    R.setPixelRatio(Math.min(devicePixelRatio, 1.25));
    var U = {uPx:{value:R.getPixelRatio()}, uL:{value:new THREE.Vector3(1,1,1)}, uAcc:{value:new THREE.Color(0xff5b1f)}, uFg:{value:new THREE.Color(0xe9e9e4)}};
    var G = new THREE.PlaneGeometry(90, 90, 300, 300); G.rotateX(-Math.PI/2);
    var pa = G.attributes.position, hh = new Float32Array(pa.count);
    for (var v = 0; v < pa.count; v++) { var h0 = Hh(pa.getX(v), pa.getZ(v)); hh[v] = h0; pa.setY(v, h0*AMP); }
    G.setAttribute('aH', new THREE.BufferAttribute(hh, 1));
    var VS = 'attribute float aH;uniform float uPx;varying float vH;varying vec3 vP;varying float vD;' +
             'void main(){vH=aH;vP=position;vec4 mv=modelViewMatrix*vec4(position,1.);vD=-mv.z;gl_PointSize=uPx*(1.1+22./vD);gl_Position=projectionMatrix*mv;}';
    var occ = new THREE.Mesh(G, new THREE.ShaderMaterial({uniforms:U, colorWrite:false, polygonOffset:true, polygonOffsetFactor:1, polygonOffsetUnits:1,
      vertexShader: VS, fragmentShader: 'void main(){gl_FragColor=vec4(0.);}'}));
    var lines = new THREE.Mesh(G, new THREE.ShaderMaterial({uniforms:U, transparent:true, depthWrite:false, extensions:{derivatives:true},
      polygonOffset:true, polygonOffsetFactor:-1, polygonOffsetUnits:-1, vertexShader: VS,
      fragmentShader:
        'precision highp float;uniform vec3 uL,uAcc,uFg;varying float vH;varying vec3 vP;varying float vD;' +
        'float ln(float v,float k){float w=max(fwidth(v),1e-4);return 1.-smoothstep(0.,k,abs(fract(v-.5)-.5)/w);}' +
        'void main(){float lv=vH*26.;float l=ln(lv,1.2)*.3+ln(lv/5.,1.5)*.5;' +
        'vec3 n=normalize(cross(dFdx(vP),dFdy(vP)));n*=(n.y<0.?-1.:1.);float sh=clamp(dot(n,normalize(vec3(.5,.8,.3))),0.,1.);' +
        'vec2 g=abs(fract(vP.xz/4.-.5)-.5)/max(fwidth(vP.xz/4.),vec2(1e-4));float gr=1.-smoothstep(0.,.8,min(g.x,g.y));' +
        'float la=uL.x*l,sa=uL.y*sh*.12,ga=uL.z*gr*.22,a=la+sa+ga;if(a<.003)discard;' +
        'vec3 hi=mix(uFg,uAcc,smoothstep(.62,.95,vH));vec3 col=(hi*la+uFg*sa+uAcc*ga)/a;' +
        'a=clamp(a,0.,1.)*clamp(1.5-vD*.011,0.,1.)*smoothstep(44.,28.,length(vP.xz));gl_FragColor=vec4(col,a);}'}));
    occ.renderOrder = 0; lines.renderOrder = 1; S.add(occ); S.add(lines);
    /* stipple around the summit */
    var NP = 5000, pp = new Float32Array(NP*3), ang, rad, px, pz;
    for (var k = 0; k < NP; k++) { ang = Math.random()*6.283; rad = 11*Math.sqrt(Math.random()); px = PK.x + Math.cos(ang)*rad; pz = PK.y + Math.sin(ang)*rad;
      pp[k*3] = px; pp[k*3+1] = Hh(px, pz)*AMP + .03; pp[k*3+2] = pz; }
    var PG = new THREE.BufferGeometry(); PG.setAttribute('position', new THREE.BufferAttribute(pp, 3));
    PG.setAttribute('aH', new THREE.BufferAttribute(new Float32Array(NP), 1));
    S.add(new THREE.Points(PG, new THREE.ShaderMaterial({uniforms:U, transparent:true, depthWrite:false, vertexShader: VS,
      fragmentShader: 'precision mediump float;uniform vec3 uFg;varying float vD;void main(){vec2 c=gl_PointCoord-.5;if(dot(c,c)>.25)discard;gl_FragColor=vec4(uFg,.75*clamp(1.5-vD*.015,0.,1.));}'})));

    /* the booster: line-art first stage that lands on the summit as you scroll */
    var mw = new THREE.LineBasicMaterial({color:0xe9e9e4, transparent:true, opacity:.92}), mo = new THREE.LineBasicMaterial({color:0xff5b1f});
    var rk = new THREE.Group(), legs = [];
    function wf(geo, m, y){ var l = new THREE.LineSegments(new THREE.WireframeGeometry(geo), m); l.position.y = y; rk.add(l); return l; }
    wf(new THREE.CylinderGeometry(.32,.32,3.8,14,5), mw, 2.55);
    wf(new THREE.CylinderGeometry(.32,.32,.28,14,1), mo, 4.59);
    wf(new THREE.CylinderGeometry(.32,.32,1.3,14,2), mw, 5.38);
    var op = []; for (var oi = 0; oi <= 8; oi++) { var ot = oi/8; op.push(new THREE.Vector2(.32*Math.pow(1-ot*ot,.6), ot*1.25)); }
    wf(new THREE.LatheGeometry(op, 14), mw, 6.03);
    wf(new THREE.CylinderGeometry(.28,.3,.3,12,1), mw, .5);
    wf(new THREE.CylinderGeometry(.08,.16,.32,8,1), mo, .17);
    for (var lk = 0; lk < 4; lk++) {
      var piv = new THREE.Group(); piv.position.set(Math.cos(lk*1.5708)*.3, 1.45, Math.sin(lk*1.5708)*.3); piv.rotation.y = -lk*1.5708;
      var lg = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(.05,1.7,.05)), mw); lg.geometry.translate(0,-.85,0);
      var arm = new THREE.Group(); arm.add(lg); piv.add(arm); rk.add(piv); legs.push(arm);
    }
    var cone = new THREE.ConeGeometry(.26,2.6,10,4,true); cone.translate(0,1.3,0);
    var flame = new THREE.LineSegments(new THREE.WireframeGeometry(cone), mo); flame.rotation.x = Math.PI; rk.add(flame);
    S.add(rk);

    var pin = document.getElementById('pin'), hud = {}, pinTxt = {};
    ['lat','lon','site','n','w','view','status'].forEach(function(k){hud[k]=document.getElementById('hud-'+k);});
    ['n','site','rate'].forEach(function(k){pinTxt[k]=document.getElementById('pin-'+k);});
    function key(k,p){for(var i=1;i<k.length;i++)if(p<=k[i][0]){var a=k[i-1],b=k[i],t=(p-a[0])/(b[0]-a[0]);t=t*t*(3-2*t);return a[1]+(b[1]-a[1])*t;}return k[k.length-1][1];}
    var PITCH=[[0,78],[.2,52],[.4,30],[.6,40],[.8,20],[1,34]], DIST=[[0,50],[.2,42],[.4,35],[.6,39],[.8,34],[1,38]];
    var pitch = 78, dist = 50, yaw = .35, prog = 0, mx = 0, dirty = true, last = '', lastSt = '';
    var tgt = new THREE.Vector3(1,1,1), v3 = new THREE.Vector3(), eye = new THREE.Vector3(), look = new THREE.Vector3(0, 2, 0);
    var peak = Hh(PK.x, PK.y)*AMP;
    function layers(){ var v = [0,0,0]; document.querySelectorAll('#layer-toggles input').forEach(function(el, q){ v[q] = el.checked ? 1 : 0; }); tgt.set(v[0], v[1], v[2]); dirty = true; }
    layers();
    document.addEventListener('change', function(e){ if (e.target.closest && e.target.closest('#layer-toggles')) layers(); });
    addEventListener('scroll', function(){ dirty = true; }, {passive:true});
    addEventListener('mousemove', function(e){ if (!reduce) { mx = e.clientX/innerWidth - .5; } });
    var size = function(){ R.setSize(innerWidth, innerHeight, false); C.aspect = innerWidth/innerHeight; C.updateProjectionMatrix(); dirty = true; };
    addEventListener('resize', size); size();

    var frame = function(){
      var p = clamp(scrollY/Math.max(1, document.documentElement.scrollHeight - innerHeight), 0, 1), e = reduce ? 1 : .07;
      var tp = reduce ? 45 : key(PITCH, p), td = reduce ? 44 : key(DIST, p), ty = .35 + (reduce ? 0 : mx*.35);
      pitch += (tp-pitch)*e; dist += (td-dist)*e; yaw += (ty-yaw)*e; prog += (p-prog)*e; U.uL.value.lerp(tgt, reduce ? 1 : .12);
      var moving = Math.abs(tp-pitch) > .02 || Math.abs(td-dist) > .02 || Math.abs(ty-yaw) > .0008 || Math.abs(p-prog) > .0008 || U.uL.value.distanceToSquared(tgt) > 1e-4;
      if (dirty || moving) {
        dirty = moving;
        var hv0 = Math.pow(1-clamp(prog/.5,0,1),2)*22, kk = clamp(prog/.15,0,1); look.set(PK.x*(.3+.45*kk), 2 + (peak*.5 + hv0*.45)*kk, PK.y*(.3+.45*kk));
        var th = pitch*Math.PI/180;
        eye.set(look.x + dist*Math.cos(th)*Math.sin(yaw), look.y + dist*Math.sin(th), look.z + dist*Math.cos(th)*Math.cos(yaw));
        C.position.copy(eye); C.lookAt(look);
        /* landing: hover height falls with scroll, burn dies as the legs lock */
        var land = clamp(prog/.5, 0, 1), hover = Math.pow(1-land, 2)*22, open = clamp((prog-.04)/.25, 0, 1);
        rk.position.set(PK.x, peak + hover, PK.y);
        legs.forEach(function(a){ a.rotation.z = open*.62; });
        var fl = clamp(hover/5, 0, 1); flame.visible = fl > .02; flame.scale.set(.6 + .4*fl, .25 + .75*fl, .6 + .4*fl);
        R.render(S, C);
        v3.set(PK.x, peak + 1.6, PK.y).project(C);
        if (pin) { pin.style.opacity = v3.z < 1 ? 1 : 0; var sx = (v3.x*.5+.5)*innerWidth, sy = (-v3.y*.5+.5)*innerHeight; pin.style.transform = 'translate3d(' + sx + 'px,' + sy + 'px,0)'; pin.classList.toggle('dim', sx > innerWidth-340 && sy < 240); }
        var f = p*(SITES.length-1), i0 = Math.floor(f), i1 = Math.min(SITES.length-1, i0+1), u = f-i0, a = SITES[i0], b = SITES[i1], s = u < .5 ? a : b;
        var lat = a.lat+(b.lat-a.lat)*u, lon = a.lon+(b.lon-a.lon)*u, view = pitch > 65 ? 'PLAN' : pitch > 30 ? 'OBLIQUE' : 'PROFILE', st = hover > .4 ? 'BURN' : 'LANDED';
        var tx = lat.toFixed(4)+'° N|'+Math.abs(lon).toFixed(4)+'° W|'+s.name+'|'+s.n+'|'+s.w+'|'+view+'|'+st;
        if (tx !== last && hud.lat) { last = tx; var q = tx.split('|');
          hud.lat.textContent = q[0]; hud.lon.textContent = q[1]; hud.site.textContent = q[2]; hud.n.textContent = q[3]; hud.w.textContent = q[4];
          hud.view.textContent = q[5]; hud.status.textContent = q[6];
          pinTxt.n.textContent = 'SITE ' + String(SITES.indexOf(s)+1).padStart(2,'0'); pinTxt.site.textContent = s.name;
          pinTxt.rate.textContent = q[0] + ' · ' + Math.round(s.w/s.n*100) + '% landed'; }
      }
      requestAnimationFrame(frame);
    };
    requestAnimationFrame(frame);
  }
  if (reduce) return;

  /* reveals and number count-ups */
  var io = new IntersectionObserver(function(es){ es.forEach(function(e){ if (e.isIntersecting){ e.target.classList.add('in'); io.unobserve(e.target);
      e.target.querySelectorAll('[data-count]').forEach(function(el){ var m = el.textContent.match(/^([\d.,]+)(.*)$/); if (!m) return;
        var end = parseFloat(m[1].replace(/,/g,'')), dec = (m[1].split('.')[1]||'').length, suf = m[2], t0 = performance.now();
        (function st(t){ var k = clamp((t-t0)/1200,0,1); k = 1-Math.pow(1-k,3); el.textContent = (end*k).toFixed(dec) + suf; if (k<1) requestAnimationFrame(st); })(t0); }); } }); }, {threshold:.15});
  document.querySelectorAll('.rv').forEach(function(el){ io.observe(el); });

  /* slow orbit of the 3D charts: only the ones on screen, about 14 times a second */
  var IDS = ['telemetry-3d-chart','towers-3d-chart','models-3d-chart','surface-3d-chart'], seen = {}, lastO = 0;
  IDS.forEach(function(id){ var el = document.getElementById(id); if (el) new IntersectionObserver(function(e){ seen[id] = e[0].isIntersecting; }).observe(el); });
  (function orb(t){
    if (t - lastO > 70 && window.Plotly) { lastO = t;
      IDS.forEach(function(id){
        if (!seen[id]) return;
        try {
          var box = document.getElementById(id); if (box.matches(':hover')) return;
          var gd = box.querySelector('.js-plotly-plot'), eye = gd && gd._fullLayout && gd._fullLayout.scene && gd._fullLayout.scene.camera.eye;
          if (!eye) return;
          var a = Math.atan2(eye.y, eye.x) + .01, r = Math.hypot(eye.x, eye.y);
          Plotly.relayout(gd, {'scene.camera.eye': {x: r*Math.cos(a), y: r*Math.sin(a), z: eye.z}});
        } catch(err){}
      });
    }
    requestAnimationFrame(orb);
  })(0);
})();
</script>
</body>
</html>""".replace('__SITES__', SITE_JSON)


# notebook 03 (orbit counts of the 90 wrangled launches) and notebook 04 (landing-outcome ranking)
ORBITS = [('GTO', 27), ('ISS', 21), ('VLEO', 14), ('PO', 9), ('LEO', 7), ('SSO', 5), ('MEO', 3), ('Other', 4)]
OUTCOMES = [('No attempt', 10), ('Success (drone ship)', 5), ('Failure (drone ship)', 5), ('Success (ground pad)', 3),
            ('Controlled (ocean)', 3), ('Uncontrolled (ocean)', 2), ('Failure (parachute)', 2), ('Precluded (drone ship)', 1)]


def notebook_bar(title, items):
    labels, vals = [i[0] for i in items][::-1], [i[1] for i in items][::-1]
    colors = [FG0] * len(items)
    colors[-1] = ORANGE
    fig = go.Figure(go.Bar(y=labels, x=vals, orientation='h', marker=dict(color=colors), text=vals, textposition='outside',
                           textfont=dict(family=MONO, size=11, color=FG0), hovertemplate='%{y}: %{x} launches<extra></extra>'))
    style_fig(fig, title, height=420)
    fig.update_xaxes(title=None, showgrid=True)
    fig.update_yaxes(title=None, automargin=True, gridcolor='rgba(0,0,0,0)')
    fig.update_layout(margin=dict(l=10, r=40, t=70, b=30), bargap=0.35)
    return fig


def surface_fig():
    import numpy as np
    d = spacex_df
    fl = np.linspace(1, float(d['Flight Number'].max()), 44)
    pl = np.linspace(0, 10000, 44)
    F, P = np.meshgrid(fl, pl)
    w = np.exp(-(((F[..., None] - d['Flight Number'].values) / 7.0) ** 2
                 + ((P[..., None] - d['Payload Mass (kg)'].values) / 2200.0) ** 2))
    Z = (w * d['class'].values).sum(-1) / w.sum(-1) * 100
    fig = go.Figure(go.Surface(
        x=fl, y=pl, z=Z, showscale=False, colorscale=[[0, '#151614'], [0.5, GREY0], [1, ORANGE]],
        contours=dict(z=dict(show=True, usecolormap=True, project=dict(z=True), width=1)),
        lighting=dict(ambient=0.6, diffuse=0.8, specular=0.4, roughness=0.6),
        hovertemplate='Flight %{x:.0f}<br>%{y:,.0f} kg<br>%{z:.0f}% landed<extra></extra>'))
    fig.update_layout(scene=scene(scene_axis('Flight number'), scene_axis('Payload (kg)'),
                                  scene_axis('Landing rate %', range=[0, 100]),
                                  dict(x=1.5, y=1.2, z=0.7), dict(x=1.7, y=-1.7, z=1.0)))
    style_fig(fig, 'The landing-rate terrain: flight number x payload (kernel-smoothed)', height=640)
    fig.update_layout(margin=dict(l=0, r=0, t=84, b=0))
    return fig


def label(text, *extra):
    return html.Div([text, *extra], className='field-label')


def layer(title, sub, desc, value):
    return {'label': html.Span([html.Span([html.B([title, html.Small(sub)]), html.Em(desc)], className='st')],
                                style={'display': 'contents'}), 'value': value}


launch_sites = [{'label': 'All Sites', 'value': 'ALL'}] + [{'label': s, 'value': s} for s in SITES]
FIRST = SITES[0]

# ------------------------------------------------------------------ layout
app.layout = html.Div([
    html.A('Skip to content', href='#main', className='skip'),
    html.Div(className='nav', children=[
        html.Div('FALCON 9 // LANDING ATLAS', className='brand'),
        html.Nav([html.A('Layers', href='#layers'), html.A('Dashboard', href='#dashboard'),
                  html.A('Models', href='#models'), html.A('Predict', href='#predict')], **{'aria-label': 'Primary'}),
        html.A('Open dashboard', href='#dashboard', className='pill')]),
    html.Div(className='hud', **{'aria-hidden': 'true'}, children=[
        html.Span('LAT'), html.B('-', id='hud-lat'), html.Span('LON'), html.B('-', id='hud-lon'),
        html.Span('SITE'), html.B('-', id='hud-site'), html.Span('LAUNCHES'), html.B('-', id='hud-n'),
        html.Span('LANDED'), html.B('-', id='hud-w'), html.Span('VIEW'), html.B('PLAN', id='hud-view'),
        html.Span('STATUS'), html.B('BURN', id='hud-status')]),
    html.Div(id='pin', className='pin', **{'aria-hidden': 'true'}, children=[
        html.I(className='ring'), html.I(className='pdot'),
        html.Div(className='ptag', children=[html.Span(id='pin-n'), html.B(id='pin-site'), html.Span(id='pin-rate')])]),

    html.Main(id='main', className='shell', children=[
        html.Div(className='hero', children=[
            html.Div(f'✳ {N} LAUNCHES · 4 CLASSIFIERS · 1 LIVE DASHBOARD', className='kick'),
            html.H1(['See the whole landing ', html.Span('before', className='it'), html.Br(), 'the burn ends.']),
            html.P('A Falcon 9 first stage lands or it does not. Scroll to fly one down onto the summit, rank every launch '
                   'site by landing record, and estimate the next touchdown.', className='lede'),
            html.Div(className='cta', children=[html.A('Open dashboard', href='#dashboard', className='pill'),
                                                html.A('Explore the launch sites', href='#layers', className='link')]),
            html.Div(className='hero-foot mono', children=[
                html.Span(className='legend', children=['TERRAIN', html.I(), 'LOW — HIGH']),
                html.Span('Scroll to land the booster'), html.Span('4 sites · CCAFS · KSC · VAFB · WGS 84')])]),

        html.Section(id='layers', children=[
            html.Div('01 / THREE LAYERS', className='kick'),
            html.H2(['One dataset, three ', html.Span('questions', className='it'), ' answered.']),
            html.P('Every launch site is scored on the same three layers. Switch them on and off: the terrain '
                   'behind this page redraws, and the ranking below re-sorts.', className='sec-lede'),
            dcc.Checklist(id='layer-toggles', className='layers', labelClassName='sw', value=['rate', 'heavy', 'modern'],
                          options=[layer('Landing rate', 'ALL LAUNCHES', 'Share of launches whose first stage landed. Draws the contour lines.', 'rate'),
                                   layer('Heavy lift', 'PAYLOAD 4,000 KG +', 'Landing rate on heavy payloads. Adds hillshading to the terrain.', 'heavy'),
                                   layer('Modern boosters', 'FT · B4 · B5', 'Landing rate on recent booster generations. Adds the survey grid.', 'modern')]),
            html.Div(id='ranking', className='tablebox glass'),
            html.P('Score is the mean landing rate across the active layers, 0 to 100. Source: spacex_launch_dash.csv; '
                   'coordinates from the Folium notebook.', className='mono', style={'marginTop': '14px'})]),

        html.Section(id='dashboard', children=[
            html.Div(f'02 / LAUNCH DASHBOARD · 4 SITES · {N} LAUNCHES', className='kick'),
            html.H2(['Every launch, ', html.Span('filtered', className='it'), ' in one click.']),
            html.P('Pick a site and a payload range. The charts follow, and the 3D views drift on their own until you grab them.', className='sec-lede'),
            html.Div(className='card controls', children=[
                html.Div([label('Launch site'),
                          dcc.Dropdown(id='site-dropdown', options=launch_sites, value='ALL',
                                       placeholder='Select a Launch Site here', searchable=True, clearable=False)]),
                html.Div([label('Payload range (Kg)', html.Span(id='range-readout', className='readout')),
                          dcc.RangeSlider(id='payload-slider', min=0, max=10000, step=1000,
                                          marks={0: '0', 2500: '2500', 5000: '5000', 7500: '7500', 10000: '10000'},
                                          value=[float(min_payload), float(max_payload)])])]),
            html.Div(id='kpi-row', className='kpis'),
            html.Div(className='grid', children=[
                html.Div(dcc.Graph(id='success-pie-chart'), className='card'),
                html.Div(dcc.Graph(id='success-payload-scatter-chart'), className='card')]),
            html.Div(dcc.Graph(id='telemetry-3d-chart', config={'displaylogo': False}), className='card wide'),
            html.Div(dcc.Graph(id='towers-3d-chart', config={'displaylogo': False}), className='card wide'),
            html.Div(dcc.Graph(figure=surface_fig(), id='surface-3d-chart', config={'displaylogo': False}), className='card wide')]),

        html.Section(id='models', children=[
            html.Div('03 / MODELS', className='kick'),
            html.H2(['Four classifiers, one ', html.Span('honest', className='it'), ' score.']),
            html.P('Each model was tuned with 10-fold GridSearchCV, then scored on 18 held-out launches. All four tie '
                   'on the test set; the decision tree leads in cross-validation.', className='sec-lede'),
            html.Div(dcc.Graph(figure=models_fig(), id='models-3d-chart', config={'displaylogo': False}), className='card wide'),
            html.Div(className='stats rv', children=[
                html.Div([html.B('66.7%', **{'data-count': '1'}), html.Span('of the 90 wrangled launches landed (class mean 0.667)')], className='stat'),
                html.Div([html.B('87.7%', **{'data-count': '1'}), html.Span('best cross-validated accuracy, decision tree at depth 2')], className='stat'),
                html.Div([html.B('83.3%', **{'data-count': '1'}), html.Span('test accuracy shared by all four models on 18 launches')], className='stat'),
                html.Div([html.B('99 / 101'), html.Span('missions ended in success in the SQL outcome query')], className='stat')]),
        ]),

        html.Section(id='notebooks', children=[
            html.Div('04 / FROM THE NOTEBOOKS', className='kick'),
            html.H2(['Two queries, one ', html.Span('picture', className='it'), ' of the record.']),
            html.P('The wrangling and SQL notebooks, charted: which orbits the 90 launches flew to, and how each landing attempt ended.', className='sec-lede'),
            html.Div(className='grid', children=[
                html.Div(dcc.Graph(figure=notebook_bar('Launches by orbit (90 launches)', ORBITS), config={'displayModeBar': False}), className='card'),
                html.Div(dcc.Graph(figure=notebook_bar('Landing outcomes, Jun 2010 to Mar 2017 (SQL)', OUTCOMES), config={'displayModeBar': False}), className='card')]),
            html.Ul(className='facts', children=[
                html.Li([html.B('22 Dec 2015'), 'first successful ground-pad landing (SQL)']),
                html.Li([html.B('45,596 kg'), 'carried for NASA (CRS) boosters (SQL)']),
                html.Li([html.B('2,928 kg'), 'average payload on the F9 v1.1 booster (SQL)']),
                html.Li([html.B('29 tables'), 'scraped from the Wikipedia Falcon 9 launch list'])]),
            html.Div('BUILT WITH  Pandas · NumPy · SQLite · scikit-learn · Folium · Plotly Dash', className='built')]),

        html.Section(id='predict', children=[
            html.Div('05 / PREDICT A LANDING', className='kick'),
            html.H2(['Describe a launch. ', html.Span('Estimate', className='it'), ' the landing.']),
            html.P(f'Enter a payload, a site and a booster. The estimate is the landing rate of the 7 most similar '
                   f'launches among the {N} in the dashboard data. It is a nearest-neighbour lookup, not the tuned model from the notebook.',
                   className='sec-lede'),
            html.Div(className='card form', children=[
                html.Div([label('Payload mass (kg)'), dcc.Input(id='pred-payload', type='number', min=0, max=10000, value=3000, className='in')]),
                html.Div([label('Launch site'), dcc.Dropdown(id='pred-site', options=SITES, value=SITES[0], clearable=False)]),
                html.Div([label('Booster version'), dcc.Dropdown(id='pred-booster', options=BOOSTERS, value=BOOSTERS[-1], clearable=False)])]),
            html.Div(style={'marginTop': '24px'}, children=[html.Button('Estimate landing', id='pred-btn', n_clicks=0, className='pill org')]),
            html.Div(id='pred-result', className='res', **{'aria-live': 'polite'})]),

        html.Div(className='foot mono', children=[
            html.Span('Falcon 9 first-stage landing prediction'), html.Span('Data: spacex_launch_dash.csv')])]),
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
@app.callback(Output('ranking', 'children'), Input('layer-toggles', 'value'))
def update_ranking(active):
    if not active:
        return html.Div('Switch on at least one layer to rank the sites.', className='hint')
    rows = []
    for site in SITES:
        d = spacex_df[spacex_df['Launch Site'] == site]
        scores = []
        for key in active:
            m = d[LAYER_MASKS[key].loc[d.index]]
            scores.append(m['class'].mean() * 100 if len(m) else 0.0)
        rows.append((sum(scores) / len(scores), site, len(d), int(d['class'].sum())))
    rows.sort(reverse=True)
    body = [html.Tr([html.Td(site), html.Td(f'{COORDS[site][0]:.4f}, {COORDS[site][1]:.4f}'),
                     html.Td(str(n)), html.Td(str(w)),
                     html.Td([f'{sc:.0f}', html.Div(html.I(style={'width': f'{sc:.0f}%'}), className='bar')])])
            for sc, site, n, w in rows]
    head = html.Tr([html.Th(h) for h in ['Launch site', 'Lat, long', 'Launches', 'Landed', 'Score']])
    return html.Table([html.Thead(head), html.Tbody(body)], className='rank')


if __name__ == '__main__':
    app.run(debug=True)
