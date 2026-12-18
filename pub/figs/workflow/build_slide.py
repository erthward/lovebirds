"""Fig 1 workflow-slide draft (TMI version) as an editable .pptx, from the
current lovebirds code (2026-12-17). Every appearance of s is in my accent
colour. Markup in the content strings:
    _{...} subscript   ^{...} superscript   [[...]] accent (s)   **...** bold
"""
import math
import re
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

HERE = Path(__file__).parent
IMG = HERE / 'img'
OUT = HERE / 'fig1_workflow_draft.pptx'

DARK = RGBColor(0x3A, 0x3A, 0x3A)
GREY = RGBColor(0x80, 0x80, 0x80)
ACC = RGBColor(0xFC, 0x03, 0x56)
PANEL = RGBColor(0xF2, 0xF2, 0xF2)
INPUT_PANEL = RGBColor(0xE6, 0xE6, 0xE6)
FONT = 'Arial'
BODY = 10.5

W, H = 20.0, 11.25
TOP = 1.05          # panels start here
BOTTOM = H - 0.25
PAD = 0.12          # inner padding of a panel


# --------
# markup -> runs
# --------
TOKEN = re.compile(r'(\[\[|\]\]|\*\*|_\{|\^\{|\})')


def parse(s):
    """markup string -> list of (text, dict(sub, sup, acc, bold)) runs"""
    runs, stack = [], []
    state = dict(sub=False, sup=False, acc=False, bold=False)
    for tok in TOKEN.split(s):
        if tok == '':
            continue
        if tok == '[[':
            state['acc'] = True
        elif tok == ']]':
            state['acc'] = False
        elif tok == '**':
            state['bold'] = not state['bold']
        elif tok == '_{':
            stack.append('sub'); state['sub'] = True
        elif tok == '^{':
            stack.append('sup'); state['sup'] = True
        elif tok == '}' and stack:
            state[stack.pop()] = False
        else:
            runs.append((tok, dict(state)))
    return runs


def plain(s):
    return ''.join(t for t, _ in parse(s))


def add_para(tf, s, size=BODY, color=DARK, italic=False, first=False,
             align=PP_ALIGN.LEFT, space_after=3, indent=False):
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.alignment = align
    p.space_after = Pt(space_after)
    if indent:
        p.level = 1
    for text, st in parse(s):
        r = p.add_run()
        r.text = text
        f = r.font
        f.name = FONT
        f.size = Pt(size)
        f.italic = italic
        f.bold = st['bold'] or st['acc']
        f.color.rgb = ACC if st['acc'] else color
        if st['sub']:
            r.font._element.set('baseline', '-25000')
        elif st['sup']:
            r.font._element.set('baseline', '30000')
    return p


def est_height(paras, width, size):
    """rough text height (in): Arial averages ~0.5 em per character"""
    per_line = max(1, int(width / (0.5 * size / 72)))
    h = 0
    for s, _kw in paras:
        n = max(1, math.ceil(len(plain(s)) / per_line))
        h += n * size * 1.22 / 72 + 3 / 72
    return h + 0.04


def textbox(slide, x, y, w, paras, size=BODY):
    """paras: list of (markup, kwargs); returns the box's estimated height"""
    h = est_height(paras, w, size)
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for side in ('left', 'right', 'top', 'bottom'):
        setattr(tf, f'margin_{side}', 0)
    for i, (s, kw) in enumerate(paras):
        kw = dict(kw)
        add_para(tf, s, size=kw.pop('size', size), first=(i == 0), **kw)
    return h


def picture(slide, name, x, y, w):
    pic = slide.shapes.add_picture(str(IMG / f'{name}.png'), Inches(x),
                                   Inches(y), width=Inches(w))
    return pic.height / 914400


def panel(slide, x, w, fill):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x),
                                 Inches(TOP), Inches(w), Inches(BOTTOM - TOP))
    shp.adjustments[0] = 0.025
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def arrow(slide, x):
    shp = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x),
                                 Inches(TOP + 0.15), Inches(0.22), Inches(0.34))
    shp.fill.solid()
    shp.fill.fore_color.rgb = GREY
    shp.line.fill.background()


def build_column(slide, x, w, items):
    """lay a column's items out top to bottom; returns the final y"""
    y = TOP + PAD
    xi, wi = x + PAD, w - 2 * PAD
    for kind, *rest in items:
        if kind == 'head':
            title, code = rest
            y += textbox(slide, xi, y, wi, [(title, dict(size=15))], size=15)
            if code:
                y += textbox(slide, xi, y, wi,
                             [(code, dict(color=GREY, italic=True, size=9))],
                             size=9)
            y += 0.08
        elif kind == 'text':
            paras = [(p, {}) if isinstance(p, str) else p for p in rest[0]]
            y += textbox(slide, xi, y, wi, paras) + 0.04
        elif kind == 'img':
            name, frac, caption = rest
            iw = wi * frac
            y += picture(slide, name, xi + (wi - iw) / 2, y, iw) + 0.03
            if caption:
                y += textbox(slide, xi, y, wi,
                             [(caption, dict(color=GREY, italic=True, size=9,
                                             align=PP_ALIGN.CENTER))], size=9)
            y += 0.05
        elif kind == 'img2':
            (n1, c1), (n2, c2) = rest
            iw = wi * 0.42
            h1 = picture(slide, n1, xi + wi * 0.05, y, iw)
            picture(slide, n2, xi + wi * 0.53, y, iw)
            y += h1 + 0.03
            textbox(slide, xi + wi * 0.05, y, iw,
                    [(c1, dict(color=GREY, italic=True, size=9,
                               align=PP_ALIGN.CENTER))], size=9)
            y += textbox(slide, xi + wi * 0.53, y, iw,
                         [(c2, dict(color=GREY, italic=True, size=9,
                                    align=PP_ALIGN.CENTER))], size=9) + 0.05
        elif kind == 'gap':
            y += rest[0]
    return y


# --------
# content (from src/lovebirds/main.py as of 2026-12-17)
# --------
HDR = dict(bold=False)
INPUTS = [
    ('head', '**Inputs** (set by the user)', None),
    ('text', [('**Landscape and turnover**', {}),
              'env: K raster layers e_{k}(x, y); NaN = outside the study area',
              'fenvs: K turnover functions f_{k} (I-spline knots, coefficients '
              '≥ 0, order 3), or converted from a fitted GDM curve '
              '(fenv_from_gdm_curve)']),
    ('text', [('**Species pool**', {}),
              'gamma γ: number of species',
              'niche_s_median m_{k}: median [[s]], one value or one per layer '
              '(default 0.1)',
              'niche_s_logsd σ_{s}: log-SD of [[s]], shared by all layers (0.5)',
              'niche_s_min: floor on [[s]] (0.02)',
              'niche_centre_weights w(x, y): where niche centres are anchored '
              '(None = uniform)',
              'min_niche_overlap p: presence probability guaranteed at each '
              "species' anchor (0.05; 1 = closed pool)",
              'max_poisson_lambda_across_spp λ_{max} (1000; A1 uses 10)',
              'detect_probs d (None = all 1; True = U(0, 1))',
              'prob_pres_thresh_round_to_1 (None)',
              'seed: one random-number generator for every draw']),
    ('text', [('**Observation** (each sim_obs call)', {}),
              'survey sites: n and sampling weights (draw_survey_sites), '
              'or every cell',
              'scheme: perfect | sample; effort f ∈ [0, 1] or None; '
              'by_detect_prob',
              'abund, absen: output data type']),
    ('text', [('**Analysis** (run_GDM)', {}),
              'data type: abun | pres; knots: input | default; '
              'implementation: py | r']),
]

STAGE1 = [
    ('head', '**1 · Landscape → spline space**', 'Sim.__init__ → update_env'),
    ('img', 'e_maps', 0.95, 'raw layers e_{1}, e_{2}, e_{3}'),
    ('text', ['mask: cells finite on every layer (masked cells get no '
              'species, communities, or observations)',
              'check: every e_{k}(x, y) lies within f_{k}\'s x-range, else '
              'error (splines must span current and future values)']),
    ('img', 'f_curves', 0.95, 'turnover functions f_{1}, f_{2}, f_{3}'),
    ('text', ['f_{k}(e) = (1/n) Σ_{i} β_{k,i} I_{i}(e),  β ≥ 0',
              '→ monotone, unbounded height; the last β sets the slope at the '
              'top (no longer forced flat)']),
    ('img', 'u_maps', 0.95, 'the landscape in spline units'),
    ('text', ['u_{k}(x, y) = f_{k}(e_{k}(x, y))',
              'Steep stretches of f are pulled apart, flat stretches squashed. '
              '**Every niche quantity from here on is in these units.**']),
]

STAGE2 = [
    ('head', '**2 · Species pool**',
     '_make_all_species: for each species sp = 1 … γ'),
    ('text', ['**2a width**  [[s_{sp,k}]] ~ LogNormal(ln m_{k}, σ_{s}), '
              'truncated at s_{min} (redrawn, not clipped); independent per '
              'species and per layer',
              '**2b anchor**  a_{sp} = a study-area cell, drawn ∝ w(x, y)',
              '**2c nudge**  z_{sp} ~ N(0, I_{K}), kept only if '
              'Σ_{k} z_{k}^{2} ≤ χ^{2}_{K}(1 − p)  (K = 3, p = 0.05: '
              'radius 2.80)',
              '**2d centre**  c_{sp,k} = u_{k}(a_{sp}) + [[s_{sp,k}]] · z_{sp,k}',
              '→ P at the anchor ≥ p, so P(occurs somewhere) ≥ p; centres may '
              "lie beyond a spline's range"]),
    ('img', 'niche_2d', 0.62, "K = 2 shown: the anchor lies inside the "
                              "centre's P = p contour"),
    ('img', 'niche_1d', 0.7, 'one layer: P peaks in a cusp, 2Φ(−|z|); the '
                             'same niche is asymmetric in raw units'),
    ('text', ['**2e**  λ_{sp} ~ U(1, λ_{max});  d_{sp} = 1 by default',
              '**2f** (reporting only)  raw centre = f_{k}^{−1}(c_{sp,k}): '
              'NaN beyond the spline; random x on flat stretches']),
]

STAGE3 = [
    ('head', '**3 · Communities**',
     '_sim_comms: every study-area cell × every species'),
    ('text', ['D^{2} = Σ_{k} ( (u_{k}(x, y) − c_{sp,k}) / [[s_{sp,k}]] )^{2}',
              'P = Pr(χ^{2}_{K} ≥ D^{2})    (K = 1: 2Φ(−|z|))',
              ('optional: P ≥ threshold → 1 (prob_pres_thresh_round_to_1)',
               dict(color=GREY, size=9)),
              'Z ~ Bernoulli(P)',
              'N = max(1, Poisson(P · λ_{sp})) if Z = 1; else 0']),
    ('img2', ('P_map', 'P, one species'), ('alpha_map', 'α (A1 settings)')),
    ('text', [('**Emergent, not set**', {}),
              'α(x, y); expected α = Σ_{sp} P',
              'range sizes; the species–area curve',
              'turnover along each axis (from the f_{k} together with the '
              'distribution of [[s]])']),
    ('text', [('**Environmental change**', {}),
              'update_env(new e): niches stay fixed; u, P, Z and N are '
              'recomputed; the mask must not change, and values must stay '
              'within the spline ranges']),
]

STAGE4 = [
    ('head', '**4 · Observations**', 'sim_obs (+ draw_survey_sites)'),
    ('img', 'survey_pts', 0.45, 'survey sites (uniform here)'),
    ('text', ['**sites**: cells drawn ∝ sampling weights, each survey placed '
              'uniformly within its cell; or every cell',
              '**perfect**: the true community (a census)',
              '**sample, effort f**: C_{sp} ~ Binomial(N_{sp}, f · d_{sp}) '
              '(binomial thinning; d = 1 unless by_detect_prob)',
              '**sample, effort None**: one record per survey, its species '
              'drawn ∝ N_{sp} · d_{sp} (presence-only)',
              '**abund × absen** → abundance–absence | abundance-only | '
              'presence–absence | presence-only',
              ('zeros mix true absences with present-but-missed species '
               '(compare against perfect)', dict(color=GREY, size=9))]),
]

STAGE5 = [
    ('head', '**5 · Analysis (GDM)**', 'run_GDM'),
    ('text', ['site × species table + environment raster → GDM (Python port; '
              'R gdm optional)',
              "knots 'input': f_{k}'s own knots and order (so the fit can "
              "match f exactly); 'default': 3 basis functions at quantiles"]),
    ('img', 'gdm_fit', 0.95, 'bold: input f_{k}; dotted: one census GDM '
                             '(share of summed height)'),
    ('text', ['outputs: fitted curves f̂_{k}; PCA of the transformed layers '
              '→ RGB map']),
    ('img', 'gdm_rgb', 0.45, 'GDM PCs 1–3 as RGB'),
    ('text', [('**In the paper**', {}),
              'compare f̂_{k} with f_{k} as shares of summed height over each '
              "layer's occupied range; RMSE per layer"]),
]


# --------
# build
# --------
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
slide = prs.slides.add_slide(prs.slide_layouts[6])

textbox(slide, 0.3, 0.25, 12.5,
        [('**lovebirds: one simulation, end to end** (draft from the current '
          'code, 2026-12-17)', dict(size=22))], size=22)
textbox(slide, 12.9, 0.3, 6.85,
        [('[[s]] = niche width, in spline units. It enters three times: '
          '**2a** drawn; **2d** scales the nudge; **3** sets tolerance '
          '(the denominator of D^{2}).', dict(size=11))], size=11)

cols = [(0.25, 3.0, INPUT_PANEL, INPUTS)]
x = 3.5
for items in (STAGE1, STAGE2, STAGE3, STAGE4, STAGE5):
    cols.append((x, 3.05, PANEL, items))
    x += 3.05 + 0.25
heights = []
for i, (x, w, fill, items) in enumerate(cols):
    panel(slide, x, w, fill)
    heights.append(build_column(slide, x, w, items))
    if i > 0:
        arrow(slide, x - 0.235)
prs.save(OUT)
print('saved', OUT)
print('column bottoms (in; panel bottom = %.2f):' % BOTTOM,
      [round(h, 2) for h in heights])
