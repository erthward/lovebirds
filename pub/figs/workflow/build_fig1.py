"""Fig 1 workflow diagram, pared back (Claude, 2026-12-18, from my dictated
vision), as an editable .pptx. Images from make_fig1_images.py (img_v2/).
Markup in the content strings:
    _{...} subscript   ^{...} superscript   **...** bold   //...// italic
    ++...++ underline (subheaders)   !!...!! parameter symbol (bold, +SYM_UP pt)
"""
import math
import re
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN

HERE = Path(__file__).parent
IMG = HERE / 'img_v2'
OUT = HERE / 'fig1_workflow.pptx'

DARK = RGBColor(0x3A, 0x3A, 0x3A)
GREY = RGBColor(0x80, 0x80, 0x80)
PANEL = RGBColor(0xEE, 0xEE, 0xEE)
FONT = 'Arial'
BODY = 10
SYM_UP = 1          # parameter symbols this many pt larger than their text
EQ_FONT = 'Cambria' # equations under the plain-English steps
INDENT = 0.22       # equations' indent under their step (in)
MAP_IN, CANVAS_W = 1.3, 2.2   # Analysis-map canvas (must match make_fig1_images.py)
MAP_W = 1.35        # drawn width of every Analysis map (in)

W, H = 16.0, 9.0
TOP = 0.15          # boxes start here; column titles sit inside, at the top
TITLE_SIZE = 14
TITLE_H = 0.42      # room taken by a column title inside its box (in)
BOTTOM = H - 0.15
PAD = 0.14          # inner padding of a box


# --------
# markup -> runs
# --------
TOKEN = re.compile(r'(\*\*|//|\+\+|!!|_\{|\^\{|\})')


def parse(s):
    """markup string -> list of (text, dict(sub, sup, bold, ital, und, sym))
    runs"""
    runs, stack = [], []
    state = dict(sub=False, sup=False, bold=False, ital=False, und=False,
                 sym=False)
    for tok in TOKEN.split(s):
        if tok == '':
            continue
        if tok == '**':
            state['bold'] = not state['bold']
        elif tok == '++':
            state['und'] = not state['und']
        elif tok == '!!':
            state['sym'] = not state['sym']
        elif tok == '//':
            state['ital'] = not state['ital']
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
             align=PP_ALIGN.LEFT, space_after=2, font=FONT):
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.alignment = align
    p.space_after = Pt(space_after)
    for text, st in parse(s):
        r = p.add_run()
        r.text = text
        f = r.font
        f.name = font
        f.size = Pt(size + SYM_UP * st['sym'])
        f.italic = italic or st['ital']
        f.bold = st['bold'] or st['sym']
        f.underline = st['und']
        f.color.rgb = color
        if st['sub']:
            r.font._element.set('baseline', '-25000')
        elif st['sup']:
            r.font._element.set('baseline', '30000')
    return p


def est_height(paras, width, size):
    """rough text height (in): Arial averages ~0.5 em per character"""
    per_line = max(1, int(width / (0.5 * size / 72)))
    h = 0
    for s, kw in paras:
        sz = kw.get('size', size)
        n = max(1, math.ceil(len(plain(s)) / per_line))
        h += n * sz * 1.22 / 72 + 2 / 72
    return h + 0.03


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


def box(slide, x, w):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x),
                                 Inches(TOP), Inches(w), Inches(BOTTOM - TOP))
    shp.adjustments[0] = 0.02
    shp.fill.solid()
    shp.fill.fore_color.rgb = PANEL
    shp.line.fill.background()
    shp.shadow.inherit = False


def arrow(slide, x):
    shp = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x),
                                 Inches(TOP + PAD + 0.02), Inches(0.2),
                                 Inches(0.3))
    shp.fill.solid()
    shp.fill.fore_color.rgb = GREY
    shp.line.fill.background()


def defn(sym, desc):
    """a parameter's symbol (bold, slightly larger) defined in plain words"""
    return f'!!{sym}!!: {desc}'


def build_column(slide, x, w, items):
    """lay a column's items out top to bottom; returns the final y"""
    y = TOP + PAD + TITLE_H
    xi, wi = x + PAD, w - 2 * PAD
    for kind, *rest in items:
        if kind == 'sub':
            y += 0.04
            y += textbox(slide, xi, y, wi, [(rest[0], dict(size=11.5))],
                         size=11.5) + 0.02
        elif kind == 'text':
            paras = [(p, {}) if isinstance(p, str) else p for p in rest[0]]
            y += textbox(slide, xi, y, wi, paras) + 0.03
        elif kind == 'steps':
            # each step: a plain-English line, then its equation(s) indented
            # beneath it in the equation font
            for label, eqs in rest[0]:
                y += textbox(slide, xi, y, wi, [(label, {})])
                paras = [(e, dict(font=EQ_FONT)) if isinstance(e, str)
                         else (e[0], dict(font=EQ_FONT, **e[1])) for e in eqs]
                y += textbox(slide, xi + INDENT, y, wi - INDENT, paras) + 0.04
        elif kind == 'img':
            name, frac, caption = rest
            iw = wi * frac
            y += picture(slide, name, xi + (wi - iw) / 2, y, iw) + 0.02
            if caption:
                y += textbox(slide, xi, y, wi,
                             [(caption, dict(color=GREY, italic=True, size=8.5,
                                             align=PP_ALIGN.CENTER))], size=8.5)
            y += 0.05
        elif kind == 'map':
            # an Analysis map on the fixed canvas from make_fig1_images.py
            # (MAP_IN-inch map at the left, legend to its right): place it
            # so the MAP's centre sits on the column's centre line
            name, map_w, caption = rest
            iw = map_w * CANVAS_W / MAP_IN
            y += picture(slide, name, xi + wi / 2 - map_w / 2, y, iw) + 0.02
            if caption:
                y += textbox(slide, xi + wi / 2 - map_w / 2, y, map_w,
                             [(caption, dict(color=GREY, italic=True, size=8.5,
                                             align=PP_ALIGN.CENTER))], size=8.5)
            y += 0.05
        elif kind == 'imgrow':
            # images side by side, each (name, width fraction), one caption
            names, caption = rest
            gap = 0.04 * wi
            tot = sum(f for _, f in names) * wi + gap * (len(names) - 1)
            xx, hmax = xi + (wi - tot) / 2, 0
            for name, f in names:
                hmax = max(hmax, picture(slide, name, xx, y, f * wi))
                xx += f * wi + gap
            y += hmax + 0.02
            if caption:
                y += textbox(slide, xi, y, wi,
                             [(caption, dict(color=GREY, italic=True, size=8.5,
                                             align=PP_ALIGN.CENTER))], size=8.5)
            y += 0.05
        elif kind == 'gap':
            y += rest[0]
    return y


# --------
# content (equations: pub/model_equations.md)
# --------
# NOTE: cells indexed by their coordinates (x, y), so per-cell quantities are
#       written as functions, P_i(x, y), rather than with a cell subscript;
#       survey j sits at (x_j, y_j) (DETH, 2026-12-18)
XY = '(//x//, //y//)'
XYJ = '(//x_{j}//, //y_{j}//)'
PARAM = [
    ('sub', '++Landscape++'),
    ('text', [defn('e_{k}(x, y)', '//K// environmental raster layers')]),
    ('img', 'e_maps', 0.8, None),
    ('sub', '++Turnover++'),
    ('text', [defn('f_{k}(e_{k})', '//K// turnover functions')]),
    ('img', 'f_curves', 0.85, None),
    ('sub', '++Species++'),
    ('text', [defn('γ', 'number of species'),
              defn('σ̃_{k}, τ', 'median and log-SD of niche widths'),
              defn('σ_{min}', 'minimum niche width'),
              defn('w(x, y)', 'niche-center weights'),
              defn('P_{min}', "presence probability guaranteed at each "
                              "species' anchor"),
              defn('λ_{max}', 'maximum expected abundance'),
              defn('d_{i}', 'detection probabilities [optional]')]),
    ('sub', '++Observation++'),
    ('text', [defn('n', 'number of surveys'),
              defn('v(x, y)', 'geographic sampling-bias raster [optional]'),
              defn('ε', 'sampling effort (none: presence-only)'),
              'data type: abundance or presence, with or without absences']),
]

COMMUNITY = [
    ('sub', '++Species++ (//i// = 1, …, //γ//)'),
    ('steps', [
        ('Draw niche width',
         ['//σ_{ik}// ~ LogNormal(ln //σ̃_{k}//, //τ//^{2}),  '
          '//σ_{ik}// ≥ //σ_{min}//']),
        ('Draw niche center',
         ['//μ_{ik}// = //f_{k}//(//e_{k}//(//a_{i}//)) + //σ_{ik} z_{ik}//',
          (f'anchor //a_{{i}}// ∝ //w//{XY}; jitter //z_{{i}}// ~ '
           '//N//(0, //I//), kept if //P_{i}//(//a_{i}//) ≥ //P_{min}//',
           dict(color=GREY, size=8.5))])]),
    ('img', 'species_1d', 0.6, None),
    ('sub', f'++Communities++ (each cell {XY})'),
    ('steps', [
        ("Calculate standardized distance to species' niche center",
         [f'//D_{{i}}//{XY}^{{2}} = Σ_{{//k//}} ((//f_{{k}}//(//e_{{k}}//{XY})'
          ' − //μ_{ik}//) / //σ_{ik}//)^{2}']),
        ('Calculate probability of species presence',
         [f'//P_{{i}}//{XY} = exp(−//D_{{i}}//{XY}^{{2}} / 2)']),
        ('Draw species presence/absence',
         [f'//Z_{{i}}//{XY} ~ Bernoulli(//P_{{i}}//{XY})']),
        ('Draw species abundance',
         [f'//N_{{i}}//{XY} = //Z_{{i}}//{XY} max(1, Poisson(//P_{{i}}//{XY}'
          ' //λ_{i}//))'])]),
    ('img', 'comms_2d', 0.38, 'P at one site (★)'),
    ('sub', '++Environmental change++ [optional]'),
    ('text', ['//e_{k}// → //e′_{k}//: niches fixed; //P//, //Z//, //N// redrawn']),
]

OBSERVATION = [
    ('sub', '++Survey sites++'),
    ('img', 'survey_both', 0.92, None),
    ('sub', '++Sampling++ (each survey //j//)'),
    ('text', [f'census: //C_{{ij}}// = //N_{{i}}//{XYJ}',
              f'structured survey: //C_{{ij}}// ~ Binomial(//N_{{i}}//{XYJ}, '
              '//ε d_{i}//)',
              'presence-only: one record per survey, species drawn ∝ '
              f'//N_{{i}}//{XYJ} //d_{{i}}//']),
    ('sub', '++Data output++'),
    ('img', 'data_out', 0.85, None),
]

ANALYSIS = [
    ('sub', '++GDM++ (built in)'),
    ('img', 'gdm_fit', 0.85, 'solid: input f_{k}; dotted: fitted f̂_{k}'),
    ('map', 'gdm_rgb', MAP_W, 'PCA'),
    ('sub', '++SDMs++ (joint, integrated, etc.)'),
    ('map', 'sdm_map', MAP_W, None),
    ('sub', '++Bioregionalization++'),
    ('map', 'bioregions', MAP_W, None),
    ('sub', '++etc. …++'),
]

COLS = [('Parameterization', 3.55, PARAM),
        ('Community simulation', 4.75, COMMUNITY),
        ('Observation simulation', 3.3, OBSERVATION),
        ('Analysis', 3.3, ANALYSIS)]


# --------
# build
# --------
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
slide = prs.slides.add_slide(prs.slide_layouts[6])
GAP = 0.3
x = (W - sum(w for _, w, _ in COLS) - GAP * (len(COLS) - 1)) / 2
bottoms = []
for i, (title, w, items) in enumerate(COLS):
    # box first, then its title inside the top (drawn later = on top)
    box(slide, x, w)
    textbox(slide, x + PAD, TOP + PAD, w - 2 * PAD,
            [(f'**{title}**', dict(size=TITLE_SIZE))], size=TITLE_SIZE)
    bottoms.append(build_column(slide, x, w, items))
    if i > 0:
        arrow(slide, x - GAP / 2 - 0.1)
    x += w + GAP
prs.save(OUT)
print('saved', OUT)
print('column bottoms (in; box bottom = %.2f):' % BOTTOM,
      [round(b, 2) for b in bottoms])
