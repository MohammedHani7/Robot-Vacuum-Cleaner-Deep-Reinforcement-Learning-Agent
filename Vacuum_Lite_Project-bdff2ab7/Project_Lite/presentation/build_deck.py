"""Build the presentation for the light project.

The look, the geometry and the animation pattern are copied from the full project's
deck: dark #0E1320 background, Segoe UI, #1A2236 cards, #5AB8F0 accent, a medium fade
between slides, and entrance animations (fade + a small rise, 600 ms, 750 ms apart).
"""
import csv
import json
import pathlib
import re
import shutil
import zipfile

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "presentation" / "Light_Vacuum_DQN.pptx"

INK = RGBColor(0x0E, 0x13, 0x20)
CARD = RGBColor(0x1A, 0x22, 0x36)
TEXT = RGBColor(0xF2, 0xF5, 0xFA)
ACCENT = RGBColor(0x5A, 0xB8, 0xF0)
MUTED = RGBColor(0x93, 0xA0, 0xB8)
DEEP = RGBColor(0x05, 0x07, 0x0D)
BLUE = RGBColor(0x4C, 0x6F, 0xB3)
PURPLE = RGBColor(0x7C, 0x62, 0xC4)
GREEN = RGBColor(0x6E, 0xD6, 0x7A)

W, H = Inches(13.333), Inches(7.5)
ANIM = {}          # slide index -> [shape ids to animate]


def new_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = INK
    return slide


def text(slide, x, y, w, h, body, size=18, bold=False, colour=TEXT, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, font="Segoe UI", spacing=1.0):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = anchor
    frame.margin_left = frame.margin_right = 0
    frame.margin_top = frame.margin_bottom = 0
    lines = body if isinstance(body, list) else [body]
    for i, line in enumerate(lines):
        para = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        para.alignment = align
        para.line_spacing = spacing
        run = para.add_run()
        run.text = line
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = colour
        run.font.name = font
    return box


def card(slide, x, y, w, h, fill=CARD, radius=0.06):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y),
                                   Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.fill.background()
    shape.adjustments[0] = radius
    shape.shadow.inherit = False
    return shape


def rect(slide, x, y, w, h, fill, shape=MSO_SHAPE.RECTANGLE, radius=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.fill.background()
    s.shadow.inherit = False
    if radius is not None and shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    return s


def _no_border(chart):
    """Drop the light frame PowerPoint draws around a chart."""
    from lxml import etree
    from pptx.oxml.ns import qn
    space = chart._chartSpace
    sp = space.find(qn("c:spPr"))
    if sp is None:
        sp = etree.SubElement(space, qn("c:spPr"))
        space.find(qn("c:chart")).addnext(sp)
    ln = etree.SubElement(sp, qn("a:ln"))
    etree.SubElement(ln, qn("a:noFill"))


def _px(path):
    """Pixel size of a PNG or GIF, straight from the header."""
    raw = pathlib.Path(path).read_bytes()
    if raw[:4] == b"\x89PNG":
        import struct
        return struct.unpack(">II", raw[16:24])
    return int.from_bytes(raw[6:8], "little"), int.from_bytes(raw[8:10], "little")


def picture(slide, path, x, y, w, h):
    """Place an image inside the (x, y, w, h) box without stretching it."""
    iw, ih = _px(path)
    scale = min(w / iw, h / ih)
    dw, dh = iw * scale, ih * scale
    return slide.shapes.add_picture(str(path), Inches(x + (w - dw) / 2), Inches(y + (h - dh) / 2),
                                    Inches(dw), Inches(dh))


def head(slide, title, kicker=None):
    if kicker:
        text(slide, 0.6, 0.2, 8.0, 0.4, kicker, 13, True, ACCENT, anchor=MSO_ANCHOR.MIDDLE)
    text(slide, 0.6, 0.55, 12.1, 0.85, title, 36, True, TEXT)


def chip(slide, x, y, w, h, label, size=18):
    card(slide, x, y, w, h, radius=0.18)
    return text(slide, x, y, w, h, label, size, True, TEXT, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)


def table_rows():
    rows = list(csv.DictReader(open(ROOT / "results" / "table.csv", encoding="utf-8")))
    return {r["Agent"]: r for r in rows}


def build():
    rows = table_rows()
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H

    # ---------- 1 title ----------
    s = new_slide(prs)
    t1 = text(s, 0.7, 1.6, 6.2, 2.3, ["Vacuum", "Lite"], 66, True, TEXT)
    t2 = text(s, 0.75, 4.1, 6.0, 0.6, "learns to clean a 6x6 room with Deep Q-Learning",
              24, False, ACCENT)
    t3 = text(s, 0.75, 6.5, 6.0, 0.4, "Advanced Machine Learning project  -  light version",
              14, False, MUTED)
    p1 = picture(s, ROOT / "results" / "room.gif", 6.9, 0.85, 5.8, 5.8)
    ANIM[0] = [t1, t2, t3, p1]

    # ---------- 2 four goals ----------
    s = new_slide(prs)
    head(s, "One robot, four goals", "THE CHALLENGE")
    goals = [
        ("Clean", "every dirty spot", "dots"),
        ("Avoid", "furniture", "block"),
        ("Move less", "no wasted steps", "arrow"),
        ("Save", "battery", "battery"),
    ]
    words = []
    for i, (word, sub, icon) in enumerate(goals):
        x = 0.7 + i * 3.06
        card(s, x, 2.0, 2.75, 4.3)
        cx = x + 1.375
        if icon == "dots":
            for dx, dy in ((-.28, -.1), (.1, -.28), (.26, .12)):
                rect(s, cx + dx - .14, 2.45 + .75 + dy - .14, .28, .28, ACCENT, MSO_SHAPE.OVAL)
        elif icon == "block":
            rect(s, cx - .38, 3.02, .76, .76, ACCENT, MSO_SHAPE.ROUNDED_RECTANGLE, .12)
        elif icon == "arrow":
            rect(s, cx - .45, 3.28, .9, .24, ACCENT, MSO_SHAPE.RIGHT_ARROW)
        else:
            rect(s, cx - .42, 3.05, .84, .5, ACCENT, MSO_SHAPE.ROUNDED_RECTANGLE, .18)
            rect(s, cx - .12, 3.55, .24, .12, ACCENT)
        wshape = text(s, x, 4.3, 2.75, 0.7, word, 32, True, TEXT, PP_ALIGN.CENTER)
        sshape = text(s, x, 5.05, 2.75, 0.5, sub, 16, False, MUTED, PP_ALIGN.CENTER)
        words += [wshape, sshape]
    ANIM[1] = words

    # ---------- 3 meet the room ----------
    s = new_slide(prs)
    head(s, "Meet the room", "THE ENVIRONMENT")
    p = picture(s, ROOT / "results" / "frame.png", 4.07, 1.55, 5.2, 5.2)
    chips = []
    for x, y, label in ((1.0, 1.9, "Furniture"), (1.0, 3.57, "Dirt"), (1.0, 5.23, "Robot"),
                        (10.2, 1.9, "Battery"), (10.2, 4.4, "Steps")):
        chips.append(chip(s, x, y, 2.1, 0.55, label, 18))
    cap = text(s, 0.6, 6.85, 12.1, 0.45,
               "A 6x6 room: new furniture, new dirt, new start, every single episode",
               16, False, MUTED)
    ANIM[2] = [p] + chips + [cap]

    # ---------- 4 you are the user ----------
    s = new_slide(prs)
    t = text(s, 0.6, 2.0, 12.1, 1.3, "Now you are the user", 60, True, TEXT)
    for i, label in enumerate(["Open", "Play", "Look inside", "Save"]):
        x = 2.1 + i * 2.75
        rect(s, x, 4.2, 0.9, 0.9, ACCENT, MSO_SHAPE.OVAL)
        text(s, x, 4.2, 0.9, 0.9, str(i + 1), 26, True, INK, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
        text(s, x - 0.75, 5.25, 2.4, 0.5, label, 20, False, TEXT, PP_ALIGN.CENTER)
    ANIM[3] = [t]

    # ---------- 5 open it ----------
    s = new_slide(prs)
    head(s, "Open it", "YOU . 1 OF 4")
    card(s, 0.7, 2.6, 5.0, 2.2, DEEP, radius=0.08)
    text(s, 0.9, 2.7, 2.0, 0.4, ". . .", 14, False, MUTED)
    code = text(s, 0.9, 3.4, 4.8, 1.0, ["> python visualize.py", "      --gif demo.gif"],
                22, False, GREEN, font="Consolas")
    p = picture(s, ROOT / "results" / "frame.png", 6.7, 1.75, 6.0, 4.23)
    ANIM[4] = [code, p]

    # ---------- 6 press play ----------
    s = new_slide(prs)
    head(s, "Press play", "YOU . 2 OF 4")
    p = picture(s, ROOT / "results" / "frame.png", 0.7, 1.6, 7.95, 5.6)
    for i, label in enumerate(["Battery on screen", "Cleaning progress", "Every move shown",
                               "Saved as a GIF"]):
        chip(s, 9.2, 1.9 + i * 1.3, 3.5, 0.95, label, 20)
    ANIM[5] = [p]

    # ---------- 7 look inside ----------
    s = new_slide(prs)
    head(s, "Look inside", "YOU . 3 OF 4")
    p = picture(s, ROOT / "results" / "inside.png", 1.59, 1.65, 10.15, 5.0)
    ANIM[6] = [p]

    # ---------- 8 done ----------
    s = new_slide(prs)
    head(s, "Done in 14 steps", "YOU . 4 OF 4")
    p = picture(s, ROOT / "results" / "frame.png", 0.7, 1.6, 5.5, 5.5)
    stats = [("100%", "dirt cleaned"), ("14", "steps"), ("86%", "battery left")]
    for i, (big, label) in enumerate(stats):
        y = 1.7 + i * 1.75
        card(s, 6.9, y, 5.8, 1.55)
        text(s, 7.2, y, 2.7, 1.55, big, 60, True, TEXT, anchor=MSO_ANCHOR.MIDDLE)
        text(s, 10.0, y, 2.6, 1.55, label, 22, False, MUTED, anchor=MSO_ANCHOR.MIDDLE)
    ANIM[7] = [p]

    # ---------- 9 it learns by playing ----------
    s = new_slide(prs)
    head(s, "It learns by playing", "NO DATASET NEEDED")
    boxes = [("Robot", "picks an action", 1.0, 2.0), ("Room", "gives a reward", 9.0, 2.0),
             ("Network", "gets better", 1.0, 5.1), ("Memory", "stores experiences", 9.0, 5.1)]
    for word, sub, x, y in boxes:
        card(s, x, y, 3.3, 1.5)
        text(s, x, y + 0.15, 3.3, 0.7, word, 28, True, TEXT, PP_ALIGN.CENTER)
        text(s, x, y + 0.85, 3.3, 0.45, sub, 15, False, MUTED, PP_ALIGN.CENTER)
    for label, x, y, w in (("action", 5.4, 2.2, 2.5), ("experience", 10.85, 4.05, 1.9),
                           ("random batch", 5.4, 5.9, 2.5), ("better choices", 0.6, 4.05, 1.9)):
        text(s, x, y, w, 0.5, label, 16, False, MUTED, PP_ALIGN.CENTER)
    big = text(s, 4.4, 3.8, 4.5, 1.0, "x 200,000", 40, True, ACCENT, PP_ALIGN.CENTER)
    ANIM[8] = [big]

    # ---------- 10 points teach it ----------
    s = new_slide(prs)
    head(s, "Points teach it", "REWARDS")
    rewards = [("+1", "clean dirt", 66), ("+5", "finish the room", 66),
               ("-0.05", "go back again", 52), ("-0.2", "hit something", 52)]
    for i, (value, label, size) in enumerate(rewards):
        x = 0.7 + i * 3.06
        card(s, x, 2.3, 2.75, 3.4)
        text(s, x, 2.7, 2.75, 1.7, value, size, True, TEXT, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
        text(s, x, 4.6, 2.75, 0.6, label, 20, False, MUTED, PP_ALIGN.CENTER)
    cap = text(s, 0.7, 6.1, 12.0, 0.5,
               "Every step and every turn also cost a little energy: -0.01",
               18, False, MUTED)
    ANIM[9] = [cap]

    # ---------- 11 the brain ----------
    s = new_slide(prs)
    head(s, "The brain", "THE NETWORK")
    layers = [("3 maps", 0.8, 2.05, 1.25, 3.9, ACCENT), ("Conv 16", 2.9, 2.3, 1.25, 3.4, BLUE),
              ("Conv 32", 5.0, 2.6, 1.25, 2.8, BLUE), ("Dense 64", 7.1, 2.85, 1.25, 2.3, PURPLE),
              ("4 Q-values", 9.2, 3.0, 1.25, 2.0, GREEN)]
    bars = []
    for label, x, y, w, h, colour in layers:
        bars.append(card(s, x, y, w, h, colour, radius=0.12))
        bars.append(text(s, x - 0.35, 6.1, 1.95, 0.5, label, 17, True, TEXT, PP_ALIGN.CENTER))
    bars.append(text(s, 8.2, 1.55, 3.6, 0.5, "+ battery and heading", 16, False, MUTED))
    ANIM[10] = bars

    # ---------- 12 one upgrade ----------
    s = new_slide(prs)
    head(s, "One upgrade", "BEYOND PLAIN DQN")
    rows_spec = [
        ("Plain", "DQN", 2.1, ["One net", "picks and scores"], "Too", "optimistic"),
        ("Double", "DQN", 4.6, ["Online net", "picks the move"], "Target net", "scores it"),
    ]
    ids = []
    for name, sub, y, first, second_a, second_b in rows_spec:
        ids.append(text(s, 0.7, y, 2.6, 1.3, [name, sub], 26, True, TEXT))
        card(s, 3.5, y, 2.5, 1.3)
        text(s, 3.5, y, 2.5, 1.3, [first[0], first[1]], 18, False, TEXT,
             PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
        arrow = text(s, 6.0, y, 0.65, 1.3, "→", 26, True, ACCENT, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
        ids.append(arrow)
        card(s, 6.65, y, 2.5, 1.3)
        text(s, 6.65, y, 2.5, 1.3, [second_a, second_b], 18, False, TEXT,
             PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
        arrow2 = text(s, 9.15, y, 0.65, 1.3, "→", 26, True, ACCENT, PP_ALIGN.CENTER,
                      MSO_ANCHOR.MIDDLE)
        ids.append(arrow2)
        card(s, 9.8, y, 2.5, 1.3)
        text(s, 9.8, y, 2.5, 1.3, "Honest value" if name == "Double" else "Overestimates",
             18, False, TEXT, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
    ANIM[11] = ids

    # ---------- 13 training ----------
    s = new_slide(prs)
    head(s, "Training", "ON A LAPTOP CPU")
    cells = []
    for i, (big, label) in enumerate([("200K", "steps per model"), ("8", "rooms at once"),
                                      ("2", "models compared")]):
        x = 0.9 + i * 4.0
        card(s, x, 1.9, 3.5, 2.7)
        cells.append(text(s, x, 2.05, 3.5, 1.6, big, 80, True, TEXT, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE))
        cells.append(text(s, x, 3.7, 3.5, 0.6, label, 18, False, MUTED, PP_ALIGN.CENTER))
    for i, label in enumerate(["Run train.py", "Run evaluate.py", "Read table.csv"]):
        cells.append(chip(s, 0.9 + i * 4.0, 5.5, 3.5, 0.9, label, 20))
    ANIM[12] = cells

    # ---------- 14 who finishes faster ----------
    s = new_slide(prs)
    head(s, "Who finishes faster?", "STEPS PER ROOM  .  LOWER IS BETTER")
    order = ["DQN", "Double DQN", "Greedy (nearest dirt)", "Snake sweep", "Random"]
    data = CategoryChartData()
    data.categories = order
    data.add_series("steps", [float(rows[k]["Steps"]) for k in order])
    frame = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.7), Inches(1.7),
                               Inches(11.9), Inches(4.8), data)
    chart = frame.chart
    chart.has_legend = False
    chart.has_title = False
    plot = chart.plots[0]
    plot.gap_width = 60
    plot.has_data_labels = True
    labels = plot.data_labels
    labels.font.size = Pt(12)
    labels.font.color.rgb = TEXT
    labels.font.name = "Segoe UI"
    labels.number_format = "0.0"
    labels.number_format_is_linked = False
    series = plot.series[0]
    series.format.fill.solid()
    series.format.fill.fore_color.rgb = ACCENT
    chart.font.size = Pt(12)
    chart.font.color.rgb = MUTED
    chart.font.name = "Segoe UI"
    chart.chart_style = 10
    _no_border(chart)
    cap = text(s, 0.7, 6.7, 12.0, 0.45,
               "Random needs 84 steps, the trained net 20, greedy BFS 18",
               16, False, MUTED)
    ANIM[13] = [frame, cap]

    # ---------- 15 it works ----------
    s = new_slide(prs)
    head(s, "It works", "RESULTS ON 200 UNSEEN ROOMS")
    picks = [("DQN", "99.2%", "20.2 steps"), ("Double DQN", "98.2%", "22.0 steps"),
             ("Greedy BFS", "100.0%", "18.2 steps")]
    for i, (name, value, steps) in enumerate(picks):
        x = 0.7 + i * 4.06
        card(s, x, 1.8, 3.75, 4.0)
        text(s, x, 2.0, 3.75, 0.6, name, 20, True, TEXT)
        text(s, x, 2.8, 3.75, 1.5, value, 52, True, TEXT)
        text(s, x, 4.25, 3.75, 0.4, "dirt cleaned", 16, False, MUTED)
        text(s, x, 4.9, 3.75, 0.6, steps, 24, False, TEXT)
    cap = text(s, 0.7, 6.2, 12.0, 0.6,
               "The net lands next to greedy BFS, and greedy BFS is given the whole map",
               18, False, MUTED)
    ANIM[14] = [cap]

    # ---------- 16 it improves ----------
    s = new_slide(prs)
    head(s, "It improves", "RESULTS")
    p = picture(s, ROOT / "results" / "learning_curves.png", 0.6, 1.9, 12.1, 4.5)
    ANIM[15] = [p]

    # ---------- 17 where it drives ----------
    s = new_slide(prs)
    head(s, "Where it drives", "RESULTS")
    p = picture(s, ROOT / "results" / "heatmaps.png", 0.6, 1.7, 12.1, 4.8)
    ANIM[16] = [p]

    # ---------- 18 thank you ----------
    s = new_slide(prs)
    t1 = text(s, 0.7, 1.2, 6.0, 1.2, "Thank you", 60, True, TEXT)
    t2 = text(s, 0.75, 2.8, 6.0, 0.5, "What comes next", 18, True, TEXT)
    for i, label in enumerate(["Bigger rooms", "Camera input", "Return to the dock"]):
        card(s, 0.75, 3.45 + i * 0.95, 5.4, 0.75, radius=0.2)
        text(s, 1.0, 3.45 + i * 0.95, 5.0, 0.75, label, 19, False, TEXT,
             anchor=MSO_ANCHOR.MIDDLE)
    p = picture(s, ROOT / "results" / "room.gif", 6.9, 0.85, 5.8, 5.8)
    ANIM[17] = [t1, t2, p]

    prs.save(OUT)
    ids = {i: [sh.shape_id for sh in shapes] for i, shapes in ANIM.items()}
    (ROOT / "presentation" / "anim_ids.json").write_text(json.dumps(ids), encoding="utf-8")
    return ids


# ---------- animations ----------
def timing_xml(spids, start=150, gap=750, dur=600):
    parts = []
    counter = [3]

    def nxt():
        counter[0] += 1
        return counter[0]

    for i, spid in enumerate(spids):
        delay = start + i * gap
        a, g, b, c, d, e, f = nxt(), nxt(), nxt(), nxt(), nxt(), nxt(), nxt()
        parts.append(f'''<p:par><p:cTn id="{a}" fill="hold"><p:stCondLst><p:cond delay="indefinite"/><p:cond evt="onBegin" delay="{delay}"><p:tn val="2"/></p:cond></p:stCondLst><p:childTnLst><p:par><p:cTn id="{g}" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst><p:par><p:cTn id="{b}" presetID="42" presetClass="entr" presetSubtype="0" fill="hold" grpId="0" nodeType="afterEffect"><p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst><p:set><p:cBhvr><p:cTn id="{c}" dur="1" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst></p:cTn><p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl><p:attrNameLst><p:attrName>style.visibility</p:attrName></p:attrNameLst></p:cBhvr><p:to><p:strVal val="visible"/></p:to></p:set><p:animEffect transition="in" filter="fade"><p:cBhvr><p:cTn id="{d}" dur="{dur}"/><p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl></p:cBhvr></p:animEffect><p:anim calcmode="lin" valueType="num"><p:cBhvr additive="base"><p:cTn id="{e}" dur="{dur}" fill="hold"/><p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl><p:attrNameLst><p:attrName>ppt_x</p:attrName></p:attrNameLst></p:cBhvr><p:tavLst><p:tav tm="0"><p:val><p:strVal val="#ppt_x"/></p:val></p:tav><p:tav tm="100000"><p:val><p:strVal val="#ppt_x"/></p:val></p:tav></p:tavLst></p:anim><p:anim calcmode="lin" valueType="num"><p:cBhvr additive="base"><p:cTn id="{f}" dur="{dur}" fill="hold"/><p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl><p:attrNameLst><p:attrName>ppt_y</p:attrName></p:attrNameLst></p:cBhvr><p:tavLst><p:tav tm="0"><p:val><p:strVal val="#ppt_y+.08"/></p:val></p:tav><p:tav tm="100000"><p:val><p:strVal val="#ppt_y"/></p:val></p:tav></p:tavLst></p:anim></p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn></p:par>''')
    return ('<p:timing><p:tnLst><p:par><p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot">'
            '<p:childTnLst><p:seq concurrent="1" nextAc="seek"><p:cTn id="2" dur="indefinite" nodeType="mainSeq">'
            '<p:childTnLst>' + "".join(parts) + '</p:childTnLst></p:cTn>'
            '<p:prevCondLst><p:cond evt="onPrev" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:prevCondLst>'
            '<p:nextCondLst><p:cond evt="onNext" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:nextCondLst>'
            '</p:seq></p:childTnLst></p:cTn></p:par></p:tnLst></p:timing>')


def inject(ids):
    """Add the medium fade transition and the entrance animations to every slide."""
    tmp = OUT.with_suffix(".tmp")
    with zipfile.ZipFile(OUT) as src, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as dst:
        for item in src.infolist():
            data = src.read(item.filename)
            m = re.fullmatch(r"ppt/slides/slide(\d+)\.xml", item.filename)
            if m:
                index = int(m.group(1)) - 1
                xml = data.decode("utf-8")
                spids = ids.get(index, []) or ids.get(str(index), [])
                # the full project's deck pushes slides 4-8 in from the right; keep that
                trans = ('<p:transition spd="med"><p:push dir="l"/></p:transition>'
                         if 3 <= index <= 7 else
                         '<p:transition spd="med"><p:fade/></p:transition>')
                add = trans
                if spids:
                    gap = 750 if len(spids) <= 4 else (350 if len(spids) <= 6 else 250)
                    add += timing_xml(spids, gap=gap)
                xml = xml.replace("</p:sld>", add + "</p:sld>")
                data = xml.encode("utf-8")
            dst.writestr(item, data)
    shutil.move(tmp, OUT)


if __name__ == "__main__":
    ids = build()
    inject(ids)
    print("saved", OUT, "animated shapes:", sum(len(v) for v in ids.values()))
