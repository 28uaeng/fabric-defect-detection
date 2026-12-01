#!/usr/bin/env python3
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
import os
prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
def sld():
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = RGBColor(0x1a, 0x1a, 0x2e)
    return s
def tb(s, text, left, top, w, h, size=18, bold=False, color=RGBColor(0xFF,0xFF,0xFF)):
    tx = s.shapes.add_textbox(Inches(left), Inches(top), Inches(w), Inches(h))
    tf = tx.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(size)
    p.font.bold = bold
    p.font.color.rgb = color
    return tf
def ap(tf, text, size=16, color=RGBColor(0xFF,0xFF,0xFF)):
    pa = tf.add_paragraph()
    pa.text = text
    pa.font.size = Pt(size)
    pa.font.color.rgb = color
    return pa
def tbl(s, data, left, top, w, h):
    t = s.shapes.add_table(len(data), len(data[0]), Inches(left), Inches(top), Inches(w), Inches(h)).table
    for r, row in enumerate(data):
        for c, val in enumerate(row):
            cell = t.cell(r, c)
            cell.text = str(val)
            for p in cell.text_frame.paragraphs:
                p.font.size = Pt(14)
                p.font.color.rgb = RGBColor(0x00,0xcc,0xff) if r == 0 else RGBColor(0xFF,0xFF,0xFF)
                if r == 0: p.font.bold = True
    return t
s = sld()
t = tb(s, 'Tianchi Fabric Defect Detection', 0.5, 2, 12, 1.5, size=40, bold=True, color=RGBColor(0x00,0xcc,0xff))
ap(t, 'Mid-Term Progress Report', 28, RGBColor(0xCC,0xCC,0xCC))
tb(s, 'Xian Polytechnic University', 0.5, 5, 12, 0.5, size=18, color=RGBColor(0x88,0x88,0x88))
sb = sld()
tb(sb, 'Dataset: Real Industrial Fabric Defect', 0.5, 0.3, 12, 0.8, size=32, bold=True, color=RGBColor(0x00,0xcc,0xff))
tbl(sb, [['','fabric-v8','Tianchi'],['Source','Roboflow','Real factory'],['Images','1,916','12,406'],['Classes','4','34'],['Normal imgs','386','3,663']], 1, 1.5, 11, 4)
sc = sld()
tb(sc, 'Experiment Results on Tianchi', 0.5, 0.3, 12, 0.8, size=32, bold=True, color=RGBColor(0x00,0xcc,0xff))
tbl(sc, [['Experiment','mAP50','mAP50-95'],['A1','0.343','0.174'],['A2','0.409','0.203'],['B2','0.390','0.186'],['B3','ready','-'],['B1','running','-']], 0.5, 1.5, 12, 4)
sd = sld()
tb(sd, 'Data Augmentation Impact', 0.5, 0.3, 12, 0.8, size=32, bold=True, color=RGBColor(0x00,0xcc,0xff))
tbl(sd, [['Metric','A1','A2','Change'],['mAP50','0.343','0.409','+19%'],['mAP50-95','0.174','0.203','+17%']], 1, 1.5, 10, 2.5)
se = sld()
tb(se, 'Dual-Branch Fusion', 0.5, 0.3, 12, 0.8, size=32, bold=True, color=RGBColor(0x00,0xcc,0xff))
tbl(se, [['Metric','A1','B2'],['mAP50','0.343','0.390'],['Precision','0.448','0.500']], 1, 1.5, 10, 2.5)
sf = sld()
tb(sf, 'Three-Tier Status', 0.5, 0.3, 12, 0.8, size=32, bold=True, color=RGBColor(0x00,0xcc,0xff))
tbl(sf, [['Tier','Method','Status'],['1','GAN','Running'],['2','Dual-Br.','Done 0.39'],['3','Contrast.','Done'],['1+2','GAN+Dual','Pending'],['2+3','Dual+Contr.','Pending'],['1+2+3','Full','Pending']], 1, 1.5, 10, 4)
sg = sld()
t = tb(sg, 'Summary', 0.5, 0.3, 12, 0.8, size=32, bold=True, color=RGBColor(0x00,0xcc,0xff))
items = ['Dataset: real Tianchi industrial (34 classes, 12K images)','A1: 0.343 | A2: 0.409 | B2: 0.390','B3 ready, B1 running, C1/C2/C3 pending']
t2 = tb(sg, items[0], 1, 1.8, 11, 0.5, size=18, color=RGBColor(0xDD,0xDD,0xDD))
for item in items[1:]:
    ap(t2, item, 18, RGBColor(0xDD,0xDD,0xDD))
out = 'fabric-defect-detection/outputs/figures/midterm_tianchi.pptx'
os.makedirs(os.path.dirname(out), exist_ok=True)
prs.save(out)
print('PPT: ' + out + ' (' + str(len(prs.slides)) + ' slides)')
