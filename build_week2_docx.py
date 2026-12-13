from pathlib import Path
import re
import html
from docx import Document
from docx.shared import Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from reportlab.platypus import Paragraph, Table, Image, PageBreak, Preformatted

root = Path(__file__).parent
source = (root / 'build_week2_report.py').read_text(encoding='utf-8-sig')
ctx = {'__file__': str(root / 'build_week2_report.py')}
exec(compile(source.split('def footer(c,doc):')[0], 'report_content', 'exec'), ctx)
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Pt(595.28), Pt(841.89)
sec.top_margin, sec.bottom_margin = Pt(40), Pt(45)
sec.left_margin = sec.right_margin = Pt(44)
for name, size in [('Normal',10),('Title',25),('Heading 1',17),('Heading 2',11)]:
    st = doc.styles[name]
    st.font.name = 'Malgun Gothic'
    st.font.size = Pt(size)
    st.font.color.rgb = RGBColor(0,0,0)
    st.element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'Malgun Gothic')
    st.paragraph_format.space_after = Pt(7)
    st.paragraph_format.line_spacing = 1.15
doc.styles['Normal'].paragraph_format.widow_control = True
for item in ctx['story']:
    if isinstance(item, PageBreak):
        doc.add_page_break()
    elif isinstance(item, Paragraph):
        style = {'title':'Title','h':'Heading 1','sub':'Heading 2'}.get(item.style.name,'Normal')
        text = html.unescape(re.sub(r'<[^>]+>', '', re.sub(r'<br\s*/?>', '\n', item.text)))
        if style != 'Normal':
            text = re.sub(r'[^\w\s가-힣]', ' ', text)
            text = re.sub(r'\s+', ' ', text).strip()
        p = doc.add_paragraph(text,style)
        if item.style.name=='small':
            for r in p.runs: r.font.size=Pt(8)
        if style=='Title': p.paragraph_format.space_after=Pt(15)
    elif isinstance(item, Preformatted):
        p=doc.add_paragraph()
        p.paragraph_format.line_spacing=1
        p.paragraph_format.space_after=Pt(9)
        r=p.add_run('\n'.join(item.lines))
        r.font.name='Consolas'; r.font.size=Pt(7.5)
        p.paragraph_format.keep_together=True
    elif isinstance(item, Image):
        p=doc.add_paragraph()
        p.alignment=WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after=Pt(5)
        p.add_run().add_picture(str(item.filename),width=Pt(item.drawWidth),height=Pt(item.drawHeight))
    elif isinstance(item, Table):
        values=item._cellvalues
        t=doc.add_table(rows=len(values), cols=len(values[0]))
        t.autofit=False
        for j,w in enumerate(item._argW): t.columns[j].width=Pt(w)
        borders=OxmlElement('w:tblBorders')
        for edge in ['top','left','bottom','right','insideH','insideV']:
            e=OxmlElement('w:'+edge)
            for k,v in {'val':'single','sz':'4','color':'D9D9D9'}.items():e.set(qn('w:'+k),v)
            borders.append(e)
        t._tbl.tblPr.append(borders)
        for i,row in enumerate(values):
            if i==0:
                repeat=OxmlElement('w:tblHeader');t.rows[i]._tr.get_or_add_trPr().append(repeat)
            for j,value in enumerate(row):
                c=t.cell(i,j); c.width=Pt(item._argW[j]); c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
                c.text=value.getPlainText()
                p=c.paragraphs[0];p.paragraph_format.space_after=Pt(4);p.paragraph_format.space_before=Pt(4)
                p.paragraph_format.line_spacing=1.05
                for r in p.runs:r.font.size=Pt(8);r.bold=i==0
                if j>0 and len(values[0])>2:p.alignment=WD_ALIGN_PARAGRAPH.CENTER
                if i==0:
                    sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'E4EEF3');c._tc.get_or_add_tcPr().append(sh)
        p=doc.add_paragraph();p.paragraph_format.space_after=Pt(0);p.paragraph_format.space_before=Pt(0)
        p.add_run().font.size=Pt(2)
footer=sec.footer.paragraphs[0]
footer.alignment=WD_ALIGN_PARAGRAPH.RIGHT
r=footer.add_run('오성빈  |  ');r.font.size=Pt(8)
field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)
doc.core_properties.author='오성빈'
doc.core_properties.title='Step2 2주차 결과보고서'
out=root/'output/docx/Step2_2주차_결과보고서_오성빈.docx'
out.parent.mkdir(parents=True,exist_ok=True)
doc.save(out)
print(out)
