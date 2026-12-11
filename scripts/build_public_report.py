"""Render the editorial public report; no source media or scientific calculation."""
import argparse
from pathlib import Path
import matplotlib
from PIL import Image as PILImage
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from common import ROOT,read,output_dir

def build(dest):
    content=read('reports/report_content_public.json')
    fonts=Path(matplotlib.get_data_path())/'fonts/ttf'
    for name,file in [('Body','DejaVuSans.ttf'),('Body-Bold','DejaVuSans-Bold.ttf'),('Body-Italic','DejaVuSans-Oblique.ttf'),('Mono','DejaVuSansMono.ttf')]:
        pdfmetrics.registerFont(TTFont(name,str(fonts/file)))
    pdfmetrics.registerFontFamily('Body',normal='Body',bold='Body-Bold',italic='Body-Italic',boldItalic='Body-Bold')
    navy='#183447';teal='#007c83';muted='#586875'
    styles={
        'p':ParagraphStyle('body',fontName='Body',fontSize=9.5,leading=13.4,textColor=colors.HexColor(navy),spaceAfter=8),
        'lead':ParagraphStyle('lead',fontName='Body',fontSize=11,leading=15,textColor=colors.HexColor(teal),spaceAfter=13),
        'sub':ParagraphStyle('sub',fontName='Body-Bold',fontSize=10.2,leading=14,textColor=colors.HexColor(teal),spaceBefore=5,spaceAfter=5,keepWithNext=True),
        'title':ParagraphStyle('title',fontName='Body-Bold',fontSize=19,leading=23,textColor=colors.HexColor(navy),spaceAfter=15),
        'cell':ParagraphStyle('cell',fontName='Body',fontSize=8.4,leading=11.5,textColor=colors.HexColor(navy)),
        'smallcell':ParagraphStyle('smallcell',fontName='Body',fontSize=7.8,leading=10.6,textColor=colors.HexColor(navy)),
        'head':ParagraphStyle('head',fontName='Body-Bold',fontSize=8.2,leading=11,textColor=colors.white),
        'caption':ParagraphStyle('caption',fontName='Body',fontSize=8,leading=10.8,textColor=colors.HexColor(muted),spaceAfter=9)}
    def para(text,kind='p'):return Paragraph(str(text).replace('\n','<br/>'),styles[kind])
    story=[]
    for i,page in enumerate(content['pages']):
        if i:story.append(PageBreak())
        story.append(para(page['title'],'title'))
        for b in page['blocks']:
            typ=b['type']
            if typ in ['p','lead','sub']:story.append(para(b['text'],typ))
            elif typ=='box':
                t=Table([[para(b['text'])]],colWidths=[510])
                t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,-1),colors.HexColor('#eaf3f3')),('BOX',(0,0),(-1,-1),.7,colors.HexColor(teal)),('LEFTPADDING',(0,0),(-1,-1),12),('RIGHTPADDING',(0,0),(-1,-1),12),('TOPPADDING',(0,0),(-1,-1),10),('BOTTOMPADDING',(0,0),(-1,-1),5)]))
                story.extend([t,Spacer(1,12)])
            elif typ=='table':
                cs='smallcell' if b.get('small') else 'cell'
                rows=[[para(x,'head') for x in b['headers']]]+[[para(x,cs) for x in row] for row in b['rows']]
                pad=4 if b.get('compact') else 6
                t=Table(rows,colWidths=b['widths'],repeatRows=1,hAlign='LEFT')
                t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor(navy)),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#f0f5f6'),colors.white]),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),pad),('BOTTOMPADDING',(0,0),(-1,-1),pad),('LINEBELOW',(0,-1),(-1,-1),.4,colors.HexColor('#c6d4da'))]))
                story.extend([t,Spacer(1,10)])
            elif typ=='image':
                path=ROOT/b['path'];w,h=PILImage.open(path).size
                scale=min(b['width']/w,b['maxheight']/h)
                im=Image(str(path),width=w*scale,height=h*scale);im.hAlign='CENTER'
                story.extend([im,Spacer(1,5),para(b['caption'],'caption')])
            else:raise ValueError(typ)
    def footer(c,doc):
        c.saveState();c.setStrokeColor(colors.HexColor('#ccd8de'));c.line(45,40,567,40)
        c.setFont('Body',7);c.setFillColor(colors.HexColor(muted))
        c.drawString(45,28,'EVAN SU • CONDITIONAL RECONSTRUCTION • PUBLIC EDITION 1.0.0')
        c.drawRightString(567,28,str(doc.page));c.restoreState()
    class Report(SimpleDocTemplate):
        def afterFlowable(self,f):
            if isinstance(f,Paragraph) and f.style.name=='title':
                key=f'section_{self.page}';self.canv.bookmarkPage(key);self.canv.addOutlineEntry(f.getPlainText(),key,0,False)
    path=dest/'technical_report_public.pdf'
    doc=Report(str(path),pagesize=(612,792),rightMargin=51,leftMargin=51,topMargin=43,bottomMargin=54,title='Ty France roof reconstruction — Public edition 1.0.0',author='Evan Su',subject='Conditional nominal-geometry reconstruction; installed-geometry uncertainty excluded')
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    print('Built',path.relative_to(ROOT),'from',len(content['pages']),'planned pages.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',default='build/report');a=p.parse_args();build(output_dir(a.output))
