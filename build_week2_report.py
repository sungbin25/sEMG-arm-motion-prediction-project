from pathlib import Path
import ast, json, csv, textwrap
from xml.sax.saxutils import escape
from PIL import Image as PILImage, ImageDraw, ImageFont
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Image, Table, TableStyle, Preformatted
import pypdfium2

ROOT = Path(__file__).parent
OUT = ROOT / 'output/pdf'
TMP = ROOT / 'tmp/pdfs'
OUT.mkdir(parents=True, exist_ok=True)
TMP.mkdir(parents=True, exist_ok=True)
pdfmetrics.registerFont(TTFont('Korean', 'C:/Windows/Fonts/malgun.ttf'))
pdfmetrics.registerFont(TTFont('KoreanBold', 'C:/Windows/Fonts/malgunbd.ttf'))
pdfmetrics.registerFont(TTFont('Code', 'C:/Windows/Fonts/consola.ttf'))
navy, teal = colors.HexColor('#16324f'), colors.HexColor('#087e8b')
styles = {
    'title': ParagraphStyle('title', fontName='KoreanBold', fontSize=25, leading=37, textColor=navy, spaceAfter=20),
    'h': ParagraphStyle('h', fontName='KoreanBold', fontSize=17, leading=25, textColor=teal, spaceAfter=14),
    'sub': ParagraphStyle('sub', fontName='KoreanBold', fontSize=11, leading=18, textColor=navy, spaceBefore=10, spaceAfter=6),
    'body': ParagraphStyle('body', fontName='Korean', fontSize=10, leading=17, wordWrap='CJK', spaceAfter=9),
    'small': ParagraphStyle('small', fontName='Korean', fontSize=8, leading=13, wordWrap='CJK', spaceAfter=6),
    'code': ParagraphStyle('code', fontName='Code', fontSize=7.3, leading=10.2, backColor=colors.HexColor('#f1f5f8'), borderPadding=8, spaceAfter=12),
}
story=[]
def p(text, kind='body'):
    story.append(Paragraph(escape(text).replace('\n','<br/>'), styles[kind]))
def heading(text): p(text,'h')
def page(): story.append(PageBreak())
def table(rows, widths=None):
    cells = [[Paragraph(escape(str(c)), styles['small']) for c in row] for row in rows]
    t=Table(cells, colWidths=widths, hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e4eef3')),
        ('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),7),
        ('BOTTOMPADDING',(0,0),(-1,-1),5),('LINEBELOW',(0,0),(-1,-1),.4,colors.HexColor('#d8e0e6'))]))
    story.append(t); story.append(Spacer(1,10))
src=(ROOT/'week2.py').read_text(encoding='utf-8')
tree=ast.parse(src)
def function(name):
    n=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
    return ast.get_source_segment(src,n)
def code(text): story.append(Preformatted(text, styles['code']))
s=json.loads((ROOT/'outputs/week2/summary.json').read_text(encoding='utf-8'))

# Render the captured real program output, without inventing a terminal session.
text=(TMP/'window_output.txt').read_text(encoding='utf-8')
font=ImageFont.truetype('C:/Windows/Fonts/consola.ttf',24)
lines=[]
for line in text.splitlines(): lines.extend(textwrap.wrap(line, width=82, subsequent_indent='  '))
img=PILImage.new('RGB',(1280,50+len(lines)*34),'#152536')
draw=ImageDraw.Draw(img)
for i,line in enumerate(lines): draw.text((24,22+i*34),line,font=font,fill='#dcecf5')
img.save(TMP/'window_output.png')

p('Step2 · 2주차 결과보고서','title')
p('sEMG 전처리와 25차원 특징 추출','h')
p('오성빈  |  2026-10-16','sub')
p('손동작 4종과 팔꿈치 각도 2종을 동시에 구분하기 위한 데이터 준비 단계이다. 1주차의 데이터 구조와 8클래스 설계를 이어받아, 실제 CSV에서 시행을 나누고 시간영역 특징을 추출한 뒤 표준화된 학습·테스트 데이터셋을 생성했다.')
table([['항목','실행 결과'],['원자료','8명 × 8조건 = 64개 연속 기록'],['시행','1,920개, 클래스당 240개'],['분석 구간','마커 기준 1.5~3.5초, 2,000표본 × 5채널'],['윈도우','200 ms / 100 ms 간격 / 시행당 19개'],['특징','RMS·MAV·WL·ZC·SSC × 5채널 = 25차원'],['학습 / 테스트','29,184 / 7,296개 윈도우'],['확인 결과','시행 ID 중복 0건, 표준화 검증 통과, 단위 테스트 5개 통과']],[110,397])
p('해석 범위','sub')
p('공개 신호에는 이미 필터가 적용되어 있다. 기본 데이터셋은 이를 그대로 사용하고, 추가 필터의 효과는 별도 실습으로 비교했다. 1.5~3.5초는 강의의 잠정 설정이며 마커와 실제 동작 시점의 정렬은 확인되지 않았다. 이번 보고서는 모델 학습이나 성능 비교 결과를 포함하지 않는다.')
p('수록 항목: ① 필터 검증  ② 윈도우 확인  ③ 특징 구현 코드\n④ 시행 우선 분할 코드  ⑤ 데이터셋 요약  ⑥ 설정 근거','small')
page()
heading('① 필터 검증 | 추가 필터 전후 비교')
p('원자료 설명에 따르면 60 Hz notch 및 20~450 Hz 4차 Butterworth가 이미 적용되어 있다. 아래의 “전”은 공개된 필터 처리 신호, “후”는 Q=30 notch와 대역통과 필터를 filtfilt로 한 번 더 적용한 결과다. 무필터 원신호와의 비교가 아니다. 학습 시행 a_30 extor#01을 예시로 사용했다.','small')
story.append(Image(str(ROOT/'outputs/week2/filter_and_segment.png'), width=410,height=410))
p('왼쪽: 공개 신호와 잠정 분석 구간(주황색). 오른쪽: 공개 신호(파랑)와 추가 필터 결과(주황)의 PSD. Welch 방법, fs=1,000 Hz, nperseg=1,000.','small')
rows=list(csv.DictReader((ROOT/'outputs/week2/filter_std.csv').open()))
table([['채널','추가 필터 전 표준편차','추가 필터 후 표준편차']]+[[r['channel'],f"{float(r['published_std']):.6f}",f"{float(r['additional_filter_std']):.6f}"] for r in rows],[100,203,204])
p('추가 필터는 스펙트럼과 진폭에 변화를 준다. 중복 필터링을 피하기 위해 최종 dataset.npz에는 already-filtered 모드를 사용했다. 이 비교만으로 분류 성능 개선을 주장할 수 없다.','small')
page()
heading('② 윈도우 확인 · ③ 특징 구현 코드')
p('실제 실행 출력','sub')
story.append(Image(str(TMP/'window_output.png'),width=507,height=img.height*507/1280))
p('실제 CSV를 다시 읽어 생성한 출력 문자열을 가독성을 위해 이미지로 표시했다. 2초 구간 → (19, 200, 5) 윈도우 → (19, 25) 특징 배열이 확인된다.','small')
p('td_features 함수 전체 (week2.py)','sub')
code(function('td_features'))
p('특징 순서는 RMS 5채널 → MAV 5채널 → WL 5채널 → ZC 5채널 → SSC 5채널이다. ZC는 부호 변화와 표본 차이 ≥ 0.01을 함께 요구한다. SSC는 강의 코드처럼 진폭 문턱값을 적용하지 않는다.','small')
p(f"전체 창·채널 평균 ZC: 문턱값 0일 때 {s['mean_zc_threshold_zero']:.4f}회, 0.01일 때 {s['mean_zc_threshold_001']:.4f}회. 이는 작은 교차의 제거 효과이며 모델 성능 비교 수치는 아니다.",'small')
page()
heading('④ 분할 코드 | 시행을 먼저 나누기')
p('CSV 한 개에는 시행 30개가 들어 있다. 파일명과 마커 순번으로 시행 ID를 만들고 클래스 비율을 유지하면서 80:20으로 먼저 분할한다. 동일 시행의 중첩 윈도우가 학습·테스트에 흩어지지 않게 하기 위한 처리다.')
code(function('split_trials'))
p('실제 처리 순서 중 핵심 부분','sub')
code('''trials, source_files = inventory(data_dir)
trials = split_trials(trials, seed)  # FIRST: split trial IDs

# Later, inside the loop over each trial:
segment = processed[segment_start:segment_start + 2000]
trial_windows = windows(segment)
for number, w in enumerate(trial_windows):
    features.append(td_features(w))
    # Save row.split together with every window.

# After collecting features, fit ONLY on training rows:
Xtr_raw, Xte_raw = X[train_mask], X[~train_mask]
scaler = StandardScaler().fit(Xtr_raw)
Xtr = scaler.transform(Xtr_raw)
Xte = scaler.transform(Xte_raw)''')
p('위 블록은 week2.py의 처리 순서를 발췌·축약하고 설명 주석을 덧붙인 것이다. 분할 함수는 원문 전체를 수록했다. seed=42, stratify=클래스, test_size=0.2를 사용했다.','small')
table([['검증 항목','결과'],['학습 / 테스트 시행','1,536 / 384'],['공유 시행 ID','0개'],['표준화 fit 대상','학습 특징만'],['최대 |학습 평균|',f"{s['max_abs_train_mean']:.3e}"],['최대 |학습 표준편차 - 1|',f"{s['max_abs_train_std_error']:.3e}"]],[220,287])
p('한계 및 다음 단계','sub')
p('같은 피험자·연속 기록의 서로 다른 시행은 양쪽에 포함된다. 따라서 새 피험자에 대한 일반화 평가가 아니다. 3주차 교차검증은 Xtr_raw와 groups_tr로 시행 그룹을 보존하고, 각 fold 안에서 스케일러를 학습해야 한다.','small')
page()
heading('⑤ 데이터셋 요약 | 샘플 수와 클래스 분포')
table([['구분','시행 수','윈도우 수','특징 차원'],['학습','1,536','29,184','25'],['테스트','384','7,296','25'],['전체','1,920','36,480','25']],[125,110,142,130])
p('클래스별 분포','sub')
table([['클래스','학습 시행','테스트 시행','학습 창','테스트 창']]+[[name,'192','48',str(v['train']),str(v['test'])] for name,v in s['class_distribution'].items()],[165,85,85,86,86])
p('30/60은 팔꿈치 각도(도), fist는 주먹 쥐기, open은 손 펴기, pronation은 회내, supination은 회외이다. 원자료 파일명 pro/extor를 각각 pronation/supination으로 대응시켰다.','small')
p('저장 결과','sub')
p('outputs/week2/dataset.npz에는 Xtr, ytr, Xte, yte를 저장했다. 추가로 표준화 전 특징(Xtr_raw, Xte_raw), 시행 그룹(groups_tr, groups_te), 피험자 ID, 클래스·특징 이름, 스케일러 평균·스케일·분산을 함께 저장했다.')
p('trials.csv와 windows.csv에는 시행과 창의 원본 파일 및 표본 위치가 기록된다. summary.json에는 입력 파일 SHA-256과 설정, environment.json에는 실제 실행 패키지 버전이 남는다. 노트북의 코드 셀 8개가 모두 오류 없이 실행되었다.')
p('독립 표본 수의 해석','sub')
p('중첩된 창은 서로 상관되어 있다. 36,480개 창을 36,480번의 독립 시행으로 해석하지 않는다. 모델 평가와 통계 검정에서는 시행·피험자 구조를 고려해야 한다.')
page()
heading('⑥ 설정 근거와 최종 정리')
p('윈도우 200 ms를 선택한 이유 (두 문장)','sub')
p('200 ms 창은 짧은 시간 구간의 근활성 특징을 계산하면서 동작의 시간 변화를 추적하기 위해 선택했다. 너무 짧은 창의 특징 불안정성과 너무 긴 창의 시간 정보 손실을 절충하는 강의 설정이며, 이번 실습에서 최적 길이를 비교 검증한 것은 아니다.')
p('오버랩 50%를 선택한 이유 (두 문장)','sub')
p('50% 중첩은 100 ms마다 특징을 생성하여 창 경계 부근의 변화가 누락되는 것을 줄이기 위해 선택했다. 인접 창 사이에 상관이 생기므로 시행을 먼저 분할하고 이후 교차검증에서도 같은 시행의 창을 하나의 그룹으로 유지해야 한다.')
p('최종 결과','sub')
p('64개 기록의 1,920개 시행에서 25차원 특징 데이터셋을 생성했다. 시행 ID 중복과 표준화 통계, 특징 수식·문턱값·창 경계·분할·필터 동작을 검증했으며 단위 테스트 5개가 통과했다. 3주차의 SVM·Random Forest·XGBoost 학습에 사용할 수 있는 데이터와 추적 정보를 준비했다.')
p('남은 확인 사항','sub')
p('마커와 실제 동작의 정렬, 원 논문의 정확한 2초 시작점, ZC·SSC 정의는 추가 확인이 필요하다. 분석 구간과 추가 필터 설정은 보고서에 명시한 실습 조건이며 논문의 모든 세부 설정을 재현했다고 주장하지 않는다.')
p('재현 방법','sub')
code('python -m pip install -r requirements.txt\npython -m unittest -v test_week2\npython week2.py')
p('원자료를 data/source/data에 준비한 뒤 프로젝트 폴더에서 실행한다. 실행 코드와 전체 결과는 로컬 week2_preprocessing.ipynb 및 README.md에 수록했다. 이 보고서 작성 시점에 GitHub에는 1주차 보고서와 요약을 업로드했다.','small')
p('근거 자료','sub')
p('1. 오성빈, Step2_1주차_결과보고서_오성빈.pdf (2026-10-12).\n2. 사용자 제공 Step2_2주차_강의와실습.pptx 및 제출 항목 스크린샷.\n3. TestUser-alt-dev/sEMG-Hand-Gesture-Elbow-Angle-Dataset, README 및 CSV.\n   사용 커밋: cb64ded658b83ae97e6388dd373efad0e97bc47c.\n4. 로컬 week2.py, 실행 노트북, outputs/week2의 생성 결과.','small')
p('데이터: https://github.com/TestUser-alt-dev/sEMG-Hand-Gesture-Elbow-Angle-Dataset\n프로젝트: https://github.com/sungbin25/sEMG-arm-motion-prediction-project','small')

def footer(c,doc):
    c.setStrokeColor(colors.HexColor('#d8e0e6')); c.line(44,39,551,39)
    c.setFont('Korean',8); c.setFillColor(navy)
    c.drawString(44,25,'Step2 | 2주차 결과보고서 | 오성빈')
    c.drawRightString(551,25,str(doc.page))
dest=OUT/'Step2_2주차_결과보고서_오성빈.pdf'
SimpleDocTemplate(str(dest),pagesize=(595.28,841.89),rightMargin=44,leftMargin=44,
                  topMargin=42,bottomMargin=52,title='Step2 2주차 결과보고서 - 오성빈',author='오성빈').build(story,onFirstPage=footer,onLaterPages=footer)
doc=pypdfium2.PdfDocument(str(dest))
for i in range(len(doc)):
    doc[i].render(scale=1.3).to_pil().save(TMP/f'page_{i+1}.png')
print('PDF pages:',len(doc))
print(dest)

