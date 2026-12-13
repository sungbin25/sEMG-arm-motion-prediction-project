from pathlib import Path
from copy import deepcopy
import json
from docx import Document
from docx.shared import Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

root=Path(__file__).parent
source=root/'output/docx/Step2_2주차_결과보고서_오성빈.docx'
doc=Document(source)
s=json.loads((root/'outputs/stability/summary.json').read_text())
def p(text,style=None):
    return doc.add_paragraph(text,style)
def title(text):
    doc.add_page_break();p(text,'Heading 1')
def image(name):
    x=doc.add_paragraph();x.alignment=WD_ALIGN_PARAGRAPH.CENTER
    x.add_run().add_picture(str(root/'outputs/stability'/name),width=Pt(495))
def table(rows,widths):
    t=doc.add_table(rows=len(rows),cols=len(rows[0]));t.autofit=False
    # Preserve the existing report's light-blue header and gray grid.
    old=t._tbl.tblPr
    t._tbl.replace(old,deepcopy(doc.tables[0]._tbl.tblPr))
    for j,w in enumerate(widths):t.columns[j].width=Pt(w)
    for i,row in enumerate(rows):
        for j,val in enumerate(row):
            c=t.cell(i,j);c.width=Pt(widths[j]);c.text=str(val)
            if i==0:
                sh=doc.tables[0].cell(0,0)._tc.get_or_add_tcPr().find('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}shd')
                if sh is not None:c._tc.get_or_add_tcPr().append(deepcopy(sh))
            for para in c.paragraphs:
                para.paragraph_format.space_before=Pt(4);para.paragraph_format.space_after=Pt(4)
                para.paragraph_format.line_spacing=1.05
                if j>0:para.alignment=WD_ALIGN_PARAGRAPH.CENTER
                for r in para.runs:r.font.size=Pt(8);r.bold=i==0
    p('')

# Add a concise signpost without altering earlier experimental results.
for para in doc.paragraphs:
    if para.text.startswith('손동작 4종과 팔꿈치'):
        para.add_run(' 추가 분석에서는 학습 시행만 사용해 분석 구간과 기록 시간에 따른 특징의 안정성을 점검했다. 구간 이동에 대한 민감도는 특징마다 달랐고, 기록 후반의 변화 방향도 기록별로 달랐다.')
        break
title('7 분석 구간과 기록 시간에 따른 특징의 안정성')
p('분석 목적과 범위','Heading 2')
p('기존 1.5~3.5초 분석 구간이 특징에 미치는 영향과 한 기록 안에서 반복 순서에 따라 특징이 달라지는지를 탐색했다. 기존 분할의 학습 시행 1,536개만 사용했으며 테스트 시행 384개는 이번 추가 분석에 사용하지 않았다. 공개 신호에 추가 필터를 적용하지 않았고 기본 dataset.npz와 분할 설정도 변경하지 않았다.')
p('분석 단위와 집계 방법','Heading 2')
p('8명 × 8조건의 64개 기록에서 각 시행의 2초 구간을 19개 창으로 나누고, 창별 25차원 특징의 산술평균을 시행 대표값으로 사용했다. 중첩 창을 독립 관측치로 세지 않았다. 기록마다 학습 시행 수가 다르므로 기록 안에서 먼저 요약하고 64개 기록에 동일한 가중치를 주었다. 같은 사람의 기록들은 독립적이지 않으므로 아래 결과는 기술통계이며 유의성 검정이나 모집단 추론 결과가 아니다.')
image('envelope.png')
p('그림 1 마커 이후 정규화 RMS 변화','Heading 2')
p('각 시행의 첫 4.9초를 100 ms 비중첩 구간 49개로 나누고 채널별 RMS를 계산했다. 각 값을 동일 시행·채널의 4.9초 전체 RMS로 나눈 뒤 채널 중앙값 → 기록 내 시행 중앙값 → 기록 간 중앙값 순서로 집계했다. 음영은 기록 간 25~75백분위 범위이며 신뢰구간이 아니다.')
p(f"중앙값 곡선의 최대값은 중심 시각 {s['envelope_peak_bin_center']:.2f}초인 구간에서 나타났다. 이는 현재 분석 구간의 앞부분에 상대적으로 높은 활성이 나타난다는 관찰이며, 실제 동작 시작 시점이나 최적 분석 구간을 확정하는 근거는 아니다. 정규화는 시간 양상을 비교하기 위한 것으로 절대 진폭의 사람 간 차이를 보여주지 않는다.")
title('8 분석 구간 이동에 대한 특징 민감도')
p('같은 학습 시행에서 0.5~2.5초, 1.0~3.0초, 기존 1.5~3.5초를 비교했다. 길이와 창 수를 같게 유지하여 구간 위치의 영향을 살폈다. 기준 구간과의 차이는 대칭 변화율의 절댓값으로 계산했다.')
p('절대 대칭 변화율 = 200 × |비교값 - 기준값| / (|비교값| + |기준값|). 두 값이 모두 0이면 0으로 정의했다. 단위는 %이고 범위는 0~200이며, 기준값을 분모로 쓰는 일반적인 증가율과 다르다.')
image('segment_sensitivity.png')
table([['특징','0.5~2.5초 비교','1.0~3.0초 비교']]+[[n]+[f"{v['median']:.2f} [{v['q25']:.2f}, {v['q75']:.2f}]" for start in (500,1000) for v in s['segment'] if v['start']==start and v['feature']==n] for n in ('RMS','MAV','WL','ZC','SSC')],[75,215,215])
p('표 1 값은 64개 기록의 중앙값 [25백분위, 75백분위]이다. 시행·채널별 변화율을 먼저 계산하고, 기록 내 시행 중앙값 → 5채널 중앙값으로 기록 대표값을 만들었다. 그림의 오차 막대는 기록 간 사분위 범위다.')
p('ZC의 변화 중앙값은 약 31~34%, RMS·MAV·WL은 약 24~27%인 반면 SSC는 약 5~6%였다. 이 집계에서 SSC는 구간 이동에 상대적으로 덜 민감했지만, 낮은 민감도가 높은 분류 성능을 뜻하지는 않는다. ZC의 0.01 문턱값은 구간별 진폭 변화와 함께 교차 수에 영향을 줄 수 있다.')
p('0.5초만 이동한 비교에서도 1초 이동보다 RMS 변화가 더 작지는 않았다. 따라서 구간 이동량과 특징 변화 크기를 단순 비례로 가정할 수 없다. 이번 탐색만으로 기본 구간을 교체하지 않고, 후속 학습 데이터 내부 검증에서 후보 구간의 성능과 안정성을 함께 평가할 필요가 있다.')
title('9 기록 초반과 후반의 특징 변화')
p('원래 시행 순번 1~10회를 초반, 11~20회를 중반, 21~30회를 후반으로 정의했다. 학습 데이터에 포함된 시행만 사용했으므로 실제 집계 수는 초반 509개, 중반 520개, 후반 507개였다. 기록별 포함 수는 초반·후반 각각 5~10개, 중반 4~10개이며, 아래 변화량은 후반과 초반의 비교다. 중반은 분할 현황만 제시하며 단조로운 추세를 검증하지 않았다.')
p('기존 1.5~3.5초의 시행 대표 특징을 기록·단계별로 중앙값 집계했다. 채널별 부호 있는 대칭 변화율 200 × (후반 - 초반) / (|후반| + |초반|)을 구한 다음 5채널 중앙값을 기록 대표 변화량으로 사용했다. 두 값이 모두 0인 경우는 0으로 처리했다.')
image('time_change.png')
table([['특징','중앙값 [25%, 75%]','증가 기록','감소 기록','변화 0']]+[[n,f"{v['median']:.2f} [{v['q25']:.2f}, {v['q75']:.2f}]",v['positive'],v['negative'],64-v['positive']-v['negative']] for n,v in s['time'].items()],[65,205,80,80,75])
p('표 2 변화율 단위는 %이며 각 행은 64개 기록을 요약한다. 그림의 상자는 사분위 범위, 가운데 선은 중앙값, 수염은 1.5 IQR 이내 값이고 바깥 점은 그 범위를 벗어난 기록이다. 이 점을 오류 데이터로 판정하거나 제거하지 않았다.')
p('RMS 변화의 중앙값은 -3.53%이고 64개 기록 중 43개에서 감소, 21개에서 증가했다. 사분위 범위는 -12.12~2.09%로 0을 포함하므로 모든 기록에 동일한 방향의 변화가 있다고 해석할 수 없다. 이 비교는 통계적 유의성 검정이 아니며 근피로의 증거로 단정하지 않는다.')
title('10 추가 분석의 결론과 다음 실험')
p('분석 구간을 고정하는 이유','Heading 2')
p('동일 시행이라도 구간 위치를 바꾸면 진폭 기반 특징과 ZC가 달라졌다. 결과를 비교할 때는 구간 시작점, 길이, 필터와 문턱값을 함께 기록해야 한다. 현재 구간을 최적이라고 주장하지 않고, 후보 선택은 학습 데이터 내부의 시행 그룹 교차검증에서 수행한 뒤 최종 테스트를 한 번 적용한다.')
p('기록 순서를 보존하는 평가','Heading 2')
p('초반과 후반의 변화 방향과 크기가 기록마다 달랐다. 기존 무작위 시행 분할만으로 시간에 따른 성능 유지 여부를 알 수 없으므로, 후속 실험에서는 기록 초반으로 학습하고 후반을 평가하는 시간 순서 분할을 별도 설정으로 비교할 수 있다. 이 경우 기존 80:20 결과와 학습·평가 범위가 달라지므로 직접 같은 조건의 성능으로 취급하지 않는다.')
p('해석상의 한계','Heading 2')
p('64개 기록은 8명의 반복 측정이며 독립적인 피험자 64명을 의미하지 않는다. 기록·채널 중앙값은 일부 채널과 특정 동작의 큰 변화를 가릴 수 있다. 이번 결과는 정해진 세 구간과 초반·후반 차이에 한정되며, 실제 동작 정렬이나 단조로운 시간 추세, 근피로·자세 변화·전극 상태 중 어떤 원인이 작용했는지를 구분하지 못한다.')
p('추가로 확인할 실험','Heading 2')
p('다음 단계에서는 피험자·클래스·채널별 결과를 분리해 변화가 집중되는 조건을 찾고, 구간별 분류 성능과 안정성을 함께 평가한다. ZC는 문턱값 변화에 대한 민감도도 확인한다. 새 피험자에 대한 적용이 목표라면 동일 피험자의 기록이 양쪽에 섞이지 않는 피험자 단위 평가를 별도로 설계한다.')
p('분석 재현과 산출물','Heading 2')
p('analyze_stability.py는 기존 trials.csv의 train 행만 선택한다. 실행 명령은 python analyze_stability.py이며 원본 데이터 위치와 환경은 기존 보고서의 재현 방법과 같다. outputs/stability에 시행별 특징, 구간별 요약, 기록별 시간 변화, 단계별 시행 수와 그림 3개를 저장했다. 기본 학습·테스트 데이터셋은 변경하지 않았다.')
p('추가 근거 자료는 outputs/stability/summary.json, segment_summary.csv, record_time_changes.csv, phase_counts.csv 및 trial_features.csv이다. 기존 보고서의 원자료 출처와 커밋을 동일하게 사용했다.')
out=root/'output/docx/Step2_2주차_결과보고서_안정성분석추가_오성빈.docx'
doc.save(out)
print(out)
