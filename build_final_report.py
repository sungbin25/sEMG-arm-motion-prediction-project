"""Build an integrated report from saved, auditable experiment outputs."""
from pathlib import Path
import csv,json
ROOT=Path(__file__).parent
OUT=ROOT/'reports/final';OUT.mkdir(parents=True,exist_ok=True)
DATA=ROOT/'outputs/final'
def read(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
comp=read(DATA/'comparison.csv'); bias=read(DATA/'angle_bias.csv')
old=json.loads((ROOT/'outputs/week3/results.json').read_text())
blocks=[]
def text(t,kind='body'):blocks.append((kind,t))
def table(rows,widths):blocks.append(('table',(rows,widths)))
def picture(path,w,h):blocks.append(('image',(str(path),w,h)))
def page():blocks.append(('page',None))
def pct(v):return f'{float(v)*100:.2f}'
def row(p,u,m):return next(r for r in comp if r['protocol']==p and r['unit']==u and r['model']==m)
text('sEMG 모델 재현 및 성능 비교','title')
text('1주차부터 3주차까지의 통합 최종 보고서','h1')
text('오성빈  |  2026년 10월 21일','small')
text('8명의 공개 근전도 신호로 손동작과 팔꿈치 각도의 결합 8클래스를 예측했다. 데이터 이해, 특징 추출, 모델 비교를 수행한 뒤 피험자를 통째로 제외하는 LOSO 평가와 시행별 다수결을 추가했다. 핵심 발견은 같은 피험자의 다른 시행을 잘 분류하는 능력과 처음 보는 피험자를 분류하는 능력이 크게 다르다는 점이다.')
text('RF의 기존 창 정확도는 65.87%, 시행별 다수결은 96.09%였다. 그러나 동일한 테스트 시행을 평가한 LOSO에서는 각각 23.08%, 31.51%였다. 따라서 다수결의 높은 점수만으로 새로운 사용자에게도 높은 성능을 기대할 수 없다.')
text('1 코드 설명','h1')
text('데이터와 주차별 수행 내용','h2')
text('원자료는 sEMG Hand Gesture Elbow Angle Dataset이다. 8명 × 8조건의 64개 연속 기록이며, 기록마다 마커 30개를 확인하여 총 1,920시행을 구성했다. 1,000 Hz의 5채널은 ECR, ED, FDS, Biceps, Triceps이다. 8클래스는 센서 8개가 아니라 손동작 4종과 각도 2종의 조합이다.')
table([['주차','수행 내용'],['1주차','데이터 품질과 마커 확인, 신호 및 RMS 관찰, 클래스 설계'],['2주차','시행 분할, 200ms 창, 25개 특징, 구간과 기록 시간 안정성'],['3주차','SVM RF XGB 비교, 교차검증, 오류와 계산 비용'],['확장 분석','손동작과 각도 오류 분해, LOSO 24회 학습, 시행별 다수결']],[65,442])
text('클래스 순서는 30_fist, 30_open, 30_pronation, 30_supination, 60_fist, 60_open, 60_pronation, 60_supination이다. fist는 주먹 쥐기, open은 손 펴기, pronation은 회내, supination은 회외다. 파일명의 pro와 extor는 각각 회내와 회외로 해석했다.')
page()
text('1 코드 설명과 재현 절차','h1')
text('전처리와 특징','h2')
text('공개 신호는 이미 필터링되어 있어 기본 실험에서는 중복 필터를 적용하지 않았다. 마커 기준 1.5~3.5초를 잠정 분석 구간으로 정했다. 200ms 창과 50% 중첩으로 시행당 19창을 생성했다. 200ms는 신호 정보를 모으면서 판단 지연을 제한하기 위한 설정이며 최적값으로 검증된 것은 아니다. 50% 중첩은 100ms 간격으로 판단을 갱신하지만 창 사이 상관을 만든다.')
text('5채널마다 RMS, MAV, WL, ZC, SSC를 추출하여 25차원으로 구성했다. RMS는 제곱평균의 제곱근, MAV는 절대값 평균, WL은 연속 표본 차이의 절대값 합이다. ZC는 부호 변화와 차이 임계값 0.01을 함께 적용하고, SSC는 연속 기울기의 부호 변화를 센다. StandardScaler는 각 평가 분할의 학습 데이터만으로 적합했다.')
table([['파일','역할'],['week2.py','시행 추출과 분할, 창과 특징 생성, 표준화'],['analyze_stability.py','분석 구간과 기록 초반 후반의 특징 변화'],['week3.py','세 모델 학습, 교차검증, 평가와 혼동행렬'],['experiment_loso.py','7명 학습과 1명 평가를 8회 반복, 오류 분해'],['analyze_final.py','손동작 각도 행렬 시각화와 시행별 투표'],['verify_week3.py / verify_loso.py','분할과 예측 및 저장된 평가 결과 검증'],['build_final_report.py','저장된 결과로 통합 보고서 생성']],[165,342])
text('실행 방법','h2')
for s in ['git clone https://github.com/TestUser-alt-dev/sEMG-Hand-Gesture-Elbow-Angle-Dataset data/source','python -m pip install -r requirements-week3.txt','python week2.py','python analyze_stability.py','python week3.py','python experiment_loso.py','python analyze_final.py','python verify_week3.py  및  python verify_loso.py']:
    text(s,'small')
text('프로젝트 루트에서 순서대로 실행한다. 원자료는 data/source/data에 위치한다. 보고서 재생성은 requirements-report.txt 설치 후 python build_final_report.py로 수행한다. 실험 입력 해시와 설정은 outputs/week3/config.json, outputs/loso/protocol.json, outputs/final/protocol.json에 저장했다.','small')
page()
text('2 모델 성능 비교','h1')
text('기존 시행 분할 평가','h2')
text('시행 ID를 먼저 층화 80 대 20으로 분할했다. 학습은 1,536시행 29,184창, 테스트는 384시행 7,296창이다. 같은 시행의 창은 양쪽에 중복되지 않지만 같은 사람과 연속 기록의 다른 시행은 양쪽에 포함된다. 클래스별 테스트 창 수는 912개다.')
table([['모델','Accuracy','Precision','Recall','F1']]+[[r['model']]+[pct(r[k]) for k in ['accuracy','precision_macro','recall_macro','f1_macro']] for r in old['holdout']],[65,110,110,110,112])
text('단위는 %이며 Precision, Recall, F1은 macro 평균이다. RF가 가장 높고 SVM이 가장 낮았다. RF의 비선형 분할이 이번 특징과 설정에 잘 맞았을 가능성은 있지만, 설정 탐색이나 원인 분리 실험 없이 알고리즘 자체의 우월성으로 일반화하지 않는다.')
table([['모델','고정 설정','CV 정확도 평균 SD'],['SVM','RBF C=1 gamma=scale','46.86 ± 1.31'],['RF','100 trees seed=42','63.40 ± 1.04'],['XGB','400 trees depth=6 lr=0.05','61.97 ± 0.69']],[60,302,145])
text('XGB의 subsample과 colsample_bytree는 각각 0.9이다. 교차검증은 학습 시행에만 적용한 5 fold이며 표준화도 fold 안에서 수행했다. SD는 ddof=0이다. 같은 fold의 모델 점수에 대한 대응 t 검정과 Holm 보정에서 명목 차이는 검출되었지만, 학습 집합이 겹치는 5개 점수의 의존성 때문에 탐색적 참고값으로만 해석한다.')
text('추가 관점과 평가 설계','h2')
text('LOSO는 7명 31,920창으로 학습하고 제외한 1명 4,560창을 평가하는 과정을 8회 반복했다. 모든 모델은 기존 설정을 유지했고 새 인체 측정이나 하이퍼파라미터 탐색은 하지 않았다. 이전 테스트 데이터를 별도 프로토콜에 통합한 사후 탐색이므로 독립적인 최종 확인 실험은 아니다.')
text('다수결은 시행의 19개 결합 클래스 예측 중 최다 득표를 사용했다. 동률이면 미리 고정한 클래스 순서에서 앞선 클래스를 선택했다. 이는 과반수 득표를 요구하는 규칙이 아니다. 새 모델을 학습하지 않았으며 두 요소를 따로 투표하지도 않았다.')
page()
text('2 평가 대상과 판단 단위의 비교','h1')
labels={'baseline':'기존','loso_matched':'LOSO 동일 대상','loso_all':'LOSO 전체'}
table([['평가','단위 수','모델','Acc','P','R','F1']]+[[labels[p],('창 ' if u=='window' else '시행 ')+row(p,u,m)['n'],m]+[pct(row(p,u,m)[k]) for k in ['accuracy','precision_macro','recall_macro','f1_macro']] for p in labels for u in ['window','trial'] for m in ['SVM','RF','XGB']],[105,82,40,70,70,70,70])
text('모든 지표는 %이며 P R F1은 macro 평균이다. 동일 대상은 기존 테스트 384시행과 그 7,296창을 뜻한다. 전체는 1,920시행과 36,480창이다. 비교표의 창과 시행은 정답 단위가 다르므로 투표 후 증가를 동일 과제의 정확도 개선으로만 표현해서는 안 된다.','small')
text('RF는 동일 대상에서 기존 창 65.87% → LOSO 창 23.08%로 42.79pp 감소했다. 다수결은 기존 96.09%, LOSO 동일 대상 31.51%였다. 전체 LOSO 다수결도 28.96%에 머물렀다. 시행 내 흔들림을 모아 줄이는 것과 새 사람에게 일반화하는 것은 다른 문제다.')
text('학습량은 기존 29,184창과 LOSO 31,920창으로 다르다. 동일 테스트 비교는 평가 표본 차이를 통제하지만 학습량과 구성 차이는 남는다. 개인 생리 특성과 전극 위치 및 기록 조건도 분리되지 않아 성능 하락을 개인차의 순수 인과 효과로 볼 수 없다.','small')
text('다수결은 2초 구간 전체를 모으며 마커 기준 3.5초까지의 자료가 필요하다. 200ms 창의 단일 판단과 응답 시간이 다르다. 모델 추론 시간만으로 실시간성을 평가해서는 안 된다.','small')
for m in ['SVM','RF','XGB']:
    page(); e=old['errors'][m]
    text('3 혼동행렬 분석 '+m,'h1')
    picture(ROOT/f'outputs/week3/confusion_{m}.png',420,334)
    text('기존 테스트 7,296창의 8클래스 혼동행렬이다. 행은 실제, 열은 예측이며 각 실제 클래스는 912창이다.','small')
    text('가장 잘 분류된 클래스: '+', '.join(e['best_classes'])+'. 가장 낮은 재현율의 클래스: '+', '.join(e['worst_classes'])+'.')
    text('주요 오분류: '+'; '.join(f"{v['actual']} → {v['predicted']} {v['count']}건" for v in e['top_errors'][:3])+'.')
    r=row('baseline','window',m)
    text(f"손동작만 정답인 오류 {r['gesture_correct_angle_wrong']}건, 각도만 정답인 오류 {r['angle_correct_gesture_wrong']}건, 둘 다 오류 {r['both_wrong']}건이다. 손동작 정확도는 {pct(r['gesture_accuracy'])}%, 각도 정확도는 {pct(r['angle_accuracy'])}%다.")
    text('같은 동작의 각도 혼동과 다른 동작 사이 혼동이 함께 나타난다. 근활성의 유사성, 잠정 분석 구간과 개인별 분포 차이는 가능한 설명이지만 행렬만으로 생리적 원인을 확정할 수 없다. 5채널 입력으로 하나의 클래스를 예측하므로 센서 하나가 다른 답을 냈다는 의미도 아니다.')
page()
text('3 LOSO 손동작과 각도 오류','h1')
text('8클래스 예측을 손동작과 각도로 사후 분해했다. 별도의 동작 전용 또는 각도 전용 모델 결과가 아니다. 각 그림은 전체 LOSO 36,480창이며 숫자는 건수와 실제 클래스 기준 비율이다.','small')
for m in ['SVM','RF','XGB']:picture(DATA/f'semantic_{m}.png',480,197)
page()
text('3 각도 혼동의 해석','h1')
table([['모델','30도 예측 비중','30도 Recall','60도 Recall','30 → 60','60 → 30']]+[[r['model'],pct(r['predicted_30_share']),pct(r['recall_30']),pct(r['recall_60']),r['actual30_pred60'],r['actual60_pred30']] for r in bias],[47,105,90,90,88,87])
text('실제 각도는 각각 18,240창으로 균형이다. 60도 예측 비중은 SVM 55.33%, RF 56.04%, XGB 59.12%로 다소 높았다. 그러나 두 방향의 오분류가 모두 수천 건이므로 각도 약 50% 정확도의 원인은 한쪽 각도만 출력하는 단순 붕괴로 설명되지 않는다.')
text('RF의 정답 재현율은 30도 43.79%, 60도 55.88%다. 한편 실제 30도에서 30도를 예측한 비율은 43.79%, 실제 60도에서 30도를 예측한 비율은 44.12%로 거의 같다. 즉 실제 각도가 달라도 예측 분포가 매우 비슷하다.')
text('전체 LOSO의 손동작 정확도는 약 42%, 각도는 약 49~51%다. 균등 무작위 기준은 각각 25%, 50%로 다르므로 원시 정확도만 보고 각도가 더 쉽다고 해석할 수 없다. 현재 표현과 모델에서 새 피험자의 각도 정보가 잘 구분되지 않는다는 기술적 관찰이며 통계적 유의성 주장은 아니다.')
text('손동작 행렬에서도 오류는 균일하지 않았다. SVM은 회내를 회외로 2,520회 혼동했고, XGB도 같은 방향이 2,249회로 가장 컸다. RF에서는 회외를 손 펴기로 분류한 2,141회가 가장 큰 비대각 오류였다. 이는 모델별 오류 구조가 다르며 단순한 각도 보정만으로 전체 오류를 해결하기 어렵다는 점을 보여 준다.','small')
text('다수결의 동률과 불확실성','h2')
table([['모델','기존 384시행','LOSO 동일 384시행','LOSO 전체 1920시행']]+[[m]+[row(p,'trial',m)['ties'] for p in labels] for m in ['SVM','RF','XGB']],[65,130,156,156])
text('LOSO에서는 동률 시행이 더 많았다. 고정 순서 규칙은 재현성을 보장하지만 앞선 클래스에 유리할 수 있다. 다른 동률 규칙에 대한 민감도는 평가하지 않았다. 겹치는 창은 독립 투표가 아니며 지속적인 오분류는 집계 후에도 남는다.')
text('개인별 차이','h2')
text('전체 LOSO 창 정확도의 범위는 SVM 17.76~24.41%, RF 18.09~28.27%, XGB 17.85~27.54%였다. 세 모델 모두 b에서 낮고 f에서 높았다. 이는 이 자료에서 관찰된 결과이며 해당 사람의 일반적인 근전도 품질이나 생리 특성에 대한 평가가 아니다. 피험자는 8명뿐이고 학습 집합도 서로 겹친다.')
page()
text('4 최종 결과와 추가 발견','h1')
text('평가 조건에 따른 결론','h2')
text('기존 평가에서는 RF가 가장 높고 SVM이 가장 낮았다. 전체 LOSO 창에서는 XGB 21.63%, RF 21.59%로 차이가 약 0.04pp에 불과하여 확실한 우열로 보지 않는다. 전체 LOSO 시행 다수결에서는 RF 28.96%, XGB 26.82%, SVM 22.81%였다. 최종 모델 선택은 평가 대상과 판단 단위를 명시해야 한다.')
text('주요 오분류는 기존 RF의 60_open → 30_open, 30_fist → 60_fist, 60_pronation → 30_pronation이었다. 새 피험자 조건에서는 양쪽 각도 혼동과 손동작 혼동이 동시에 증가했다. 다수결이 기존 평가에서 높은 점수를 만들어도 새 피험자 문제를 해결하지는 못했다.')
text('2주차의 안정성 관찰과 연결','h2')
text('학습 시행만으로 분석 구간을 바꾸었을 때 RMS, MAV, WL, ZC의 대칭 변화율 중앙값은 약 24~34%였고 SSC는 약 5~6%로 덜 민감했다. 기록 후반과 초반의 RMS 부호 있는 대칭 변화율 중앙값은 −3.53%였지만 감소 43기록과 증가 21기록이 함께 존재했다. 안정적인 특징이 분류에 가장 유용하다는 뜻이나 근피로가 확인되었다는 뜻은 아니다.')
text('이 관찰과 LOSO 결과는 분석 구간과 기록 조건을 명시해야 한다는 공통 시사점을 준다. 다만 이번 실험은 구간을 고정했으므로 구간 민감도가 일반화 저하를 일으켰다는 인과 연결은 검증되지 않았다.')
text('학습 과정에서 얻은 점','h2')
text('점수 하나보다 무엇을 정답으로 보고 누구를 대상으로 평가했는지가 결과 해석에 중요하다는 점을 확인했다. 신호를 센서 채널, 결합 클래스, 시행, 피험자로 나누어 이해하고 각 수준의 정보를 혼동하지 않는 것이 재현의 핵심이다. 기존 자료만으로도 오류를 분해하고 평가 단위를 바꾸면 처음의 모델 순위에서 보이지 않던 한계를 발견할 수 있었다.')
text('한계와 다음 검증','h2')
text('마커와 실제 동작 시작의 정렬, 전극 부착과 생리 차이의 분리는 미확인이다. 중첩 창과 8명 자료의 의존성 때문에 표본 수를 독립적인 관측 수로 해석하지 않는다. 향후에는 학습자 내부에서만 정규화 및 특징 선택을 결정하고, 피험자 단위 외부 평가를 유지한 채 효과를 확인할 수 있다. 이번 보고서는 해당 개선 실험을 수행했다고 주장하지 않는다.')
text('근거 자료','h2')
text('reports/week1 및 reports/week2의 제출 PDF, reports/week3의 실험 보고서, outputs/week3의 예측과 지표, outputs/loso의 24개 fold 결과, outputs/final의 투표 예측과 비교표에 근거했다. 원자료 저장소: https://github.com/TestUser-alt-dev/sEMG-Hand-Gesture-Elbow-Angle-Dataset . 프로젝트: https://github.com/sungbin25/sEMG-arm-motion-prediction-project .','small')

# Reuse the established report renderer without executing its week3 content.
source=(ROOT/'build_week3_report.py').read_text(encoding='utf-8')
imports=source.split('ROOT=')[0]
exec(imports)
renderer=source.split('# Native editable Word paragraphs and tables; figures remain images.')[1]
renderer=renderer.replace('Step2_week3_report_OhSeongbin','Step2_final_report_OhSeongbin').replace('Step2 3주차 결과보고서','sEMG 통합 최종 보고서').replace('Step2 3주차 |','sEMG 통합 결과 |').replace('tmp/week3_report_qa','tmp/final_report_qa')
renderer=renderer.replace('Pt(595.28)','Pt(612)').replace('Pt(841.89)','Pt(792)').replace('595.28,841.89','612,792')
renderer=renderer.replace("('Normal',9.5)","('Normal',11)").replace("('body',9.5,15,8)","('body',11,16,8)")
renderer=renderer.replace('font.size=Pt(8)','font.size=Pt(9)').replace("('small',8,12,6)","('small',9,13,6)")
exec(renderer)
md=['# sEMG 통합 최종 보고서','', '[편집용 Word](Step2_final_report_OhSeongbin.docx)','', '[PDF](Step2_final_report_OhSeongbin.pdf)','']
for kind,v in blocks:
    if kind=='page':continue
    if kind=='table':
        rs=v[0];md+=['|'+'|'.join(map(str,rs[0]))+'|','|'+'|'.join(['---']*len(rs[0]))+'|']+['|'+'|'.join(map(str,r))+'|' for r in rs[1:]]+['']
    elif kind=='image':md+=['![결과 그림](../../'+Path(v[0]).relative_to(ROOT).as_posix()+')','']
    else:md+=[('## ' if kind in ['h1','title'] else '### ' if kind=='h2' else '')+v,'']
(OUT/'README.md').write_text('\n'.join(md),encoding='utf-8')
