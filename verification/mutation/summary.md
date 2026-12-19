16개 중 12개 검출(killed), 0개 오류, 4개 생존(전체 입력에서 동등성이 입증된 변이 0개)

# ULT-CNN Stage 3 RTL 변이 시험

원본 FPGA 릴리스의 RTL·테스트벤치·가중치·정수 참조 벡터를 복사해 Windows PC에서 Icarus Verilog 12.0으로 실행했다. 한 벡터의 두 프레임은 동일 입력을 리셋 없이 연속 전송한다. 26프레임은 서로 다른 입력 13종이다.

## 기준선과 비교기 음성 대조

원본 13종 × 2프레임 모두 통과했다. 프레임당 연산은 632,216사이클이었다. 4상태 엄격 비교(`!==`, 허용 오차 0)로 프레임당 24,503개 값을 대조한다.

| 경로 | 비교 항목과 원소 수 |
|---|---|
| 조향 | Conv1 768, Pool1 192, Conv2 384, Pool2 96, FC1 12, logits 6 |
| 문맥 | Conv1 12,288, Pool1 3,072, Conv2 6,144, Pool2 1,536, logit 1 |
| 출력 | 원시 클래스 1, 최종 클래스 1, 활성·유지 플래그 각 1 |

원본 RTL의 class_stop 입력을 사용했다. 저장된 참조 배열 13종(클래스 포함)의 첫 원소를 각각 +1 바꾼 시험과 legacy_conv1 참조를 한 원소 줄인 시험을 독립적으로 실시했다. 플래그 기대값은 문맥 logit에서 파생되며 별도 참조 파일이 없다.

| 음성 대조 | 위치 | 원본 비교기 판정 및 메시지 |
|---|---:|---|
| legacy_conv1 (+1) | 0 | FAIL · legacy conv1 0 got 1 expected 2 |
| legacy_pool1 (+1) | 0 | FAIL · legacy pool1 0 |
| legacy_conv2 (+1) | 0 | FAIL · legacy conv2 0 |
| legacy_pool2 (+1) | 0 | FAIL · legacy pool2 0 |
| legacy_fc1 (+1) | 0 | FAIL · legacy fc1 0 |
| legacy_logits (+1) | 0 | FAIL · legacy logits 0 |
| context_conv1 (+1) | 0 | FAIL · context conv1 0 got 5610 expected 5611 |
| context_pool1 (+1) | 0 | FAIL · context pool1 0 |
| context_conv2 (+1) | 0 | FAIL · context conv2 0 got 10764 expected 10765 |
| context_pool2 (+1) | 0 | FAIL · context pool2 0 |
| context_logit (+1) | 0 | FAIL · context logit got -48503 expected -48502 |
| raw_class (+1) | 0 | FAIL · raw class |
| class_result (+1) | 0 | FAIL · final class |
| legacy_conv1 (shorten_by_one) | 767 | FAIL · legacy conv1 767 got 0 expected x |

## 변이별 판정

기존 테스트벤치와 똑같은 검사에서 한 번이라도 예상값 불일치가 나면 검출로 판정했다. 최초 불일치는 manifest 순서와 0부터 시작하는 프레임·원소 번호로 기록했다. 기존 비교기는 첫 불일치에서 중단되므로, 중단된 입력은 동일 자극을 별도로 재생해 최종 클래스와 사이클 수를 측정했다. 보조 관측은 변이의 합격·실패 판정에 사용하지 않았다. 사이클 수는 입력 적재 뒤부터 result_valid까지다.

| ID | 범주 | 층 | 판정 | 처음 어긋난 벡터·프레임·층[원소] | 최종 클래스만 비교 시 검출(프레임) | 사이클 변화(프레임) |
|---|---|---|---|---|---:|---:|
| [M01](mutants/M01/change.diff) | 곱셈 | Conv1 | killed | class_stop · F0 · legacy conv1[0] | 0/26 | 0/26 |
| [M02](mutants/M02/change.diff) | 곱셈 | FC2 | killed | class_stop · F0 · legacy logits[0] | 0/26 | 0/26 |
| [M03](mutants/M03/change.diff) | 시프트 | Conv2 | killed | class_stop · F0 · legacy conv2[0] | 2/26 | 0/26 |
| [M04](mutants/M04/change.diff) | 시프트 | FC1 | killed | class_stop · F0 · legacy fc1[1] | 0/26 | 0/26 |
| [M05](mutants/M05/change.diff) | 반올림 | FC1 | killed | class_stop · F0 · legacy fc1[1] | 0/26 | 0/26 |
| [M06](mutants/M06/change.diff) | 바이어스 | 문맥 출력 | killed | class_stop · F0 · context logit[0] | 0/26 | 0/26 |
| [M07](mutants/M07/change.diff) | 바이어스 | FC1 | killed | class_stop · F0 · legacy fc1[1] | 0/26 | 0/26 |
| [M08](mutants/M08/change.diff) | ReLU | Conv2 | killed | class_stop · F0 · legacy conv2[64] | 4/26 | 0/26 |
| [M09](mutants/M09/change.diff) | 포화 | 16비트 활성값 | survived | — | 0/26 | 0/26 |
| [M10](mutants/M10/change.diff) | 주소 | Conv1 가중치 | killed | class_stop · F0 · legacy conv1[34] | 8/26 | 0/26 |
| [M11](mutants/M11/change.diff) | 풀링 | Pool1 | killed | class_stop · F0 · legacy pool1[9] | 8/26 | 0/26 |
| [M12](mutants/M12/change.diff) | 프레임 상태 | argmax | killed | class_left · F1 · raw class[0] | 8/26 | 13/26 |
| [M13](mutants/M13/change.diff) | 판정 | 문맥 유지 | survived | — | 0/26 | 0/26 |
| [M14](mutants/M14/change.diff) | 판정 | argmax 마지막 클래스 | survived | — | 0/26 | 0/26 |
| [M15](mutants/M15/change.diff) | 가중치 | FC2 가중치[0] | survived | — | 0/26 | 0/26 |
| [M16](mutants/M16/change.diff) | 가중치 | Conv1 가중치[0] | killed | class_stop · F0 · legacy conv1[103] | 0/26 | 0/26 |

## 생존 변이 분석

- **M09** 입력 미충족(b). 16비트 층 출력의 관측 최댓값은 28,478이다. 원본 값이 32,767이어야 상한 32,766과 구별된다. 포화 경계에 도달하는 입력 또는 산술 단위 경계 시험이 필요하다.
- **M13** 입력 미충족(b). 유지 임계값 4,500과 문맥 정수 점수가 정확히 같은 벡터가 0/13개였다. 4,500에서는 원본 유지 플래그가 1, 변이 플래그가 0이다. 플래그는 원래 테스트벤치의 검사 대상이다.
- **M14** 입력 미충족(b). 마지막 후보 logit[5]가 앞선 다섯 후보의 최댓값과 같은 벡터는 0/13개였다. 이 동점에서 우선순위가 바뀐다. 문맥 활성에 의한 최종 클래스 덮어쓰기와 별개로 원시 클래스도 검사한다.
- **M15** 입력 미충족(b). 바뀐 FC2 가중치[0]과 곱해지는 FC1 출력[0]이 0인 벡터는 13/13개였다. 해당 활성이 0이 아니며 가중치 차이가 재양자화 경계를 넘는 입력이 필요하다.

프레임 상태 오류 M12에서 3/13개 벡터는 원래 비교를 통과했는데도 사이클 수가 달라졌다. 기존 테스트벤치는 타임아웃을 검사하고 사이클을 출력하지만 632,216과의 일치 자체를 합격 조건으로 두지는 않는다. 사이클 변화는 이 보고서에서 별도로 집계했다.

## 논문에 사용할 수 있는 결과

동일한 13종 입력에 대해 최종 클래스만 비교하면 5/16개 변이를 검출했고, 층별 텐서와 출력까지 검사한 기존 Stage 3은 12/16개를 검출했다. 이 결과는 선정된 오류에 대한 기존 검증 절차의 검출력을 보여준다. 정수 참조와 RTL에 공통으로 존재하는 설계 오류, 미시험 입력에서의 동작, 실차 장면 분류 정확도는 이 시험으로 검증할 수 없다.

활성·유지 플래그 검사에는 한 가지 독립성 한계가 있다. RTL과 테스트벤치가 같은 quant_config.vh 임계값을 읽는다. 공통 설정 파일 자체의 수치가 잘못되면 두 플래그 비교가 함께 잘못될 수 있다. 최종 클래스의 기대값은 별도 저장 파일이지만, 임계값 변화가 해당 입력의 최종 클래스를 바꿀 때만 이 출력으로 검출된다. 이번 M13은 공통 설정값을 고정한 채 RTL의 비교 연산자만 바꾼 시험이다.

## 재실행과 근거

이 폴더에서 Windows Git Bash로 `bash run_all.sh`를 실행한다. Windows용 Icarus와 고정 참조 파일을 baseline에 포함했다. Python 3.9 이상(표준 라이브러리)을 사용한다. `--jobs 4`처럼 동시 실행 수를 지정할 수 있다. 기본 실행은 원본 기준선부터 새로 계산한다.

원본 검사 결과는 baseline/simulation_final, 음성 대조는 negative_controls, 변이별 diff·시뮬레이터 원문 로그는 mutants에 들어 있다. report.json은 모든 벡터의 판정·최종 클래스·사이클·최초 실패와 입력 파일 해시를 포함한다.
