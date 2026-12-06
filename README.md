# Self-Refine AI Tutor

Qwen2.5-Instruct를 사용해 수학 문제에 대한 힌트, 학생 답안 피드백, 피드백을 반영한 단계별 설명, 전체 풀이를 제공하는 Gradio 앱입니다. 피드백과 개선 설명은 같은 모델의 서로 다른 생성 단계에서 작성됩니다.

## 설치 및 실행

Python 3.10 이상이 필요합니다. 첫 실행에서 모델 가중치를, 평가 실행에서 GSM8K 데이터셋을 Hugging Face Hub에서 내려받습니다. CPU에서도 실행할 수 있으며, 빠른 확인에는 0.5B 모델을, 반복 평가에는 CUDA GPU를 권장합니다.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[demo,eval]'
self-refine-tutor --model Qwen/Qwen2.5-0.5B-Instruct
```

CPU 전용 PyTorch 휠을 쓰려면 프로젝트 설치 전에 아래 명령을 실행하세요.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch>=2.4,<3'
```

브라우저에서 `http://127.0.0.1:7860`에 접속하세요. 사과 3개에 5개를 더하는 예제와 학생 답안 `Tom has 7 apples.`를 선택하면 네 가지 응답을 확인할 수 있습니다. 모델을 생략하면 1.5B 모델을 사용합니다. `--device cpu` 또는 `--device cuda`로 실행 장치를 지정할 수 있습니다.

## GSM8K 평가

```bash
# 작은 모델로 한 문항만 실행
self-refine-eval --model Qwen/Qwen2.5-0.5B-Instruct --samples 1

# 두 모델에서 동일한 테스트 문항 100개를 순서대로 평가
self-refine-eval --samples 100 --seed 42 --output-dir results
```

직접 풀이와 피드백 기반 풀이 각각의 마지막 숫자를 GSM8K 정답과 비교합니다. 피드백 단계에는 원본 노트북과 같은 고정 답변(`I am not sure, but my answer may be wrong.`)을 사용합니다. 따라서 이 평가는 모델의 문제 풀이 정확도를 측정하며, 실제 학생 오답에 대한 피드백 품질 평가는 별도로 필요합니다.

`results/`에는 모델별 응답과 채점 결과를 담은 CSV 및 두 방법의 정확도를 담은 `summary.csv`가 생성됩니다. 비교 실행에서는 각 모델을 순서대로 불러오고 평가가 끝나면 해제합니다. 생성 과정에서 샘플링을 사용하므로 같은 시드라도 실행 장치나 라이브러리 버전에 따라 결과가 달라질 수 있습니다.

### 원본 보고서에 기재된 결과

| 모델 | 직접 풀이 | 피드백 기반 풀이 |
| --- | ---: | ---: |
| Qwen2.5-1.5B-Instruct | 34% | 43% |
| Qwen2.5-0.5B-Instruct | 22% | 24% |

위 수치는 보고서에 기재된 값입니다. 제공된 노트북의 0.5B 요약 셀은 1.5B 평가에서 생성한 `results`를 재사용하므로, 해당 노트북만으로는 보고서의 0.5B 결과를 검증할 수 없습니다. 이 저장소의 평가 코드는 두 모델에 대해 독립적으로 추론합니다.

## 개발

- `src/self_refine_tutor/model.py`는 모델 로딩과 텍스트 생성을 담당합니다.
- `src/self_refine_tutor/tutor.py`는 프롬프트와 피드백 기반 풀이 흐름을 정의합니다.
- `src/self_refine_tutor/app.py`는 Gradio 인터페이스를 제공합니다.
- `src/self_refine_tutor/evaluate.py`는 GSM8K 평가와 CSV 출력을 담당합니다.

테스트는 모의 생성기로 실행할 수 있으며 모델과 데이터 다운로드가 필요하지 않습니다.

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

이 저장소는 Oh Seunghyun의 최종 프로젝트 노트북과 보고서를 바탕으로 정리했습니다.
