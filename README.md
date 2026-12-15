# PenGPT 한국어

[PenGPT](https://github.com/greydanus/pengpt)(Sam Greydanus, Apache 2.0)를 한국어 손글씨에 맞게 고친 파생 프로젝트입니다.
영어 손글씨 모델(6M 파라미터)을 한국어 획 데이터로 이어 학습했고, 모델은 브라우저에서 서버 없이 돌아갑니다(5.8 MB).
원래 PenGPT 설명은 [`PENGPT_README.md`](PENGPT_README.md)에 그대로 두었습니다.

웹 데모: https://sunlitkoreakorea.github.io/pengpt-korean/

![웹 기본 필체 ko_neat(ko18, 필자의 또렷한 글씨 쪽으로 1.5배, 정자체 35%)가 쓴 문장](static/ko_samples.png)

## 바꾼 것

- 어절 단위 데이터. [jbaudanza/korean-handwriting-strokes](https://huggingface.co/datasets/jbaudanza/korean-handwriting-strokes)
  (CC BY-SA 4.0, 한 사람이 쓴 6,448줄)의 줄을 획 사이 빈칸으로 잘라 어절로 만듭니다(`tools/korean.py convert`).
  두 번째 필체로 [rmpp-hwr-db](https://github.com/lorancecall/rmpp-hwr-db)(CC BY 4.0)의 한국어 777어절도 넣었습니다(`tools/korean.py rmpp`).
- 모델로 다시 자르기(`tools/realign.py`). 규칙으로 자르면 빈칸 위치가 애매한 줄 4분의 1을 버리게 됩니다. 가끔 쉼표나 '는' 같은 조각이
  옆 단어에 붙기도 합니다. 줄마다 자르는 후보를 여럿 만들어 학습된 모델이 가장 그럴듯하다고 보는 것을 고르게 했더니, 버리던 줄 1,423개를
  되살렸고 잘못 자른 31줄을 바로잡았습니다. 판독률을 재는 테스트 단어가 든 줄은 빼 두어서 평가가 섞이지 않습니다.
- OCR로 고른 데이터(`tools/neat.py`). 필자는 빨리 쓸 때 글자를 흘립니다. EasyOCR로 실제 단어 24,516개를 모두 읽혀서, 자모의 절반 넘게
  틀리게 읽히는 단어 6,725개를 빼고 학습했습니다(ko12). 필체는 그대로이고 글자가 덜 뭉개집니다.
- 정자체 섞기(`tools/pack.py --neat`). 필자는 ㅈ을 두 가지로 씁니다. 두 번째 획을 꺾이는 곳에서 오른쪽 아래로 긋는 ㅈ과, 오른쪽 위에
  가로 점을 찍는 ㅈ입니다. 모델은 뒤의 것을 골라서 '족'이 '곡', '조'가 '고'처럼 보였습니다. 데이터를 골라서는 고쳐지지 않았습니다.
  모델에는 필체마다 벡터가 하나씩 있습니다. `ko` 벡터에 합성 필체 12개의 평균 벡터를 60% 섞어 `ko_neat`라는 필체를 하나 더 만들었습니다.
  손떨림과 기울기는 필자 것이 남고, 자모의 짜임은 표준 필순 쪽으로 갑니다. 웹은 이 필체로 열리고, 원래 `ko`도 고를 수 있습니다.
  처음(ko12)에는 섞은 글씨가 정자체처럼 반듯했습니다. 합성 필체의 획이 곧고(획 양 끝 거리 ÷ 획 길이 0.69, 필자는 0.53) 글자를
  넓게 띄워 썼기(글자 폭이 높이의 0.99배, 필자는 0.75배) 때문입니다. 합성 필체를 필자에 맞게 고쳐 다시 학습한 것이 ko16입니다.
- 필자의 또렷한 글씨 쪽으로 옮기기(`tools/neat.py clear`, `tools/pack.py --toward`, ko18). 정자체를 많이 섞을수록 필자의 손맛이
  빠집니다. 그래서 OCR이 하나도 틀리지 않고 읽는 필자의 단어 4,782개에 `ko_clear`라는 필체 이름을 따로 붙여 학습했습니다. 모델은
  두 필체 벡터의 차이에 필자가 또박또박 쓸 때 달라지는 점을 담습니다. 웹의 `ko_neat`는 `ko`에서 `ko_clear` 쪽으로 그 거리의 1.5배를
  가고 정자체를 35%만 섞은 필체입니다. 다만 필자는 ㅗ, ㅜ 위의 ㅈ을 또렷하게 쓸 때도 ㄱ에 점을 찍은 모양으로 씁니다. 그래서 이런 ㅈ이
  든 단어는 `ko_clear`에서 빼고, 이 ㅈ으로 시작하는 단어 415개에서는 점 하나만 ㅈ의 오른쪽 다리(꺾인 획 가운데에서 오른쪽 아래로)로
  다시 그려 `ko_clear`에 넣었습니다. 나머지 획은 필자가 쓴 그대로입니다.
- 자모 단위 입력(`--jamo`). 원래 모델은 글자를 UTF-8 바이트로 받습니다. 데이터에 나오는 음절은 11,172개 중 1,534개라서
  바이트로 받으면 본 적 없는 음절(뷁, 읊, 쌍시옷 홀로 등)을 제대로 못 씁니다. 음절을 초성, 중성, 종성 토큰으로 풀어 주면 자모는 모두
  데이터에 있으므로 처음 보는 음절도 조합해서 씁니다. 학습(`pengpt.py`), numpy 추론(`inference/pen.py`), 웹(`web/index.html`)이
  같은 방식으로 토큰을 만듭니다.
- 필순을 따른 합성 필체(`tools/hangul_print.py`). 자모마다 표준 필순(가로획은 왼쪽에서 오른쪽, 세로획은 위에서 아래, ㅇ은 위에서
  시작해 왼쪽으로 돌림)대로 획을 정해 두고, 모음 모양에 따라 초성, 중성, 받침 자리를 나눠 11,172자를 모두 조합합니다. 필체 12개
  (`print0`~`print11`)가 저마다 기울기와 폭, 획이 휘는 정도, 초성과 받침 크기가 다르고, 일부는 ㄹ을 한 획으로, ㅁ을 두 획으로 쓰거나
  자모 안의 획을 이어 씁니다. 실제 데이터에 없던 조합(ㅣ 아래 ㄲ 받침 같은 것)을 모델이 보게 됩니다. `print` 필체를 고르면 획을
  또박또박 끊어서 씁니다. ko16부터는 사람 손처럼 씁니다(`--human 1`, 기본값). 가로획은 오른쪽으로 올라가며 위로 살짝 휘고, 세로획은
  활처럼 휘고, 모서리는 둥글고, 획을 이을 때는 가던 방향으로 이어 곡선으로 돌아 들어갑니다. 글자는 필자처럼 붙여 쓰고 크기와 높이가
  들쭉날쭉합니다. ㅗ, ㅜ 위의 쌍자음은 넓게 써서 ㅉ이 ㅆ처럼 찌그러지지 않게 했습니다. `--human 0`은 ko7~ko12가 배운 예전 필체를 그대로 만듭니다.
- 사람다운 배치. 실제 줄에서 잰 어절 간격 분포, 기준선 흔들림, 줄 기울기를 `data/korean_layout.json`에 담아 팩 파일에 넣고,
  numpy 추론과 웹이 그대로 씁니다. 간격은 글자 높이의 3분의 1(0.07)보다 좁히지 않아 단어끼리 붙어 보이지 않습니다.
- Windows에서 학습. flash attention이 없는 Windows용 torch에서 head 크기를 8의 배수로 맞춰 효율적인 커널을 쓰게 했고,
  데이터 로더는 fork 대신 spawn을 씁니다. 8 GB GPU에서는 `--no-graphs --gpu_memory 0.85`와
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`로 메모리가 넘치지 않게 합니다.
- 획을 곡선으로 되살리기(`strokes.soft`, `inference/pen.py`, `web/index.html`). 모델은 획을 격자 위 8방향 걸음으로 씁니다.
  원래 PenGPT는 이 걸음을 3점 이동평균으로 다듬은 뒤, 직선에서 반 칸 넘게 벗어나는 모서리만 남겨 둥글렸습니다. 학습할 때 한국어
  단어는 글자 높이가 격자 열두어 칸이 되게 줄어듭니다. 이 크기에서는 획이 반 칸도 휘지 않는 일이 많아서, 휜 획이 곧은 선과 둥근
  모서리로 바뀌었습니다. 필자의 실제 획을 토큰으로 바꿨다가 되살리면 획 직선도(양 끝 거리 ÷ 획 길이)가 0.483에서 0.554로, 4° 미만으로만
  꺾이는 곳이 42%에서 61%로 늘었습니다. 지금은 날카롭게 꺾이는 곳(획 끝이 되돌아오는 곳)에서만 획을 자르고, 나머지는 4분의 1칸마다
  점을 찍어 1.4칸 폭의 가우스 필터로 다듬습니다. ㅇ처럼 닫힌 획은 고리를 따라 다듬습니다. 같은 실험에서 직선도는 0.525, 곧은 곳은
  53%가 되었고, 되살린 획과 실제 획 사이의 평균 거리는 0.0050에서 0.0043으로 줄었습니다. 그릴 때도 점 사이를 직선 대신
  Catmull-Rom 곡선으로 잇습니다. 세 곳의 구현은 같은 결과를 내도록 맞췄습니다(42개 획에서 차이 10⁻¹⁵ 이하).
- 웹 데모. 손글씨 모델만 담은 번들을 지원합니다(그리기 쪽은 숨김). 기본 필체는 팩 파일에 적힌 `ko_neat`입니다. 기본 온도는 0.15입니다.

![모델로 다시 자르기: 왼쪽 규칙, 오른쪽 모델](static/ko_realign.png)

![규칙으로 만든 합성 필체, 획마다 다른 색](static/ko_rules.png)

![ko6와 ko9](static/ko_jamo.png)

![ko16의 print3 필체](static/ko_print.png)

![ko9, ko16의 정자체 60%, ko18의 `ko_neat`(지금 웹)](static/ko_neat.png)

## 결과

모든 모델을 같은 기준으로 쟀습니다. 테스트 단어 손실은 어느 모델도 학습에 쓰지 않은 실제 단어 1,000개의 획을 모델이 얼마나 그럴듯하게
보는지입니다(획 토큰 한 수당 nats, 낮을수록 좋음). 판독 오류는 EasyOCR 한국어 인식기로 읽혀서 잰 자모 단위 오류율입니다(온도 0.3,
top-k 3, `ko` 필체). 같은 사람이 실제로 쓴 글씨의 판독 오류는 37.3%입니다.

| 모델 | 바꾼 것 | 테스트 단어 손실 | 학습에 안 쓴 단어 400개 | 데이터에 없는 음절로 만든 단어 300개 |
|---|---|---|---|---|
| ko3 | 바이트 입력 | 0.5838 | 32.0% | 81.7% |
| ko6 | 자모 입력 | 0.5720 | 29.7% | 76.0% |
| ko7 | + 합성 필체 6개 | 0.5717 | 30.8% | 73.4% |
| ko9 | + 사람다운 합성 필체 12개, 모델로 다시 자른 데이터 | 0.5685 | 30.7% | 72.8% |

ko9는 온도를 낮출수록 더 잘 읽힙니다. 온도 0.15(웹 기본값)에서 29.7%와 71.9%, 온도 0에서 29.1%와 71.3%입니다.

아래는 웹 기본값인 온도 0.15(top-k 없음)로 다시 쟀습니다. 한 글자씩은 데이터에 가장 많이 나오는 음절 400개를 하나씩 두 번 썼습니다.
앞뒤 글자로 짐작할 수 없으니 글자 모양만 보게 됩니다. ㅈ은 그중 ㅈ으로 시작하는 36개입니다.

| 필체 | 테스트 단어 손실 | 단어 400개 | 한 글자씩 | ㅈ으로 시작하는 글자 | 데이터에 없는 음절 |
|---|---|---|---|---|---|
| ko9 `ko` | 0.5685 | 29.2% | 18.9% | 36% | 71.6% |
| ko12 `ko` (OCR로 고른 데이터) | 0.5723 | 26.5% | 18.7% | 39% | 72.8% |
| ko12, 정자체 50% | 0.5952 | 12.2% | 12.8% | 21% | 69.1% |
| ko12, 정자체 60% | 0.6479 | 9.5% | 11.5% | 19% | 69.8% |
| ko16 `ko` (사람다운 합성 필체) | 0.5720 | 28.7% | 19.1% | 35% | 73.6% |
| ko16, 정자체 60% | 0.6511 | 13.6% | 13.9% | 36% | 70.3% |
| ko18 `ko` (`ko_clear`를 따로 배운 모델) | 0.5721 | 28.5% | 18.9% | 39% | 74.6% |
| ko18, `ko_clear` 쪽 1.5배 | 0.5771 | 23.9% | 18.4% | 40% | 72.1% |
| ko18, `ko_clear` 쪽 1.5배와 정자체 35% (`ko_neat`, 웹 기본) | 0.5903 | 19.3% | 15.6% | 40% | 72.1% |

정자체를 섞으면 손실이 커집니다. 필자의 실제 획과 덜 닮게 쓴다는 뜻이고 읽기 쉬워진 만큼의 대가입니다. ko16에 정자체를 60% 섞은
글씨는 잘 읽혔지만 여전히 반듯했습니다(획 직선도 0.69, 필자의 글씨를 같은 방식으로 재면 0.55). ko18의 `ko_neat`는 직선도 0.62로
필자에 더 가깝고, 실제 테스트 단어로 잰 손실도 0.590으로 ko16(0.651)보다 필자의 손에 가깝습니다. 단어 판독 오류는 19.3%로
ko16(13.6%)보다 높지만 ko9(29.2%)보다는 훨씬 낮습니다. ㅈ 판독 오류는 OCR로 재면 40%입니다. 그래도 눈으로 보면 '족', '조', '좀'의
ㅈ에 오른쪽 다리가 생겼습니다(위 그림). OCR은 정자체로 또박또박 쓴 '족'도 '좀'으로 읽어서 이 칸은 잡음이 큽니다.

해 봤지만 효과가 없었던 것:

- 음절당 획 수 힌트(`--hint`, ko5). 필체가 한 사람이라 획 수가 거의 변하지 않아(음절당 3.6획 안팎) 힌트를 줘도 그대로였습니다.
- classifier-free guidance(`--label_drop 0.1`, ko8). guidance 1에서 29.3%이던 판독 오류가 1.5, 2, 3에서 34%, 36%, 47%로 늘었습니다.
- dropout 0.2(ko10). 합성 필체 쪽 손실은 줄었지만 `ko` 필체의 테스트 단어 손실은 0.5707로 ko9보다 나빴습니다.
- OCR이 잘 읽는 단어 두 배로 넣기(ko11). 단어 판독 오류 28.7%로 ko12(26.5%)만 못했고, ㅈ은 39%로 그대로였습니다.
- ㅈ을 다른 자음으로 읽힌 단어 빼기(ko13, `tools/neat.py keep --misread ㅈ`). ㅈ은 33%로 조금 나아졌지만 단어 판독 오류가 28.2%로
  ko12보다 나빴습니다. 단어 가운데 있는 ㅈ은 어느 획인지 가를 수 없어서 데이터로는 손이 닿지 않습니다.
- 두 번째 필자(`rm-990e`) 쪽으로 섞기. 획은 덜 곧아지지만 50%에서 단어 판독 오류 26.8%, ㅈ 31%로 거의 나아지지 않았습니다.
- 획을 부드럽게 그리기(Chaikin). 모델이 내는 점이 이미 촘촘해서 눈에 띄는 차이가 없었습니다.
- 휘기만 하고 글자를 띄워 쓰는 합성 필체(ko14). 60%에서 직선도 0.70으로 거의 그대로였고 여전히 정자체처럼 보였습니다.
- 글자를 붙여 쓰는 합성 필체(ko15). 사람 글씨처럼 보였지만 ㅉ이 ㅆ처럼 찌그러져 '쪽'이 '쏙'에 가까웠습니다. ko16에서 고쳤습니다.
- `ko_clear`만 따로 배우기(ko17, ㅈ을 고치지 않은 것). 필자처럼 보이고 판독 오류도 1.5배로 옮기면 22.3%까지 내려갔지만, '족'과 '조'의
  ㅈ이 다시 ㄱ처럼 보였습니다. 2배, 3배로 더 옮겨도 판독률은 그대로였습니다.

## 써 보기

```bash
cd web && python -m http.server        # localhost:8000
```

```bash
python inference/pen.py write "안녕하세요" --model hand_ko.npz --writer ko
```

## 내 글씨로 학습시키기

[녹화 페이지](https://sunlitkoreakorea.github.io/pengpt-korean/record.html)(`web/record.html`)에서 화면에 나온 줄을 펜으로 쓰면
획의 좌표, 시각, 필압이 줄마다 기록됩니다. 태블릿이나 폰을 가로로 두고 쓰는 것이 가장 좋습니다. 펜이 한 번 닿은 뒤로는 손바닥
터치를 무시합니다. 단어 사이를 띄우지 않으면 저장하기 전에 알려 줍니다. 기록은 브라우저(localStorage)에만 남고, "파일로 저장"을
눌러야 JSON 파일로 나옵니다. 줄 목록(`web/record_lines.json`, 400줄)은 데이터에 많이 나오는 음절이 앞쪽에 몰리도록 골랐습니다.
처음 50줄에 든 음절이 데이터에 나오는 음절의 75%를 차지합니다. README 그림에 쓰는 네 문장은 넣지 않아서, 학습한 모델이
본 적 없는 문장으로 비교할 수 있습니다.

```bash
python -m tools.mine convert --src pengpt-ko-lines-20261216-120.json --writer me   # data/me.hand.parquet
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python pengpt.py train $COMMON --steps 3000 --init out/ko18/last.pt \
  --dataset data/korean6.hand.parquet:1.378,data/korean6.fixj.hand.parquet:5,data/rmpp.hand.parquet:3,data/print.hand.parquet:0.4,data/me.hand.parquet:20 \
  --out_dir out/me
python -m tools.korean sample --checkpoint out/me/last.pt --writer me --text "주말에 좀 쉬자" --temperatures 0.15 --layout data/korean_layout.json
```

`convert`는 원래 데이터의 줄을 자를 때와 같은 방법(`tools/korean.py`의 `cut`, `frame`)으로 줄을 단어로 자릅니다. 원래 데이터에서
네 줄의 획을 녹화 페이지에 펜 입력으로 다시 넣고 저장한 파일을 바꿔 보니, 원래 데이터에서 자른 단어와 크기와 획 수가 같았습니다.
학습 단계 수와 `me`의 비중은 녹화한 양에 맞춰 정해야 합니다.

## 다시 만들기

```bash
python -m tools.korean convert                                   # data/raw_ko/recordings.parquet -> data/korean.hand.parquet
python -m tools.korean rmpp                                      # data/raw_rmpp (rmpp-hwr-db 클론) -> data/rmpp.hand.parquet
python -m tools.korean layout                                    # data/korean_layout.json
COMMON="--preset mix --no-graphs --gpu_memory 0.85 --max_seq_length 384 --max_text_length 64 --batch_size 128 --dropout 0.1 --jamo \
  --matrix_lr 0.02 --embedding_lr 0.03 --learning_rate 3e-3"
python pengpt.py train $COMMON --steps 5000 --init ckpt/hand.pt \
  --dataset data/korean.hand.parquet,data/rmpp.hand.parquet:3 --out_dir out/ko6                  # RTX 4060에서 약 13분
python -m tools.hangul_print --src data/korean.hand.parquet --random 30000 --human 0 --out data/print.hand.parquet
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python pengpt.py train $COMMON --steps 8000 --init out/ko6/last.pt --label_drop 0.1 \
  --dataset data/korean.hand.parquet,data/rmpp.hand.parquet:3,data/print.hand.parquet:0.4 --out_dir out/ko8
python -m tools.realign --checkpoint out/ko8/last.pt             # data/korean2.hand.parquet
python -m tools.hangul_print --random 30000 --human 0            # data/print.hand.parquet, korean2의 단어로
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python pengpt.py train $COMMON --steps 6000 --init out/ko6/last.pt \
  --dataset data/korean2.hand.parquet,data/rmpp.hand.parquet:3,data/print.hand.parquet:0.4 --out_dir out/ko9   # 약 21분
python -m tools.neat score                                       # data/korean2.ocr.json, EasyOCR로 약 7분
python -m tools.neat keep --max_error 0.5                        # data/korean3.hand.parquet, 17,791단어
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python pengpt.py train $COMMON --steps 6000 --init out/ko6/last.pt \
  --dataset data/korean3.hand.parquet:1.378,data/rmpp.hand.parquet:3,data/print.hand.parquet:0.4 --out_dir out/ko12  # ko 비중을 ko9와 같게
python -m tools.hangul_print --random 30000                      # 사람다운 합성 필체(--human 1)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python pengpt.py train $COMMON --steps 6000 --init out/ko6/last.pt \
  --dataset data/korean3.hand.parquet:1.378,data/rmpp.hand.parquet:3,data/print.hand.parquet:0.4 --out_dir out/ko16  # 약 18분
python -m tools.neat clear                                       # data/korean6.hand.parquet, data/korean6.fixj.hand.parquet
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python pengpt.py train $COMMON --steps 6000 --init out/ko6/last.pt \
  --dataset data/korean6.hand.parquet:1.378,data/korean6.fixj.hand.parquet:5,data/rmpp.hand.parquet:3,data/print.hand.parquet:0.4 \
  --out_dir out/ko18                                             # 약 16분
python -m tools.pack --checkpoint out/ko18/last.pt --out hand_ko.npz --bits 8 --layout data/korean_layout.json --writer ko \
  --toward ko_clear:1.5 --neat 0.35
python web/words.py bundle --hand hand_ko.npz --sketch "" --words "" --out web/pengpt.npz
python -m tools.korean legible --checkpoints out/ko18/last.pt --temperatures 0.3 --top_k 3             # 판독률
python -m tools.korean legible --unseen --checkpoints out/ko18/last.pt --temperatures 0.3 --top_k 3
python -m tools.korean legible --single --n 400 --checkpoints out/ko18/last.pt --temperatures 0.15     # 한 글자씩
python -m tools.korean sample --checkpoint out/ko9/last.pt,out/ko16/last.pt,out/ko18/last.pt --neat 0,0.6,0.35 --toward ,,ko_clear:1.5 --writer ko \
  --text "가족과 민족, 조선을 좋아하는 존재|주말에 좀 쉬자" --temperatures 0.15 --layout data/korean_layout.json --out static/ko_neat.png
```

`ckpt/hand.pt`는 원래 PenGPT 릴리스의 손글씨 체크포인트입니다. ko8은 다시 자르기에만 쓰므로 `--label_drop`은 결과에 상관없습니다.

## 한계

- 실제 한국어 필체는 사실상 한 사람(흘림이 섞인 반흘림체)입니다. 합성 필체는 규칙으로 만든 것이라 사람 손글씨보다 반듯합니다.
- `ko_neat`는 필자의 글씨보다 조금 또렷하지만 흘림은 남아 있어서, 문장에 따라 '에'가 '네'처럼 보이기도 합니다. 필자 그대로의 글씨는
  필체 목록의 `ko`, 필자가 또박또박 쓴 글씨는 `ko_clear`입니다.
- 영어 필체 1,192개도 그대로 들어 있지만, 이 필체들로 쓴 한국어는 모양이 덜 잡힙니다.
- EasyOCR은 실제 손글씨도 37%를 틀리게 읽을 만큼 엄격하지 않은 잣대라, 모델끼리의 1~2%p 차이는 잡음일 수 있습니다.

## 라이선스

코드는 원래 PenGPT와 같은 Apache 2.0입니다([`LICENSE`](LICENSE), 바꾼 내용은 [`NOTICE`](NOTICE)).
한국어 데이터에서 만든 `data/*.parquet`와 `web/pengpt.npz`, `hand_ko.npz` 가중치는 원 데이터의 조건을 따라 CC BY-SA 4.0입니다.
