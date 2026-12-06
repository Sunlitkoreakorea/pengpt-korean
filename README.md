# PenGPT 한국어

[PenGPT](https://github.com/greydanus/pengpt)(Sam Greydanus, Apache 2.0)를 한국어 손글씨에 맞게 고친 파생 프로젝트입니다.
영어 손글씨 모델(6M 파라미터)을 한국어 획 데이터로 이어 학습했고, 모델은 브라우저에서 서버 없이 돌아갑니다(5.8 MB).
원래 PenGPT 설명은 [`PENGPT_README.md`](PENGPT_README.md)에 그대로 두었습니다.

웹 데모: https://sunlitkoreakorea.github.io/pengpt-korean/

![ko9가 쓴 문장](static/ko_samples.png)

## 바꾼 것

- 어절 단위 데이터. [jbaudanza/korean-handwriting-strokes](https://huggingface.co/datasets/jbaudanza/korean-handwriting-strokes)
  (CC BY-SA 4.0, 한 사람이 쓴 6,448줄)의 줄을 획 사이 빈칸으로 잘라 어절로 만듭니다(`tools/korean.py convert`).
  두 번째 필체로 [rmpp-hwr-db](https://github.com/lorancecall/rmpp-hwr-db)(CC BY 4.0)의 한국어 777어절도 넣었습니다(`tools/korean.py rmpp`).
- 모델로 다시 자르기(`tools/realign.py`). 규칙으로 자르면 빈칸 위치가 애매한 줄 4분의 1을 버리게 됩니다. 가끔 쉼표나 '는' 같은 조각이
  옆 단어에 붙기도 합니다. 줄마다 자르는 후보를 여럿 만들어 학습된 모델이 가장 그럴듯하다고 보는 것을 고르게 했더니, 버리던 줄 1,423개를
  되살렸고 잘못 자른 31줄을 바로잡았습니다. 판독률을 재는 테스트 단어가 든 줄은 빼 두어서 평가가 섞이지 않습니다.
- 자모 단위 입력(`--jamo`). 원래 모델은 글자를 UTF-8 바이트로 받습니다. 데이터에 나오는 음절은 11,172개 중 1,534개라서
  바이트로 받으면 본 적 없는 음절(뷁, 읊, 쌍시옷 홀로 등)을 제대로 못 씁니다. 음절을 초성, 중성, 종성 토큰으로 풀어 주면 자모는 모두
  데이터에 있으므로 처음 보는 음절도 조합해서 씁니다. 학습(`pengpt.py`), numpy 추론(`inference/pen.py`), 웹(`web/index.html`)이
  같은 방식으로 토큰을 만듭니다.
- 필순을 따른 합성 필체(`tools/hangul_print.py`). 자모마다 표준 필순(가로획은 왼쪽에서 오른쪽, 세로획은 위에서 아래, ㅇ은 위에서
  시작해 왼쪽으로 돌림)대로 획을 정해 두고, 모음 모양에 따라 초성, 중성, 받침 자리를 나눠 11,172자를 모두 조합합니다. 필체 12개
  (`print0`~`print11`)가 저마다 기울기와 폭, 획이 휘는 정도, 초성과 받침 크기가 다르고, 일부는 ㄹ을 한 획으로, ㅁ을 두 획으로 쓰거나
  자모 안의 획을 이어 씁니다. 실제 데이터에 없던 조합(ㅣ 아래 ㄲ 받침 같은 것)을 모델이 보게 됩니다. `print` 필체를 고르면 획을
  또박또박 끊어서 씁니다.
- 사람다운 배치. 실제 줄에서 잰 어절 간격 분포, 기준선 흔들림, 줄 기울기를 `data/korean_layout.json`에 담아 팩 파일에 넣고,
  numpy 추론과 웹이 그대로 씁니다. 간격은 글자 높이의 3분의 1(0.07)보다 좁히지 않아 단어끼리 붙어 보이지 않습니다.
- Windows에서 학습. flash attention이 없는 Windows용 torch에서 head 크기를 8의 배수로 맞춰 효율적인 커널을 쓰게 했고,
  데이터 로더는 fork 대신 spawn을 씁니다. 8 GB GPU에서는 `--no-graphs --gpu_memory 0.85`와
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`로 메모리가 넘치지 않게 합니다.
- 웹 데모. 손글씨 모델만 담은 번들을 지원합니다(그리기 쪽은 숨김). 기본 필체는 팩 파일에 적힌 `ko`입니다. 기본 온도는 0.15입니다.

![모델로 다시 자르기: 왼쪽 규칙, 오른쪽 모델](static/ko_realign.png)

![규칙으로 만든 합성 필체, 획마다 다른 색](static/ko_rules.png)

![ko6와 ko9](static/ko_jamo.png)

![ko9의 print3 필체](static/ko_print.png)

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

해 봤지만 효과가 없었던 것:

- 음절당 획 수 힌트(`--hint`, ko5). 필체가 한 사람이라 획 수가 거의 변하지 않아(음절당 3.6획 안팎) 힌트를 줘도 그대로였습니다.
- classifier-free guidance(`--label_drop 0.1`, ko8). guidance 1에서 29.3%이던 판독 오류가 1.5, 2, 3에서 34%, 36%, 47%로 늘었습니다.
- dropout 0.2(ko10). 합성 필체 쪽 손실은 줄었지만 `ko` 필체의 테스트 단어 손실은 0.5707로 ko9보다 나빴습니다.

## 써 보기

```bash
cd web && python -m http.server        # localhost:8000
```

```bash
python inference/pen.py write "안녕하세요" --model hand_ko.npz --writer ko
```

## 다시 만들기

```bash
python -m tools.korean convert                                   # data/raw_ko/recordings.parquet -> data/korean.hand.parquet
python -m tools.korean rmpp                                      # data/raw_rmpp (rmpp-hwr-db 클론) -> data/rmpp.hand.parquet
python -m tools.korean layout                                    # data/korean_layout.json
COMMON="--preset mix --no-graphs --gpu_memory 0.85 --max_seq_length 384 --max_text_length 64 --batch_size 128 --dropout 0.1 --jamo \
  --matrix_lr 0.02 --embedding_lr 0.03 --learning_rate 3e-3"
python pengpt.py train $COMMON --steps 5000 --init ckpt/hand.pt \
  --dataset data/korean.hand.parquet,data/rmpp.hand.parquet:3 --out_dir out/ko6                  # RTX 4060에서 약 13분
python -m tools.hangul_print --src data/korean.hand.parquet --random 30000 --out data/print.hand.parquet
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python pengpt.py train $COMMON --steps 8000 --init out/ko6/last.pt --label_drop 0.1 \
  --dataset data/korean.hand.parquet,data/rmpp.hand.parquet:3,data/print.hand.parquet:0.4 --out_dir out/ko8
python -m tools.realign --checkpoint out/ko8/last.pt             # data/korean2.hand.parquet
python -m tools.hangul_print --random 30000                      # data/print.hand.parquet, korean2의 단어로
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python pengpt.py train $COMMON --steps 6000 --init out/ko6/last.pt \
  --dataset data/korean2.hand.parquet,data/rmpp.hand.parquet:3,data/print.hand.parquet:0.4 --out_dir out/ko9   # 약 21분
python -m tools.pack --checkpoint out/ko9/last.pt --out hand_ko.npz --bits 8 --layout data/korean_layout.json --writer ko
python web/words.py bundle --hand hand_ko.npz --sketch "" --words "" --out web/pengpt.npz
python -m tools.korean legible --checkpoints out/ko9/last.pt --temperatures 0.3 --top_k 3              # 판독률
python -m tools.korean legible --unseen --checkpoints out/ko9/last.pt --temperatures 0.3 --top_k 3
```

`ckpt/hand.pt`는 원래 PenGPT 릴리스의 손글씨 체크포인트입니다. ko8은 다시 자르기에만 쓰므로 `--label_drop`은 결과에 상관없습니다.

## 한계

- 실제 한국어 필체는 사실상 한 사람(흘림이 섞인 반흘림체)입니다. 합성 필체는 규칙으로 만든 것이라 사람 손글씨보다 반듯합니다.
- 영어 필체 1,192개도 그대로 들어 있지만, 이 필체들로 쓴 한국어는 모양이 덜 잡힙니다.
- EasyOCR은 실제 손글씨도 37%를 틀리게 읽을 만큼 엄격하지 않은 잣대라, 모델끼리의 1~2%p 차이는 잡음일 수 있습니다.

## 라이선스

코드는 원래 PenGPT와 같은 Apache 2.0입니다([`LICENSE`](LICENSE), 바꾼 내용은 [`NOTICE`](NOTICE)).
한국어 데이터에서 만든 `data/*.parquet`와 `web/pengpt.npz`, `hand_ko.npz` 가중치는 원 데이터의 조건을 따라 CC BY-SA 4.0입니다.
