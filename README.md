# PenGPT 한국어

[PenGPT](https://github.com/greydanus/pengpt)(Sam Greydanus, Apache 2.0)를 한국어 손글씨에 맞게 고친 파생 프로젝트입니다.
영어 손글씨 모델(6M 파라미터)을 한국어 획 데이터로 이어 학습했고, 모델은 브라우저에서 서버 없이 돌아갑니다(5.8 MB).
원래 PenGPT 설명은 [`PENGPT_README.md`](PENGPT_README.md)에 그대로 두었습니다.

웹 데모: https://sunlitkoreakorea.github.io/pengpt-korean/

![ko7이 쓴 문장](static/ko_samples.png)

## 바꾼 것

- 어절 단위 데이터. [jbaudanza/korean-handwriting-strokes](https://huggingface.co/datasets/jbaudanza/korean-handwriting-strokes)
  (CC BY-SA 4.0, 한 사람이 쓴 6,448줄)의 줄을 획 사이 빈칸으로 잘라 어절 21,134개로 만들었습니다(`tools/korean.py convert`).
  빈칸이 어절 안 간격과 뚜렷이 구분되지 않는 줄은 버립니다. 두 번째 필체로
  [rmpp-hwr-db](https://github.com/lorancecall/rmpp-hwr-db)(CC BY 4.0)의 한국어 777어절도 넣었습니다(`tools/korean.py rmpp`).
- 자모 단위 입력(`--jamo`). 원래 모델은 글자를 UTF-8 바이트로 받습니다. 데이터에 나오는 음절은 11,172개 중 1,534개라서
  바이트로 받으면 본 적 없는 음절(뷁, 읊, 쌍시옷 홀로 등)을 제대로 못 씁니다. 음절을 초성, 중성, 종성 토큰으로 풀어 주면 자모는 모두
  데이터에 있으므로 처음 보는 음절도 조합해서 씁니다. 학습(`pengpt.py`), numpy 추론(`inference/pen.py`), 웹(`web/index.html`)이
  같은 방식으로 토큰을 만듭니다.
- 필순을 따른 합성 정자체(`tools/hangul_print.py`). 자모마다 표준 필순(가로획은 왼쪽에서 오른쪽, 세로획은 위에서 아래, ㅇ은 위에서
  시작해 왼쪽으로 돌림)대로 획을 정해 두고, 모음 모양에 따라 초성, 중성, 받침 자리를 나눠 11,172자를 모두 조합합니다. 기울기와 폭이
  조금씩 다른 필체 6개(`print0`~`print5`)로 데이터의 어절과 무작위 음절 어절 31,510개를 써서 실제 필체와 함께 학습합니다.
  실제 데이터에 없던 조합(ㅣ 아래 ㄲ 받침 같은 것)을 모델이 보게 됩니다. `print` 필체를 고르면 획을 또박또박 끊어서 씁니다.
- 사람다운 배치. 실제 줄에서 잰 어절 간격 분포, 기준선 흔들림, 줄 기울기를 `data/korean_layout.json`에 담아 팩 파일에 넣고,
  numpy 추론과 웹이 그대로 씁니다.
- Windows에서 학습. flash attention이 없는 Windows용 torch에서 head 크기를 8의 배수로 맞춰 효율적인 커널을 쓰게 했고,
  데이터 로더는 fork 대신 spawn을 씁니다. 8 GB GPU에서는 `--no-graphs --gpu_memory 0.8`로 메모리가 넘치지 않게 합니다.
- 웹 데모. 손글씨 모델만 담은 번들을 지원합니다(그리기 쪽은 숨김). 기본 필체는 팩 파일에 적힌 `ko`입니다.

![규칙으로 만든 합성 정자체, 획마다 다른 색](static/ko_rules.png)

![ko6(실제 필체만)와 ko7(합성 정자체를 섞음)](static/ko_jamo.png)

![ko7의 print0 필체](static/ko_print.png)

## 결과

EasyOCR 한국어 인식기로 읽혀서 자모 단위 오류율을 쟀습니다(낮을수록 잘 읽힘). 기준은 같은 사람이 실제로 쓴 글씨입니다.

| | 학습에 안 쓴 단어 400개 | 데이터에 없는 음절로 만든 단어 300개 |
|---|---|---|
| 실제 손글씨 | 37.3% | |
| ko3 (바이트 입력), 온도 0.3, top-k 3 | 32.0% | 81.7% |
| ko6 (자모 입력), 온도 0.3, top-k 3 | 29.7% | 76.0% |
| ko7 (자모 입력 + 합성 정자체), ko 필체 | 30.8% | 73.4% |
| ko7, print0 필체 | | 69.9% |

test loss는 1.662(ko3)에서 1.623(ko6)으로 내려갔습니다. 합성 정자체를 섞은 ko7은 처음 보는 음절을 더 잘 쓰고, 학습에 안 쓴 실제 단어는 비슷하게 씁니다. 음절당 획 수를 지정하는 힌트(`--hint`)도 학습해 봤지만,
필체가 한 사람이라 획 수가 거의 변하지 않아(음절당 3.6획 안팎) 효과가 없었습니다.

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
python -m tools.hangul_print                                     # data/print.hand.parquet (합성 정자체)
python pengpt.py train --preset mix --no-graphs --gpu_memory 0.8 \
  --dataset data/korean.hand.parquet,data/rmpp.hand.parquet:3 --max_seq_length 384 --max_text_length 64 \
  --batch_size 128 --steps 5000 --dropout 0.1 --init ckpt/hand.pt --jamo \
  --matrix_lr 0.02 --embedding_lr 0.03 --learning_rate 3e-3 --out_dir out/ko6   # RTX 4060에서 약 13분
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python pengpt.py train --preset mix --no-graphs --gpu_memory 0.85   --dataset data/korean.hand.parquet,data/rmpp.hand.parquet:3,data/print.hand.parquet:0.5 --max_seq_length 384 --max_text_length 64   --batch_size 128 --steps 5000 --dropout 0.1 --init out/ko6/last.pt --jamo   --matrix_lr 0.02 --embedding_lr 0.03 --learning_rate 3e-3 --out_dir out/ko7   # 약 16분
python -m tools.pack --checkpoint out/ko7/last.pt --out hand_ko.npz --bits 8 --layout data/korean_layout.json --writer ko
python web/words.py bundle --hand hand_ko.npz --sketch "" --words "" --out web/pengpt.npz
python -m tools.korean legible --checkpoints out/ko7/last.pt --temperatures 0.3 --top_k 3   # 판독률
```

`ckpt/hand.pt`는 원래 PenGPT 릴리스의 손글씨 체크포인트입니다.

## 한계

- 실제 한국어 필체는 사실상 한 사람(흘림이 섞인 반흘림체)입니다. 정자체는 규칙으로 만든 필체라 사람 손글씨보다 반듯합니다.
- 영어 필체 1,192개도 그대로 들어 있지만, 이 필체들로 쓴 한국어는 모양이 덜 잡힙니다.

## 라이선스

코드는 원래 PenGPT와 같은 Apache 2.0입니다([`LICENSE`](LICENSE), 바꾼 내용은 [`NOTICE`](NOTICE)).
한국어 데이터에서 만든 `data/*.parquet`와 `web/pengpt.npz` 가중치는 원 데이터의 조건을 따라 CC BY-SA 4.0입니다.
