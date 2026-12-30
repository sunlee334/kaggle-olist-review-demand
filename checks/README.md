# 어느 주의 리뷰를 쓰는가

`study.py`의 `features`가 대상을 주차 5부터 유지하고, 지연 d가 0 또는 1인 경우를 분석했다. 상품군마다 월요일 순으로 한 주 한 행이고 주문·리뷰가 없는 주의 개수를 0으로 채운다. pandas의 양의 시차 이동과 현재 행을 포함하는 후행 합계 규칙을 가정한다.

* 모델은 예측 주차 t에서 사용할 수 있는 리뷰 주차가 정확히 t−d−4부터 t−d−1까지임을 가정에 맞는 모든 입력에서 증명한다. Lean 정수는 관측 범위 0~85를 벗어난 가상 주차도 허용한다. 실제 패널 밖의 주차는 적용 대상에서 제외한다.
* `a66ad9e`의 코드를 기준으로, Lean 커널이 선언 19개를 다시 검사했다. 추가 공리나 미완성 증명은 없었다. 720개 유한 조합도 탐색했다. 모델 사본에 넣은 오류 6개 모두 기존 증명 또는 검사를 실패시켰다. 이 결과만으로 변형된 명제가 거짓임이 증명되지는 않는다.
* 실제 Python 코드와 직접 대조한 경계 예시 20개 및 생성 예시 256개가 일치했다. 별도 호출 예시 8개도 일치했다. 이는 해당 예시들에 대한 근거다. Python 인덱스와 모델은 고정 비트 폭으로 제한되지 않으며 실제 패널의 주차는 0~85다.
* 원본의 실제 온라인 게시 시점, pandas 구현 자체, 감성의 의미, 추정의 인과성은 이 증명의 대상이 아니다. 별도 증명 명세 심사는 하지 않았다.

전체 재검증은 가상환경 활성화 후 `SKILL`에 agent-formal-verify의 formal-verify 디렉터리를 지정해 실행한다. Python 실험만 실행할 때 Lean은 필요하지 않다.

```bash
bash "$SKILL/scripts/setup.sh" lean "$PWD/lean"
bash "$SKILL/scripts/lean-check.sh" "$PWD/lean"
python "$SKILL/scripts/complete.py" lean/Model/ReviewWindow.lean --new --no-fixes \
  --contract checks/window_cases.json ce645f61387d89323af5368ee8dcf8e14cdaddcee97f6cbda4cbe86df276d41e \
  -- python -B -m checks.window_probe
python -m pytest -q -W error
```

최초 검증 결과는 `SUMMARY 6 of 6 mutations detected`, `CONTRACT PASS`, `COMPLETE`였다.
