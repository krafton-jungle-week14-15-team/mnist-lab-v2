# REPORT - NumPy 신경망으로 손글씨 숫자 인식

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성하세요.

## 0. 팀 정보

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
| --- | --- | --- | --- |
|4  |4조  |오동환, 이현지  |교재 참고, Claude 리뷰  |

## 1. 전체 학습 흐름

실제 실행한 batch의 shape를 채우세요.

```text
x_batch                       (128, 784)
-> Affine 1                   (128, 128)
-> ReLU                       (128, 128)
-> Affine 2 / logits          (128, 10)
-> SoftmaxWithLoss            scalar

loss
-> dlogits                    (128, 10)
-> Affine 2 backward          dW2 (128, 10) / db2 (10,) / dx (128, 128)
-> ReLU backward              (128, 128)
-> Affine 1 backward          dW1 (784, 128) / db1 (128,) / dx (128, 784)
-> optimizer update
```

`Forward -> Loss -> Backward -> Update`가 이 순서여야 하는 이유를 설명하세요.

1. Forward: x_batch (128, 784)를 Affine -> ReLU -> Affine에 통과시켜 logits (128, 10)를 구한다. 이때 각 계층은 backward에 필요한 값(Affine은 입력 x, ReLU는 mask)을 저장한다.

2. Loss: logits가 있어야 SoftmaxWithLoss로 현재 W, b가 얼마나 틀렸는지 나타내는 손실을 계산할 수 있다.

3. Backward: 손실 계산에서 저장한 확률(y)과 정답(t)으로 dlogits = (y - t)/N을 만들고, forward에서 저장한 값을 사용해 각 매개변수에 대한 손실의 기울기(dW, db)를 구한다. forward와 loss가 먼저 실행되지 않으면 저장된 값이 없어 계산할 수 없다.

4. Update: 기울기가 있어야 W <- W - lr * dW로 매개변수를 고칠 수 있다. 모든 매개변수의 기울기를 같은 위치(현재 W, b)에서 다 구한 뒤 한꺼번에 갱신하며, 갱신된 W, b는 다음 배치의 forward에서 사용된다.

## 2. 핵심 구현

### 2.1 Affine

- `x @ W + b`에서 각 배열의 shape
  - x: (B, 784)
  - W: (784, H)
  - b: (H,)
  - 출력: (B, H)

- `dW = x.T @ dout`이 되는 이유:
  출력의 한 원소는 `out[n, j] = Σ_i x[n, i] · W[i, j] + b[j]`이다. 곱셈 노드의 국소 미분은 "상대편 입력"이므로 `∂out[n, j] / ∂W[i, j] = x[n, i]`이다. 그런데 같은 `W[i, j]`가 배치의 모든 샘플 n에 쓰이므로, 각 샘플에서 온 기울기를 모두 더해야 한다. 즉 `dW[i, j] = Σ_n x[n, i] · dout[n, j]`이고, 이것을 행렬로 쓰면 `x.T @ dout`이다. shape도 (784, B) @ (B, H) = (784, H)로 W와 같다.

- `db`를 batch 방향으로 합산하는 이유:
  b는 (H,) 하나뿐인데 broadcasting으로 배치의 모든 행(샘플)에 똑같이 더해진다. 덧셈 노드의 국소 미분은 1이라 dout이 그대로 전달되는데, 하나의 `b[j]`가 N개 샘플 모두의 출력에 영향을 주므로 N개 샘플에서 온 기울기를 합해야 한다. 그래서 `db = sum(dout, axis=0)`이고 shape은 b와 같은 (H,)가 된다.

- forward 입력을 저장해야 하는 이유:
  dW를 구하려면 곱셈의 상대편 값인 x가 필요하다. backward는 h를 넣어 다시 계산하는 수치 미분이 아니라 국소 미분 공식에 forward 때의 값을 대입하는 방식이므로, forward에서 x를 저장해 두지 않으면 backward에서 dW를 계산할 수 없다. (dx = dout @ W.T에 필요한 W는 계층이 이미 가지고 있다.)

### 2.2 ReLU

- forward에서 저장한 mask:
  입력 x에서 0 이하인 위치를 표시한 boolean 배열이다. 우리 코드는 `self.mask = x <= 0`으로 저장하므로 mask는 x와 같은 shape(Affine 1 뒤에서는 (128, 128))의 `True/False` 배열이다. forward에서는 `temp = x.copy()` 후 `temp[self.mask] = 0`으로 이 위치의 출력을 0으로 만든다. 입력 x를 직접 수정하지 않고 복사본을 고치는 이유는, x가 Affine 1의 출력이기도 해서 원본을 바꾸면 다른 곳에서 쓰는 값까지 바뀔 수 있기 때문이다 (`test_forward_does_not_modify_input`로 확인).
  예: `x = [[-1, 2], [0, -3]]` → `mask = [[True, False], [True, True]]` → 출력 `[[0, 2], [0, 0]]`. 0도 `x <= 0`에 포함되므로 0인 위치도 막힌다.

- backward에서 gradient가 0이 되는 위치와 이유:
  forward에서 입력이 0 이하였던 위치(mask가 True인 위치)이다. 코드에서는 `dx = dout.copy()` 후 `dx[self.mask] = 0`으로 forward 때와 같은 mask를 재사용한다. 이 위치는 입력을 조금 바꿔도 출력이 계속 0이므로 국소 미분이 0이고, 뒤에서 온 dout에 0을 곱하게 되어 기울기가 앞으로 전달되지 않는다. 반대로 입력이 양수였던 위치는 출력 = 입력이라 국소 미분이 1이므로 dout이 그대로 통과한다. 어느 위치가 0이었는지는 backward 시점에는 알 수 없으므로 forward에서 mask를 저장해야 한다.

### 2.3 SoftmaxWithLoss

- logits와 확률의 차이:
  logits는 Affine 2의 출력 (B, 10)으로, 각 숫자(0~9)에 대한 범위 제한 없는 점수이다. 음수일 수도 있고 합이 1도 아니다. 확률은 logits에 softmax를 적용한 값으로 각 원소가 0~1이고 행의 합이 1이다. 모델의 마지막 출력은 logits이고, 확률과 loss는 SoftmaxWithLoss.forward가 계산한다.

- max-shift를 적용한 이유:
  logits가 크면 `exp`가 overflow되어 inf나 nan이 된다(예: e^1000). softmax는 분자와 분모에 같은 `e^(-c)`를 곱해도 약분되어 결과가 같으므로, 각 행의 최댓값을 빼고 계산해도 확률은 변하지 않는다. 최댓값을 빼면 가장 큰 항이 e^0 = 1이 되고 나머지는 1 이하가 되어 overflow가 생기지 않는다.

- 모든 logits가 같을 때 loss가 `ln(10)`인 이유:
  10개의 logits가 모두 같으면 softmax 확률은 각각 1/10이다. Cross Entropy는 정답 클래스 확률의 `-log`이므로 `-ln(1/10) = ln(10) ≈ 2.3026`이고, 모든 샘플이 같으므로 배치 평균도 같다. 이는 "아무 정보 없이 10개 중 하나를 균등하게 찍는 상태"의 loss이므로, 학습 전 초기 loss가 2.3 근처인지 확인하는 기준이 된다.

- gradient가 `(확률 - 정답 one-hot) / batch_size`가 되는 의미:
  Softmax와 Cross Entropy를 묶어서 logits로 미분하면 `y - t`가 된다. 정답 칸은 `y - 1`로 음수가 되어 "정답 logit을 키워라", 오답 칸은 `y`로 양수가 되어 "오답 logit을 줄여라"는 신호가 된다. 예측 확률과 정답의 차이 자체가 오차 신호이고, 정답 확률이 1에 가까울수록 기울기가 0에 가까워진다. batch_size N으로 나누는 이유는 loss가 N개 샘플의 평균(`L = (1/N) Σ L_n`)이라서 샘플 하나가 전체 loss에 주는 영향이 1/N이기 때문이다. 이렇게 하면 배치 크기를 바꿔도 기울기 크기가 일정하게 유지된다.

### 2.4 SGD와 학습 루프

- gradient 반대 방향으로 이동하는 이유:
  각 매개변수의 gradient(편미분)는 "그 매개변수만 조금 늘렸을 때 loss가 얼마나 늘어나는가"이다. 이를 모은 기울기 벡터는 loss가 가장 가파르게 증가하는 방향을 가리키므로, loss를 줄이려면 반대 방향으로 가야 한다. `W <- W - lr * dW`에서 기울기가 양수인 매개변수는 줄어들고 음수인 매개변수는 늘어난다. lr은 한 번에 이동하는 보폭이다. 예를 들어 f = x0² + x1²에서 (3, 4)의 기울기는 (6, 8)이고, lr = 0.1로 한 걸음 가면 (2.4, 3.2)가 되어 f가 25에서 16으로 줄어든다.

- 파라미터를 제자리에서 갱신해야 하는 이유:
  `model.params`의 배열과 각 layer가 forward에서 쓰는 `self.W`, `self.b`는 같은 배열 객체여야 한다. `params[key] = params[key] - lr * grads[key]`처럼 대입하면 새 배열이 만들어져 params만 새 배열을 가리키고 layer는 예전 배열을 계속 쓰게 되므로, params 값은 바뀌어도 모델 출력은 그대로가 된다. `params[key] -= lr * grads[key]`로 원래 배열을 제자리 갱신해야 layer에도 변경이 반영된다. (5장 오류 사례 참고)

- 한 미니배치에서 실행한 네 단계:
  `src/training.py`의 `train()` 안에서 미니배치마다 아래 네 줄을 순서대로 실행한다.
  1. Forward: `logits = model.forward(x_batch, train=True)` → logits (128, 10). 이 과정에서 Affine은 `self.x`, ReLU는 `self.mask`를 저장한다.
  2. Loss: `loss = criterion.forward(logits, y_batch)` → scalar. SoftmaxWithLoss가 `self.y_prob`(128, 10)와 `self.y_true`(128,)를 저장한다.
  3. Backward: `dout = criterion.backward()` → (128, 10), 이어서 `model.backward(dout)` → 레이어를 역순으로 돌며 `model.grads`의 W1, b1, W2, b2를 params와 같은 shape으로 채운다.
  4. Update: `optimizer.update(model.params, model.grads)` → `params[key] -= self.lr * grads[key]`로 제자리 갱신.

  그 뒤 `batch_losses.append(loss)`로 배치 손실을 모아 epoch이 끝나면 평균을 `loss_history`에 기록한다. 참고로 60,000 / 128 = 468.75이므로 한 epoch은 469배치이고, 마지막 배치만 96개 샘플(shape (96, 784))이다. backward에서 `batch_size = self.y_prob.shape[0]`로 실제 배치 크기를 쓰기 때문에 마지막 배치도 올바르게 평균이 맞춰진다.

## 3. 검증 결과

| 검증 | 실행 조건 | 결과 | 무엇을 확인했는가 |
| --- | --- | --- | --- |
| 작은 배열 단위 테스트 | 각 함수 (Affine 8개, ReLU 5개, SoftmaxWithLoss 11개, SGD 4개) | 28개 모두 통과 | 값과 shape (예: Affine 손계산 `[[10,12,14],[20,26,32]]` 일치, dW·db·dx shape = W·b·x shape) |
| 초기 loss | 모든 logits 0 → `ln(10)`과 비교 / 학습 전 모델(seed=0)에 MNIST 128개 입력 | logits 0: `ln(10) = 2.3026`과 일치 (rtol 1e-6) / 실제 초기 모델: 2.4359 | 출력층 forward. 실제 모델은 He 초기화된 가중치 때문에 logits가 완전히 같지 않아 ln(10)보다 약간 크지만 2.3 근처임 |
| gradient check | TwoLayerNet(hidden 16), MNIST 8개, 파라미터별 6곳, 허용 1e-6 | 최대 상대 오차 0.00e+00 → 통과 | backward 수학적 일치. 검사한 모든 위치에서 수치 미분과 backward 값의 차이가 atol(1e-8) 이하여서 상대 오차가 0으로 기록됨 |
| 학습 Smoke | 인공 데이터 1,000개, Adam(lr=0.001), 5 epoch, batch 128 | loss 1.650 -> 0.007 | 네 단계 연결과 parameter 변화 (W1, b1, W2, b2 모두 변함: `all parameters changed: True`) |
| 전체 테스트 | `pytest tests/ -v` | 36 passed (0.17s) | 전체 불변조건 |

인공 데이터 정확도 검사는 학습 연결을 확인하는 테스트일 뿐 MNIST 성능 목표가 아닙니다.

## 4. MNIST 실행 관찰

| 항목 | 값 |
| --- | --- |
| hidden size | 128 |
| optimizer / learning rate | SGD / 0.1 |
| epochs / batch size | 10 / 128 |
| 파라미터 수 | 101,770 (W1 784×128 + b1 128 + W2 128×10 + b2 10) |
| 첫 epoch loss | 0.4561 |
| 마지막 epoch loss | 0.0903 |
| 관찰한 정확도 | 97.05% (test 10,000개) |
| 실행 시간 | 약 2.1초 (10 epoch 전체) |

정확도는 실행 상태를 관찰하기 위한 값이며 제출 통과 기준이 아닙니다. 학습 전후 예측이 어떻게 달라졌는지 한두 문장으로 적으세요.

test 앞 10장(정답 `[7 2 1 0 4 1 4 9 5 9]`)에 대해 학습 전 모델은 `[3 2 2 3 2 2 2 2 1 0]`으로 2, 3 같은 특정 숫자에 몰려 사실상 찍는 수준(1/10 정답)이었다. 학습 후에는 `[7 2 1 0 4 1 4 9 6 9]`로 10장 중 9장을 맞혔고, 5를 6으로 잘못 본 한 장만 틀렸다.

## 5. 오류와 해결 과정

| 증상 | 처음 세운 가설 | 확인한 최소 입력 | 실제 원인 | 수정 후 검증 |
| --- | --- | --- | --- | --- |
| `params[key] - self.lr * grads[key]`로 계산했지만 매개변수가 그대로임 | 계산식만 쓰면 배열이 갱신된다고 생각함 | 갱신 전 W1을 `.copy()`해 두고 update 후 `np.allclose(before, params["W1"])` → `True` (변화 없음) | 계산 결과를 어디에도 저장하지 않음. 그렇다고 `params[key] = …`로 대입하면 **새 배열**이 만들어져, 레이어가 들고 있는 W와 연결이 끊김 | `params[key] -= self.lr * grads[key]`로 원래 배열을 제자리 갱신. `model.params["W1"] is model.layers[0].W` → `True` 확인. SGD(lr=0.1) 학습에서 loss 0.4561 → 0.0903 감소 |
| learning rate 비교 실험(선택 심화)에서 lr=3.0, 10.0일 때 loss가 10 epoch 내내 2.30~2.34에 머무르고 정확도가 11.35%, 10.28%로 찍기 수준이 됨 (lr=0.1은 97.05%, lr=1.0은 97.41%) | 구현 버그가 아니라 learning rate가 너무 커서 생긴 문제라고 봄. 같은 코드에서 lr=0.01~1.0은 정상적으로 학습되고, gradient check와 전체 테스트(36개)도 통과했기 때문 | 같은 seed(0), hidden 128, batch 128로 lr만 [0.01, 0.1, 1.0, 3.0, 10.0]으로 바꿔 10 epoch씩 학습 | loss가 ln(10) ≈ 2.30 근처라는 것은 출력 확률이 거의 균등해 정보가 없는 상태라는 뜻임. 정확도 11.35%와 10.28%는 MNIST test에서 숫자 1(1,135장)과 숫자 7(1,028장)이 차지하는 비율과 정확히 같으므로, 모델이 모든 입력을 한 숫자로만 예측하게 무너진 것으로 보임. 첫 몇 번의 큰 갱신으로 가중치가 크게 튀면서 은닉층 ReLU가 대부분 0만 출력하게 되었을 가능성이 있음 (추정, 아직 확인하지 않음) | 해당 lr에서 `np.bincount(model.predict(x_test).argmax(axis=1))`로 예측이 한 클래스에 몰리는지, 은닉층 ReLU 출력에서 0의 비율을 확인할 예정. 기본 설정은 정상 학습되는 lr=0.1로 유지함 |

## 6. 참고와 AI 사용 기록

| 출처 | 질문·참고 내용 | 내가 먼저 시도한 것 | 직접 검증한 방법 |
| --- | --- | --- | --- |
| AI | `SGD.update` 구현 방향. 답은 받지 않고 방향만 요청함 ("params의 key는 무엇인가", "배열을 어떻게 꺼내는가") | `key - self.lr * grads[key]` → `params[key] - self.lr * grads[key]` 순서로 직접 고쳐 가며 `params[key] -= self.lr * grads[key]`에 도달 | SGD(lr=0.1)로 전체 학습해 loss가 0.4561 → 0.0903으로 줄어드는 것을 확인 |
| 교재 + AI | SoftmaxWithLoss backward에서 `(y − t)`를 배치 크기 N으로 나누는 이유 (교재 그림 5-30) | "화살표 하나가 L에 주는 영향이 1/N"이라고 이해함 → 그림은 샘플 1개 기준이고, loss가 N개 샘플의 평균이라 **샘플 하나**의 영향이 1/N이라는 것으로 정정 | gradient check에서 수치 미분과 backward 결과 비교 → 최대 상대 오차 0.00e+00 (허용 1e-06) 통과 |
| 교재 4~5장 + AI | 교차 엔트로피 손실과 `-log` 그래프, 정확도 대신 손실을 쓰는 이유, 손실 함수를 매개변수에 대해 미분한다는 의미, 편미분·기울기·경사 하강법, 수치 미분과 오차역전파(국소적 미분, 연쇄 법칙)의 차이를 질문함. REPORT 2장·7장 설명 초안을 AI가 작성하고 검토함 | 손실 함수를 "확률 y를 넣으면 L이 나오는 함수"로만 이해함 → 입력과 정답은 고정값이고 L은 매개변수 w의 함수라는 것으로 정정. 수치 미분을 "파라미터를 바꿔 보고 갱신까지 하는 과정 전체"로 이해함 → 기울기를 구하는 부분만 수치 미분이고 갱신은 경사 하강법이라는 것으로 구분 | (1) logits를 모두 0으로 넣어 loss가 `ln(10) = 2.3026`이 되는지 확인 (2) gradient check로 수치 미분과 오차역전파의 기울기를 비교 → 최대 상대 오차 0.00e+00 (3) 128개 배치 기준으로 시간 측정: 역전파 1배치 0.39 ms, 수치 미분은 forward 2회 × 파라미터 101,770개로 추정 시 1배치 약 48.7 s (약 12만 배), 10 epoch이면 약 63.5시간 → 오차역전파가 필요한 이유를 수치로 확인 |

## 7. 회고

**이현지**

- 이제 코드와 shape으로 설명할 수 있는 개념:
  - 교차 엔트로피 손실은 결국 `-log(정답 클래스 확률)`이고, 정답 확률이 1이면 0, 0에 가까울수록 급격히 커진다. 배치에서는 샘플별 손실의 평균을 지표로 쓴다.
  - 손실은 확률 y의 함수이면서, y가 W와 b로 정해지므로 결국 매개변수의 함수이다. 입력 x와 정답 t는 그래프에 보이지 않는 고정값이라서 데이터마다 손실 곡선 모양이 달라진다.
  - 정확도는 맞힌 개수를 세는 계단 모양이라 대부분의 위치에서 기울기가 0이므로 학습 지표로 쓸 수 없다.
  - 편미분은 나머지 매개변수를 고정하고 하나만 바꿨을 때의 변화율이고, 이를 매개변수와 같은 shape의 배열로 모은 것이 기울기이다. 이것으로 `W <- W - lr * dW`를 한 번에 적용한다.
  - 수치 미분은 작은 h를 직접 넣는 근사 계산이라 매개변수마다 forward를 두 번 해야 하고, 오차역전파는 각 노드의 국소 미분 공식(덧셈은 1, 곱셈은 상대편 입력)에 forward 때 저장한 값을 넣고 연쇄 법칙으로 곱해 나가므로 forward 1회와 backward 1회로 모든 기울기를 구한다.
- 아직 설명하기 어려운 개념:
  - Affine backward의 `x.T @ dout`을 shape 맞추기가 아니라 원소 단위 계산으로 자연스럽게 설명하는 것
  - 매개변수가 많을 때 기울기 벡터가 "가장 가파른 방향"이라는 것의 직관
  - 손실 지형에 골짜기가 여러 개일 때(국소 최솟값) 학습이 어떻게 되는지
- 다시 구현한다면 먼저 확인할 것:
  - 각 계층의 forward가 backward에 필요한 값(x, mask, 확률)을 저장하는지
  - 매개변수와 기울기의 shape이 항상 같은지
  - 작은 배열로 손계산한 값과 코드 결과가 같은지, 그리고 gradient check로 backward를 먼저 검증하는지

**오동환**

- 이제 코드와 shape으로 설명할 수 있는 개념: **[나중에 채워야 함]**
- 아직 설명하기 어려운 개념: **[나중에 채워야 함]**
- 다시 구현한다면 먼저 확인할 것: **[나중에 채워야 함]**
