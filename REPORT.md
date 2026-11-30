# REPORT - NumPy 신경망으로 손글씨 숫자 인식

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성하세요.

## 0. 팀 정보

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
| --- | --- | --- | --- |
|4  |4조  |오동환, 이현지  |교제 참고, Claude 리뷰  |

## 1. 전체 학습 흐름

실제 실행한 batch의 shape를 채우세요.

```text
x_batch                       (128, 784)
-> Affine 1                   (784, 128)
-> ReLU                       (128, 128)
-> Affine 2 / logits          (128, 10)
-> SoftmaxWithLoss            scalar

loss
-> dlogits                    (128, 10)
-> Affine 2 backward          dW2 / db2 / dx
-> ReLU backward              (128, 128)
-> Affine 1 backward          dW1 / db1 / dx
-> optimizer update
```

`Forward -> Loss -> Backward -> Update`가 이 순서여야 하는 이유를 설명하세요.

1. Forward: x_batch (128, 784)를 Affine -> Relu -> Affine을 통과시켜 logits (128, 10)를 구한다. 이때 각 계층은 backward에 필요한 값(x, mask)를 저장한다.

2. Loss: logits가 있어야 SofmaxWithLoss로 현재 W, b가 얼마나 틀렸는지 나타내는 손실을 계산할 수 있다.

3. Backward: 손실 계산에서 저장한 y_prob와 정답으로 dlogits = (y - t)/N을 만들고, forward와 저장된 값을 사용해 각 매개변수에 대한 손실의 기울기(dW, db)를 구한다. forward와 loss가 먼저 실행되지 않으면 저장된 값이 없어 계산할 수 없다.

4. Update: 기울기가 있어야 W <- W - lr * dW로 매개변수를 고칠 수 있다. 갱신된 W, b는 다음 배치의 forward에서 사용된다.
## 2. 핵심 구현

### 2.1 Affine (여기까지 했습니다. - 동환 -)

- `x @ W + b`에서 각 배열의 shape
  - x: (B, 784)
  - W: (784, H)
  - b: (H,)
  - 출력: (B, H)

- `dW = x.T @ dout`이 되는 이유
- `db`를 batch 방향으로 합산하는 이유:
- forward 입력을 저장해야 하는 이유:

### 2.2 ReLU

- forward에서 저장한 mask:
- backward에서 gradient가 0이 되는 위치와 이유:

### 2.3 SoftmaxWithLoss

- logits와 확률의 차이:
- max-shift를 적용한 이유:
- 모든 logits가 같을 때 loss가 `ln(10)`인 이유:
- gradient가 `(확률 - 정답 one-hot) / batch_size`가 되는 의미:

### 2.4 SGD와 학습 루프

- gradient 반대 방향으로 이동하는 이유:
- 파라미터를 제자리에서 갱신해야 하는 이유:
- 한 미니배치에서 실행한 네 단계:

## 3. 검증 결과

| 검증 | 실행 조건 | 결과 | 무엇을 확인했는가 |
| --- | --- | --- | --- |
| 작은 배열 단위 테스트 | 각 함수 |  | 값과 shape |
| 초기 loss | `ln(10)`과 비교 |  | 출력층 forward |
| gradient check | 최대 상대 오차 |  | backward 수학적 일치 |
| 학습 Smoke | 인공 데이터 |  ->  | 네 단계 연결과 parameter 변화 |
| 전체 테스트 | `pytest tests/ -v` |  | 전체 불변조건 |

인공 데이터 정확도 검사는 학습 연결을 확인하는 테스트일 뿐 MNIST 성능 목표가 아닙니다.

## 4. MNIST 실행 관찰

| 항목 | 값 |
| --- | --- |
| hidden size |  |
| optimizer / learning rate |  |
| epochs / batch size |  |
| 파라미터 수 |  |
| 첫 epoch loss |  |
| 마지막 epoch loss |  |
| 관찰한 정확도 |  |
| 실행 시간 |  |

정확도는 실행 상태를 관찰하기 위한 값이며 제출 통과 기준이 아닙니다. 학습 전후 예측이 어떻게 달라졌는지 한두 문장으로 적으세요.

## 5. 오류와 해결 과정

| 증상 | 처음 세운 가설 | 확인한 최소 입력 | 실제 원인 | 수정 후 검증 |
| --- | --- | --- | --- | --- |
| `params[key] - self.lr * grads[key]`로 계산했지만 매개변수가 그대로임 | 계산식만 쓰면 배열이 갱신된다고 생각함 | 갱신 전 W1을 `.copy()`해 두고 update 후 `np.allclose(before, params["W1"])` → `True` (변화 없음) | 계산 결과를 어디에도 저장하지 않음. 그렇다고 `params[key] = …`로 대입하면 **새 배열**이 만들어져, 레이어가 들고 있는 W와 연결이 끊김 | `params[key] -= self.lr * grads[key]`로 원래 배열을 제자리 갱신. `model.params["W1"] is model.layers[0].W` → `True` 확인. SGD(lr=0.1) 학습에서 loss 0.4561 → 0.0903 감소 |

## 6. 참고와 AI 사용 기록

| 출처 | 질문·참고 내용 | 내가 먼저 시도한 것 | 직접 검증한 방법 |
| --- | --- | --- | --- |
| AI | `SGD.update` 구현 방향. 답은 받지 않고 방향만 요청함 ("params의 key는 무엇인가", "배열을 어떻게 꺼내는가") | `key - self.lr * grads[key]` → `params[key] - self.lr * grads[key]` 순서로 직접 고쳐 가며 `params[key] -= self.lr * grads[key]`에 도달 | SGD(lr=0.1)로 전체 학습해 loss가 0.4561 → 0.0903으로 줄어드는 것을 확인 |
| 교재 + AI | SoftmaxWithLoss backward에서 `(y − t)`를 배치 크기 N으로 나누는 이유 (교재 그림 5-30) | "화살표 하나가 L에 주는 영향이 1/N"이라고 이해함 → 그림은 샘플 1개 기준이고, loss가 N개 샘플의 평균이라 **샘플 하나**의 영향이 1/N이라는 것으로 정정 | gradient check에서 수치 미분과 backward 결과 비교 → 최대 상대 오차 0.00e+00 (허용 1e-06) 통과 |

## 7. 회고

- 이제 코드와 shape으로 설명할 수 있는 개념:
- 아직 설명하기 어려운 개념:
- 다시 구현한다면 먼저 확인할 것:
