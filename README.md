# 수치 미분 vs 오차역전파

> MNIST 2층 신경망(NumPy)을 직접 구현하며, 두 기울기 계산법의 원리와 속도 차이를 비교하고 각각의 역할을 정리했습니다.

**실험 환경**: 학습 데이터 60,000장, batch_size = 128, `TwoLayerNet(hidden_size=128)`

---
 
## 1. 신경망 학습 흐름
 
신경망 학습은 4단계를 반복합니다. 각 단계에서 사용한 방식은 다음과 같습니다.

| 단계 | 사용한 방식 |
|---|---|
| 1. 미니배치 | 매 에폭 무작위로 섞어 128장씩 |
| 2. 기울기 산출 | forward → loss → backward (오차역전파) |
| 3. 매개변수 갱신 | SGD (lr = 0.1) |
| 4. 반복 | 10에폭 × 배치 469개 = 4,690번 갱신 |
 

## 2. 신경망 학습 결과 (SGD, lr=0.1)

<img width="960" alt="image" src="https://github.com/user-attachments/assets/457d18b4-f3b2-4355-b90f-1aa7f860f0dd" />


| 항목 | Train | Test |
|---|---|---|
| Loss 변화 (1 → 10에폭) | 0.4561 → 0.0902 | 0.2664 → 0.0984 |
| 최종 정확도 | 97.71% | 97.07% |
| 매개변수 수 | 101,770 | |

- train과 test의 loss가 함께 꾸준히 감소하고, 최종 정확도 차이도 0.64%p로 작아 과적합 없이 일반화가 잘 되었습니다.

---
 
## 2. 기울기 계산법

 **기울기 산출**에서 각 매개변수에 대한 손실의 기울기 ∂L/∂W를 구하는 방법은 두 가지입니다.


### 수치 미분

다른 매개변수는 모두 고정한 채 매개변수 하나를 아주 작은 값 h(= 10⁻⁴)만큼 더하고 빼서 손실을 두 번 구하고, 그 차이를 2h로 나눠 실제 편미분 ∂L/∂w의 근사값을 구하는 방법

![alt text](image-2.png)

- h를 더하고 빼는 과정에서 매개변수 하나당 forward 실행이 **2번** 필요합니다.
- 매개변수마다 손실에 주는 영향이 달라 forward를 총 매개변수 개수 × 2회 반복해야합니다.

```python3
def numerical_gradient(model, criterion, x, t, h=1e-4):
    grads = {}
    for key, param in model.params.items():          # W1, b1, W2, b2
        grad = np.zeros_like(param)
        it = np.nditer(param, flags=["multi_index"])
        while not it.finished:                        # 매개변수 원소 하나씩 (총 101,770번)
            idx = it.multi_index
            original = param[idx]

            param[idx] = original + h                 # w + h
            loss_plus = criterion.forward(model.forward(x), t)    # forward 1

            param[idx] = original - h                 # w − h
            loss_minus = criterion.forward(model.forward(x), t)   # forward 2

            param[idx] = original                     # 복원
            grad[idx] = (loss_plus - loss_minus) / (2 * h)        # 편미분 근사
            it.iternext()
        grads[key] = grad
    return grads
```

### 오차 역전파

forward의 계산 그래프에서 손실 L부터 시작하여 거꾸로 국소적 미분을 곱해 전달하며 모든 매개변수의 편미분 ∂L/∂W를 한 번에 계산

![alt text](image-3.png)

- 빨간 화살표 값은 dout × 국소적 미분으로, 연쇄법칙에 의해 그 변수가 손실에 주는 영향(∂L/∂변수), 즉 기울기가 됩니다.

<img width="480" alt="image" src="https://github.com/user-attachments/assets/8edd2dc4-3ee5-4282-b8b0-f19b1ba30bf5" />

- 신경망의 각 계층은 forward 때 저장한 값을 사용하여 국소적 미분을 구한 뒤, `dout`을 곱해 각 계층의 입력에 대한 손실의 기울기(dx)를 계산합니다.
  - Affine: `self.x`
  - ReLU: `self.mask`
  - SoftmaxWithLoss: `self.y_prob`, `self.y_true`

- Affine 계층은 기울기 (dW, db)를 따로 저장해두고, 모든 역전파 계산이 끝난 뒤 이를 활용하여 경사 하강법(SGD)에서 W, b를 갱신합니다.

```python3
def backprop_gradient(model, criterion, x, t):
    loss = criterion.forward(model.forward(x), t)     # forward 1번 (x, mask, y_prob 저장)
    dlogits = criterion.backward()                    # ∂L/∂z = (y − t) / N
    model.backward(dlogits)                           # backward 1번: 모든 계층을 거꾸로 통과
    return model.grads                                # dW1, db1, dW2, db2 한 번에 완성
```

---

## 3. 신경망 학습에 수치 미분을 사용하지 않는 이유
 
수치 미분은 신경망 학습용이 아닌 범용으로 사용하는 기울기 근사 방법이라, 학습에 쓸 수는 있지만 매개변수가 많아지면 계산 시간을 감당할 수 없기 때문.

### 속도 측정
 
**측정 환경**: 배치 128장, `TwoLayerNet(hidden_size=128)`, 100번 실행한 평균 시간

**forward 1회 시간**: 약 0.24 ms

| | 역전파 | 수치 미분 |
|---|---|---|
| 1배치 연산 | forward 1번 + backward 1번 | forward 203,540번 (2 × 101,770) |
| 1배치 시간 | **0.39 ms** | **약 48.7 s** (추정) |
| 10에폭 학습 | **약 2초** | **약 63.5시간** (추정) |

- 수치 미분이 역전파보다 약 **12만 배** 느립니다.
- 역전파는 뒤에서 넘어온 기울기(`dout`)를 한 번만 계산해, 그 계층의 모든 매개변수가 공유합니다.
- 따라서 forward 한 번과 유사한 비용으로 기울기 10만 개를 모두 얻기 때문입니다.

---
 
## 4. 수치 미분의 용도: Gradient Check
 
수치 미분은 느리지만 구현이 단순해 계산한 기울기 값이 틀리기 어려우므로, 신경망 학습이 아니라 **역전파 구현이 맞는지 검증하는 용도**로 사용

```text
1. 작은 모델에서 수치 미분 ≈ 역전파 확인   ← gradient check (느려도 금방 끝남)
2. 통과하면 큰 모델은 역전파로만 학습        ← 실제 학습 (빠름)
```

```python
check_model = TwoLayerNet(hidden_size=16, seed=0)
ok, max_error = gradient_check(
    check_model, SoftmaxWithLoss(), x_train[:8], y_train[:8], num_checks=6
)
# gradient check 통과: 최대 상대 오차 0.00e+00 (허용 1e-06)
``` 
