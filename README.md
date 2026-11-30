# 수치 미분 vs 오차역전파

> MNIST 2층 신경망(NumPy)을 직접 구현하며, 두 기울기 계산법의 원리와 속도 차이를 비교하고 각각의 역할을 정리했습니다.

**실험 환경**: 학습 데이터 60,000장, batch_size = 128, `TwoLayerNet(hidden_size=128)`, 매개변수 101,770개

---
 
## 1. 학습 흐름
 
신경망 학습은 4단계를 반복합니다. 각 단계에서 사용한 방식은 다음과 같습니다.

| 단계 | 사용한 방식 |
|---|---|
| 1. 미니배치 | 에폭마다 데이터 순서를 무작위로 섞은 뒤(`seed=0`) 앞에서부터 128장씩 자름. 마지막 배치는 96장 |
| 2. 기울기 산출 | forward → loss → backward. 손실은 Softmax + 교차 엔트로피(배치 평균), 기울기는 **오차역전파** |
| 3. 매개변수 갱신 | **SGD**(lr = 0.1), `W -= lr × dW` 제자리 갱신 |
| 4. 반복 | 10에폭, 1에폭마다 배치 469개(60,000 / 128을 올림) → 총 4,690번 갱신 |
 

## 2. Baseline 학습 결과 (SGD, lr=0.1)

<img width="480" alt="image" src="https://github.com/user-attachments/assets/b14d5a2f-9245-436a-afad-9f89750e3684" />

| 항목 | 값 |
|---|---|
| 매개변수 수 | 101,770 |
| Loss 변화 | 0.4561 → 0.0903 |
| Test 정확도 | 97.05% |

---
 
## 2. 기울기 계산법

 **기울기 산출**에서 각 매개변수에 대한 손실의 기울기 ∂L/∂W를 구하는 방법은 두 가지입니다.


### 수치 미분

다른 매개변수는 모두 고정한 채 매개변수 하나를 w + h, w − h로 바꿔 손실을 두 번 구하고, 그 차이를 2h로 나눠 편미분 ∂L/∂w를 근사하는 방법

![alt text](image-2.png)

- 중앙 차분 방식을 사용하기 때문에 매개변수 하나당 forward를 **2번** 돌립니다.
- 모든 가중치마다 h를 더하고 빼서 손실을 따로 구해야 하므로, 이 과정을 매개변수 개수(101,770개)만큼 반복합니다.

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

손실 L에서부터 거꾸로 국소적 미분을 곱해 전달하며, 모든 매개변수의 편미분 ∂L/∂W를 한 번에 계산

![alt text](image-3.png)

<img width="480" alt="image" src="https://github.com/user-attachments/assets/0ba07ebc-d2ca-456a-9cd1-690c38ec103c" />

- 각 계층은 forward 때 저장한 값(x, mask, y_prob)과 뒤에서 받은 `dout`만으로 자기 기울기를 계산합니다.
- 빨간 화살표 값은 dout × 국소적 미분으로, 연쇄법칙에 의해 그 변수가 손실에 주는 영향(∂L/∂변수)이 됩니다.
- `dlogits`는 배치 크기 N으로 나눕니다. loss가 배치 전체 샘플 손실의 평균이므로, 샘플 하나가 L에 주는 영향은 1/N이기 때문입니다.

```python3
def backprop_gradient(model, criterion, x, t):
    loss = criterion.forward(model.forward(x), t)     # forward 1번 (x, mask, y_prob 저장)
    dlogits = criterion.backward()                    # ∂L/∂z = (y − t) / N
    model.backward(dlogits)                           # backward 1번: 모든 계층을 거꾸로 통과
    return model.grads                                # dW1, db1, dW2, db2 한 번에 완성
```

---

## 3. 신경망 학습에 수치 미분을 사용하지 않는 이유
 
수치 미분은 신경망 학습용이 아닌 범용 근사 방법이라, 학습에 쓸 수는 있지만 매개변수가 많아지면 계산 시간을 감당할 수 없기 때문.

### 속도 측정
 
**측정 환경**: 배치 128장, `TwoLayerNet(hidden_size=128)`, 100번 실행한 평균 시간

**forward 1회 시간**: 약 0.24 ms

| | 역전파 | 수치 미분 |
|---|---|---|
| 1배치 연산 | forward 1번 + backward 1번 | forward 203,540번 (2 × 101,770) |
| 1배치 시간 | **0.39 ms** | **약 48.7 s** (추정) |
| 10에폭 학습 | **약 2초** | **약 63.5시간** (추정) |

- 역전파는 뒤에서 넘어온 기울기(`dout`)를 한 번만 계산해, 그 계층의 모든 매개변수가 공유합니다.
- forward 한 번 정도의 추가 비용으로 기울기 10만 개를 모두 얻습니다. 역전파 비용(0.39 ms)은 forward 1회(0.24 ms)의 두 배가 안 됩니다. 
- 수치 미분이 역전파보다 약 **12만 배** 느립니다.

---
 
## 4. 수치 미분의 용도: Gradient Check
 
수치 미분은 느리지만 구현이 단순해 틀리기 어려우므로, 학습이 아니라 **역전파 구현이 맞는지 검증하는 용도**로 사용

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
