# 수치 미분 vs 오차역전파: 왜 역전파로 학습하는가
 
> MNIST 2층 신경망(NumPy)을 직접 구현하며 확인한, 기울기 계산 방식의 차이와 속도
 
**실험 환경**: `TwoLayerNet(hidden_size=128)`, batch_size = 128, 매개변수 101,770개, 학습 데이터 60,000장
 
---
 
## 1. 학습 흐름
 
신경망 학습은 4단계를 반복합니다. 각 학습 단계에 대응하는 `train()` 코드는 다음과 같습니다.
 
| 단계 | train() 코드 |
|---|---|
| 1단계 - 미니배치 | `iterate_minibatches`로 128장 꺼내기 |
| 2단계 - 기울기 산출 | `forward` → `loss` → `backward` |
| 3단계 - 매개변수 갱신 | `optimizer.update(model.params, model.grads)` |
| 4단계 - 반복 | 배치 for 문 + 에폭 for 문 |
 
```python
for epoch in range(epochs):
    for x_batch, y_batch in iterate_minibatches(x_train, y_train, batch_size, rng=rng):
        logits = model.forward(x_batch, train=True)   # Forward
        loss = criterion.forward(logits, y_batch)     # Loss
        dlogits = criterion.backward()                # Backward
        model.backward(dlogits)
        optimizer.update(model.params, model.grads)   # Update
```
 
네 단계는 각자 앞 단계의 결과가 있어야 실행할 수 있어서 이 순서를 따릅니다.
 
- 손실을 계산하려면 점수(logits)가 필요합니다.
- 기울기를 계산하려면 손실과 forward에서 저장한 값이 필요합니다.
- 갱신하려면 기울기가 필요합니다.
**계층별 형상 (batch = 128, hidden = 128)**
 
```text
x_batch                  (128, 784)
-> Affine 1              (128, 128)    W1 (784, 128), b1 (128,)
-> ReLU                  (128, 128)
-> Affine 2 / logits     (128, 10)     W2 (128, 10),  b2 (10,)
-> SoftmaxWithLoss       scalar
```
 
---
 
## 2. 2단계 기울기 산출: 두 가지 방법
 
2단계 **기울기 산출**에서 각 매개변수에 대한 손실의 기울기 ∂L/∂W를 구하는 방법은 두 가지입니다.
 
| | 수치 미분 | 오차역전파 |
|---|---|---|
| 아이디어 | 매개변수 하나를 아주 조금(h) 움직여 손실이 얼마나 변하는지 직접 측정 | 연쇄법칙으로 뒤에서부터 국소적 미분을 곱해 전달 |
| 식 | `(L(w + h) − L(w − h)) / 2h` | 예: `dW = xᵀ @ dout`, `dlogits = (y − t) / N` |
| 매개변수 1개당 비용 | forward 2번 | 따로 들지 않음 (한 번에 모두 계산) |
| 전체 비용 | forward 2 × 101,770번 | forward 1번 + backward 1번 |
| 정확도 | 근사값 (h 때문에 오차가 남음) | 해석적으로 정확한 값 |
| 구현 난이도 | 쉬움 | 계층마다 backward를 구현해야 함 |
 
---
 
## 3. 각 방식의 기울기 계산법
 
### 수치 미분: 직접 흔들어 보기
 
![alt text](image-3.png)

- 중앙 차분을 쓰기 때문에 매개변수 하나당 forward를 **2번** 돌립니다.
- 이 과정을 매개변수 개수(101,770개)만큼 반복합니다.
### 오차역전파: 한 번 거꾸로 지나가기

![alt text](image-2.png)
 
- 각 계층은 forward 때 저장한 값(x, mask, y_prob)과 뒤에서 받은 `dout`만으로 자기 기울기를 계산합니다.
- 화살표 아래 값 = **dout × 국소적 미분** = 그 변수가 손실에 주는 영향(∂L/∂변수)입니다.
- 배치 크기 N으로 나누는 작업은 `dlogits`에서 **한 번만** 합니다. loss가 배치 평균이므로 샘플 하나가 L에 주는 영향은 1/N이기 때문입니다.
---
 
## 4. 역전파가 빠른 이유
 
> 수치 미분은 매개변수마다 **네트워크 전체를 다시 계산**하고, 역전파는 **중간 결과를 재사용해 한 번에** 모든 기울기를 구합니다.
 
1. **매개변수마다 따로 계산하지 않는다**
   수치 미분은 w₁을 볼 때 한 번, w₂를 볼 때 또 한 번 forward를 돌립니다. 역전파는 backward 한 번으로 101,770개를 동시에 구합니다.
2. **공통 부분을 재사용한다**
   W1의 모든 원소는 기울기를 계산할 때 같은 `dout`(뒤쪽 계층에서 온 기울기)을 공유합니다. 역전파는 이 값을 한 번 계산해서 모두가 나눠 씁니다. 수치 미분은 이 공통 부분을 매번 처음부터 다시 계산합니다.
3. **행렬 연산으로 한꺼번에 처리한다**
   `dW = xᵀ @ dout` 한 줄로 W의 원소 100,352개의 기울기가 한 번에 나옵니다.
---
 
## 5. 얼마나 빠른가: 측정 결과
 
| 항목 | 값 | 구한 방법 |
|---|---|---|
| forward 1회 | 약 0.24 ms | 128장 배치, 100회 평균 측정 |
| **역전파 1배치** (forward + backward) | **0.39 ms** | 100회 평균 측정 |
| **수치 미분 1배치** | **약 48.7 s** | forward 1회 × 2 × 101,770 (추정) |
| 배율 | **약 124,623배** | 48.7 s ÷ 0.39 ms |
| 10에폭 학습 (4,690배치), 역전파 | **약 2초** | 실제 학습 로그 |
| 10에폭 학습 (4,690배치), 수치 미분 | **약 63.5시간** | 48.7 s × 4,690 (추정) |
 
**같은 학습이 역전파로는 2초, 수치 미분으로는 약 63시간(2.6일)이 걸립니다.**
 
- 역전파의 비용(0.39 ms)은 forward 1회(0.24 ms)의 두 배가 안 됩니다. forward 한 번 정도의 추가 비용으로 기울기 10만 개를 모두 얻는 셈입니다.
- 추정에는 매개변수를 바꾸고 되돌리는 비용과 Python 반복문 비용이 빠져 있습니다. 따라서 실제 수치 미분은 이보다 **더 느릴** 가능성이 큽니다.
- 절대 시간은 컴퓨터마다 다르지만, 배율은 대체로 비슷하게 나옵니다.
<details>
<summary>측정 코드</summary>
```python
import time
model = TwoLayerNet(hidden_size=128, seed=0)
crit = SoftmaxWithLoss()
x, y = x_train[:128], y_train[:128]
n_params = sum(p.size for p in model.params.values())   # 101,770
 
t = time.perf_counter()
for _ in range(100):
    crit.forward(model.forward(x), y)
t_fwd = (time.perf_counter() - t) / 100
 
t = time.perf_counter()
for _ in range(100):
    crit.forward(model.forward(x), y)
    model.backward(crit.backward())
t_bp = (time.perf_counter() - t) / 100
 
t_num = t_fwd * 2 * n_params
print(f"역전파 1배치: {t_bp*1000:.2f} ms")
print(f"수치 미분 1배치(추정): {t_num:.1f} s")
print(f"배율: 약 {t_num / t_bp:,.0f}배")
print(f"10에폭(4,690배치) 수치 미분 추정: {t_num * 4690 / 3600:.1f} 시간")
```
 
</details>
---
 
## 6. 그래도 수치 미분은 쓴다: Gradient Check
 
수치 미분은 느리지만 **구현이 단순해서 틀리기 어렵습니다.** 그래서 학습이 아니라 **역전파 구현이 맞는지 검증하는 용도**로 씁니다.
 
```text
수치 미분 결과  ≈  역전파 결과   →  backward 구현이 맞다
```
 
| 조건 | 결과 |
|---|---|
| `hidden_size=16`, 샘플 8개, 매개변수별 무작위 6곳 검사 | **통과** |
| 최대 상대 오차 | **0.00e+00** (허용 1e-06) |
 
- 두 기울기의 차이가 atol(1e-8)보다 작으면 상대 오차를 0으로 처리하기 때문에 0.00e+00이 나왔습니다.
- 검사는 매개변수 전체가 아니라 무작위 몇 곳만 봅니다. 그래서 느린 수치 미분으로도 금방 끝납니다.
---
 
## 정리
 
| | 수치 미분 | 오차역전파 |
|---|---|---|
| 역할 | 정답 확인용 (gradient check) | 실제 학습용 |
| 10에폭 학습 시간 | 약 63시간 (추정) | 약 2초 |
| 강점 | 단순하고 믿을 수 있음 | 빠르고 정확함 |
 
> **역전파로 빠르게 학습하고, 수치 미분으로 역전파가 맞는지 확인한다.**
 
