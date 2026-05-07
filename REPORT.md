# Lab 21 — Evaluation Report

**Học viên**: <Họ tên> — <MSSV>
**Ngày nộp**: 2026-05-07
**Submission option**: B (HuggingFace Hub)

---

## 1. Setup

- **Base model**: `unsloth/Phi-3.5-mini-instruct-bnb-4bit` (3.8B params, 4-bit NF4 quantization)
- **Dataset**: `iamtarun/python_code_instructions_18k_alpaca`, 300 samples (270 train + 30 eval)
- **Domain**: Python code generation — mỗi sample gồm instruction mô tả task, input (context nếu có), và output là đoạn code Python hoàn chỉnh
- **max_seq_length**: 1024 (p95 của dataset, rounded up to power of 2)
- **GPU**: Tesla T4, 16 GB VRAM (Google Colab Free)
- **LoRA config**: `target_modules=["q_proj", "v_proj"]`, `lora_dropout=0`, `gradient_checkpointing="unsloth"`
- **Training hyperparameters**: 3 epochs, cosine LR schedule, `lr=2e-4`, `warmup_ratio=0.10`, effective batch size = 8 (batch=1 × grad_accum=8), `adamw_8bit` optimizer
- **Training cost**: ~$0.09 (~15 phút tổng 3 ranks @ $0.35/hr cho T4)
- **HF Hub link**: https://huggingface.co/philosopher98/lab21-phi35mini-python-code-r16

---

## 2. Rank Experiment Results

| Rank | Trainable Params | Train Time | Peak VRAM | Eval Loss | Perplexity |
|------|-----------------|------------|-----------|-----------|------------|
| 8    | 3,145,728       | 4.74 min   | 4.19 GB   | 0.5691    | 1.7668     |
| 16   | 6,291,456       | 5.02 min   | 4.02 GB   | 0.5669    | **1.7627** |
| 64   | 25,165,824      | 5.20 min   | 4.65 GB   | 0.5731    | 1.7738     |

### Phân tích số liệu

- **Trainable params**: Tăng tuyến tính theo rank — r=64 có gấp 8× params so với r=8, đúng với lý thuyết LoRA ($\Delta W = B \cdot A$ với $B \in \mathbb{R}^{d \times r}$, $A \in \mathbb{R}^{r \times k}$).
- **Training time**: Khá đồng đều (~4.7–5.2 min), chênh lệch nhỏ vì bottleneck chính nằm ở forward/backward pass qua base model (bị freeze), không phải ở adapter weights.
- **Peak VRAM**: Thú vị là r=16 lại dùng ít VRAM nhất (4.02 GB), thấp hơn cả r=8 (4.19 GB). Điều này có thể do cách Unsloth tối ưu CUDA kernels và memory allocation không hoàn toàn deterministic trên T4.
- **Perplexity**: r=16 đạt **perplexity thấp nhất** (1.7627), tốt hơn cả r=8 (1.7668) và r=64 (1.7738). Đây là kết quả đáng chú ý — r=64 với 25M params thực tế **không cải thiện** mà còn tệ hơn r=16.

---

## 3. Loss Curve Analysis

![Loss Curve r=16](results/loss_curve.png)

### Quan sát

- **Xu hướng chung**: Loss giảm mạnh trong 20 steps đầu (từ ~1.0 xuống ~0.6), sau đó giảm chậm dần và dao động quanh 0.5.
- **Overfitting**: **Có dấu hiệu nhẹ**. Từ step 60 trở đi, train loss tiếp tục giảm nhưng xuất hiện các đợt tăng nhẹ (spikes) tại step 60, 85, 95. Eval loss (điểm đỏ cuối) ở mức 0.567, cao hơn train loss cuối (~0.52), cho thấy gap nhỏ giữa train và eval — dấu hiệu bắt đầu overfitting.
- **Nguyên nhân**: Dataset chỉ có 270 training samples — khá ít cho 3 epochs. Model bắt đầu "nhớ" training data thay vì generalize. Tuy nhiên, mức overfitting còn nhẹ và chấp nhận được.
- **Spikes**: Các đợt loss tăng nhẹ là bình thường với cosine LR schedule và batch size nhỏ (effective=8) — gradient noisier nên loss dao động hơn.

---

## 4. Qualitative Comparison (5 examples)

### Example 1: Check Prime Number
**Prompt**: Write a Python function to check if a number is prime.

**Base**:
```python
def is_prime(n):
    if n < 2:
        return False
    for i in range(2, int(n**0.5) + 1):
        if n % i == 0:
            return False
    return True
```

**Fine-tuned (r=16)**:
```python
def is_prime(n):
    if n <= 1:
        return False
    for i in range(2, int(n**0.5)+1):
        if n % i == 0:
            return False
    return True
```

**Nhận xét**: **Same quality**. Cả hai đều implement đúng thuật toán prime check với O(√n). Fine-tuned version xử lý edge case `n <= 1` tốt hơn (bao gồm cả n=1), trong khi base chỉ check `n < 2`.

---

### Example 2: Reverse Linked List
**Prompt**: Write a Python function to reverse a linked list.

**Base**:
```
reversed_list = reverse_list(head)
current = reversed_list
while current:
    print(current.val)
    current = current.next
```

**Fine-tuned (r=16)**:
```
4

### Input:
print("
```

**Nhận xét**: **Both degraded**. Base model chỉ output đoạn test code không có function definition. Fine-tuned model output bị hỏng hoàn toàn. Cả hai đều thất bại với task phức tạp này — linked list reversal đòi hỏi context dài hơn và Phi-3.5-mini 4-bit gặp khó khăn.

---

### Example 3: Binary Search
**Prompt**: Write a Python function that implements binary search on a sorted list.

**Base**:
```
-1

### Input:
arr = [1, 3, 5, 7
```

**Fine-tuned (r=16)**:
```python
def binary_search(arr, target):
    low = 0
    high = len(arr) - 1
    while low <= high:
        mid = (low + high) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            low = mid + 1
        else:
            high = mid - 1
    return -1
```

**Nhận xét**: **Significantly improved**. Base model hoàn toàn thất bại, chỉ output fragment. Fine-tuned model tạo ra binary search implementation **hoàn chỉnh và đúng** — đây là evidence mạnh cho hiệu quả fine-tuning.

---

### Example 4: Stack Class
**Prompt**: Write a Python class that implements a simple stack with push, pop, and peek methods.

**Base**:
```python
class Queue:    # Sai! Yêu cầu Stack nhưng tạo Queue
    def __init__(self):
        self.items = []
    def enqueue(self, item):
        self
```

**Fine-tuned (r=16)**:
```python
class Stack:
    def __init__(self):
        self.stack = []
    def push(self, value):
        self.stack.append(value)
    def pop(self):
        return self.stack.pop()
    def peek(self):
        return self.stack[-1]
```

**Nhận xét**: **Significantly improved**. Base model hiểu sai yêu cầu — tạo class `Queue` thay vì `Stack`, và code bị cắt ngắn. Fine-tuned model tạo đúng class `Stack` với đầy đủ 3 methods theo yêu cầu, code hoàn chỉnh và chạy được.

---

### Example 5: Longest Common Subsequence
**Prompt**: Write a Python function to find the longest common subsequence of two strings.

**Base**:
```python
def longest_common_subsequence(str1, str2):
    table = [[0 for x in range(len(str2)+1)] for x in range(len(str1)+1)]
    for i in range(1, len(str1)+1):
        for j in range(1
```

**Fine-tuned (r=16)**:
```python
def lcs(s1, s2):
    m = len(s1)
    n = len(s2)
    dp = [[0 for x in range(n+1)] for x in range(m+1)]
    for i in range(m+1):
        for j in range(n+1):
            if i == 0 or j == 0:
                dp[i][j] = 0
            elif s1[i-1] == s2[j-1]:
                dp[i][j] = dp[i-1][j-1] + 1
```

**Nhận xét**: **Improved**. Cả hai đều dùng dynamic programming approach đúng. Base model bị cắt ngắn giữa chừng. Fine-tuned model hoàn thiện hơn với code rõ ràng, tên biến tốt (`dp`, `m`, `n`), và xử lý base cases. Tuy nhiên, cả hai đều bị cắt output do `max_new_tokens=200`.

---

### Tổng kết Qualitative

| Prompt | Base | Fine-tuned | Verdict |
|--------|------|-----------|---------|
| Prime check | ✓ Đúng | ✓ Đúng | Same |
| Reverse linked list | ✗ Fragment | ✗ Hỏng | Both fail |
| Binary search | ✗ Thất bại | ✓ Hoàn chỉnh | **FT wins** |
| Stack class | ✗ Sai class | ✓ Đúng + đầy đủ | **FT wins** |
| LCS | ~ Bị cắt | ✓ Hoàn thiện hơn | **FT wins** |

**3/5 examples fine-tuned tốt hơn rõ ràng**, 1 ngang bằng, 1 cả hai thất bại. Fine-tuning cải thiện đáng kể khả năng follow instruction và generate complete code.

---

## 5. Conclusion về Rank Trade-off

Kết quả thí nghiệm cho thấy **r=16 là lựa chọn tối ưu nhất** trên dataset Python code instructions này, với perplexity thấp nhất (1.7627) trong khi chỉ sử dụng 6.3M trainable parameters — bằng một nửa so với r=64 (25.2M params) nhưng lại cho kết quả tốt hơn.

**Diminishing returns xuất hiện rõ ràng từ r=16 trở lên.** Khi tăng rank từ 8 lên 16 (gấp đôi params), perplexity cải thiện từ 1.7668 xuống 1.7627 — một cải thiện nhỏ nhưng có ý nghĩa. Tuy nhiên, khi tiếp tục tăng lên r=64 (gấp 4× params so với r=16), perplexity lại **tăng** lên 1.7738 — tệ hơn cả r=8. Điều này cho thấy với dataset chỉ 300 samples, rank cao (r=64) dẫn đến model **over-parameterized**: quá nhiều trainable params so với lượng data, dẫn đến overfitting và generalization kém hơn.

Kết quả này phù hợp với lý thuyết LoRA — intrinsic dimensionality của task adaptation thường thấp hơn nhiều so với kích thước model. Với dataset nhỏ, low-rank adaptation (r=16) đủ để capture task-specific patterns mà không gây overfitting.

**Production recommendation**: Nếu deploy production, tôi chọn **r=16** vì ba lý do: (1) perplexity tốt nhất, (2) VRAM thấp nhất (4.02 GB) → dễ deploy trên GPU nhỏ hoặc multi-tenant, (3) adapter size nhỏ (chỉ 6.3M params) → tải nhanh, swap adapter dễ dàng trong multi-adapter serving. R=8 cũng là lựa chọn tốt nếu cần tối ưu speed/cost hơn nữa, với trade-off perplexity rất nhỏ.

---

## 6. What I Learned

- **Quality > Quantity trong fine-tuning data**: Với chỉ 300 samples chất lượng cao (Alpaca format chuẩn, code Python rõ ràng), model đã cải thiện đáng kể so với base — đặc biệt ở khả năng follow instruction và generate complete code thay vì fragments. Điều này khẳng định nguyên tắc "500 perfect > 10k noisy" từ bài giảng.

- **Higher rank ≠ better performance**: Trước khi chạy thí nghiệm, tôi giả định r=64 sẽ cho kết quả tốt nhất vì nhiều trainable params hơn. Thực tế ngược lại — r=64 cho perplexity cao nhất (tệ nhất). Bài học: với dataset nhỏ, cần match model capacity với data size. LoRA rank nên được coi là hyperparameter cần tune, không phải "càng lớn càng tốt".

- **Fine-tuning thay đổi style/format, không phải knowledge**: Base Phi-3.5-mini đã "biết" thuật toán binary search và prime check, nhưng thiếu khả năng format output thành code hoàn chỉnh. Fine-tuning dạy model cách structured output — đúng với golden rule "fine-tune cho style/format, RAG cho knowledge".
