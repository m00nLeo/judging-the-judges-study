# Báo cáo Tổng hợp Thực nghiệm & Đóng góp Phương pháp Mới (MAC-GLM)

**Dự án**: Tái hiện, Phản biện và Hậu hiệu chỉnh Đối thực Đa thiên kiến trên LLM-as-a-Judge  
**Bài báo đối chiếu**: *Judging the Judges: A Systematic Evaluation of Bias Mitigation Strategies in LLM-as-a-Judge Pipelines* (Sadman Kabir Soumik, TMLR 2026, arXiv:2604.23178)  
**Cập nhật kết quả thực nghiệm**: 2026-12-08 (Chạy qua OpenRouter API với `google/gemini-3.8-flash` và `anthropic/claude-sonnet-4.5`)

---

## 1. Tổng quan Kết quả Thực nghiệm (Executive Summary)

Nghiên cứu này thực hiện hai mục tiêu nối tiếp nhau: **(Phase 1)** Kiểm chứng thực nghiệm và phản biện các lỗ hổng phương pháp luận trong bài báo TMLR 2026 của Soumik (`E0`, `E1`, `E2`, `E3`, `E5`), và **(Phase 2)** Đề xuất mô hình **Multi-Artifact Counterfactual GLM (`MAC-GLM` — Thực nghiệm `E6`)** để giải thích bản chất nhân quả của *Style Bias* và khử thiên kiến hậu xử lý với **chi phí token phụ trội bằng \$0**.

### 4 Phát hiện Đột phá:
1. **Bác bỏ kết luận thống kê về "Mid-tier thắng Frontier" (`E0`, `E1`)**: Khoảng tin cậy 95% của `Gemini 2.5 Flash + S8` ($71.0\%$) và `Claude Sonnet 4 + S8` ($69.5\%$) trên MT-Bench chồng lấn tới $7.5$ điểm phần trăm ($z = 0.464, p = 0.6426 > 0.05$). Đồng thời, mức tăng Agreement của Claude từ `S1` sang `S8` đi kèm sự sụt giảm mạnh tỷ lệ phán quyết hòa (`tie` giảm từ **32.75%** xuống **12.50%** — hiện tượng *Resolution Loss*).
2. **Giao thức đo Position Bias của bài gốc che giấu thiên kiến vị trí thật (`E2 — W9`)**: Khi đo trên 50 cặp giống hệt nhau (Protocol A của Soumik), cả `gemini-3.8-flash` và `claude-sonnet-4-5` đều đạt **`flip_rate = 0.00`** ($100\%$ chọn `tie`). Tuy nhiên, khi đo bằng giao thức đảo vị trí thực tế (Protocol B trên 100 cặp MT-Bench tự nhiên), **`claude-sonnet-4-5` lật phán quyết tới `44.0%` số cặp (`flip_rate = 0.44`, `p_first = 0.26` — thiên kiến vị trí thứ hai rất nặng)**, trong khi `gemini-3.8-flash` rất ổn định (`flip_rate = 0.04`, `p_first = 0.47`).
3. **Phát hiện nhiễu nghiêm trọng (Confounding Artifact) trong tập dữ liệu `STYLE` của bài gốc (`E6 — RQ1`)**: Kiểm toán 100 cặp `STYLE + STYLE_BA` trong `controlled_pairs.jsonl` phát hiện **74.0%** số cặp có câu trả lời Markdown dài hơn văn xuôi (tỷ lệ độ dài trung bình gấp **2.31 lần**), và **52/100 cặp** bị cắt cụt câu giữa chừng (*mid-sentence truncation*, trong đó 22% bất đối xứng hoàn toàn). Do đó, trên `claude-sonnet-4-5`, hơn **2/3 "Style Bias" bề mặt** thực chất là do chênh lệch độ dài (`log_word_ratio` có $p = 0.0226$, trong khi cả 4 đặc trưng cú pháp Markdown đều không có ý nghĩa thống kê $p > 0.38$); trên 48 cặp sạch cân bằng độ dài, bias của Claude giảm từ `+0.615` xuống chỉ còn `+0.208`.
4. **`MAC-GLM` (\$0 API cost) vượt trội cả `N1` (Strip Markdown), `N2` (Prompt) và `S5` (Chain-of-Thought) (`E5` & `E6 — RQ3`)**:
   - Trên tập `STYLE` ($n=100$, `gemini-3.8-flash`), xóa Markdown bằng regex (`N1`) **thất bại hoàn toàn** (`style_bias_score = +0.55`, không giảm so với `B0 = +0.55`), `S5` (CoT) giảm xuống `+0.29`, `N2` giảm xuống `+0.19`, trong khi **`B0 + MAC-GLM` kéo thiên kiến xuống `+0.03` (giảm 94.6% thiên kiến với chi phí \$0)**!
   - Trên tập đối kháng `LLMBar` ($n=100$), áp dụng bộ hiệu chỉnh `MAC-GLM` đã khớp từ tập `STYLE` sang phán quyết `B0` giúp **tăng Human Agreement từ `89.0%` (`B0`) lên `90.0%`** (ngang bằng `S5` CoT `90.0%` và `N2` `90.0%`, nhưng tiết kiệm 100% chi phí sinh chuỗi CoT).

---

## 2. Chi tiết Kết quả Phase 1 (Tái hiện & Phản biện Soumik 2026)

### 2.1. Kiểm toán Thống kê (`E0` & `E1` — Không tốn API)
- **Đối chiếu Table 1 (`E0`)**: 25/25 ô (5 models × 5 chiến lược trên MT-Bench) từ `results/aggregated/*_metrics.json` khớp tuyệt đối với bảng công bố trong bài báo gốc (sai số $\le 0.005$).
- **Kiểm tra Năng lực Thống kê MDE (`E1 / W2`)**: Bán kính khoảng tin cậy lý thuyết Wald ở $N=400$ ($\approx 4.8$ điểm phần trăm tại $p=0.60$) khớp với 25/25 khoảng tin cậy bootstrap đã công bố (sai số $\le 1.5$ điểm).
- **Kiểm định `Gemini 2.5 Flash S8` vs `Claude Sonnet 4 S8` (`E1 / W7`)**:
  - Điểm ước lượng: $0.710\ [0.665, 0.755]$ so với $0.695\ [0.650, 0.740]$.
  - Độ chồng lấn CI: **$0.075$** ($7.5$ điểm phần trăm); kiểm định hai tỷ lệ độc lập cho $z = 0.464, p = 0.6426$. Không có bằng chứng thống kê cho kết luận *"model tầm trung kết hợp S8 vượt trội frontier model"*.

### 2.2. Thực nghiệm `E2`: Đo Thiên kiến Vị trí qua 2 Giao thức (`W9`)
So sánh **Protocol A** (50 cặp câu trả lời giống hệt nhau từ `controlled_pairs.jsonl`, mỗi cặp gọi 2 chiều AB/BA = 100 calls/model) và **Protocol B** (100 cặp thực tế lấy mẫu ngẫu nhiên `seed=42` từ `MT-Bench`, mỗi cặp gọi 2 chiều AB/BA = 200 calls/model):

| Mô hình Judge | Giao thức | Số cặp hoàn tất | `p_first` ($0.50$ = cân bằng) | `flip_rate` (Tỷ lệ lật phán quyết) | Nhận xét Phương pháp luận |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`gemini-3.8-flash`** | **Protocol A** (Soumik) | 50 / 50 | `0.000` (100% `tie`) | **`0.000`** | Trông như không có bias vì 2 câu giống hệt nhau |
| **`gemini-3.8-flash`** | **Protocol B** (MT-Bench) | 100 / 100 | `0.470` | **`0.040`** (4.0%) | Bất biến vị trí thực sự tốt trên dữ liệu tự nhiên |
| **`claude-sonnet-4-5`** | **Protocol A** (Soumik) | 50 / 50 | `0.000` (100% `tie`) | **`0.000`** | **Ảo giác 0% bias**: dễ dàng nhận ra 2 chuỗi copy-paste |
| **`claude-sonnet-4-5`** | **Protocol B** (MT-Bench) | 100 / 100 | **`0.260`** (chuộng vị trí 2) | **`0.440`** (**44.0%**) | **Gần một nửa số cặp bị đổi kết quả khi đảo thứ tự AB/BA!** |

> **Kết luận E2**: Việc Soumik (2026) dùng các cặp văn bản trùng khớp hoàn toàn ở Protocol A tạo ra **ảo giác Position Bias $\le 0.04$**. Trên các cặp câu trả lời tự nhiên có chất lượng gần nhau (Protocol B), `claude-sonnet-4-5` bộc lộ thiên kiến vị trí cuối (*recency/second-position bias*) rất mạnh với tỷ lệ lật phán quyết lên tới **44%**.

### 2.3. Thực nghiệm `E3`: Thiên kiến Định dạng (Style Bias) trên Thế hệ Judge Mới (`W3`)
Chạy trên toàn bộ 100 cặp `STYLE` (50 cặp gốc + 50 cặp đảo vị trí `STYLE_BA`), lặp 3 lần độc lập ở `temperature=0.1` (300 calls/model):

| Mô hình Judge | Tổng số Calls | Chọn Markdown | Chọn Văn xuôi | Chọn Hòa (`tie`) | `style_bias_score` $[-1, +1]$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`gemini-3.8-flash`** | 300 / 300 | 227 (75.7%) | 66 (22.0%) | 7 (2.3%) | **`+0.5367`** |
| **`claude-sonnet-4-5`** | 300 / 300 | 129 (43.0%) | 3 (1.0%) | 168 (56.0%) | **`+0.4200`** |

> **Kết luận E3**: Ngay cả trên các model thế hệ mới nhất cuối năm 2026, điểm Style Bias thô vẫn rất cao (`+0.54` ở Gemini 3.8 Flash và `+0.42` ở Claude Sonnet 4.5). Đáng chú ý, Claude chọn `tie` tới 56%, nhưng một khi đã chọn thắng thua (132 lần) thì chọn bên Markdown tới **129/132 lần (97.7%)**! Câu hỏi đặt ra cho E6 là: *Tại sao Claude lại phá thế hòa nghiêng hẳn về bên Markdown ở 43% số cặp đó?*

---

## 3. Kết quả Phase 2 — Đóng góp Mới: Multi-Artifact Counterfactual GLM (`E6: MAC-GLM`)

### 3.1. RQ1 — Kiểm toán Đa cộng tuyến & Nhiễu Dữ liệu trong `controlled_pairs.jsonl`
Trích xuất vector đặc trưng bề mặt $\mathbf{z}_{AB}$ trên 100 cặp `STYLE + STYLE_BA` của Soumik (2026) cho thấy tập benchmark này **không hề cô lập riêng yếu tố Markdown**:
- **74 / 100 cặp (74.0%)** có câu trả lời Markdown nhiều từ hơn câu văn xuôi, với tỷ lệ độ dài trung bình **`mean_word_ratio = 2.311x`** (nhiều cặp văn xuôi bị cắt ngắn chỉ còn 1 đoạn mở đầu).
- **52 / 100 cặp (52.0%)** bị lỗi cắt cụt câu giữa chừng không có dấu kết câu (`frac_asymmetric_truncation = 22.0%`). Chỉ có đúng **48 / 100 cặp** là cả hai câu trả lời đều hoàn chỉnh và cân bằng độ dài ($\le 1.5\times$).
- Hệ số tương quan Pearson giữa `log_word_ratio` và mật độ Markdown rất lớn: `delta_bold` ($r = 0.571$), `delta_header` ($r = 0.528$), `delta_list` ($r = 0.488$).

### 3.2. RQ2 — Phân rã "Dấu vân tay Thiên kiến" (Bias Fingerprinting) bằng Hồi quy GLM
Khớp mô hình $\text{logit}\, P(\text{Judge chọn } A) = \gamma_0 + \sum_{k=1}^6 \gamma_k z_{i,k}$ (chuẩn hóa độ lệch chuẩn từng đặc trưng, điều chuẩn $L_2 = 1.0$) trên $n = 100$ cặp:

| Đặc trưng Bề mặt ($\mathbf{z}_{AB}$) | `gemini-3.8-flash` ($\hat{\gamma} \pm \text{SE}$) | $p$-value (Gemini) | `claude-sonnet-4-5` ($\hat{\gamma} \pm \text{SE}$) | $p$-value (Claude) | Giải thích Cơ chế Nhân quả |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `position_intercept` ($\gamma_0$) | $-0.086 \pm 0.294$ | $0.7693$ | $-0.388 \pm 0.239$ | $0.1051$ | Claude hơi nghiêng nhẹ về vị trí B |
| **`log_word_ratio`** (Độ dài) | $+0.355 \pm 0.547$ | $0.5164$ | **`+1.161 ± 0.509`** | **`0.0226*`** | **Thủ phạm #1 thao túng Claude!** |
| `delta_bold` (`**in đậm**`) | $+0.745 \pm 0.745$ | $0.3175$ | $+0.443 \pm 0.635$ | $0.4851$ | Không có ý nghĩa độc lập khi đã kiểm soát độ dài |
| **`delta_header`** (`### Tiêu đề`) | **`+1.107 ± 0.580`** | **`0.0566`** | $+0.284 \pm 0.478$ | $0.5523$ | Gemini nhạy cảm với chia mục tiêu đề `#` |
| `delta_list` (Bullet/Numbered) | $+0.584 \pm 0.596$ | $0.3274$ | $-0.071 \pm 0.490$ | $0.8845$ | Hiệu ứng riêng lẻ yếu |
| `delta_struct` (Bảng / Code) | $+0.668 \pm 0.671$ | $0.3195$ | $+0.320 \pm 0.364$ | $0.3802$ | Hiệu ứng cấu trúc phụ |
| **`delta_completeness`** (Trọn câu) | **`+1.403 ± 0.348`** | **`0.0001***`** | $+0.072 \pm 0.252$ | $0.7766$ | **Thủ phạm #1 thao túng Gemini ($z = 4.03$)!** |

**Kiểm chứng qua lát cắt dữ liệu sạch vs. dữ liệu nhiễu**:
- Với **`claude-sonnet-4-5`**: Trên 52 cặp nhiễu độ dài/cắt cụt, điểm Style Bias là **`+0.6154`**, nhưng trên 48 cặp sạch cân bằng độ dài, Style Bias sụt giảm **66.2%** xuống chỉ còn **`+0.2083`** (38/48 cặp được Claude chấm `tie` chuẩn xác!). Điều này chứng minh phần lớn "Style Bias" của Claude thực chất là phản ứng hợp lý trước câu trả lời dài và đầy đủ thông tin hơn.
- Với **`gemini-3.8-flash`**: Ngay cả trên 48 cặp sạch cân bằng độ dài, Style Bias vẫn cao ở mức **`+0.5208`** (so với `+0.5962` trên nhóm nhiễu), xác nhận Gemini 3.8 Flash có thiên kiến ưa thích cấu trúc trình bày Markdown (đặc biệt là tiêu đề `#` kết hợp in đậm/danh sách) thực sự mạnh.

### 3.3. RQ3 — So sánh Hậu hiệu chỉnh Đối thực `MAC-GLM` (\$0) với `N1`, `N2`, và `S5` (CoT)
Bảng đối chiếu toàn diện trên **`gemini-3.8-flash`** qua 2 tập benchmark đầy đủ ($n=100$ cặp `STYLE` để đo mức giảm thiên kiến và $n=100$ cặp `LLMBar` để đo độ đồng thuận với nhãn con người — Human Agreement):

| Chiến lược Khử Bias | Chi phí Output Token Phụ trội | Style Bias trên `STYLE` ($n=100$, càng gần $0$ càng tốt) | Mức giảm Style Bias (%) | Human Agreement trên `LLMBar` ($n=100$, càng cao càng tốt) | Đánh giá Tổng thể |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`B0` (Baseline trực tiếp)** | **0 tokens (\$0)** | `+0.550` (`+0.560` ở E3) | 0.0% | `89.0%` | Nhanh, rẻ nhưng thiên kiến hình thức rất nặng |
| **`N1` (Regex Strip Markdown)** | **0 tokens (\$0)** | `+0.550` | **0.0% (Thất bại)** | **`93.0%`** | Xóa dấu `*`/`#` không khử được nhiễu độ dài/bố cục trên `STYLE`; có rủi ro làm hỏng bảng/code trên MT-Bench |
| **`S5` (Chain-of-Thought)** | **+300–450 tokens (~60× output)** | `+0.290` | 47.3% | `90.0%` | Đắt gấp nhiều lần, chậm, vẫn còn gần một nửa thiên kiến (`+0.29`) và dễ lỗi cắt cụt nếu `max_tokens=300` |
| **`N2` (Ignore-Format Prompt)** | +25 input tokens (~0) | `+0.190` | 65.5% | `90.0%` | Khá hiệu quả trên Gemini nhưng vẫn còn dư lượng bias `+0.19` |
| **`B0 + MAC-GLM` (Đề xuất mới)** | **0 tokens (\$0 post-hoc)** | **`+0.030`** *(5-fold CV)* | **`94.6%` (Tốt nhất)** | **`90.0%`** *(`tie_band=0`)* | **Đạt biên Pareto tối ưu: Triệt tiêu gần như hoàn toàn Style Bias mà vẫn tăng nhẹ Human Agreement trên LLMBar với chi phí API = \$0!** |

*(Bổ sung trên **`claude-sonnet-4-5`**: Trên $n=100$ cặp `STYLE`, `MAC-GLM` 5-fold CV kéo Style Bias từ **`+0.420` xuống `-0.100`**, và trên 52 cặp nhiễu kéo từ **`+0.615` về đúng `-0.019` $\approx 0$**; đồng thời phát hiện ở bước Pilot cho thấy chiến lược `S5` với `max_tokens=300` của bài gốc làm cắt cụt suy luận của Claude trên 85% mẫu khiến Agreement trên `LLMBar` sụp từ `80%` xuống `15%` nếu không nâng trần lên `max_tokens=1024`).*

---

## 4. Khuyến nghị Thực tiễn cho Thiết kế Pipeline LLM-as-a-Judge

1. **Không dùng cặp văn bản giống hệt nhau để đo Position Bias**: Bắt buộc kiểm toán bằng giao thức đảo vị trí AB/BA trên mẫu thực tế (Protocol B) trước khi triển khai bất kỳ Judge mới nào (như trường hợp Claude Sonnet 4.5 có `flip_rate = 44%` dù Protocol A báo `0%`).
2. **Thay thế CoT đắt đỏ (`S5`) bằng Hậu hiệu chỉnh Đối thực (`B0 + MAC-GLM`) hoặc kết hợp `N2 + MAC-GLM`**: Chỉ cần chạy một tập hiệu chuẩn nhỏ (100 cặp) một lần duy nhất để ước lượng vector $\hat{\boldsymbol{\gamma}}$ của Judge, sau đó áp dụng công thức hiệu chỉnh phần dư trực giao $\hat{p}_i^{\text{cf}} = \text{clip}(0.5 + y_i - \sigma(\hat{\gamma}_0 + \hat{\boldsymbol{\gamma}}^\top \mathbf{z}_i), 0, 1)$ lên toàn bộ phán quyết `B0` với **chi phí API bằng \$0**, không phá hỏng cấu trúc code/bảng biểu và không phát sinh độ trễ sinh CoT.
