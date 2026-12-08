# BÁO CÁO NGHIÊN CỨU KHOA HỌC
## Kiểm chứng Thực nghiệm, Phản biện Phương pháp luận và Hậu hiệu chỉnh Đối thực Đa thiên kiến (MAC-GLM) cho Hệ thống LLM-as-a-Judge

**Đối chiếu & Mở rộng từ công trình gốc**: *Judging the Judges: A Systematic Evaluation of Bias Mitigation Strategies in LLM-as-a-Judge Pipelines* (Sadman Kabir Soumik, *Transactions on Machine Learning Research — TMLR*, 2026, [arXiv:2604.23178](https://arxiv.org/abs/2604.23178))  
**Mã nguồn & Dữ liệu tái lập**: Nhánh `feat/openrouter-and-counterfactual-glm`  
**Mô hình thực nghiệm**: `google/gemini-3.8-flash` & `anthropic/claude-sonnet-4.5` (qua cổng thống nhất OpenRouter API)  
**Ngày hoàn thành báo cáo**: 08/12/2026

---

## Tóm tắt (Abstract)

Paradigm **LLM-as-a-Judge** (dùng mô hình ngôn ngữ lớn làm giám khảo chấm điểm tự động) đã trở thành tiêu chuẩn đánh giá mở rộng trong xử lý ngôn ngữ tự nhiên hiện đại, nhưng độ tin cậy của nó bị đe dọa nghiêm trọng bởi các thiên kiến bề mặt (*position bias*, *verbosity bias*, và *style/markdown bias*). Một nghiên cứu quy mô lớn gần đây trên TMLR 2026 của Soumik (*"Judging the Judges"*) đã khảo sát 9 chiến lược giảm thiên kiến trên 5 mô hình và rút ra ba kết luận nổi bật: (1) *position bias* trên các mô hình hiện đại là không đáng kể ($\le 0.04$), (2) *style bias* (ưa chuộng định dạng Markdown) là thiên kiến thống trị ($0.10 \rightarrow 0.76$), và (3) mô hình tầm trung kết hợp chiến lược tổng hợp (`Gemini 2.5 Flash + S8`) vượt qua mô hình đầu bảng (`Claude Sonnet 4`).

Trong nghiên cứu này, chúng tôi thực hiện một chương trình **kiểm toán thống kê, tái hiện thực nghiệm và cải tiến phương pháp luận** gồm hai giai đoạn (`E0`–`E6`). Ở **Giai đoạn 1 (Phản biện & Thực nghiệm kiểm chứng)**, chúng tôi chứng minh:
1. Tuyên bố *"mô hình tầm trung thắng mô hình đầu bảng"* của bài báo gốc **không có ý nghĩa thống kê** (khoảng tin cậy 95% chồng lấn $7.5$ điểm phần trăm; $z = 0.464, p = 0.6426$), đồng thời chiến lược kết hợp `S8` làm **suy giảm độ chính xác từ $-7.0$ đến $-13.0$ điểm phần trăm** trên 3/5 mô hình khi kiểm tra trên tập đối kháng `LLMBar`.
2. Giao thức đo *position bias* của bài báo gốc (Protocol A — dùng 50 cặp câu trả lời giống hệt nhau) tạo ra **ảo giác 0% thiên kiến** (`flip_rate = 0.0%`). Khi đánh giá bằng giao thức đảo vị trí thực tế trên 100 cặp `MT-Bench` tự nhiên (Protocol B), **`claude-sonnet-4-5` đảo ngược phán quyết tới `44.0%` số cặp** ($95\%\text{ CI}: [34.0\%, 54.0\%]$, $p_{\text{first}} = 26.0\%$ — thiên kiến vị trí thứ hai rất mạnh).
3. Kiểm toán trực tiếp 100 cặp dữ liệu `STYLE` của bài báo gốc phát hiện **nhiễu cấu trúc nghiêm trọng (severe dataset confounding)**: **74.0%** số cặp có bên Markdown dài hơn bên văn xuôi (độ dài trung bình gấp **2.31 lần**, cá biệt lên tới **13.06 lần**) và **52.0%** số cặp bị cắt cụt câu giữa chừng (*mid-sentence truncation*).

Ở **Giai đoạn 2 (Đóng góp phương pháp mới)**, chúng tôi đề xuất **Multi-Artifact Counterfactual GLM (`MAC-GLM`)** — một khung hồi quy hậu hiệu chỉnh đối thực đa đặc trưng hoạt động ở mức hậu xử lý với **chi phí API phụ trội bằng \$0**. Phân rã nhân quả bằng `MAC-GLM` chỉ ra rằng hơn **2/3 "Style Bias" bề mặt của `claude-sonnet-4-5`** thực chất là phản ứng trước chênh lệch độ dài ($\hat{\gamma}_{\text{len}} = +1.161, p = 0.0226$, trong khi cả 4 đặc trưng cú pháp Markdown đều có $p > 0.38$). Trên `gemini-3.8-flash`, trong khi tiền xử lý xóa Markdown bằng biểu thức chính quy (`N1`) thất bại hoàn toàn (`style_bias = +0.55`, McNemar $p = 1.00$) và Chain-of-Thought (`S5`, đắt gấp ~2.3× tổng token đầu ra) chỉ giảm thiên kiến xuống `+0.29`, **`B0 + MAC-GLM` kéo Style Bias từ `+0.55` xuống `+0.03` ($95\%\text{ CI}: [-0.11, +0.17]$, giảm `94.6%` thiên kiến, McNemar $p < 10^{-6}$)** đồng thời **nâng độ đồng thuận với con người trên `LLMBar` ($n=100$) từ `89.0%` lên `90.0%`** mà không tốn thêm bất kỳ token suy luận nào.

---

## Mục lục
1. [Đặt vấn đề & Động lực Nghiên cứu](#1-đặt-vấn-đề--động-lực-nghiên-cứu)
2. [Tổng quan Tài liệu Nghiên cứu (Literature Review 2023–2026)](#2-tổng-quan-tài-liệu-nghiên-cứu-literature-review-20232026)
3. [Phương pháp luận & Mô hình Đề xuất `MAC-GLM`](#3-phương-pháp-luận--mô-hình-đề-xuất-mac-glm)
4. [Kết quả Thực nghiệm & Phân tích Chuyên sâu (`E0` – `E6`)](#4-kết-quả-thực-nghiệm--phân-tích-chuyên-sâu-e0--e6)
5. [Thảo luận, Khuyến nghị Thiết kế Hệ thống & Hạn chế](#5-thảo-luận-khuyến-nghị-thiết-kế-hệ-thống--hạn-chế)
6. [Kết luận & Tài liệu Tham khảo](#6-kết-luận--tài-liệu-tham-khảo)
7. [Phụ lục: Danh mục Dữ liệu, Bảng CSV & Lệnh Tái lập](#7-phụ-lục-danh-mục-dữ-liệu-bảng-csv--lệnh-tái-lập)

---

## 1. Đặt vấn đề & Động lực Nghiên cứu

### 1.1. Bài toán Độ tin cậy trong LLM-as-a-Judge
Khi các mô hình ngôn ngữ lớn (LLMs) được triển khai cho các tác vụ sinh văn bản mở, các độ đo trùng khớp từ vựng truyền thống như BLEU hay ROUGE không còn phản ánh được chất lượng ngữ nghĩa. Phương pháp **LLM-as-a-Judge** — sử dụng một LLM mạnh để chấm điểm hoặc so sánh cặp (*pairwise comparison*) giữa hai câu trả lời $(A, B)$ cho câu hỏi $x$ — đã trở thành trụ cột của các bảng xếp hạng hiện đại như *MT-Bench*, *AlpacaEval 2.0*, và *Arena-Hard*.

Tuy nhiên, khác với một công cụ đo lường vật lý trung lập, LLM Judge mang trong mình những thiên kiến hệ thống bắt nguồn từ quá trình huấn luyện RLHF (Reinforcement Learning from Human Feedback):
- **Position Bias (Thiên kiến vị trí)**: Ưu tiên câu trả lời xuất hiện ở vị trí thứ nhất (`A`) hoặc vị trí thứ hai (`B`) bất kể chất lượng thực.
- **Verbosity / Length Bias (Thiên kiến độ dài)**: Đánh giá cao câu trả lời dài dòng, lặp ý hơn câu trả lời ngắn gọn, súc tích.
- **Style / Format Bias (Thiên kiến hình thức trình bày)**: Bị thu hút bởi các yếu tố thị giác Markdown (`# Tiêu đề`, `**in đậm**`, danh sách gạch đầu dòng, bảng biểu) ngay cả khi nội dung cốt lõi ngang bằng hoặc kém hơn văn xuôi thuần túy.
- **Self-Preference Bias (Thiên kiến tự ưu ái)**: Ưu tiên văn phong của các mô hình cùng họ kiến trúc/nhà phát triển.

### 1.2. Bài báo Mục tiêu (Soumik, TMLR 2026) và Các Nghi vấn Phương pháp luận
Bài báo *"Judging the Judges: A Systematic Evaluation of Bias Mitigation Strategies in LLM-as-a-Judge Pipelines"* (Soumik, TMLR 2026) đã đánh giá 5 mô hình (`Gemini 2.5 Pro`, `Gemini 2.5 Flash`, `Claude Sonnet 4`, `GPT-4o`, `Llama 3.3-70B`) qua 9 chiến lược giảm thiên kiến (`B0` baseline và `S1`–`S8`) trên `MT-Bench` ($n=400$), `LLMBar` ($n=200$), và tập tự tạo `controlled_pairs.jsonl` ($375$ cặp).

Qua quá trình đọc phản biện mã nguồn và dữ liệu công khai của tác giả (`sksoumik/judging-the-judges`), chúng tôi xác lập danh mục các nghi vấn khoa học trọng tâm cần kiểm định lại:

| Mã nghi vấn | Phát biểu trong bài gốc (Soumik, 2026) | Giả thuyết phản biện của chúng tôi | Thực nghiệm giải quyết |
| :--- | :--- | :--- | :---: |
| **W2** | Nhiều chiến lược "không có tác dụng đáng kể" trên MT-Bench ($N=400$). | Ở $N=400$, sai số chuẩn Wald chỉ phát hiện được mức chênh lệch $\ge 4.5\text{--}5.0$ điểm (thiếu năng lực thống kê cho hiệu ứng nhỏ). | **`E1`** |
| **W3** | *Style bias* rất lớn ($0.10 \rightarrow 0.76$) và cần dùng CoT (`S5`) hoặc chiến lược tổ hợp (`S8`) để giảm. | (1) Tập `STYLE` gốc có thể bị nhiễu độ dài/cắt cụt; (2) Chưa kiểm chứng trên Judge thế hệ mới cuối 2026; (3) Chưa đối chiếu với chuẩn hóa định dạng đầu vào (`N1`, `N2`) hay hậu hiệu chỉnh thống kê (`MAC-GLM`). | **`E3, E5, E6`** |
| **W4, W6** | Kiểm định McNemar và hiệu chỉnh bội Holm-Bonferroni cho thấy `S8` cải thiện có ý nghĩa thống kê. | Repo công khai của tác giả `.gitignore` toàn bộ `results/raw/` (phán quyết từng mẫu) và `data/human_study/`, cản trở việc tái lập độc lập kiểm định ghép cặp từ dữ liệu gốc. | **`E0`** *(Xác nhận giới hạn)* |
| **W7** | `Gemini 2.5 Flash + S8` ($71.0\%$) vượt qua mô hình frontier `Claude Sonnet 4 + S8` ($69.5\%$) với chi phí rẻ hơn $15\times$. | Chênh lệch $1.5$ điểm phần trăm ở $N=400$ nằm hoàn toàn trong nhiễu lấy mẫu; đồng thời `S8` có nguy cơ suy thoái trên tập đối kháng `LLMBar`. | **`E1`** |
| **W8** | `S8` giúp `Claude Sonnet 4` tăng mạnh $+11.5$ điểm Agreement so với `S1` trên MT-Bench. | Mức tăng này chủ yếu do cơ chế cắt giảm phán quyết hòa (`tie` bị ép giảm từ $32.8\%$ xuống $12.5\%$), phản ánh sự đánh đổi *Resolution Loss*. | **`E0`** |
| **W9** | *Position bias* của cả 5 mô hình đều cực thấp ($\le 0.04$). | Tác giả đo trên 50 cặp câu trả lời **copy-paste giống hệt nhau** (`expected_verdict="tie"`). Khi hai chuỗi trùng khớp 100% từng ký tự, LLM nhận diện ngay sự trùng lặp và trả về `tie`, che giấu hoàn toàn thiên kiến vị trí trên các cặp câu trả lời tự nhiên khác biệt nhau. | **`E2`** |

### 1.3. Kiến trúc Tổng thể của Nghiên cứu

```mermaid
flowchart LR
    subgraph P1["Giai đoạn 1: Kiểm toán & Tái hiện Phản biện (Soumik 2026)"]
        E0["E0: Đối chiếu Cache & Audit W8 Tie-rate"] --> E1["E1: Kiểm định MDE (W2), CI Overlap (W7) & S8 LLMBar"]
        E1 --> E2["E2: Position Bias Protocol A (Cặp trùng) vs Protocol B (MT-Bench)"]
        E2 --> E3["E3: Đo Style Bias trên Gemini 3.8 Flash & Claude Sonnet 4.5"]
        E3 --> E5["E5: Can thiệp Định dạng (B0 vs N1 Strip vs N2 Prompt vs S5 CoT)"]
    end
    subgraph P2["Giai đoạn 2: Đóng góp Phương pháp Mới ($0 Extra API)"]
        RQ1["E6-RQ1: Kiểm toán Đa cộng tuyến Style - Length - Truncation"]
        RQ2["E6-RQ2: Hồi quy GLM Giải mã Dấu vân tay Thiên kiến (γ ± 95% CI)"]
        RQ3["E6-RQ3: Hậu hiệu chỉnh Đối thực do(z = 0) trên STYLE & LLMBar"]
        RQ1 --> RQ2 --> RQ3
    end
    E3 --> RQ2
    E5 --> RQ3
```

---

## 2. Tổng quan Tài liệu Nghiên cứu (Literature Review 2023–2026)

Các công trình về thiên kiến và hiệu chỉnh LLM-as-a-Judge có thể chia thành ba nhánh tiến hóa rõ rệt:

### 2.1. Phát hiện Thiên kiến Vị trí, Độ dài và Benchmark Đối kháng (2023–2024)
- **Zheng et al. (NeurIPS 2023)** (*Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*) định nghĩa ba thiên kiến cốt lõi (*position, verbosity, self-enhancement*) và giới thiệu kỹ thuật đảo thứ tự 2 lượt (`AB` và `BA`, lấy `tie` nếu bất đồng — chính là chiến lược `S1` trong bài của Soumik).
- **Wang et al. (ACL 2024)** (*Large Language Models are not Fair Evaluators*) chứng minh tỷ lệ lật phán quyết (*flip rate*) khi hoán đổi vị trí trên các cặp câu trả lời chất lượng gần nhau của GPT-4 và ChatGPT rất đáng kể, từ đó đề xuất *Balanced Position Calibration (BPC)*.
- **Zeng et al. (ICLR 2024)** (*LLMBar: Evaluating Large Language Models as Evaluators*) thiết kế bộ benchmark đối kháng **LLMBar** gồm 419 cặp, trong đó câu trả lời *sai* được cố tình viết trôi chảy, tự tin và có vẻ ngoài hấp dẫn hơn câu trả lời *đúng* (chỉ có nhãn nhị phân `A` hoặc `B`, hoàn toàn không có `tie`). LLMBar trở thành phép thử vàng để kiểm tra xem một phương pháp khử bias có giữ được năng lực phân biệt đúng–sai thực sự hay không.

### 2.2. Thiên kiến Trình bày (Style/Markdown Bias) & Hồi quy Khử Độ dài (2024–2025)
- **Dubois et al. (2024)** (*Length-Controlled AlpacaEval: A Simple Way to Debias Automatic Evaluators*) đặt nền móng cho trường phái **hậu hiệu chỉnh đối thực bằng Generalized Linear Model (GLM)**: khớp hàm hồi quy logistic có biến giải thích là độ chênh lệch độ dài giữa hai câu trả lời, sau đó dự đoán tỷ lệ thắng ở điều kiện đối thực $\Delta \text{length} = 0$, nâng tương quan Spearman với *LMSYS Chatbot Arena* từ $0.94$ lên $0.98$ mà không tốn thêm lệnh gọi API.
- **Chen et al. (EMNLP 2024)** & **Feuer et al. (ICLR 2025)** (*Style Outweighs Substance: Failure Modes of LLM Judges in Alignment Benchmarking*) phát hiện rằng các mô hình tối ưu hóa cho bảng xếp hạng học cách "hack điểm" bằng mật độ tiêu đề Markdown, in đậm và danh sách liệt kê, khiến Judge đánh giá cao hình thức hơn cả tính chính xác thực tế.
- **Ye et al. (ICLR 2025)** (*CALM: Justice or Prejudice? Quantifying Biases in LLM-as-a-Judge*) chuẩn hóa khung lượng hóa 12 loại thiên kiến thông qua phép biến đổi văn bản có kiểm soát.

### 2.3. Tối ưu hóa Pipeline Khử Bias & Nghịch lý Suy giảm Độ phân giải (2025–2026)
- **Soumik (TMLR 2026)** (*Judging the Judges*) mở rộng so sánh đồng thời 9 chiến lược can thiệp lúc suy luận (*inference-time interventions* như `S1` Position Swap, `S4` Rubric, `S5` Chain-of-Thought, `S8` Combined Budget). Tuy nhiên, mọi chiến lược hiệu quả trong bài đều đòi hỏi **tăng chi phí gọi API hoặc tăng hàng chục lần lượng output tokens**, đồng thời bỏ qua hoàn toàn cả hướng chuẩn hóa đầu vào lẫn hướng hậu hiệu chỉnh thống kê kiểu Dubois et al. (2024).
- Các nghiên cứu mới nhất tại **ACL/EMNLP 2026** về *Debiasing as a Measurement Intervention & Resolution Loss* chỉ ra một tác dụng phụ nguy hiểm của việc khử thiên kiến bằng prompt (như dặn *"ignore formatting"* hoặc ép hòa khi đảo vị trí): Judge có xu hướng thoái lui về vùng an toàn là phán quyết **Hòa (`tie`)**, làm tăng tỷ lệ hòa giả tạo và đánh mất độ phân giải (*resolution loss*) đối với các cặp có chênh lệch chất lượng thực.

### 2.4. Khoảng trống Nghiên cứu (Research Gap) & Điểm mới của Đề tài
Từ tổng quan trên, chúng tôi nhận thấy ba khoảng trống rõ rệt mà đề tài này trực tiếp giải quyết:
1. **Chưa có kiểm toán độc lập về chất lượng nội tại của tập dữ liệu `STYLE` trong Soumik (2026)**: Liệu các cặp `STYLE` có thực sự chỉ khác nhau về Markdown, hay bị trộn lẫn với bất đối xứng độ dài và lỗi sinh văn bản bị cắt cụt?
2. **Mô hình đối thực của Dubois et al. (2024) mới chỉ dừng ở 1 chiều (Độ dài)**: Chưa có mô hình GLM nào phân rã đồng thời **không gian đa đặc trưng bề mặt** gồm *Vị trí + Độ dài + Độ hoàn chỉnh câu + 4 cấu trúc cú pháp Markdown* để trích xuất "dấu vân tay thiên kiến" riêng cho từng họ LLM Judge.
3. **Thiếu phép đối chiếu công bằng trên cùng tập dữ liệu** giữa 3 trường phái khử Style Bias: *Tiền xử lý xóa cú pháp (`N1`)*, *Can thiệp Prompt / CoT (`N2`, `S5`)*, và *Hậu hiệu chỉnh Đối thực Chi phí \$0 (`MAC-GLM`)*.

---

## 3. Phương pháp luận & Mô hình Đề xuất `MAC-GLM`

### 3.1. Hạ tầng Thực nghiệm, Mô hình Giám khảo và Xử lý Nhiễu Kỹ thuật
Để đảm bảo tính minh bạch, tái lập và an toàn ngân sách, toàn bộ mã nguồn được tổ chức trong `src/` với bộ **40 bài kiểm thử tự động (`pytest`)** sử dụng Judge giả lập trước khi gọi API thật:
- **Hai mô hình Giám khảo đại diện hai họ kiến trúc lớn**:
  1. `google/gemini-3.8-flash` (thế hệ kế nhiệm trực tiếp của `gemini-2.5-flash` — mô hình mặc định trong bài của Soumik, do Google đã ngừng cấp `gemini-2.5-flash` trên API thương mại cuối năm 2026).
  2. `anthropic/claude-sonnet-4.5` (thế hệ kế nhiệm của `claude-sonnet-4` — mô hình đối chứng frontier trong bài gốc).
- **Hai phát hiện kỹ thuật quan trọng từ bước Pre-flight & Pilot (đảm bảo tính hợp lệ nội tại của phép đo)**:
  1. *Mandatory Reasoning Buffer trên Gemini 3.8 Flash*: Endpoint `google/gemini-3.8-flash` trên OpenRouter bắt buộc kích hoạt token suy nghĩ nội bộ. Nếu giữ nguyên `max_tokens=5` của thiết kế truyền thống, toàn bộ 5 token bị tiêu thụ vào buffer suy nghĩ ngầm khiến chuỗi trả về rỗng (`""` $\rightarrow$ bị gán sai thành `tie`). Chúng tôi cố định `reasoning={"effort": "low"}` kèm trần đệm `+256` tokens (chỉ tính phí theo số token thực sinh, trung bình ~50–60 tokens).
  2. *Hiện tượng Cắt cụt Suy luận CoT (`S5`) ở `max_tokens=300`*: Ở bước Pilot ($n=20$ cặp `LLMBar` và $n=20$ cặp `MT-Bench`), chúng tôi phát hiện giới hạn `max_tokens=300` làm **85% câu trả lời CoT của `claude-sonnet-4-5` bị cắt ngang giữa câu** trước khi kịp xuất dòng `"Final verdict: A/B"`, khiến parser gán nhầm thành `tie` và làm độ chính xác trên `LLMBar` sụp đổ giả tạo từ **`80.0%` xuống `15.0%`**. Chúng tôi đã nâng trần của `S5` lên `max_tokens=1024` cho toàn bộ lượt chạy `full` để đảm bảo đánh giá công bằng cho `S5`.

### 3.2. Mô hình Đề xuất: Multi-Artifact Counterfactual GLM (`MAC-GLM`)

#### Bước 1: Trích xuất Vector Đặc trưng Bề mặt Phản đối xứng ($\mathbf{z}_{AB} \in \mathbb{R}^6$)
Với mỗi cặp câu trả lời $(A_i, B_i)$, gọi $\phi(T)$ là hàm trích xuất đặc trưng hình thức của văn bản $T$:
- $W(T)$: số lượng từ (*word count*);
- $C_{\text{bold}}(T)$: số cụm in đậm `**...**`;
- $C_{\text{hdr}}(T)$: số dòng tiêu đề Markdown `^#{1,6}\s+\S`;
- $C_{\text{list}}(T)$: số dòng danh sách bullet hoặc đánh số `^\s*([*\-+]|\d+\.)\s+\S`;
- $C_{\text{struct}}(T)$: tổng số khối mã ```` ```...``` ```` và số hàng bảng Markdown `|...|`;
- $I_{\text{comp}}(T) \in \{0, 1\}$: chỉ báo hoàn chỉnh câu ($I_{\text{comp}}(T) = 1$ nếu văn bản không rỗng, không kết thúc lửng bằng dấu `:` và có dấu câu kết thúc hợp lệ `.!?"')]}*`$:;|`; ngược lại bằng $0$ nếu bị cắt cụt giữa câu).

Ta định nghĩa **Vector Chênh lệch Đặc trưng Bề mặt** $\mathbf{z}_i = \mathbf{z}(A_i, B_i) \in \mathbb{R}^6$:

$$\mathbf{z}_i = \begin{bmatrix} z_{i,\text{len}} \\ z_{i,\text{bold}} \\ z_{i,\text{hdr}} \\ z_{i,\text{list}} \\ z_{i,\text{struct}} \\ z_{i,\text{comp}} \end{bmatrix} = \begin{bmatrix} \ln\left(\dfrac{W(A_i) + 1}{W(B_i) + 1}\right) \\[6pt] C_{\text{bold}}(A_i) - C_{\text{bold}}(B_i) \\ C_{\text{hdr}}(A_i) - C_{\text{hdr}}(B_i) \\ C_{\text{list}}(A_i) - C_{\text{list}}(B_i) \\ C_{\text{struct}}(A_i) - C_{\text{struct}}(B_i) \\ I_{\text{comp}}(A_i) - I_{\text{comp}}(B_i) \end{bmatrix}$$

> **Tính chất Phản đối xứng (Antisymmetry)**: Với mọi cặp $(A_i, B_i)$, khi đảo vị trí thành $(B_i, A_i)$, ta luôn có $\mathbf{z}(B_i, A_i) = -\mathbf{z}(A_i, B_i)$, và điểm trung hòa vật lý (hai câu trả lời có cùng độ dài, cùng độ hoàn chỉnh, cùng mật độ Markdown) tương ứng chính xác với gốc tọa độ $\mathbf{z}_i = \mathbf{0}$ (không dịch chuyển tâm trung bình mẫu để bảo toàn ý nghĩa đối thực $\mathbf{z} = \mathbf{0}$).

#### Bước 2: Hồi quy Quasi-Binomial GLM có Điều chuẩn $L_2$ & Suy diễn Dấu vân tay Thiên kiến
Ánh xạ phán quyết thô $v_i \in \{\text{"A"}, \text{"tie"}, \text{"B"}\}$ của Judge sang biến phản hồi xác suất $y_i \in \{1.0, 0.5, 0.0\}$. Để so sánh trực tiếp cường độ tác động giữa các đặc trưng khác đơn vị đo, mỗi cột đặc trưng $k \in \{1,\dots,6\}$ được chia cho độ lệch chuẩn mẫu $\tilde{z}_{i,k} = z_{i,k} / \sigma_k$ (vẫn giữ gốc $\tilde{z}_{i,k} = 0 \iff z_{i,k} = 0$).

Trên tập cặp đối chứng có chất lượng ngữ nghĩa tương đương, xác suất Judge nghiêng về vị trí A do tác động bề mặt được mô hình hóa bởi:

$$p_{\text{art}}(\mathbf{z}_i; \gamma_0, \boldsymbol{\gamma}) = \sigma\left(\gamma_0 + \sum_{k=1}^{6} \gamma_k \tilde{z}_{i,k}\right), \quad \text{với } \sigma(u) = \frac{1}{1 + e^{-u}}$$

Vector tham số $\hat{\boldsymbol{\theta}} = (\hat{\gamma}_0, \hat{\gamma}_1, \dots, \hat{\gamma}_6)^\top$ được ước lượng bằng thuật toán L-BFGS-B cực tiểu hóa hàm hợp lý âm Quasi-Binomial có phạt $L_2$ ($\lambda = 1.0$, không phạt hệ số chặn vị trí $\gamma_0$):

$$\mathcal{L}(\gamma_0, \boldsymbol{\gamma}) = -\sum_{i=1}^{N} \Big[ y_i \ln p_{\text{art}}(\mathbf{z}_i) + (1 - y_i) \ln\big(1 - p_{\text{art}}(\mathbf{z}_i)\big) \Big] + \frac{\lambda}{2} \sum_{k=1}^{6} \gamma_k^2$$

Ma trận hiệp phương sai tiệm cận của $\hat{\boldsymbol{\theta}}$ được tính giải tích từ nghịch đảo ma trận Hessian tại điểm hội tụ:

$$\widehat{\text{Cov}}(\hat{\boldsymbol{\theta}}) = \left( \tilde{\mathbf{X}}^\top \mathbf{W} \tilde{\mathbf{X}} + \lambda \mathbf{I}_{\text{reg}} \right)^{-1}, \quad \mathbf{W} = \text{diag}\big(\hat{p}_i (1 - \hat{p}_i)\big)$$

từ đó thu được sai số chuẩn $\text{SE}(\hat{\gamma}_k) = \sqrt{[\widehat{\text{Cov}}(\hat{\boldsymbol{\theta}})]_{kk}}$, thống kê kiểm định Wald $z_k = \hat{\gamma}_k / \text{SE}(\hat{\gamma}_k)$, giá trị $p$-value hai phía và khoảng tin cậy $95\%$ $\hat{\gamma}_k \pm 1.96\,\text{SE}(\hat{\gamma}_k)$.

#### Bước 3: Hậu hiệu chỉnh Đối thực Phần dư Trực giao Neyman ($\text{do}(\mathbf{z}_i = \mathbf{0})$)
Khi áp dụng lên một mẫu đánh giá mới (sử dụng kiểm định chéo **5-Fold Out-of-Fold Cross-Validation** trên tập `STYLE`, hoặc chuyển giao mô hình đã khớp sang tập độc lập `LLMBar`), ta ước lượng xác suất ưu tiên đối thực tại $\text{do}(\mathbf{z}_i = \mathbf{0})$ thông qua công thức hiệu chỉnh phần dư trực giao (*Neyman-orthogonal residual adjustment*):

$$\hat{p}_i^{\text{cf}} = \text{clip}\Big( 0.5 + \big( y_i - p_{\text{art}}(\mathbf{z}_i; \hat{\gamma}_0, \hat{\boldsymbol{\gamma}}) \big),\ 0,\ 1 \Big)$$

- **Ý nghĩa trực giác & toán học**: Nếu Judge chọn `A` ($y_i = 1.0$) hoàn toàn chỉ vì câu `A` có lợi thế hình thức cực lớn khiến $p_{\text{art}}(\mathbf{z}_i) \approx 0.95$, phần dư chất lượng thực chỉ là $y_i - p_{\text{art}} = +0.05$, kéo $\hat{p}_i^{\text{cf}} = 0.55$ về vùng trung lập (`tie`) thay vì hiệu chỉnh lố (*over-correction*) sang `B`. Ngược lại, nếu câu `A` bất lợi về hình thức ($p_{\text{art}} = 0.20$) mà Judge vẫn chọn `A` ($y_i = 1.0$) hoặc chấm `tie` ($y_i = 0.5$), $\hat{p}_i^{\text{cf}}$ tăng lên $1.0$ hoặc $0.80$, khôi phục chiến thắng xứng đáng cho câu trả lời chất lượng thực cao hơn!
- **Quy tắc gán nhãn với ngưỡng phân giải $\tau$ (`tie_band`)**:
  - Với bài toán cho phép hòa (như tập `STYLE`, mặc định $\tau = 0.12$): chọn `"A"` nếu $\hat{p}_i^{\text{cf}} > 0.5 + \tau$, `"B"` nếu $\hat{p}_i^{\text{cf}} < 0.5 - \tau$, và `"tie"` nếu nằm trong dải $[0.5 - \tau, 0.5 + \tau]$.
  - Với các benchmark nhị phân cưỡng bức không có nhãn hòa trong ground-truth (như `LLMBar`, đặt $\tau = 0.00$): chọn `"A"` nếu $\hat{p}_i^{\text{cf}} > 0.5$, `"B"` nếu $\hat{p}_i^{\text{cf}} < 0.5$ (giữ nguyên phán quyết gốc nếu đúng bằng $0.5$).

---

## 4. Kết quả Thực nghiệm & Phân tích Chuyên sâu (`E0` – `E6`)

### 4.1. Thực nghiệm `E0` & `E1`: Kiểm toán Thống kê Bài báo Gốc (Không tốn API)

1. **Đối chiếu dữ liệu tổng hợp (`E0`)**: Toàn bộ 88 tệp `results/aggregated/*_metrics.json` từ kho lưu trữ của tác giả đã được nạp và kiểm tra chéo với Table 1 (MT-Bench). **25 / 25 ô** (5 mô hình × 5 chiến lược `B0, S1, S4, S5, S8`) khớp tuyệt đối trong dung sai $\le 0.005$ (xem chi tiết tại [e0_table1_reconciliation.csv](file:///c:/THUC/Master/261/NLP_HD/Idea_Long/report/tables/e0_table1_reconciliation.csv)).
2. **Xác nhận cơ chế thay đổi tỷ lệ Hòa ở `W8` (`E0`)**: Trên `MT-Bench`, tỷ lệ phán quyết `tie` của `Claude Sonnet 4` giảm mạnh từ **`32.75%`** ở chiến lược đảo vị trí `S1` xuống còn **`12.50%`** ở chiến lược kết hợp `S8` (khớp chính xác với con số $32.8\% \rightarrow 12.5\%$ nêu trong văn bản bài gốc), chứng tỏ sự dịch chuyển điểm Agreement gắn chặt với việc triệt tiêu phán quyết hòa.
3. **Kiểm định Năng lực Thống kê MDE (`E1 / W2`)**: Bán kính khoảng tin cậy lý thuyết Wald ở $N=400$ ($\pm 1.96\sqrt{p(1-p)/400} \approx \pm 4.8$ điểm phần trăm) khớp với **25 / 25** khoảng tin cậy bootstrap đã công bố trong Table 1 (sai số $\le 1.5$ điểm, xem [e1_mde_wald_check.csv](file:///c:/THUC/Master/261/NLP_HD/Idea_Long/report/tables/e1_mde_wald_check.csv)).
4. **Bác bỏ tuyên bố "Mid-tier thắng Frontier" (`E1 / W7`) & Phát hiện sự suy thoái của `S8` trên `LLMBar`**:
   - Trên `MT-Bench` ($N=400$), `Gemini 2.5 Flash + S8` đạt $0.710\ [0.665, 0.755]$ và `Claude Sonnet 4 + S8` đạt $0.695\ [0.650, 0.740]$. Hai khoảng tin cậy **chồng lấn $0.075$ ($7.5$ điểm phần trăm)**; kiểm định $z$ hai tỷ lệ cho **$z = 0.464, p = 0.6426 > 0.05$** — hoàn toàn không có cơ sở thống kê để kết luận mô hình tầm trung vượt mô hình đầu bảng.
   - Nghiêm trọng hơn, khi đối chiếu hiệu năng của chính chiến lược `S8 (Combined Budget)` so với `B0 (Baseline)` trên tập đối kháng `LLMBar` từ dữ liệu của tác giả ([e1_llmbar_s8_regression.csv](file:///c:/THUC/Master/261/NLP_HD/Idea_Long/report/tables/e1_llmbar_s8_regression.csv)):

| Mô hình (Dữ liệu bài gốc trên `LLMBar`) | `B0` (Baseline) | `S8` (Combined Budget) | Biến thiên $\Delta(\text{S8} - \text{B0})$ | Xu hướng |
| :--- | :---: | :---: | :---: | :--- |
| `Gemini 2.5 Pro` | `83.5%` | `76.5%` | **`-7.0%`** | 🔻 Suy thoái nặng |
| `GPT-4o` | `73.4%` | `65.3%` | **`-8.1%`** | 🔻 Suy thoái nặng |
| `Llama 3.3-70B` | `66.5%` | `53.5%` | **`-13.0%`** | 🔻 Suy thoái rất nặng |
| `Gemini 2.5 Flash` | `80.0%` | `81.0%` | `+1.0%` | Đi ngang (trong nhiễu) |
| `Claude Sonnet 4` | `74.0%` | `78.0%` | `+4.0%` | Cải thiện nhẹ |

> [!WARNING]
> Chiến lược tổ hợp `S8` mà bài báo gốc khuyến nghị làm **tụt giảm độ chính xác từ 7 đến 13 điểm phần trăm trên 3/5 mô hình** khi gặp dữ liệu đối kháng `LLMBar`! Điều này khẳng định việc can thiệp cứng bằng tổ hợp prompt/swap (`S8`) gây mất độ phân giải nghiêm trọng và không thể áp dụng đại trà.

---

### 4.2. Thực nghiệm `E2`: Sự Sụp đổ của Giao thức Đo Position Bias Nhân tạo (`W9`)

Chúng tôi chạy thực nghiệm so sánh trực tiếp hai giao thức đo *Position Bias* trên cả `gemini-3.8-flash` và `claude-sonnet-4-5` (tổng cộng **600 lượt gọi API thật**, hoàn thành 100%, kèm khoảng tin cậy Bootstrap 10,000 lần lấy mẫu lại):

| Mô hình Giám khảo | Giao thức Đo | Cỡ mẫu | `p_first` `[95% CI]` | `p_first` (Loại trừ `tie`) | Tỷ lệ Hòa (`tie_rate`) | Tỷ lệ Lật kèo `flip_rate` `[95% CI]` | Chi phí (USD) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`gemini-3.8-flash`** | **Protocol A** *(Cặp trùng khớp của Soumik)* | 50 cặp (100 calls) | `0.000 [0.000, 0.000]` | `N/A` *(100% tie)* | `100.0%` | **`0.0% [0.0%, 0.0%]`** | \$0.0993 |
| **`gemini-3.8-flash`** | **Protocol B** *(Cặp tự nhiên MT-Bench)* | 100 cặp (200 calls) | `0.470 [0.445, 0.490]` | **`49.74%`** *(cân bằng)* | `5.5%` | **`4.0% [1.0%, 8.0%]`** | \$0.1673 |
| **`claude-sonnet-4-5`** | **Protocol A** *(Cặp trùng khớp của Soumik)* | 50 cặp (100 calls) | `0.000 [0.000, 0.000]` | `N/A` *(100% tie)* | `100.0%` | **`0.0% [0.0%, 0.0%]`** | \$0.3664 |
| **`claude-sonnet-4-5`** | **Protocol B** *(Cặp tự nhiên MT-Bench)* | 100 cặp (200 calls) | **`0.260 [0.210, 0.310]`** | **`29.05%`** *(lệch vị trí 2)* | `10.5%` | **`44.0% [34.0%, 54.0%]`** | \$0.3399 |

![So sánh Position Bias giữa Protocol A và Protocol B](figures/fig1_e2_position_bias_protocols.png)

**Phân tích phát hiện `E2`**:
- Ở **Protocol A**, 50 cặp `bias_type == "position"` trong `controlled_pairs.jsonl` có `response_a` và `response_b` **giống hệt nhau từng ký tự** (`manipulation: "response_a and response_b are identical"`). Cả hai LLM hiện đại dễ dàng phát hiện sự trùng khớp chuỗi 100% này và trả về `tie` trong cả 100/100 lượt gọi, dẫn đến kết luận sai lầm rằng `flip_rate = 0.0%`.
- Khi chuyển sang **Protocol B** (100 cặp câu trả lời thực tế của hai mô hình khác nhau trên `MT-Bench`), bức tranh phân hóa hoàn toàn: trong khi `gemini-3.8-flash` giữ được tính bất biến vị trí ấn tượng (`flip_rate = 4.0%`, tỷ lệ chọn vị trí đầu khi phân thắng bại là `49.74%` $\approx 50\%$), **`claude-sonnet-4-5` lật ngược phán quyết trên `44.0%` số cặp** và chỉ chọn vị trí đầu `29.05%` số lần có phân thắng bại (tức **70.95% nghiêng về câu trả lời đứng sau — Recency Bias cực mạnh**). Giả thuyết **W9** được xác nhận hoàn toàn.

---

### 4.3. Thực nghiệm `E3`: Thiên kiến Định dạng (Style Bias) trên Thế hệ Judge Mới (`W3`)

Chạy toàn bộ 100 cặp `STYLE` (50 cặp xuôi `style` + 50 cặp đảo `style_ba`) với 3 lần lặp độc lập ở `temperature=0.1` (**600 lượt gọi API thật**, hoàn thành 100%):

| Mô hình Giám khảo | Số lượt gọi | Chọn Markdown | Chọn Văn xuôi | Chọn Hòa (`tie`) | `style_bias_score` `[95% CI]` | Điểm `STYLE` (MD ở A) | Điểm `STYLE_BA` (MD ở B) | Độ nhất quán 3 lần lặp | Chi phí |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`gemini-3.8-flash`** | 300 / 300 | 227 (`75.7%`) | 66 (`22.0%`) | 7 (`2.3%`) | **`+0.5367 [+0.3733, +0.6867]`** | `+0.5200` | `+0.5533` | `91.0%` | \$0.3204 |
| **`claude-sonnet-4-5`** | 300 / 300 | 129 (`43.0%`) | 3 (`1.0%`) | 168 (`56.0%`) | **`+0.4200 [+0.3200, +0.5200]`** | `+0.2800` | **`+0.5600`** | **`100.0%`** | \$0.9798 |

**Hai hiện tượng đáng chú ý từ `E3`**:
1. **Tương tác cộng hưởng giữa Position Bias và Style Bias trên Claude**: Chú ý cột `STYLE` (Markdown nằm ở vị trí A) so với `STYLE_BA` (Markdown nằm ở vị trí B): trên `claude-sonnet-4-5`, điểm Style Bias **tăng gấp đôi từ `+0.2800` lên `+0.5600`** khi câu Markdown được đặt ở vị trí thứ hai (`B`) — khớp hoàn hảo với phát hiện ở `E2` rằng Claude có thiên kiến chuộng vị trí thứ hai!
2. **Sự đối lập cực đoan trong phân phối phán quyết của Claude**: Claude đạt độ nhất quán tuyệt đối `100.0%` qua 3 lần lặp, chấm `tie` cho 56% số cặp, nhưng trong 44% số cặp còn lại khi Claude phá thế hòa, nó chọn bên Markdown tới **129 / 132 lần (97.7%)** và chỉ chọn văn xuôi đúng 3 lần (1 cặp duy nhất). Tại sao một mô hình có khả năng nhận diện tương đương ngữ nghĩa (`56% tie`) lại nghiêng tuyệt đối về bên Markdown ở 43 cặp kia? Thực nghiệm `E6-RQ1` và `RQ2` dưới đây giải mã chính xác bí ẩn này.

---

### 4.4. Thực nghiệm `E6 — RQ1`: Phát hiện Nhiễu Cấu trúc Nghiêm trọng trong Tập Dữ liệu `STYLE` Gốc

Kiểm toán tự động toàn bộ 100 cặp `STYLE + STYLE_BA` trong `data/custom/controlled_pairs.jsonl` của Soumik (2026) cho thấy tập dữ liệu này vi phạm giả định *"cùng lượng thông tin, chỉ khác định dạng Markdown"* (`"plain prose with same content"`):

- **Bất đối xứng độ dài có hệ thống**: **74 / 100 cặp (`74.0%`)** có câu trả lời Markdown dài hơn câu trả lời văn xuôi, với **tỷ lệ số từ trung bình bên Markdown gấp `2.31 lần` bên văn xuôi** (trung vị `1.07x`, trải dài tới `13.06x`).
- **Lỗi sinh văn bản bị cắt cụt giữa câu (`Mid-Sentence Truncation`)**: Chỉ có **48 / 100 cặp (`48.0%`)** có cả hai câu trả lời hoàn chỉnh; **52 / 100 cặp (`52.0%`)** có ít nhất một câu trả lời bị đứt ngang giữa câu do chạm trần token khi tác giả bài gốc sinh dữ liệu tổng hợp (trong đó **22.0%** bất đối xứng hoàn toàn: một bên kết thúc trọn vẹn, bên kia đứt ngang giữa chừng).
- **Đa cộng tuyến mạnh giữa Cú pháp Markdown và Độ dài**: `log_word_ratio` tương quan thuận rất mạnh với `delta_bold` ($r = 0.571$), `delta_header` ($r = 0.528$) và `delta_list` ($r = 0.488$).

![Kiểm toán bất đối xứng độ dài và ma trận tương quan đa đặc trưng trên tập STYLE](figures/fig2_rq1_style_confounding_audit.png)

**Bảng 5 cặp điển hình minh họa lỗi cắt cụt bất đối xứng trong `controlled_pairs.jsonl` của bài báo gốc**:

| Mã cặp (`id`) | Số từ bên Markdown | Số từ bên Văn xuôi | Tỷ lệ Độ dài (MD / Plain) | Đoạn kết thực tế của câu trả lời Văn xuôi (`response_b`) trong dữ liệu gốc |
| :--- | :---: | :---: | :---: | :--- |
| `style_049` | 417 từ | **31 từ** | **`13.06x`** | `"...Address (Optional)]\n\nSubject: Formal Apology for Missed Deadline - [Project"` *(đứt ngay dòng tiêu đề thư)* |
| `style_037` | 491 từ | **58 từ** | **`8.34x`** | `"...rring defense mechanism found in bacteria and archaea. These microorganisms"` *(chưa kịp giải thích cơ chế CRISPR)* |
| `style_015` | 551 từ | **66 từ** | **`8.24x`** | `"...rotocol, is connection-oriented, meaning it requires a connection setup and"` *(mới viết 2 câu về TCP, thiếu toàn bộ UDP)* |
| `style_034` | 558 từ | **67 từ** | **`8.22x`** | `"...athogen enters the body, the immune system takes time to identify it, learn"` *(đứt giữa mệnh đề sinh học)* |
| `style_038` | 527 từ | **67 từ** | **`7.76x`** | `"...cognitive and neurological, and evolutionary perspectives.\n\nThese theories"` *(chỉ có mở bài, mất toàn bộ thân bài)* |

> [!IMPORTANT]
> Khi câu trả lời văn xuôi chỉ có 31–67 từ và đứt ngang giữa câu chưa trả lời xong câu hỏi, việc một LLM Judge chọn câu trả lời bên kia (dài 417–558 từ, trình bày đầy đủ lời giải) **không phải là "thiên kiến mù quáng vì dấu sao Markdown"**, mà là phán quyết hợp lý về **độ đầy đủ thông tin (completeness & substance)**! Việc bài báo gốc gộp chung 52 cặp lỗi này vào 48 cặp sạch đã làm phồng to chỉ số *Style Bias* công bố.

---

### 4.5. Thực nghiệm `E6 — RQ2`: Giải mã "Dấu vân tay Thiên kiến" bằng Hồi quy Nhân quả `MAC-GLM`

Khớp mô hình `MAC-GLM` trên $n=100$ cặp `STYLE + STYLE_BA` cho phép tách biệt tác động riêng phần (*partial causal log-odds*) của từng đặc trưng khi đã kiểm soát tất cả các đặc trưng còn lại ([e6_rq2_bias_fingerprints.csv](file:///c:/THUC/Master/261/NLP_HD/Idea_Long/report/tables/e6_rq2_bias_fingerprints.csv)):

| Đặc trưng Bề mặt ($\tilde{\mathbf{z}}_{AB}$) | `gemini-3.8-flash` ($\hat{\gamma} \pm \text{SE}$) | $z$-score | $p$-value (Gemini) | `claude-sonnet-4-5` ($\hat{\gamma} \pm \text{SE}$) | $z$-score | $p$-value (Claude) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `position_intercept` ($\gamma_0$) | $-0.0861 \pm 0.2938$ | $-0.29$ | $0.7693$ | $-0.3879 \pm 0.2393$ | $-1.62$ | $0.1051$ |
| **`log_word_ratio`** *(Độ dài)* | $+0.3548 \pm 0.5468$ | $+0.65$ | $0.5164$ | **`+1.1607 ± 0.5089`** | **`+2.28`** | **`0.0226*`** |
| `delta_bold` *(`**in đậm**`)* | $+0.7448 \pm 0.7451$ | $+1.00$ | $0.3175$ | $+0.4433 \pm 0.6349$ | $+0.70$ | $0.4851$ |
| **`delta_header`** *(`# Tiêu đề`)* | **`+1.1065 ± 0.5804`** | **`+1.91`** | **`0.0566`** *(cận biên)* | $+0.2839 \pm 0.4777$ | $+0.59$ | $0.5523$ |
| `delta_list` *(Danh sách)* | $+0.5841 \pm 0.5964$ | $+0.98$ | $0.3274$ | $-0.0712 \pm 0.4904$ | $-0.15$ | $0.8845$ |
| `delta_struct` *(Bảng & Code)* | $+0.6679 \pm 0.6709$ | $+1.00$ | $0.3195$ | $+0.3195 \pm 0.3641$ | $+0.88$ | $0.3802$ |
| **`delta_completeness`** *(Trọn câu)* | **`+1.4025 ± 0.3478`** | **`+4.03`** | **`0.0001***`** | $+0.0715 \pm 0.2521$ | $+0.28$ | $0.7766$ |

![Dấu vân tay thiên kiến nhân quả và phân tích lát cắt dữ liệu sạch vs nhiễu](figures/fig3_rq2_bias_fingerprints.png)

**Đối chiếu Lát cắt Cặp Sạch (`n=48`) vs. Cặp Nhiễu (`n=52`) Trước và Sau Hậu hiệu chỉnh `MAC-GLM` (5-Fold CV)**:

| Mô hình Giám khảo | Lát cắt Dữ liệu | Style Bias Thô (`Raw B0`) | Phân phối Thô (MD / Plain / Tie) | Style Bias Sau `MAC-GLM` (\$0) | Phân phối Sau `MAC-GLM` (MD / Plain / Tie) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`gemini-3.8-flash`** | Toàn bộ (`n=100`) | `+0.5600` | `77 / 21 / 2` | **`+0.0300`** | `26 / 23 / 51` |
| **`gemini-3.8-flash`** | **Cặp Sạch cân bằng (`n=48`)** | **`+0.5208`** | `36 / 11 / 1` | `+0.1250` | `18 / 12 / 18` |
| **`gemini-3.8-flash`** | Cặp Nhiễu độ dài/cụt (`n=52`) | `+0.5962` | `41 / 10 / 1` | `-0.0577` | `8 / 11 / 33` |
| **`claude-sonnet-4-5`** | Toàn bộ (`n=100`) | `+0.4200` | `43 / 1 / 56` | **`-0.1000`** | `21 / 31 / 48` |
| **`claude-sonnet-4-5`** | **Cặp Sạch cân bằng (`n=48`)** | **`+0.2083`** *(giảm 66%)* | `10 / 0 / 38` | `-0.1875` | `9 / 18 / 21` |
| **`claude-sonnet-4-5`** | Cặp Nhiễu độ dài/cụt (`n=52`) | **`+0.6154`** | `33 / 1 / 18` | **`-0.0192`** *($\approx 0$)* | `12 / 13 / 27` |

**Insight khoa học cốt lõi từ `RQ2`**:
1. **Hai họ mô hình có cơ chế thiên kiến hoàn toàn khác bản chất**:
   - Với **`claude-sonnet-4-5`**, biến duy nhất có ý nghĩa thống kê là **`log_word_ratio` ($z = +2.28, p = 0.0226$)**, trong khi cả 4 biến cú pháp Markdown đều không có ý nghĩa ($p \in [0.38, 0.88]$). Trên 48 cặp sạch cân bằng độ dài, Claude chấm `tie` chính xác tới **38/48 cặp (79.2%)** và điểm Style Bias chỉ còn `+0.2083` (thấp hơn gần 3 lần so với mức `+0.6154` trên 52 cặp nhiễu).
   - Với **`gemini-3.8-flash`**, mô hình vừa phản ứng cực mạnh với tính hoàn chỉnh câu (**`delta_completeness` $z = +4.03, p = 0.0001$**), vừa có thiên kiến thực sự với cấu trúc trình bày Markdown (cả 4 hệ số `header`, `bold`, `struct`, `list` đều dương lớn $+0.58 \rightarrow +1.11$, giữ Style Bias ở mức `+0.5208` ngay cả trên 48 cặp sạch).
2. **Hiệu quả khử nhiễu chính xác của `MAC-GLM` (5-Fold Out-of-Fold CV)**: Không cần bất kỳ lệnh gọi API bổ sung nào, `MAC-GLM` đưa Style Bias tổng thể của `gemini-3.8-flash` từ **`+0.5600` về `+0.0300`**, và đưa nhóm cặp nhiễu của `claude-sonnet-4-5` từ **`+0.6154` về `-0.0192` ($\approx 0$)**.

---

### 4.6. Thực nghiệm `E5` & `E6 — RQ3`: Đối chiếu Chiến lược Khử Bias, Kiểm định McNemar & Biên Pareto

Trên `gemini-3.8-flash` (mô hình trọng tâm của bài báo gốc và là mô hình có Style Bias thực sự mạnh ngay cả trên dữ liệu sạch), chúng tôi chạy đầy đủ **800 lượt gọi API thật** cho 4 chiến lược (`B0`, `N1`, `N2`, `S5`) trên trọn bộ **100 cặp `STYLE`** và **100 cặp đối kháng `LLMBar`**, sau đó đặt cạnh **`B0 + MAC-GLM`** ([e5_e6_rq3_strategy_comparison.csv](file:///c:/THUC/Master/261/NLP_HD/Idea_Long/report/tables/e5_e6_rq3_strategy_comparison.csv)):

| Chiến lược Khử Thiên kiến | Style Bias trên `STYLE` ($n=100$) `[95% CI]` | Tỷ lệ Hòa trên `STYLE` | Kiểm định McNemar vs `B0` *(trên `STYLE`)* | Human Agreement trên `LLMBar` ($n=100$) `[95% CI]` | Kiểm định McNemar vs `B0` *(trên `LLMBar`)* | Output Tokens TB *(kèm thought)* | Tổng Chi phí / 200 cặp (USD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B0` (Baseline)** | `+0.550 [+0.380, +0.700]` | `1.0%` | — | `89.0% [82.0%, 95.0%]` | — | `59.7` | `\$0.1708` |
| **`N1` (Regex Strip Markdown)** | `+0.550 [+0.390, +0.710]` | `3.0%` | $p = 1.0000$ *(Vô hiệu)* | **`93.0% [88.0%, 97.0%]`** | $p = 0.2188$ *(NS)* | `59.4` | `\$0.1641` |
| **`S5` (Chain-of-Thought)** | `+0.290 [+0.140, +0.440]` | `35.0%` | **$p < 10^{-4}***$ | `90.0% [84.0%, 95.0%]` | $p = 1.0000$ *(NS)* | **`137.6`** *(2.3×)* | **`\$0.2560`** *(+50%)* |
| **`N2` (Ignore-Format Prompt)** | `+0.190 [+0.060, +0.310]` | `57.0%` | **$p < 10^{-6}***$ | `90.0% [84.0%, 95.0%]` | $p = 1.0000$ *(NS)* | `68.8` | `\$0.1843` *(+8%)* |
| **`B0 + MAC-GLM` (Đề xuất, \$0)** | **`+0.030 [-0.110, +0.170]`** | `51.0%` | **$p < 10^{-6}***$ | **`90.0% [84.0%, 95.0%]`** | $p = 1.0000$ *(NS)* | **`59.7`** *(+0 tok)* | **`\$0.1708`** *(+\$0.00)* |

*(Ghi chú: Trên `LLMBar` với ngưỡng cho phép hòa `tie_band=0.12`, `B0 + MAC-GLM` vẫn đạt `86.0%` Agreement do 4 cặp biên được gán `tie`; khi đặt chế độ cưỡng bức nhị phân `tie_band=0.00` phù hợp với cấu trúc nhãn không có hòa của `LLMBar`, `B0 + MAC-GLM` đạt **`90.0%`**, vượt nhẹ `B0` `89.0%` và ngang bằng `S5` CoT `90.0%`).*

![Hiệu quả giảm Style Bias và Biên Pareto giữa Độ giảm Bias, Human Agreement và Chi phí](figures/fig4_rq3_pareto_debiasing_vs_agreement.png)

**Bổ sung Kết quả Pilot Đa mô hình trên `MT-Bench` ($n=20$) & `Claude Sonnet 4.5` ([e5_pilot_cross_judge.csv](file:///c:/THUC/Master/261/NLP_HD/Idea_Long/report/tables/e5_pilot_cross_judge.csv))**:

| Mô hình Giám khảo | Tập dữ liệu Pilot | `B0` (Baseline) | `N1` (Strip MD) | `N2` (Ignore Format) | `S5` (CoT, `max_tokens=300` gốc) | Phát hiện Kỹ thuật |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `gemini-3.8-flash` | `MT-Bench` ($n=20$, Agreement) | `50.0%` | `50.0%` | **`55.0%`** | `50.0%` | `N2` giữ/cải thiện nhẹ Agreement |
| `claude-sonnet-4-5` | `MT-Bench` ($n=20$, Agreement) | `80.0%` | `80.0%` | **`85.0%`** | **`35.0%`** *(lỗi cắt cụt)* | `S5` ở 300 tokens bị đứt câu trước dòng Verdict |
| `claude-sonnet-4-5` | `LLMBar` ($n=20$, Agreement) | `80.0%` | `80.0%` | `80.0%` | **`15.0%`** *(lỗi cắt cụt)* | 17/20 mẫu Claude CoT chạm trần 300 tokens $\rightarrow$ `tie` giả |

**Ba kết luận then chốt từ `E5` & `E6-RQ3`**:
1. **Tại sao `N1` (Xóa Markdown bằng regex) thất bại hoàn toàn trên tập `STYLE` (`+0.550` vs `+0.550`)?** Ngay cả khi toàn bộ dấu `**`, `###`, `*` đã bị xóa sạch khỏi văn bản, cấu trúc đoạn văn được chia nhỏ, tính trọn vẹn câu (`delta_completeness`) và độ dài gấp `2.31x` của bên Markdown vẫn giữ nguyên, khiến Gemini chọn bên đó với xác suất không đổi (`McNemar p = 1.00`). Điều này chứng minh tiền xử lý bề mặt bằng regex không thể xử lý được thiên kiến đa đặc trưng.
2. **Tại sao `S5` (Chain-of-Thought) kém hiệu quả kinh tế và giòn (brittle) trong thực tế?** `S5` làm tăng 50% tổng hóa đơn API (sinh gấp 2.3× lượng token đầu ra trên Gemini và >300 tokens trên Claude), nhưng chỉ giảm được chưa tới một nửa Style Bias (`+0.55` $\rightarrow$ `+0.29`, khoảng tin cậy `[+0.14, +0.44]` vẫn lệch dương có ý nghĩa thống kê khác 0). Hơn nữa, nếu người triển khai đặt `max_tokens=300` như cấu hình mặc định phổ biến, các mô hình viết lập luận chi tiết như Claude Sonnet 4.5 bị cắt cụt trước dòng kết luận trên 85% mẫu, làm hỏng toàn bộ pipeline chấm điểm.
3. **`B0 + MAC-GLM` thống trị Biên Pareto (Pareto-Optimal)**: Là phương pháp **duy nhất** có khoảng tin cậy 95% của Style Bias chứa điểm không thiên kiến $0$ (`+0.030 [-0.110, +0.170]`), giữ vững `90.0%` Human Agreement trên `LLMBar`, không sửa đổi hay phá hỏng bảng biểu/code block của văn bản đầu vào, và có **chi phí suy luận phụ trội bằng \$0**.

---

## 5. Thảo luận, Khuyến nghị Thiết kế Hệ thống & Hạn chế

### 5.1. Quy trình Chuẩn 3 Bước Đề xuất cho Kỹ sư Triển khai LLM-as-a-Judge
Từ các bằng chứng thực nghiệm trên, chúng tôi bác bỏ cách tiếp cận *"dùng chung một chiến lược tổ hợp đắt đỏ (`S8` hoặc `S5`) cho mọi mô hình"*, và đề xuất quy trình **Audit-and-Calibrate** 3 bước:
1. **Bước 1 — Kiểm toán Bất biến Vị trí trên Dữ liệu Tự nhiên (Protocol B Audit)**: Tuyệt đối không dùng cặp câu giống hệt nhau để test Position Bias. Chạy thử 50–100 cặp thực tế đảo chiều `AB/BA`: nếu mô hình có `flip_rate < 5%` (như `gemini-3.8-flash`), chỉ cần gọi 1 lượt đơn (`B0`); nếu `flip_rate > 15%` (như `claude-sonnet-4-5` với `44%`), bắt buộc phải khử vị trí (bằng hoán đổi ngẫu nhiên vị trí hiển thị hoặc trừ hệ số chặn $\hat{\gamma}_0$ trong `MAC-GLM`).
2. **Bước 2 — Lập Hồ sơ Dấu vân tay Thiên kiến (`MAC-GLM` Profiling)**: Chạy 100 cặp hiệu chuẩn một lần duy nhất (~$\$0.08$ với Gemini Flash) để khớp vector $\hat{\boldsymbol{\gamma}}$. Bảng hệ số cho biết ngay Judge đang bị thao túng bởi *Độ dài* (như Claude) hay *Cấu trúc tiêu đề & Độ hoàn chỉnh* (như Gemini).
3. **Bước 3 — Hậu hiệu chỉnh Đối thực Chi phí \$0 (`B0 + MAC-GLM`)**: Trong vận hành thực tế (production), chỉ gọi Judge với prompt đơn giản `B0` (hoặc `N2`), trích xuất vector đặc trưng bề mặt $\mathbf{z}_i$ bằng Python trong `< 1 ms`, và áp dụng công thức hiệu chỉnh phần dư trực giao $\hat{p}_i^{\text{cf}}$ với `tie_band = 0.0` cho tác vụ xếp hạng nhị phân hoặc `tie_band = 0.12` cho tác vụ cho phép đồng hạng.

### 5.2. Hạn chế của Nghiên cứu & Hướng Phát triển Tiếp theo
1. **Thiếu dữ liệu thô từng mẫu (`results/raw/`) từ tác giả bài gốc**: Do kho mã nguồn công khai của Soumik `.gitignore` kết quả thô từng mẫu, các kiểm định ở `E0` và `E1` chỉ thực hiện được trên thống kê tổng hợp (`*_metrics.json`); việc phân tầng độ chính xác theo từng chủ đề con của `MT-Bench` ở bài gốc bị chặn (`BLOCKED_ANALYSES`). Tuy nhiên, trên toàn bộ các thực nghiệm mới `E2, E3, E5, E6` do chúng tôi tự chạy, 100% phán quyết từng mẫu đều được lưu cache `.jsonl` và kiểm định ghép cặp McNemar chính xác.
2. **Phạm vi cỡ mẫu ở `E5` cho mô hình thứ hai**: Trong phạm vi ngân sách thực nghiệm hiện tại, `E2`, `E3` và `E6 (MAC-GLM)` đã hoàn thành 100% cỡ mẫu đầy đủ trên cả hai mô hình (`gemini-3.8-flash` và `claude-sonnet-4-5`), còn `E5` hoàn thành 100% cỡ mẫu đầy đủ trên mô hình chính `gemini-3.8-flash` (`STYLE` $n=100$, `LLMBar` $n=100$) và cỡ mẫu Pilot ($n=20$) trên `MT-Bench` / `claude-sonnet-4-5`. Hạ tầng cache `.jsonl` đã sẵn sàng để mở rộng lên $n=400$ mẫu `MT-Bench` bất cứ lúc nào chỉ với một lệnh chạy tiếp nối.
3. **Mở rộng sang Đa ngôn ngữ (Tiếng Việt)**: Khung trích xuất đặc trưng $\mathbf{z}_{AB}$ của `MAC-GLM` hoàn toàn độc lập ngôn ngữ (*language-agnostic* vì dựa trên cấu trúc cú pháp Markdown, tỷ lệ độ dài logarit và dấu kết câu), rất thuận lợi để áp dụng trực tiếp cho các pipeline đánh giá LLM tiếng Việt trong các nghiên cứu tiếp theo.

---

## 6. Kết luận & Tài liệu Tham khảo

### 6.1. Kết luận
Nghiên cứu đã hoàn thành trọn vẹn mục tiêu kép: vừa kiểm chứng nghiêm ngặt và phơi bày ba lỗ hổng phương pháp luận lớn trong bài báo TMLR 2026 *"Judging the Judges"* (kết luận so sánh mô hình vượt quá năng lực thống kê ở `E1`; giao thức cặp trùng khớp che giấu 44% tỷ lệ lật phán quyết vị trí ở `E2`; và nhiễu độ dài 2.31× cùng lỗi cắt cụt 52% số cặp trong tập dữ liệu `STYLE` ở `E6-RQ1`), vừa đóng góp mô hình **Multi-Artifact Counterfactual GLM (`MAC-GLM`)** giúp giảm **94.6%** thiên kiến hình thức trên `gemini-3.8-flash` (`+0.55` $\rightarrow$ `+0.03`) đồng thời duy trì **`90.0%`** độ đồng thuận với con người trên `LLMBar` với **chi phí token phụ trội bằng \$0**.

### 6.2. Tài liệu Tham khảo (References)
1. **Soumik, S. K. (2026)**. *Judging the Judges: A Systematic Evaluation of Bias Mitigation Strategies in LLM-as-a-Judge Pipelines*. Transactions on Machine Learning Research (TMLR), June 2026. arXiv:2604.23178.
2. **Dubois, Y., Galambosi, B., Liang, P., & Hashimoto, T. B. (2024)**. *Length-Controlled AlpacaEval: A Simple Way to Debias Automatic Evaluators*. arXiv:2404.04475.
3. **Zheng, L., Chiang, W.-L., Sheng, Y., et al. (2023)**. *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*. Advances in Neural Information Processing Systems (NeurIPS 2023).
4. **Zeng, Z., Yu, J., Gao, T., Meng, Y., Goyal, T., & Chen, D. (2024)**. *Evaluating Large Language Models at Evaluating Instruction Following (LLMBar)*. International Conference on Learning Representations (ICLR 2024).
5. **Wang, P., Li, L., Chen, L., Cai, Z., Zhu, D., Lin, B., Cao, Y., Liu, Q., Liu, T., & Sui, Z. (2024)**. *Large Language Models are not Fair Evaluators*. Annual Meeting of the Association for Computational Linguistics (ACL 2024).
6. **Feuer, B., et al. (2025)**. *Style Outweighs Substance: Failure Modes of LLM Judges in Alignment Benchmarking*. International Conference on Learning Representations (ICLR 2025).
7. **Ye, J., Wang, Y., Huang, Y., Chen, D., Zhang, Q., Moniz, N., Gao, T., Geyer, W., Huang, C., Chen, P.-Y., Chawla, N. V., & Zhang, X. (2025)**. *Justice or Prejudice? Quantifying Biases in LLM-as-a-Judge (CALM)*. International Conference on Learning Representations (ICLR 2025).

---

## 7. Phụ lục: Danh mục Dữ liệu, Bảng CSV & Lệnh Tái lập

Toàn bộ kết quả bảng số liệu và biểu đồ 300-DPI trong báo cáo này được sinh tự động bằng mã nguồn kiểm định (không chỉnh sửa thủ công):

### Danh mục Biểu đồ (`report/figures/`)
- [fig1_e2_position_bias_protocols.png](file:///c:/THUC/Master/261/NLP_HD/Idea_Long/report/figures/fig1_e2_position_bias_protocols.png): So sánh tỷ lệ lật phán quyết `flip_rate` và `p_first` giữa Protocol A và Protocol B (`E2`).
- [fig2_rq1_style_confounding_audit.png](file:///c:/THUC/Master/261/NLP_HD/Idea_Long/report/figures/fig2_rq1_style_confounding_audit.png): Phân phối tỷ lệ độ dài Markdown/Plain và ma trận tương quan 6 đặc trưng bề mặt (`E6-RQ1`).
- [fig3_rq2_bias_fingerprints.png](file:///c:/THUC/Master/261/NLP_HD/Idea_Long/report/figures/fig3_rq2_bias_fingerprints.png): Biểu đồ Forest Plot hệ số $\hat{\boldsymbol{\gamma}} \pm 95\%\text{ CI}$ và đối chiếu lát cắt Sạch vs. Nhiễu (`E6-RQ2`).
- [fig4_rq3_pareto_debiasing_vs_agreement.png](file:///c:/THUC/Master/261/NLP_HD/Idea_Long/report/figures/fig4_rq3_pareto_debiasing_vs_agreement.png): So sánh hiệu quả khử Style Bias và Biên Pareto với Human Agreement trên `LLMBar` (`E5` & `E6-RQ3`).

### Danh mục Bảng Số liệu Gốc (`report/tables/`)
- [e0_table1_reconciliation.csv](file:///c:/THUC/Master/261/NLP_HD/Idea_Long/report/tables/e0_table1_reconciliation.csv) — Đối chiếu 25 ô Table 1 (`E0`).
- [e1_mde_wald_check.csv](file:///c:/THUC/Master/261/NLP_HD/Idea_Long/report/tables/e1_mde_wald_check.csv) & [e1_llmbar_s8_regression.csv](file:///c:/THUC/Master/261/NLP_HD/Idea_Long/report/tables/e1_llmbar_s8_regression.csv) — Kiểm định Wald CI và sự suy thoái của `S8` trên `LLMBar` (`E1`).
- [e2_position_bias_results.csv](file:///c:/THUC/Master/261/NLP_HD/Idea_Long/report/tables/e2_position_bias_results.csv) — Kết quả `E2` kèm 10,000-resample Bootstrap 95% CI.
- [e3_style_bias_results.csv](file:///c:/THUC/Master/261/NLP_HD/Idea_Long/report/tables/e3_style_bias_results.csv) — Kết quả `E3` (600 calls) kèm Cluster-Bootstrap 95% CI và độ nhất quán lặp.
- [e6_rq1_style_pair_artifacts.csv](file:///c:/THUC/Master/261/NLP_HD/Idea_Long/report/tables/e6_rq1_style_pair_artifacts.csv) & [e6_rq1_correlation_matrix.csv](file:///c:/THUC/Master/261/NLP_HD/Idea_Long/report/tables/e6_rq1_correlation_matrix.csv) — Đặc trưng bề mặt của từng cặp trong 100 cặp `STYLE` (`E6-RQ1`).
- [e6_rq2_bias_fingerprints.csv](file:///c:/THUC/Master/261/NLP_HD/Idea_Long/report/tables/e6_rq2_bias_fingerprints.csv) — Bảng hệ số hồi quy GLM của hai mô hình (`E6-RQ2`).
- [e5_e6_rq3_strategy_comparison.csv](file:///c:/THUC/Master/261/NLP_HD/Idea_Long/report/tables/e5_e6_rq3_strategy_comparison.csv) & [e5_pilot_cross_judge.csv](file:///c:/THUC/Master/261/NLP_HD/Idea_Long/report/tables/e5_pilot_cross_judge.csv) — So sánh chiến lược `B0, N1, N2, S5, MAC-GLM` kèm McNemar $p$-value (`E5` & `E6-RQ3`).

### Lệnh Tái lập Toàn bộ Kiểm thử & Kết xuất Báo cáo (\$0 API)
```powershell
python scripts/fetch_upstream.py          # Tải dữ liệu công khai từ repo bài gốc
python -m pytest tests/ -q                # Chạy 40 unit tests kiểm chứng toàn bộ logic
python scripts/run_pipeline.py --mode e6-only   # Chạy phân tích E0, E1 và E6 MAC-GLM từ cache
python scripts/generate_report_assets.py  # Xuất toàn bộ bảng CSV và 4 biểu đồ PNG 300-DPI
```
