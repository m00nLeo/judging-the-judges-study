# Tóm tắt Kết quả (đã hiệu đính và chạy lại trên cache thật, 2026-12-15)

**Dự án**: Tái hiện, phản biện và phân tích thiên kiến cho LLM-as-a-Judge
**Bài đối chiếu**: *Judging the Judges* (Sadman Kabir Soumik, TMLR 2026, arXiv:2604.23178)
**Judge dùng**: `google/gemini-3.8-flash`, `anthropic/claude-sonnet-4.5` (qua OpenRouter)

File này là bản tóm tắt ngắn. Phân tích đầy đủ, bảng số liệu và các lưu ý phương pháp luận nằm ở [BAO_CAO_DAY_DU.md](BAO_CAO_DAY_DU.md); số liệu gốc ở [tables/](tables/).

> **Trạng thái số liệu.** Toàn bộ bảng và hình đã được sinh lại bằng `python scripts/generate_report_assets.py` trên cache API thật. Ước lượng điểm của E2/E3/E5/GLM trùng với bản trước; chỉ các số hậu hiệu chỉnh `MAC-GLM` (nay dùng 5-fold CV chia theo nhóm cặp/hoán vị) và các khoảng tin cậy (nay bootstrap theo cụm) thay đổi. Cache `results/` bị `.gitignore`, cần lưu trữ riêng.

## 1. Kiểm toán thống kê bài gốc (E0, E1 — không tốn API)

- **E0**: 25/25 ô Table 1 (5 mô hình × 5 chiến lược) khớp với `results/aggregated/*_metrics.json` (dung sai ≤ 0.005). Tỷ lệ `tie` của Claude Sonnet 4 trên MT-Bench giảm từ **32.75%** (`S1`) xuống **12.50%** (`S8`): mức tăng Agreement của `S8` đi kèm việc ép giảm hòa.
- **E1 / W2**: nửa độ rộng CI Wald ở N=400 (~4.8 điểm) khớp 25/25 CI công bố.
- **E1 / W7**: `Gemini 2.5 Flash + S8` (0.710) vs `Claude Sonnet 4 + S8` (0.695): CI chồng lấn 7.5 điểm; z-test **không ghép cặp** cho p = 0.6426. Kết luận: **chưa đủ bằng chứng** cho "mô hình tầm trung vượt đầu bảng" (McNemar ghép cặp cần dữ liệu từng mẫu mà tác giả không công bố).
- **S8 trên LLMBar** (`S8` − `B0`, n≈200, z-test không ghép cặp): Gemini 2.5 Pro −7.0 (p=0.080), GPT-4o −8.1 (p=0.082), **Llama 3.3-70B −13.0 (p=0.008)**, Gemini 2.5 Flash +1.0, Claude Sonnet 4 +4.0. Chỉ Llama giảm có ý nghĩa thống kê; hai mô hình còn lại ở mức biên.

## 2. Position bias: hai giao thức (E2, W9)

| Judge | Protocol A (50 cặp trùng nhau) | Protocol B (100 cặp MT-Bench) |
| :--- | :---: | :---: |
| `gemini-3.8-flash` | `flip_rate` 0.0 (100% `tie`) | `flip_rate` 0.04, `p_first` 0.47 |
| `claude-sonnet-4-5` | `flip_rate` 0.0 (100% `tie`) | `flip_rate` **0.44**, `p_first` **0.26** |

Giao thức của bài gốc (cặp trùng nhau) cho `flip_rate = 0` ở cả hai judge, nhưng trên cặp tự nhiên Claude đảo phán quyết ở 44% số cặp (nghiêng về vị trí thứ hai). Tách riêng đảo vị trí thật (`hard_flip_rate`, chỉ trên cặp mà cả hai chiều đều phân thắng bại): Claude **39.3%** (33/84 cặp), Gemini **1.1%** (1/93 cặp). Lưu ý: `flip_rate` đếm cả trường hợp một chiều hòa/một chiều phân thắng bại (Claude có 10.5% hòa; 3/200 lượt không parse được); một prompt, một nhiệt độ, n=100 — kết luận cho cấu hình này, chưa tổng quát hóa.

## 3. Style bias và chất lượng tập STYLE (E3, E6-RQ1)

- **E3** (100 cặp × 3 lần lặp): `style_bias_score` = **+0.537** [+0.313, +0.743] (Gemini 3.8 Flash), **+0.420** [+0.31, +0.53] (Claude Sonnet 4.5); CI bootstrap theo cụm. Kiểm toán parse: 0 lỗi trên 600 lượt, nên `tie` 56% của Claude là thật. Khi phá hòa Claude chọn bên Markdown 129/132 lần.
- **RQ1**: 100 cặp `STYLE` thực chất là 50 mục × 2 thứ tự. 74% cặp có bên Markdown dài hơn (trung bình 2.31×, tối đa 13.06×); 52% cặp có ít nhất một bên bị cắt cụt giữa câu, trong đó **22% bất đối xứng** (16 cặp Markdown bị cắt, 6 cặp văn xuôi bị cắt) và 30% cắt cả hai bên. Cắt cụt không nhất quán thiên về Markdown; nhiễu có hệ thống là chênh lệch độ dài.
- **RQ2** (GLM, p chưa hiệu chỉnh bội): Claude — chỉ `log_word_ratio` có ý nghĩa danh nghĩa (p=0.0226, Holm p=0.249: không còn ý nghĩa sau hiệu chỉnh bội); Gemini — `delta_completeness` (p=0.0001, Holm p=0.0012). Style Bias thô của Claude là +0.615 trên 52 cặp nhiễu so với +0.208 trên 48 cặp sạch; của Gemini vẫn +0.52 trên cặp sạch. Đây là liên hệ quan sát, không phải hiệu ứng nhân quả (GLM học từ chính phán quyết của judge, không có nhãn chất lượng).

## 4. So sánh chiến lược trên Gemini 3.8 Flash (E5, E6-RQ3)

| Chiến lược | Style Bias (STYLE, n=100) [CI 95% theo cụm] | Tỷ lệ hòa | Agreement LLMBar (n=100) | Output token TB | Chi phí / 200 cặp |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `B0` | +0.550 [+0.32, +0.76] | 1% | 89.0% | 59.7 | $0.171 |
| `N1` (xóa Markdown bằng regex) | +0.550 [+0.33, +0.76] (p=1.00) | 3% | 93.0% (p=0.22) | 59.4 | $0.164 |
| `N2` (prompt bỏ qua định dạng) | +0.190 [+0.02, +0.36] | 57% | 90.0% | 68.8 | $0.184 |
| `S5` (CoT) | +0.290 [+0.09, +0.48] | 35% | 90.0% | 137.6 (**2.3×**) | $0.256 |
| `B0 + MAC-GLM` | +0.040 [−0.14, +0.21] | 52% | 90.0% (1 cặp, p=1.00) | 59.7 | $0.171 |

Cách đọc:
- `N1` không đổi Style Bias; `S5` giảm một phần với chi phí +50%; `N2` giảm tốt hơn `S5` nhưng cũng tăng hòa mạnh (57%).
- Công thức hiệu chỉnh của `MAC-GLM` (`p_cf = 0.5 + y − p_art`) **không thể đảo một phán quyết A/B** (chỉ chuyển sang `tie`, hoặc phân giải `tie` có sẵn). Style Bias của nó xuống gần 0 vì hòa tăng 1% → 52%, không phải vì lựa chọn được sửa. Trên 48 cặp sạch của Claude nó còn hiệu chỉnh lố: +0.208 → −0.229 (9 Markdown / 20 văn xuôi / 19 hòa).
- Trên `LLMBar`, `MAC-GLM` hơn `B0` đúng 1 cặp (không có ý nghĩa) và thấp hơn `N1`. Do đó **không** khẳng định nó thống trị Biên Pareto; giá trị đã có bằng chứng của `MAC-GLM` là phần **chẩn đoán** (mục 3, RQ2).
- Pilot: `S5` với `max_tokens=300` bị cắt cụt ở 85% mẫu Claude (Agreement LLMBar tụt 80% → 15%); lượt chạy đầy đủ dùng `max_tokens=1024`.

## 5. Khuyến nghị thực tiễn

1. Đo position bias bằng đảo AB/BA trên **cặp tự nhiên**, không dùng cặp trùng nhau.
2. Luôn báo cáo tỷ lệ hòa cùng Agreement/Style Bias, và tỷ lệ lỗi parse (`parse_failure_rate`) trước khi diễn giải tỷ lệ hòa.
3. Dùng hồ sơ `MAC-GLM` để chẩn đoán judge và gắn cờ cặp có chênh lệch bề mặt lớn. Chỉ áp dụng hậu hiệu chỉnh khi tác vụ chấp nhận đồng hạng, và kiểm chứng trên tập có nhãn chất lượng bằng CV chia theo nhóm.
4. Khi tự sinh dữ liệu kiểm thử thiên kiến, kiểm soát độ dài và loại cặp bị cắt cụt.

## 6. Giới hạn đã biết

- Cache API của E2–E6 nằm ngoài git (`results/` bị `.gitignore`); người khác chỉ tái lập được nếu cache được lưu trữ. Các file `*_full` của Claude (E5) và `mtbench_full` của Gemini chưa chạy hết nên không dùng; E5 của Claude chỉ ở mức pilot (n=20).
- Hai judge, một prompt, một nhiệt độ, n=100 cặp; CI Style Bias đã bootstrap theo cụm, nhưng SE của GLM (RQ2) vẫn coi 100 cặp là độc lập (thực chất 50 mục).
- Kiểm định không ghép cặp ở E1; p-value ở RQ2 đã có cột Holm (chỉ `delta_completeness` của Gemini còn ý nghĩa); tập STYLE không có nhãn chất lượng.
