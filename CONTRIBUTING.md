# Hướng dẫn làm việc trên repo này (cho người mới + AI)

Đọc `docs/MASTER_PLAN.md` trước — file đó nói dự án này là gì và đang ở bước nào. File này nói **cách làm cụ thể**: quy tắc bắt buộc, cách data hoạt động, và thứ tự chạy từng phase.

## 1. Quy tắc bắt buộc (áp dụng cho cả người và AI assistant)

1. **Không bịa số liệu hoặc cấu trúc file.** Chưa biết định dạng dữ liệu thì viết code khám phá trước (đọc vài dòng, in ra schema), không đoán rồi viết thẳng logic dựa trên đoán đó.
2. **Logic nằm trong `src/`, notebook chỉ gọi hàm.** Một notebook không được chứa quá vài dòng xử lý — nếu thấy mình viết loop/if phức tạp trong cell, dừng lại, chuyển vào `src/experiments/` hoặc `src/`, viết test, rồi mới gọi từ notebook.
3. **Mọi lời gọi API thật phải:**
   - Ghi cache từng mẫu ra file `.jsonl` (append, không ghi đè) — để phiên Colab bị ngắt vẫn resume được từ cache, không gọi lại.
   - Có trần ngân sách (`budget_usd` + `cost_model`) — chặn **trước** khi vượt, không phải cảnh báo sau.
   - Có retry + backoff cho lỗi tạm thời (503/429/timeout), fail ngay cho lỗi thật (sai key, 400).
   - Có timeout — không được để một request treo vô thời hạn.
   
   Hạ tầng này đã có sẵn trong `src/experiments/common.py` (`run_cached_calls`) — **dùng lại nó**, đừng viết loop gọi API mới từ đầu.
4. **Key chỉ lấy từ Colab Secrets hoặc biến môi trường** (`src/judges/clients.py::get_secret`). Không bao giờ dán key vào cell hay commit vào file.
5. **Mỗi hàm xử lý/tính toán phải có chế độ `--dry-run`/`dry_run=True`** không gọi API thật (dùng `build_judge("dry-run", dry_run=True)`), và phải chạy thử dry-run **trước** khi chạm vào key thật.
6. **Mỗi bước phải có test hoặc kiểm tra chấp nhận rõ ràng.** Viết test trong `tests/` dùng judge giả (xem các `ScriptedJudge`/`FakeTranslatorJudge` có sẵn làm mẫu) — không cần gọi API thật để test logic. Chạy `python -m pytest tests/ -q` phải pass trước khi coi bước đó là xong.
7. **Xong một bước thì dừng, không tự ý làm sang bước kế** trừ khi được yêu cầu rõ ràng. Báo cáo kết quả, chờ xác nhận.
8. **Phán quyết không đọc được không được đoán.** Mọi judge phải trả `JudgeVerdict.parse_ok`; dùng `parse_verdict` (không `startswith`). Trước khi diễn giải tỷ lệ `tie`, chạy `parse_failure_rate` trên cache.
9. **Phép chia fold phải theo nhóm** khi dữ liệu có cặp hoán vị (`STYLE`/`STYLE_BA`): dùng `make_group_folds`, không dùng `array_split` trên danh sách thô.
10. **Báo cáo phải nêu loại kiểm định** (ghép cặp hay không, có hiệu chỉnh bội hay không) và không viết "chứng minh"/"thống trị" khi bằng chứng chỉ là gợi ý.
11. **AI assistant không tự ý `git commit`** trừ khi chủ repo yêu cầu rõ ràng. Sửa file thoải mái, nhưng để người review diff rồi tự commit/push.

## 2. Cách bắt đầu (môi trường mới, máy mới, hoặc Colab)

```bash
git clone https://github.com/m00nLeo/judging-the-judges-study.git
cd judging-the-judges-study
pip install -r requirements.txt   # numpy, pandas, scipy, PyYAML, matplotlib, openai, pytest
bash scripts/fetch_upstream.sh   # tải lại data công khai từ repo tác giả — xem mục 3
python -m pytest tests/ -q        # 122 test, phải pass hết trước khi chạy bất kỳ notebook nào
```

Trên Colab, thêm key vào **Secrets** (icon 🔑 bên trái) trước khi chạy cell nào gọi API thật. Mặc định mọi judge đi qua OpenRouter nên chỉ cần **`OPENROUTER_API_KEY`** (cũng đọc được từ biến môi trường hoặc file `.env` gitignored ở thư mục gốc). Các key riêng (`GOOGLE_API_KEY`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GROQ_API_KEY`) chỉ là phương án dự phòng khi không có key OpenRouter; khi đó cần cài thêm SDK tương ứng (`anthropic`, `google-genai`).

## 3. Các loại file data và cách xử lý

| Thư mục/file | Là gì | Có commit không? | Lấy/tạo lại bằng cách nào |
| --- | --- | --- | --- |
| `data/upstream/` | Mirror các file **công khai** từ repo tác giả (aggregated metrics, controlled_pairs.jsonl, mt_bench.jsonl, llmbar.jsonl, configs, table CSV) | **Không** — `.gitignore` | `bash scripts/fetch_upstream.sh` (chỉ tải GitHub raw công khai, không cần key, miễn phí) |
| `config.yaml` | Seed, trần ngân sách, judge mặc định, cỡ mẫu từng phase | **Có** — không chứa key | Sửa trực tiếp, không có key thật trong này |
| `results/` (toàn bộ) | Output API thật: cache jsonl của E2/E3/E5 (mỗi dòng có `verdict_raw`, `parse_ok`, `raw_text`, token, cost) | **Không** — `.gitignore` toàn bộ thư mục | Sinh ra khi chạy `scripts/run_pipeline.py` hoặc notebook. **Cache là bằng chứng gốc của mọi số trong báo cáo E2–E6**: sau mỗi lần chạy thật, nén và lưu riêng (ví dụ đính kèm GitHub Release hoặc ổ đĩa của nhóm); không có nó thì `generate_report_assets.py` không sinh lại được bảng/hình E2–E6 |
| `report/` | Báo cáo (`BAO_CAO_DAY_DU.md`), tóm tắt (`findings.md`), bảng CSV, hình | Có | Bảng/hình sinh bằng `python scripts/generate_report_assets.py`; không sửa tay số liệu |
| `tests/` | Test, dùng judge giả | Có | — |
| `src/`, `notebooks/`, `docs/`, `scripts/` | Code + tài liệu | Có | — |

**Vì sao `data/upstream/` không commit**: đó là bản sao của repo người khác, tải lại được bất cứ lúc nào, commit vào sẽ làm phình repo không cần thiết và không phải nội dung gốc của dự án này.

**Vì sao `results/` không commit**: chứa output API thật gắn với một lần chạy cụ thể — không phải code, dễ phình repo, và có thể chứa văn bản do model sinh ra. Nhưng vì đó là bằng chứng gốc của báo cáo nên **phải được lưu trữ ở nơi khác** (xem bảng trên), không được để mất.

## 4. Thứ tự chạy các phase (xem `docs/MASTER_PLAN.md` mục 3 để biết trạng thái hiện tại)

Mọi notebook từ 03 trở đi đều theo đúng 1 khuôn: **dry-run (0 đồng) → pilot (mẫu nhỏ, kiểm tra cost/chất lượng) → full**. Không bỏ qua bước nào, kể cả khi đã quen.

1. `00_setup_and_data_audit.ipynb` — không API, chạy để xác nhận cache tác giả còn tải được.
2. `01_E0_recompute_from_cache.ipynb`, `02_E1_power_and_strata.ipynb` — không API.
3. `03_E2_position_bias_protocols.ipynb` — API, 2 judge mặc định (`config.yaml` → `judges.e2_position_bias`).
4. `04_E3_style_bias_new_judges.ipynb` và `05_E5_format_normalization.ipynb` — độc lập nhau, có thể làm song song.
5. `06_E6_counterfactual_glm_debiasing.ipynb` — không API ($0): RQ1 chạy trên dữ liệu gốc; RQ2/RQ3 cần cache E3/E5.
6. Tổng hợp: `python scripts/generate_report_assets.py` sinh bảng/hình trong `report/`; cập nhật `report/findings.md` và `report/BAO_CAO_DAY_DU.md` theo số mới.

Có thể chạy cả pipeline bằng `python scripts/run_pipeline.py --mode dry-run | pilot | full | e6-only` thay cho notebook.

> Nhánh E4 (nghiên cứu tiếng Việt với người gán nhãn) đã được **bỏ khỏi dự án**; nếu thấy tham chiếu `e4`/`vietnamese` còn sót lại thì đó là di tích, có thể xóa.

Mỗi notebook ghi rõ trong markdown cell đầu: cần secret nào, cost dự kiến, và cần gửi file gì lại sau khi chạy xong.

## 5. Khi đổi judge mặc định

Sửa `config.yaml` → mục `judges.*` và `cost_per_1k_tokens.*`. Model id phải khớp đúng prefix mà `src/judges/clients.py::build_judge()` nhận diện (`claude-`, `gpt-`, `gemini-`, `llama-`) — thêm provider mới thì thêm cả class `*Judge` tương ứng (với endpoint tương thích OpenAI, copy `OpenRouterJudge`/`GroqJudge` làm mẫu; nhớ kiểm key **trước** khi import SDK). Nếu đổi model, thêm bảng giá vào `cost_per_1k_tokens` — giá không được thấp hơn giá thật, nếu không trần ngân sách đếm thiếu.
