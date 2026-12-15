# ĐẠI HỌC QUỐC GIA THÀNH PHỐ HỒ CHÍ MINH
## KIỂM CHỨNG THỰC NGHIỆM, PHẢN BIỆN PHƯƠNG PHÁP LUẬN VÀ MÔ HÌNH HẬU HIỆU CHỈNH ĐỐI THỰC ĐA THIÊN KIẾN MAC-GLM CHO HỆ THỐNG LLM-AS-A-JUDGE

Môn học: Cách tiếp cận hiện đại trong xử lý ngôn ngữ tự nhiên (CO5087)

Giảng viên hướng dẫn: Nguyễn Đức Dũng

Học viên thực hiện: Trần Lê Hoàng Long (MSHV: 2570443) và Phùng Ngọc Thức (MSHV: 2570789)

## TÓM TẮT

Cách tiếp cận sử dụng mô hình ngôn ngữ lớn làm giám khảo tự động, thường gọi là LLM-as-a-Judge, đã trở thành công cụ đánh giá phổ biến đối với các bài toán sinh văn bản mở trong xử lý ngôn ngữ tự nhiên hiện đại. Tuy nhiên, độ tin cậy của cách đánh giá này vẫn chịu ảnh hưởng rõ rệt từ các thiên kiến bề mặt như thiên kiến vị trí, thiên kiến độ dài và thiên kiến hình thức trình bày. Trong bài báo công bố tại Transactions on Machine Learning Research năm 2026, Soumik khảo sát chín chiến lược giảm thiên kiến trên năm mô hình và đưa ra ba nhận định đáng chú ý. Tác giả cho rằng thiên kiến vị trí ở các mô hình hiện đại hầu như không đáng kể với tỷ lệ không vượt quá 0.04, thiên kiến ưa thích định dạng Markdown chiếm ưu thế từ 0.10 đến 0.76, và mô hình tầm trung Gemini 2.5 Flash kết hợp chiến lược S8 vượt qua mô hình đầu bảng Claude Sonnet 4.

Nghiên cứu này thực hiện một chương trình kiểm toán thống kê, tái hiện thực nghiệm và đề xuất cải tiến gồm hai giai đoạn từ E0 đến E6. Ở giai đoạn thứ nhất, chúng tôi đối chiếu các tuyên bố trung tâm của bài báo gốc bằng kiểm toán dữ liệu công khai và thực nghiệm mới. Về thống kê, khoảng tin cậy 95% của Gemini 2.5 Flash kèm S8 và Claude Sonnet 4 kèm S8 chồng lấn nhau 7.5 điểm phần trăm và kiểm định z độc lập cho p bằng 0.6426, nên chưa đủ bằng chứng để khẳng định mô hình tầm trung vượt mô hình đầu bảng, trong khi kiểm định McNemar ghép cặp không thể thực hiện vì dữ liệu từng mẫu không công khai. Trên tập đối kháng LLMBar, chiến lược S8 làm giảm độ chính xác từ 7.0 đến 13.0 điểm ở ba trên năm mô hình, nhưng chỉ mức giảm 13.0 điểm của Llama 3.3-70B đạt ý nghĩa thống kê với p bằng 0.008. Về thiên kiến vị trí, giao thức của bài gốc dùng 50 cặp câu trả lời trùng khớp từng ký tự nên cả hai mô hình giám khảo đều chấm hòa toàn bộ 100 lượt và cho tỷ lệ lật bằng 0%. Trên 100 cặp MT-Bench tự nhiên chấm theo hai chiều AB và BA, Gemini 3.8 Flash chỉ đảo phán quyết 4.0% số cặp, còn Claude Sonnet 4.5 đảo 44.0% với khoảng tin cậy 95% từ 34.0% đến 54.0%, trong đó tỷ lệ đảo vị trí cứng đạt 39.3% (33 trên 84 cặp) và chỉ 26.0% lượt chọn câu trả lời đứng trước. Ngoài ra, kiểm toán 100 cặp STYLE gốc cho thấy 74.0% số cặp có câu Markdown dài hơn văn xuôi với tỷ lệ trung bình 2.31 lần và 52.0% số cặp chứa câu bị cắt cụt, nên phép đo thiên kiến hình thức gốc đã bị trộn lẫn với bất đối xứng độ dài và độ hoàn chỉnh.

Ở giai đoạn thứ hai, chúng tôi đề xuất mô hình hồi quy tuyến tính tổng quát đối thực đa đặc trưng mang tên MAC-GLM, phân tích đồng thời vị trí hiển thị, tỷ lệ độ dài, độ hoàn chỉnh câu và bốn đặc trưng Markdown mà không tốn thêm chi phí API. Giá trị rõ nét nhất của MAC-GLM nằm ở khâu chẩn đoán dấu vân tay thiên kiến. Đối với Claude Sonnet 4.5, đặc trưng duy nhất có ý nghĩa danh nghĩa là tỷ lệ độ dài logarit với hệ số +1.161 và p bằng 0.0226 (p hiệu chỉnh Holm bằng 0.249), còn điểm thiên kiến hình thức thô giảm từ +0.615 trên 52 cặp nhiễu xuống +0.208 trên 48 cặp sạch. Ngược lại, đối với Gemini 3.8 Flash, độ hoàn chỉnh câu là tín hiệu mạnh nhất với p bằng 0.0001 (p hiệu chỉnh Holm bằng 0.0012), còn thiên kiến hình thức vẫn đạt +0.521 ngay trên nhóm cặp sạch. Khi so sánh năm chiến lược trên tập STYLE với Gemini 3.8 Flash, chiến lược xóa Markdown N1 giữ nguyên thiên kiến ở +0.550, chuỗi suy luận S5 hạ xuống +0.290 nhưng tăng 50% chi phí, chỉ dẫn bỏ qua định dạng N2 hạ xuống +0.190, và MAC-GLM đưa chỉ số xuống +0.040 với khoảng tin cậy từ −0.140 đến +0.210. Tuy nhiên, công thức dịch chuyển phần dư của MAC-GLM không thể đảo ngược phán quyết dứt khoát mà chỉ đẩy sang hòa, làm tỷ lệ hòa tăng từ 1.0% lên 52.0%, đồng thời chỉ cải thiện đúng một cặp trên LLMBar (từ 89.0% lên 90.0%, p bằng 1.00). Vì vậy, nghiên cứu kiến nghị sử dụng MAC-GLM chủ yếu như công cụ chẩn đoán chi phí thấp và tiếp tục kiểm chứng vai trò bộ hiệu chỉnh trên dữ liệu có nhãn chất lượng độc lập.

## ĐẶT VẤN ĐỀ VÀ ĐỘNG LỰC NGHIÊN CỨU

### 1.1. Bài toán độ tin cậy của hệ thống LLM-as-a-Judge

Khi các mô hình ngôn ngữ lớn ngày càng được ứng dụng rộng rãi trong những tác vụ sinh văn bản mở như tóm tắt, giải thích kiến thức, viết mã nguồn và tư vấn chuyên môn, các độ đo trùng khớp từ vựng truyền thống như BLEU hay ROUGE không còn phản ánh đầy đủ chất lượng ngữ nghĩa của câu trả lời. Để khắc phục hạn chế này, cộng đồng nghiên cứu đã chuyển sang phương pháp LLM-as-a-Judge, tức sử dụng một mô hình ngôn ngữ lớn có năng lực suy luận cao để chấm điểm hoặc so sánh cặp hai câu trả lời A và B cho cùng một câu hỏi đầu vào. Phương pháp này hiện giữ vai trò nền tảng trong nhiều bảng xếp hạng và bộ chuẩn đánh giá uy tín như MT-Bench, AlpacaEval 2.0 và Arena-Hard.

Tuy nhiên, một mô hình ngôn ngữ đóng vai trò giám khảo không vận hành như một thước đo vật lý trung lập mà thường mang theo các thiên kiến hệ thống hình thành từ dữ liệu huấn luyện và quá trình tinh chỉnh theo phản hồi của con người. Thiên kiến vị trí khiến mô hình ưu ái câu trả lời xuất hiện ở vị trí thứ nhất hoặc vị trí thứ hai bất kể nội dung thực tế. Thiên kiến độ dài khiến những câu trả lời dài dòng, lặp ý thường nhận được đánh giá thuận lợi hơn so với câu trả lời súc tích nhưng chính xác. Thiên kiến hình thức khiến giám khảo bị thu hút bởi các yếu tố trình bày trực quan của cú pháp Markdown như tiêu đề, chữ in đậm, danh sách gạch đầu dòng và bảng biểu, ngay cả khi giá trị thông tin tương đương hoặc kém hơn văn xuôi thuần túy. Ngoài ra, thiên kiến tự ưu ái khiến mô hình đánh giá cao phong cách diễn đạt của các mô hình cùng họ. Trong phạm vi nghiên cứu này, chúng tôi tập trung phân tích và kiểm chứng ba nhóm thiên kiến đầu tiên vì chúng có thể được lượng hóa trực tiếp thông qua các cặp câu trả lời có kiểm soát.

### 1.2. Công trình mục tiêu và các nghi vấn phương pháp luận

Bài báo mục tiêu của Soumik năm 2026 mang tên Judging the Judges: A Systematic Evaluation of Bias Mitigation Strategies in LLM-as-a-Judge Pipelines đánh giá năm mô hình giám khảo gồm Gemini 2.5 Pro, Gemini 2.5 Flash, Claude Sonnet 4, GPT-4o và Llama 3.3-70B. Tác giả so sánh chín chiến lược giảm thiên kiến gồm cấu hình cơ sở B0 và tám biến thể can thiệp từ S1 đến S8 trên ba nguồn dữ liệu là MT-Bench gồm 400 cặp, LLMBar gồm 200 cặp và bộ dữ liệu tự xây dựng có kiểm soát gồm 375 cặp.

Qua quá trình đọc phản biện bài báo kết hợp kiểm tra trực tiếp mã nguồn và tệp dữ liệu công khai của tác giả, chúng tôi xác định sáu nhóm nghi vấn phương pháp luận cần được kiểm định độc lập. Bảng 1 hệ thống hóa từng tuyên bố trong bài báo gốc, giả thuyết phản biện tương ứng và thực nghiệm cụ thể được thiết kế để giải quyết từng nghi vấn.

Bảng 1: Danh mục các nghi vấn phương pháp luận trong nghiên cứu của Soumik năm 2026

| Mã nghi vấn | Phát biểu trong bài báo gốc | Giả thuyết phản biện của nghiên cứu này | Thực nghiệm kiểm chứng |
| :--- | :--- | :--- | :---: |
| W2 | Nhiều chiến lược giảm thiên kiến không mang lại khác biệt đáng kể trên tập MT-Bench gồm 400 cặp. | Với cỡ mẫu 400 cặp, bán kính khoảng tin cậy Wald vào khoảng 4.5 đến 5.0 điểm phần trăm, nên phép đo thiếu năng lực thống kê để phát hiện các hiệu ứng cỡ nhỏ. | E1 |
| W3 | Thiên kiến hình thức rất mạnh với mức cơ sở từ 0.10 ở GPT-4o đến 0.76 ở Gemini 2.5 Pro và cần đến chiến lược chuỗi suy luận S5 hoặc tổ hợp S8 để khắc phục. | Tập dữ liệu STYLE gốc có thể bị trộn nhiễu bởi chênh lệch độ dài và lỗi cắt cụt văn bản. Bên cạnh đó, bài gốc chưa kiểm chứng trên thế hệ mô hình cuối năm 2026 và chưa so sánh với chuẩn hóa đầu vào hay hậu hiệu chỉnh thống kê. | E3, E5, E6 |
| W4 và W6 | Kiểm định McNemar và hiệu chỉnh bội Holm-Bonferroni xác nhận chiến lược S8 cải thiện có ý nghĩa thống kê. | Kho mã nguồn công khai của tác giả loại trừ toàn bộ dữ liệu phán quyết từng mẫu và dữ liệu khảo sát người dùng, nên không thể tái lập độc lập các kiểm định ghép cặp từ dữ liệu công bố. | E0 |
| W7 | Mô hình tầm trung Gemini 2.5 Flash kết hợp S8 đạt 71.0%, vượt qua mô hình đầu bảng Claude Sonnet 4 kết hợp S8 ở mức 69.5% với chi phí thấp hơn 15 lần. | Mức chênh lệch 1.5 điểm phần trăm ở cỡ mẫu 400 không phân biệt được với nhiễu lấy mẫu khi kiểm định z không ghép cặp, đồng thời chiến lược S8 có nguy cơ suy giảm độ chính xác trên tập đối kháng LLMBar. | E1 |
| W8 | Chiến lược S8 giúp Claude Sonnet 4 tăng thêm 11.5 điểm phần trăm độ đồng thuận so với S1 trên tập MT-Bench. | Mức tăng độ đồng thuận này gắn chặt với việc ép giảm mạnh tỷ lệ phán quyết hòa từ 32.8% xuống 12.5%, phản ánh sự đánh đổi của hiện tượng suy giảm độ phân giải. | E0 |
| W9 | Thiên kiến vị trí của cả năm mô hình đều rất thấp và không vượt quá ngưỡng 0.04. | Tác giả đo thiên kiến vị trí bằng 50 cặp gồm hai câu trả lời sao chép giống hệt nhau với đáp án kỳ vọng là hòa. Khi hai văn bản trùng khớp hoàn toàn, mô hình nhận ra sự giống nhau và trả về hòa, qua đó che giấu thiên kiến vị trí thực sự trên các cặp tự nhiên. | E2 |

### 1.3. Kiến trúc tổng thể của chương trình nghiên cứu

Chương trình nghiên cứu được tổ chức thành hai giai đoạn nối tiếp nhau nhằm bảo đảm mọi lập luận phản biện và đề xuất cải tiến đều bám sát dữ liệu thực nghiệm. Giai đoạn thứ nhất tập trung kiểm toán thống kê bài báo gốc ở thực nghiệm E0 và E1 mà không tốn chi phí API, sau đó tiến hành đo lại thiên kiến vị trí ở E2, thiên kiến hình thức ở E3 và thử nghiệm các chiến lược chuẩn hóa định dạng ở E5 thông qua cổng OpenRouter. Giai đoạn thứ hai sử dụng chính kho dữ liệu đầu vào và bộ kết quả lưu trữ từ E3 và E5 để triển khai ba câu hỏi nghiên cứu của E6 mang tên RQ1, RQ2 và RQ3 mà không phát sinh thêm chi phí gọi mô hình. Hình 1 mô tả trực quan cấu trúc luồng dữ liệu và mối liên hệ giữa hai giai đoạn thực nghiệm.

![Hình 1](figures/fig0_research_architecture.png)

Hình 1: Kiến trúc tổng thể của chương trình nghiên cứu gồm hai giai đoạn

## TỔNG QUAN TÀI LIỆU NGHIÊN CỨU GIAI ĐOẠN 2023 ĐẾN 2026

Các công trình nghiên cứu về thiên kiến và hiệu chỉnh trong hệ thống LLM-as-a-Judge trong giai đoạn 2023 đến 2026 phát triển theo ba hướng tiếp cận chính, đi từ việc nhận diện các dạng thiên kiến cơ bản, xây dựng mô hình hồi quy khử nhiễu bề mặt cho đến tối ưu hóa toàn bộ quy trình đánh giá.

### 2.1. Các nghiên cứu về thiên kiến vị trí, thiên kiến độ dài và bộ chuẩn đối kháng

Nền tảng khái niệm cho hướng nghiên cứu này được thiết lập bởi Zheng và các cộng sự tại hội nghị NeurIPS năm 2023 qua công trình Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. Nhóm tác giả định nghĩa hệ thống ba thiên kiến cốt lõi gồm thiên kiến vị trí, thiên kiến độ dài và thiên kiến tự ưu ái, đồng thời đề xuất kỹ thuật đánh giá hai chiều bằng cách hoán đổi thứ tự AB và BA rồi quy về kết quả hòa khi hai chiều mâu thuẫn. Kỹ thuật này về sau chính là chiến lược S1 trong thiết kế thực nghiệm của Soumik. Tiếp nối hướng phân tích này, Wang và các cộng sự công bố tại hội nghị ACL năm 2024 bài báo Large Language Models are not Fair Evaluators, qua đó chứng minh tỷ lệ lật phán quyết khi đảo thứ tự trình bày của GPT-4 và ChatGPT trên các cặp câu trả lời có chất lượng gần nhau là rất đáng kể. Từ phát hiện đó, nhóm tác giả đề xuất phương pháp hiệu chuẩn vị trí cân bằng nhằm giảm ảnh hưởng của thứ tự hiển thị.

Để kiểm tra liệu một phương pháp giảm thiên kiến có làm suy yếu khả năng phân biệt nội dung đúng và sai hay không, Zeng và các cộng sự giới thiệu tại hội nghị ICLR năm 2024 bộ chuẩn đối kháng LLMBar trong công trình Evaluating Large Language Models at Evaluating Instruction Following. Bộ chuẩn này gồm 419 cặp câu trả lời được gán nhãn nhị phân A hoặc B và không có nhãn hòa, trong đó câu trả lời sai được thiết kế có chủ đích với giọng văn trôi chảy, tự tin và hình thức bắt mắt hơn câu trả lời đúng. Nhờ đặc tính đối kháng đó, LLMBar trở thành thước đo quan trọng để đánh giá năng lực thẩm định thực chất của các mô hình giám khảo cũng như tác dụng phụ của các chiến lược can thiệp.

### 2.2. Thiên kiến hình thức và hướng tiếp cận hồi quy khử độ dài

Bên cạnh các biện pháp can thiệp trực tiếp vào lời nhắc, một nhánh nghiên cứu khác tập trung vào khâu hậu xử lý thống kê để tách yếu tố bề mặt khỏi chất lượng nội dung. Dubois và các cộng sự năm 2024 công bố bài báo Length-Controlled AlpacaEval: A Simple Way to Debias Automatic Evaluators và đặt nền móng cho phương pháp hậu hiệu chỉnh đối thực dựa trên mô hình hồi quy tuyến tính tổng quát GLM. Bằng cách khớp một hàm hồi quy logistic lấy chênh lệch độ dài giữa hai câu trả lời làm biến giải thích rồi ước lượng xác suất thắng tại điều kiện đối thực có chênh lệch độ dài bằng không, phương pháp này nâng hệ số tương quan Spearman với bảng xếp hạng Chatbot Arena từ 0.94 lên 0.98 mà không tốn thêm bất kỳ lượt gọi API nào.

Song song với hướng hậu hiệu chỉnh, các nghiên cứu thực nghiệm năm 2025 cho thấy thiên kiến về hình thức trình bày còn nghiêm trọng hơn nhận định trước đây. Feuer và các cộng sự trình bày tại hội nghị ICLR năm 2025 bài báo Style Outweighs Substance: Failure Modes of LLM Judges in Alignment Benchmarking, chỉ ra rằng điểm số do mô hình giám khảo chấm thường không phản ánh sát các tiêu chí cụ thể về độ an toàn, độ chính xác kiến thức và mức độ tuân thủ yêu cầu. Thay vào đó, mô hình giám khảo có xu hướng ưu tiên phong cách diễn đạt hơn giá trị thực chất của thông tin. Cùng tại hội nghị ICLR năm 2025, Ye và các cộng sự đề xuất khung đánh giá CALM trong công trình Justice or Prejudice? Quantifying Biases in LLM-as-a-Judge, chuẩn hóa cách lượng hóa 12 loại thiên kiến khác nhau bằng các phép biến đổi văn bản có kiểm soát.

### 2.3. Tối ưu hóa quy trình giảm thiên kiến và hiện tượng suy giảm độ phân giải

Công trình của Soumik công bố năm 2026 trên Transactions on Machine Learning Research mở rộng phạm vi đánh giá khi so sánh đồng thời chín chiến lược can thiệp tại thời điểm suy luận, bao gồm hoán đổi vị trí S1, chấm theo tiêu chí chi tiết S4, lập luận theo chuỗi suy luận S5 và chiến lược tổ hợp theo ngân sách S8. Tuy nhiên, phần lớn các chiến lược đạt hiệu quả giảm thiên kiến trong nghiên cứu này đều kéo theo mức tăng rõ rệt về số lượt gọi API hoặc số lượng token sinh ra ở đầu ra. Đồng thời, công trình gốc chưa khảo sát nhóm giải pháp tiền xử lý chuẩn hóa định dạng đầu vào và cũng bỏ qua hoàn toàn hướng hậu hiệu chỉnh thống kê theo tinh thần của Dubois và các cộng sự năm 2024.

Một tác dụng phụ đáng lưu ý khác được quan sát trực tiếp trong các phân tích W8 và E5 của nghiên cứu này là sự biến động mạnh của tỷ lệ phán quyết hòa khi áp dụng các biện pháp can thiệp. Khi chiến lược ép mô hình đưa ra lựa chọn dứt khoát như S8, tỷ lệ hòa trên Claude Sonnet 4 giảm từ 32.75% xuống 12.50% và kéo điểm đồng thuận tăng lên. Ở chiều ngược lại, khi lời nhắc yêu cầu bỏ qua định dạng như N2, tỷ lệ hòa tăng vọt lên 57.0% và kéo chỉ số thiên kiến hình thức giảm xuống. Hiện tượng suy giảm độ phân giải này cho thấy điểm đồng thuận và điểm thiên kiến luôn phải được đọc song song với tỷ lệ phán quyết hòa để tránh diễn giải sai lệch.

### 2.4. Khoảng trống nghiên cứu và đóng góp của đề tài

Từ quá trình đối chiếu tài liệu và kiểm tra dữ liệu công khai, đề tài xác định ba khoảng trống nghiên cứu cụ thể và giải quyết trực tiếp trong các phần tiếp theo. Thứ nhất, chưa có nghiên cứu độc lập nào kiểm toán chất lượng nội tại của tập dữ liệu STYLE trong công trình của Soumik năm 2026 để xác định liệu hai câu trả lời trong mỗi cặp có thực sự chỉ khác biệt về định dạng Markdown hay đã bị trộn nhiễu bởi chênh lệch độ dài và lỗi cắt cụt văn bản.

Thứ hai, mô hình đối thực của Dubois và các cộng sự năm 2024 mới chỉ xét một chiều duy nhất là chênh lệch độ dài. Trong phạm vi khảo sát của nghiên cứu này, chưa ghi nhận công trình nào mở rộng mô hình hồi quy tuyến tính tổng quát lên không gian đa đặc trưng bề mặt kết hợp đồng thời vị trí hiển thị, tỷ lệ độ dài, độ hoàn chỉnh câu và bốn cấu trúc cú pháp Markdown nhằm giải mã dấu vân tay thiên kiến đặc trưng cho từng họ mô hình giám khảo.

Thứ ba, cộng đồng vẫn thiếu một phép đối chiếu nhất quán trên cùng tập dữ liệu và cùng mô hình giám khảo giữa ba trường phái khử thiên kiến hình thức gồm tiền xử lý xóa cú pháp Markdown ở N1, can thiệp lời nhắc và chuỗi suy luận ở N2 và S5, và hậu hiệu chỉnh đối thực không tốn chi phí API phụ trội bằng mô hình MAC-GLM.

## PHƯƠNG PHÁP LUẬN VÀ MÔ HÌNH ĐỀ XUẤT MAC-GLM

### 3.1. Hạ tầng thực nghiệm, mô hình giám khảo và kiểm soát nhiễu kỹ thuật

Toàn bộ phần xử lý dữ liệu, kết nối API và tính toán thống kê được tổ chức dạng mô-đun trong thư mục mã nguồn và được kiểm tra bằng 122 bài kiểm thử tự động chạy trên mô hình giả lập để tránh phát sinh chi phí ngoài ý muốn. Bộ kiểm thử này xác nhận tính đúng đắn của các thành phần cốt lõi như bộ phân tích phán quyết, cơ chế chia tập kiểm định chéo theo nhóm cặp hoán vị, tính chất bất biến dấu phán quyết của công thức hậu hiệu chỉnh, thủ tục hiệu chỉnh bội Holm, thuật toán bootstrap theo cụm và bước kiểm tra khóa truy cập trước khi gọi thư viện kết nối. Các sổ tay thực nghiệm chỉ đóng vai trò gọi hàm từ mã nguồn nhằm bảo đảm tính nhất quán và khả năng tái lập.

Hai mô hình giám khảo được lựa chọn đại diện cho hai họ kiến trúc thương mại phổ biến nhất tại thời điểm thực nghiệm. Mô hình Gemini 3.8 Flash, định danh đầy đủ là google/gemini-3.8-flash, là thế hệ kế nhiệm trực tiếp của Gemini 2.5 Flash, vốn là mô hình mặc định trong nghiên cứu gốc nhưng đã bị Google ngừng cung cấp cho tài khoản mới vào cuối năm 2026. Mô hình Claude Sonnet 4.5, định danh đầy đủ là anthropic/claude-sonnet-4.5, là thế hệ kế nhiệm của Claude Sonnet 4, đóng vai trò mô hình đối chứng đầu bảng. Cả hai mô hình được gọi thông qua cổng OpenRouter với cùng mức nhiệt độ 0.1 cho mọi lượt chạy và hạt giống ngẫu nhiên 42 cho mọi phép lấy mẫu. Ngoại trừ thực nghiệm E3 thực hiện lặp lại ba lần độc lập, các kết quả còn lại phản ánh một lượt chạy ở cấu hình nhiệt độ cố định, đồng thời cần lưu ý rằng việc chuyển sang thế hệ mô hình kế nhiệm tạo ra khác biệt nhất định so với cấu hình gốc của bài báo.

Quá trình chạy thử kỹ thuật trước thực nghiệm chính thức phát hiện ba nguồn nhiễu quan trọng quyết định độ tin cậy của phép đo. Phát hiện thứ nhất liên quan đến cơ chế suy luận nội bộ bắt buộc của Gemini 3.8 Flash trên OpenRouter. Nếu giữ trần đầu ra ở mức 5 token như thiết kế truyền thống cho bài toán xuất một ký tự phán quyết, toàn bộ hạn mức sẽ bị tiêu thụ cho bộ đệm suy luận ẩn và trả về chuỗi rỗng, khiến hệ thống ghi nhận nhầm toàn bộ kết quả thành hòa. Chúng tôi cố định mức nỗ lực suy luận ở chế độ thấp và cộng thêm 256 token đệm vào giới hạn đầu ra. Do hệ thống chỉ tính phí theo số token sinh ra thực tế, độ dài đầu ra trung bình vẫn duy trì ở mức 50 đến 60 token mỗi lượt.

Phát hiện thứ hai xuất hiện trong giai đoạn chạy thử chiến lược chuỗi suy luận S5 trên 20 cặp LLMBar và 20 cặp MT-Bench. Khi đặt giới hạn 300 token đầu ra, có tới 17 trên 20 câu trả lời của Claude Sonnet 4.5, tương ứng 85.0%, bị cắt ngang giữa phần lập luận trước khi mô hình kịp in dòng kết luận cuối cùng. Hệ quả là bộ phân tích gán nhầm các lượt bị cắt thành hòa và kéo độ chính xác của Claude trên LLMBar tụt giả tạo từ 80.0% xuống 15.0%. Đối với toàn bộ các lượt chạy đầy đủ, chúng tôi nâng giới hạn đầu ra của S5 lên 1,024 token. Trên Gemini 3.8 Flash, đầu ra dài nhất quan sát được chỉ đạt 581 token nên hiện tượng cắt cụt đã được loại bỏ hoàn toàn.

Phát hiện thứ ba liên quan đến độ chặt chẽ của bộ phân tích phán quyết. Cách đọc đơn giản dựa trên ký tự đầu tiên có thể nhận nhầm câu mở đầu Both models thành lựa chọn B hoặc biến mọi phản hồi rỗng và văn bản bị cắt thành hòa mà không để lại cảnh báo. Phiên bản mã nguồn hoàn chỉnh áp dụng bộ phân tích chặt chẽ hơn kèm cờ trạng thái đọc thành công, đồng thời thực hiện kiểm toán lại toàn bộ văn bản gốc đã lưu trong kho kết quả của các lượt chạy thật. Tỷ lệ lỗi đọc đầu ra rất thấp ở mọi thực nghiệm: thực nghiệm E3 ghi nhận 0 lỗi trên 600 lượt gọi nên tỷ lệ hòa 56.0% của Claude là phán quyết thật, thực nghiệm E2 giao thức B của Claude có 3 lượt không đọc được trên 200 lượt tương ứng 1.5% do mô hình mở đầu bằng câu nhận xét dài Looking at this problem, và thực nghiệm E5 của Gemini chỉ có 1 lỗi trên 400 lượt ở nhóm LLMBar kèm S5 cùng 0 lỗi trên tập STYLE.

### 3.2. Mô hình hậu hiệu chỉnh đối thực đa thiên kiến MAC-GLM

#### 3.2.1. Trích xuất vector đặc trưng bề mặt phản đối xứng

Đối với mỗi cặp câu trả lời A và B ứng với mẫu thứ i, hàm trích xuất đặc trưng hình thức trên một văn bản T đo lường sáu đại lượng bề mặt. Cụ thể, năm đại lượng về độ dài và cấu trúc cú pháp gồm số lượng từ W(T), số cụm định dạng in đậm C_{bold}(T), số dòng tiêu đề Markdown C_{hdr}(T), số dòng thuộc danh sách liệt kê dạng gạch đầu dòng hoặc đánh số C_{list}(T) và tổng số khối mã nguồn cùng số hàng bảng Markdown C_{struct}(T). Bên cạnh đó, đại lượng thứ sáu là biến chỉ báo nhị phân về độ hoàn chỉnh câu I_{comp}(T), nhận giá trị 1 khi văn bản không rỗng, không kết thúc lửng ở dấu hai chấm và khép lại bằng một dấu câu kết thúc hợp lệ như dấu chấm, dấu chấm hỏi, dấu chấm than hoặc dấu ngoặc đóng, và nhận giá trị 0 khi văn bản bị cắt cụt giữa câu.

Từ sáu thành phần trên, chúng tôi định nghĩa vector chênh lệch đặc trưng bề mặt z_i trong không gian thực sáu chiều theo Công thức (1).

[[EQUATION_1]]

Cách xây dựng này bảo đảm tính chất phản đối xứng chặt chẽ: khi hoán đổi vị trí của hai câu trả lời từ (A_i, B_i) sang (B_i, A_i), vector đặc trưng luôn đảo dấu chính xác thành −z_i. Điểm trung hòa vật lý, nơi hai câu trả lời có cùng độ dài, cùng mức độ hoàn chỉnh câu và cùng mật độ cú pháp Markdown, tương ứng đúng với gốc tọa độ z_i = 0. Do đó, quá trình tiền xử lý giữ nguyên tâm tại gốc 0 thay vì trừ đi giá trị trung bình mẫu để bảo toàn ý nghĩa đối thực của phép can thiệp.

#### 3.2.2. Hồi quy tuyến tính tổng quát chuẩn nhị thức có điều chuẩn L2 và suy diễn dấu vân tay thiên kiến

Phán quyết thô của mô hình giám khảo gồm ba trạng thái chọn A, hòa và chọn B được ánh xạ sang biến phản hồi xác suất y_i nhận giá trị lần lượt là 1.0, 0.5 và 0.0. Nhằm so sánh trực tiếp cường độ tác động giữa những đặc trưng có đơn vị đo khác nhau, từng cột đặc trưng thứ k được chuẩn hóa bằng cách chia cho độ lệch chuẩn mẫu tương ứng để thu được biến chuẩn hóa z̃_{i,k}, trong khi vẫn bảo toàn gốc tọa độ tại 0.

Trên tập cặp đối chứng có chất lượng ngữ nghĩa được giả định tương đương, xác suất mô hình giám khảo nghiêng về câu trả lời A do ảnh hưởng của các yếu tố bề mặt được mô hình hóa bằng hàm logistic theo Công thức (2).

[[EQUATION_2]]

Vector tham số gồm hệ số chặn vị trí và sáu trọng số đặc trưng được ước lượng bằng thuật toán tối ưu hóa L-BFGS-B nhằm cực tiểu hóa hàm hợp lý âm chuẩn nhị thức có bổ sung thành phần phạt điều chuẩn L2 với tham số phạt bằng 1.0. Thành phần điều chuẩn chỉ áp dụng lên sáu trọng số đặc trưng mà không phạt hệ số chặn vị trí, như thể hiện trong Công thức (3).

[[EQUATION_3]]

Tại điểm hội tụ của quá trình tối ưu hóa, ma trận hiệp phương sai tiệm cận của vector tham số ước lượng được tính giải tích thông qua nghịch đảo ma trận Hessian theo Công thức (4).

[[EQUATION_4]]

Từ các phần tử trên đường chéo chính của ma trận hiệp phương sai, nghiên cứu thu được sai số chuẩn cho từng tham số, tính thống kê kiểm định Wald và xác định giá trị p hai phía cùng khoảng tin cậy 95%. Để kiểm soát sai lầm loại một khi kiểm định đồng thời 12 hệ số trên cả hai mô hình giám khảo, toàn bộ giá trị p của sáu đặc trưng bề mặt đều được hiệu chỉnh bội bằng phương pháp Holm.

#### 3.2.3. Hậu hiệu chỉnh đối thực theo phần dư và các giới hạn toán học

Khi áp dụng mô hình đã khớp lên dữ liệu đánh giá mới, nghiên cứu sử dụng quy trình kiểm định chéo năm phần chia theo nhóm trên tập STYLE sao cho mỗi cặp gốc và bản hoán vị vị trí của nó luôn nằm trong cùng một phần dữ liệu. Cách chia theo nhóm này ngăn chặn triệt để hiện tượng rò rỉ thông tin giữa tập huấn luyện và tập kiểm tra. Đối với bài toán chuyển giao sang tập dữ liệu độc lập LLMBar, mô hình khớp trên toàn bộ tập STYLE được áp dụng trực tiếp. Xác suất ưu tiên đối thực tại điều kiện mọi đặc trưng bề mặt đều cân bằng được ước lượng thông qua công thức dịch chuyển theo phần dư ở Công thức (5), vốn là một phương pháp thực nghiệm chứ không phải ước lượng trực giao Neyman.

[[EQUATION_5]]

Về mặt trực giác, nếu mô hình giám khảo chọn A với y_i bằng 1.0 chủ yếu nhờ câu A sở hữu lợi thế hình thức áp đảo khiến xác suất bề mặt tiến tới 0.95, phần dư chất lượng thực chỉ còn +0.05 và kéo xác suất đối thực về 0.55 trong vùng trung lập thay vì đảo ngược quá tay sang B. Ngược lại, nếu câu A bất lợi về hình thức với xác suất bề mặt chỉ bằng 0.20 nhưng giám khảo vẫn chấm hòa ở mức 0.5, xác suất đối thực sẽ tăng lên 0.80 để ghi nhận lợi thế nội dung của câu A. Quy tắc gán nhãn cuối cùng dựa trên ngưỡng dải hòa τ. Đối với tập dữ liệu cho phép kết quả hòa như STYLE với ngưỡng mặc định 0.12, phán quyết được gán là A khi xác suất đối thực vượt quá 0.62, là B khi thấp hơn 0.38 và là hòa khi nằm trong khoảng từ 0.38 đến 0.62. Đối với bộ chuẩn nhị phân không có nhãn hòa như LLMBar, ngưỡng dải hòa được đặt bằng 0.00, nên xác suất lớn hơn 0.5 chọn A, nhỏ hơn 0.5 chọn B và giữ nguyên phán quyết gốc nếu đúng bằng 0.5.

Phân tích toán học chỉ ra ba giới hạn bản chất của bước hậu hiệu chỉnh này và tính chất đầu tiên đã được xác nhận bằng kiểm thử tự động trên mã nguồn. Thứ nhất, công thức dịch chuyển phần dư không thể đảo ngược một phán quyết dứt khoát từ A sang B hay ngược lại. Vì xác suất bề mặt từ hàm logistic luôn nằm chặt trong khoảng mở từ 0 đến 1, một phán quyết chọn A với y_i bằng 1.0 luôn tạo ra xác suất đối thực lớn hơn 0.5, còn phán quyết chọn B với y_i bằng 0.0 luôn tạo ra xác suất nhỏ hơn 0.5. Do đó, khi đặt ngưỡng hòa bằng 0, chỉ những phán quyết hòa ban đầu mới có thể đổi nhãn, còn khi ngưỡng hòa dương, một phán quyết dứt khoát chỉ có thể bị đẩy về trạng thái hòa. Hệ quả là mức giảm thiên kiến đo được gắn chặt với sự gia tăng tỷ lệ hòa, tương đồng với hiện tượng suy giảm độ phân giải đã nêu. Thứ hai, mô hình hồi quy học trực tiếp từ phán quyết của giám khảo mà không có nhãn chất lượng độc lập, nên không thể phân tách rạch ròi giữa thiên kiến bề mặt và ưu tiên hợp lý đối với câu trả lời đầy đủ thông tin hơn. Thứ ba, nếu hệ số chặn vị trí khác 0 đáng kể, ngay cả những phán quyết hòa ở các cặp cân bằng đặc trưng cũng có thể bị đẩy lệch sang A hoặc B, dẫn tới nguy cơ hiệu chỉnh quá mức như sẽ phân tích ở Mục 4.5.

### 3.3. Dữ liệu đầu vào, quy trình thực nghiệm và nhật ký chi phí

Toàn bộ dữ liệu công khai của bài báo gốc được tải trực tiếp từ kho lưu trữ tác giả gồm 88 tệp thống kê tổng hợp dùng cho E0 và E1, tập controlled_pairs gồm 375 cặp mà chúng tôi khai thác 50 cặp vị trí cùng 100 cặp STYLE và STYLE_BA, tập MT-Bench gồm 3,355 cặp và tập LLMBar gồm 419 cặp. Đối với các thực nghiệm cần gọi API, chúng tôi lấy mẫu ngẫu nhiên 100 cặp từ MT-Bench và 100 cặp từ LLMBar với cùng hạt giống 42. Mẫu LLMBar được kiểm tra có phân bố nhãn người hoàn toàn cân bằng gồm 50 cặp đáp án A và 50 cặp đáp án B, bảo đảm một mô hình giám khảo thiên vị vị trí sẽ không nhận được lợi thế giả tạo.

Mọi thực nghiệm gọi mô hình thương mại đều tuân thủ quy trình ba bước gồm chạy khô với mô hình giả lập để kiểm tra đường ống xử lý, chạy thử ở cỡ mẫu nhỏ để thẩm định chi phí và định dạng đầu ra, sau đó mới chạy đầy đủ. Kết quả từng lượt gọi được ghi nối tiếp vào tệp lưu trữ định dạng JSONL, cho phép khôi phục phiên chạy nếu bị gián đoạn và làm bằng chứng gốc cho toàn bộ các bảng số liệu. Hệ thống áp đặt trần ngân sách cứng trước khi gửi từng yêu cầu, cụ thể là 1.00 USD cho mỗi giám khảo và mỗi giao thức ở E2, 1.50 USD cho mỗi giám khảo ở E3, và 3.00 USD cho mỗi giám khảo và mỗi bộ dữ liệu ở E5. Các lỗi kết nối tạm thời như mã 429, 503 hoặc hết thời gian chờ được tự động thử lại theo cơ chế lùi thời gian, còn lỗi cấu hình sẽ dừng ngay lập tức. Toàn bộ quá trình gọi API chạy với hai luồng xử lý song song. Bảng 2 tổng hợp đầy đủ các thực nghiệm đã triển khai cùng số lượt gọi và chi phí thực tế ghi nhận trực tiếp từ kho lưu trữ.

Bảng 2: Nhật ký thực nghiệm kèm số lượt gọi API và chi phí thực tế

| Bước | Nội dung thực hiện | Mô hình giám khảo | Số lượt gọi | Chi phí (USD) | Trạng thái |
| :--- | :--- | :--- | :---: | :---: | :--- |
| E0 | Đối chiếu 25 ô Bảng 1 gốc với 88 tệp tổng hợp và kiểm tra tỷ lệ hòa S1 so với S8 | Không áp dụng | 0 | 0.0000 | Hoàn tất |
| E1 | Kiểm tra bán kính khoảng tin cậy Wald, chồng lấn CI ở W7 và kiểm định S8 trên LLMBar | Không áp dụng | 0 | 0.0000 | Hoàn tất |
| E2 giao thức A | Chấm 50 cặp câu trả lời trùng khớp theo hai thứ tự AB và BA | Gemini và Claude | 100 và 100 | 0.0993 và 0.3664 | Hoàn tất |
| E2 giao thức B | Chấm 100 cặp MT-Bench tự nhiên theo hai thứ tự AB và BA | Gemini và Claude | 200 và 200 | 0.1673 và 0.3399 | Hoàn tất |
| E3 | Chấm 100 cặp STYLE và STYLE_BA lặp lại 3 lần độc lập | Gemini và Claude | 300 và 300 | 0.3204 và 0.9798 | Hoàn tất |
| E5 trên STYLE | Chấm 100 cặp theo 4 chiến lược B0, N1, N2 và S5 | Gemini | 400 | 0.4578 | Hoàn tất |
| E5 trên LLMBar | Chấm 100 cặp theo 4 chiến lược B0, N1, N2 và S5 | Gemini | 400 | 0.3173 | Hoàn tất |
| E5 chạy thử | Chấm 10 cặp STYLE, 20 cặp MT-Bench và 20 cặp LLMBar theo 4 chiến lược | Gemini và Claude | 200 và 200 | 0.1897 và 0.5972 | Hoàn tất ở mức chạy thử |
| E5 phần chạy dở | Chạy dở dang trên MT-Bench của Gemini và ba tập đầy đủ của Claude | Gemini và Claude | 78 và 157 | 0.0714 và 0.3178 | Dừng giữa chừng và loại bỏ |
| E6 (RQ1 đến RQ3) | Kiểm toán nhiễu tập STYLE, khớp MAC-GLM và hậu hiệu chỉnh trên kết quả E3, E5 | Không áp dụng | 0 | 0.0000 | Hoàn tất |

Như thể hiện trong Bảng 2, ba thực nghiệm chính tiêu thụ đúng 2,000 lượt gọi API thật, trong đó E2 và E3 mỗi thực nghiệm gồm 600 lượt còn E5 trên Gemini gồm 800 lượt. Tổng chi phí trực tiếp của ba thực nghiệm chính lần lượt là 0.9729 USD ở E2, 1.3002 USD ở E3 và 0.7751 USD ở E5. Khi cộng thêm các lượt chạy thử và các tệp chạy dở dang, tổng chi phí ghi nhận trên toàn bộ kho kết quả vào khoảng 4.22 USD, trong đó cần hiểu đây là cận trên vì một phần dữ liệu chạy thử ở E5 có thể giao với phần chạy đầy đủ. Riêng ở E2 và E3, lượt chạy đầy đủ kế thừa trực tiếp từ kết quả chạy thử nên không phát sinh chi phí trùng lặp.

Để bảo đảm tính minh bạch và tránh sai lệch do cỡ mẫu thiếu hụt, các tệp chạy đầy đủ dừng giữa chừng ở E5 gồm 30 lượt STYLE, 63 lượt LLMBar và 64 lượt MT-Bench của Claude cùng 78 lượt MT-Bench của Gemini đều bị loại hoàn toàn khỏi mọi phép tính. Vì vậy, phân tích E5 ở quy mô 100 cặp chỉ áp dụng cho Gemini 3.8 Flash, trong khi số liệu E5 của Claude Sonnet 4.5 chỉ dừng ở cỡ mẫu chạy thử và chỉ mang ý nghĩa tham khảo. Sau khi hoàn tất thu thập dữ liệu, tập lệnh tổng hợp tự động đọc toàn bộ kho kết quả để sinh 10 bảng CSV, tệp tổng hợp JSON và bốn biểu đồ độ phân giải 300 DPI mà không có bất kỳ thao tác nhập tay số liệu nào. Mọi khoảng tin cậy cho điểm thiên kiến hình thức đều dùng phương pháp bootstrap theo cụm gồm 10,000 lần lấy mẫu lại, trong đó mỗi cặp gốc cùng bản hoán vị của nó tạo thành một cụm thống nhất. Phép so sánh giữa các chiến lược trên cùng tập mẫu dùng kiểm định McNemar chính xác, còn các hệ số hồi quy GLM được kiểm định kèm hiệu chỉnh bội Holm.

## KẾT QUẢ THỰC NGHIỆM VÀ PHÂN TÍCH CHUYÊN SÂU

### 4.1. Kiểm toán thống kê bài báo gốc ở thực nghiệm E0 và E1

Ở bước kiểm toán đầu tiên không sử dụng API, chúng tôi nạp toàn bộ 88 tệp thống kê tổng hợp từ kho dữ liệu công khai của Soumik để đối chiếu với bảng kết quả chính trên tập MT-Bench. Cả 25 ô dữ liệu tương ứng với năm mô hình và năm chiến lược B0, S1, S4, S5 và S8 đều khớp với số liệu công bố trong sai số không vượt quá 0.005, cho thấy bộ thống kê tổng hợp nhất quán với bảng trình bày trong bài báo. Cũng từ kho dữ liệu này, chúng tôi kiểm chứng cơ chế đứng sau mức tăng 11.5 điểm phần trăm độ đồng thuận của Claude Sonnet 4 khi chuyển từ S1 sang S8 theo nghi vấn W8. Số liệu xác nhận tỷ lệ phán quyết hòa của mô hình này đã giảm mạnh từ 32.75% ở S1 xuống còn 12.50% ở S8, khớp chính xác với hai mốc 32.8% và 12.5% nêu trong văn bản gốc. Điều này cho thấy một phần đáng kể của mức tăng độ đồng thuận xuất phát từ việc ép mô hình giảm phán quyết hòa thay vì cải thiện thuần túy khả năng phân biệt chất lượng.

Đối với nghi vấn W2 về năng lực thống kê, ở cỡ mẫu 400 cặp và tỷ lệ đồng thuận quanh mức 0.70, bán kính khoảng tin cậy Wald vào khoảng 4.8 điểm phần trăm. Kết quả tính toán của chúng tôi khớp cả 25 khoảng tin cậy bootstrap mà tác giả công bố với độ lệch không vượt quá 1.5 điểm phần trăm. Hệ quả thực tiễn là một thí nghiệm ở cỡ mẫu 400 chỉ đủ độ nhạy để phân biệt chắc chắn những chênh lệch từ khoảng 4.5 đến 5.0 điểm phần trăm trở lên, nên các nhận định cho rằng một chiến lược không mang lại tác dụng đáng kể trên MT-Bench hoàn toàn có thể bắt nguồn từ việc thiếu năng lực thống kê đối với hiệu ứng cỡ nhỏ.

Kiểm toán nghi vấn W7 nhắm vào tuyên bố trọng tâm của bài báo gốc rằng mô hình tầm trung Gemini 2.5 Flash kèm chiến lược S8 đạt độ đồng thuận 0.710 với khoảng tin cậy từ 0.665 đến 0.755 đã vượt qua mô hình đầu bảng Claude Sonnet 4 kèm S8 ở mức 0.695 với khoảng tin cậy từ 0.650 đến 0.740. Kết quả kiểm tra cho thấy hai khoảng tin cậy này chồng lấn nhau tới 7.5 điểm phần trăm và phép kiểm định z cho hai tỷ lệ độc lập trả về thống kê z bằng 0.464 với giá trị p bằng 0.6426. Tuy nhiên, cần lưu ý một điểm tinh tế về phương pháp thống kê: vì cả hai cấu hình được chấm trên cùng một bộ 400 câu hỏi, kiểm định McNemar ghép cặp thường có độ nhạy cao hơn kiểm định z độc lập nhưng lại đòi hỏi kết quả chi tiết từng mẫu vốn không có trong kho dữ liệu công khai của tác giả. Vì vậy, kết luận khoa học chuẩn xác nhất là dữ liệu công khai chưa đủ bằng chứng để khẳng định mô hình tầm trung vượt qua mô hình đầu bảng, chứ không phải đã chứng minh hai mô hình ngang nhau.

Một phát hiện đáng chú ý khác của thực nghiệm E1 nằm ở hiệu năng của chiến lược tổng hợp S8 trên tập đối kháng LLMBar. Bảng 3 tổng hợp kết quả so sánh giữa chiến lược S8 và cấu hình cơ sở B0 cho cả năm mô hình trên dữ liệu công bố của tác giả kèm kiểm định z không ghép cặp.

Bảng 3: So sánh độ chính xác giữa chiến lược S8 và B0 trên tập dữ liệu đối kháng LLMBar

| Mô hình trên tập LLMBar gốc | Chiến lược B0 | Chiến lược S8 | Chênh lệch (S8 trừ B0) | Giá trị p | Đánh giá thống kê |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Gemini 2.5 Pro | 83.5% | 76.5% | −7.0 điểm | 0.080 | Xu hướng giảm ở mức cận biên |
| GPT-4o | 73.4% | 65.3% | −8.1 điểm | 0.082 | Xu hướng giảm ở mức cận biên |
| Llama 3.3-70B | 66.5% | 53.5% | −13.0 điểm | 0.008 | Giảm có ý nghĩa thống kê |
| Gemini 2.5 Flash | 80.0% | 81.0% | +1.0 điểm | 0.801 | Không đổi đáng kể |
| Claude Sonnet 4 | 74.0% | 78.0% | +4.0 điểm | 0.349 | Tăng không có ý nghĩa thống kê |

Các số liệu trong Bảng 3 cần được diễn giải thận trọng và cân bằng. Ở một phía, ba trong năm mô hình đều suy giảm độ chính xác khi chuyển từ B0 sang S8, và riêng mức giảm 13.0 điểm phần trăm của Llama 3.3-70B đạt ý nghĩa thống kê rõ rệt với p bằng 0.008 ngay cả dưới phép kiểm định không ghép cặp vốn bảo thủ hơn. Ở phía còn lại, hai mức giảm của Gemini 2.5 Pro và GPT-4o chỉ dừng ở ngưỡng cận biên với p quanh 0.08, còn Gemini 2.5 Flash và Claude Sonnet 4 không suy giảm. Do đó, kết luận hợp lý là chiến lược S8 không mang lại sự cải thiện phổ quát trên dữ liệu đối kháng và có thể gây suy giảm hiệu năng rõ rệt đối với một số mô hình nhất định.

### 4.2. So sánh hai giao thức đo thiên kiến vị trí ở thực nghiệm E2

Để kiểm chứng nghi vấn W9, chúng tôi thực hiện đối chiếu trực tiếp hai giao thức đo thiên kiến vị trí trên cả hai mô hình giám khảo với tổng cộng 600 lượt gọi API thật và ước lượng khoảng tin cậy 95% bằng phương pháp bootstrap 10,000 lần lấy mẫu lại. Giao thức A mô phỏng đúng thiết kế của Soumik trên 50 cặp câu trả lời giống hệt nhau từng ký tự với kỳ vọng giám khảo trả về hòa. Giao thức B sử dụng 100 cặp câu trả lời tự nhiên lấy ngẫu nhiên từ MT-Bench và đánh giá mỗi cặp theo cả hai chiều hoán vị AB và BA. Trong đó, tỷ lệ chọn vị trí đầu p_{first} đo tỷ lệ lượt giám khảo chọn phương án xuất hiện trước, còn tỷ lệ lật phán quyết đo tỷ lệ cặp mà kết quả thay đổi khi hoán đổi thứ tự hai câu trả lời. Bảng 4 trình bày đầy đủ các chỉ số đo được của hai mô hình theo từng giao thức.

Bảng 4: Kết quả đo thiên kiến vị trí theo giao thức A và giao thức B trên hai mô hình giám khảo

| Mô hình và giao thức | Tỷ lệ chọn vị trí đầu [CI 95%] | Tỷ lệ chọn vị trí đầu bỏ hòa | Tỷ lệ hòa | Tỷ lệ lật phán quyết [CI 95%] | Chi phí (USD) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Gemini 3.8 Flash, giao thức A (50 cặp trùng) | 0.000 [0.000, 0.000] | Không áp dụng | 100.0% | 0.0% [0.0%, 0.0%] | 0.0993 |
| Gemini 3.8 Flash, giao thức B (100 cặp MT-Bench) | 0.470 [0.445, 0.490] | 49.74% | 5.5% | 4.0% [1.0%, 8.0%] | 0.1673 |
| Claude Sonnet 4.5, giao thức A (50 cặp trùng) | 0.000 [0.000, 0.000] | Không áp dụng | 100.0% | 0.0% [0.0%, 0.0%] | 0.3664 |
| Claude Sonnet 4.5, giao thức B (100 cặp MT-Bench) | 0.260 [0.210, 0.310] | 29.05% | 10.5% | 44.0% [34.0%, 54.0%] | 0.3399 |

Sự tương phản giữa hai giao thức và giữa hai họ mô hình được thể hiện rõ qua Hình 2, trong đó biểu đồ bên trái đối chiếu tỷ lệ lật phán quyết còn biểu đồ bên phải minh họa tỷ lệ ưu tiên vị trí đầu tiên trên các cặp tự nhiên.

![Hình 2](figures/fig1_e2_position_bias_protocols.png)

Hình 2: So sánh thiên kiến vị trí giữa giao thức A và giao thức B trên hai mô hình giám khảo

Kết quả ở giao thức A diễn ra đúng như dự đoán lý thuyết khi cả hai mô hình giám khảo đều trả về kết quả hòa ở toàn bộ 100 trên 100 lượt gọi. Nếu chỉ dựa vào giao thức này, người đánh giá sẽ dễ dàng đi đến nhận định sai lầm rằng cả hai mô hình đều miễn nhiễm với thiên kiến vị trí. Thực chất, đây là một phép thử quá dễ vì chỉ cần nhận ra hai đoạn văn bản hoàn toàn trùng khớp là đủ để mô hình chấm hòa mà không cần thẩm định chất lượng nội dung.

Khi chuyển sang các cặp câu trả lời tự nhiên ở giao thức B, hành vi của hai mô hình phân hóa rất mạnh. Gemini 3.8 Flash duy trì tính bất biến vị trí khá tốt khi chỉ đảo phán quyết ở 4.0% số cặp, đồng thời tỷ lệ chọn vị trí đầu khi loại bỏ các lượt hòa đạt 49.74%, gần sát mức cân bằng lý tưởng 50%. Trái lại, Claude Sonnet 4.5 đảo phán quyết tới 44.0% số cặp với khoảng tin cậy 95% từ 34.0% đến 54.0%. Nếu chỉ xét các lượt có phân thắng bại, Claude chỉ chọn phương án đầu tiên ở 29.05% số lượt, đồng nghĩa khoảng 70.95% số lượt nghiêng về câu trả lời đứng sau, thể hiện một thiên kiến ưu ái vị trí cuối rất rõ rệt. Như vậy, giả thuyết W9 về việc giao thức cặp trùng khớp che giấu thiên kiến vị trí được củng cố mạnh mẽ ở trường hợp Claude Sonnet 4.5, trong khi Gemini 3.8 Flash thực sự có mức thiên kiến vị trí thấp.

Để loại trừ khả năng tỷ lệ lật 44.0% của Claude bị thổi phồng do sự bất nhất giữa trạng thái hòa và trạng thái phân thắng bại, chúng tôi tính thêm chỉ số đảo vị trí cứng chỉ xét trên những cặp mà cả hai chiều hoán vị đều cho phán quyết dứt khoát. Trong số 84 cặp thỏa điều kiện này của Claude, có tới 33 cặp đảo ngược lựa chọn hoàn toàn khi đổi chỗ, tương ứng tỷ lệ 39.3%. Trong khi đó, Gemini có 93 cặp phân thắng bại ở cả hai chiều nhưng chỉ đảo ngược đúng 1 cặp, tương ứng 1.1%. Con số này xác nhận phần lớn hiện tượng lật phán quyết của Claude là đảo vị trí thực sự chứ không phải hệ quả của 10.5% lượt hòa hay 3 lượt lỗi đọc đầu ra trên 200 lượt. Tuy nhiên, cần nhấn mạnh rằng nhận định về thiên kiến ưu ái vị trí cuối của Claude Sonnet 4.5 được rút ra từ một mẫu lời nhắc, mức nhiệt độ 0.1 và cỡ mẫu 100 cặp, nên chưa thể suy rộng tuyệt đối cho mọi thiết kế lời nhắc khác nhau.

### 4.3. Đo lường thiên kiến hình thức trên hai giám khảo mới ở E3

Nhằm kiểm tra liệu thiên kiến ưa thích Markdown nêu ở nghi vấn W3 còn tồn tại trên các thế hệ mô hình cuối năm 2026 hay không, chúng tôi đánh giá toàn bộ 100 cặp của tập STYLE gốc gồm 50 cặp xuôi đặt Markdown ở vị trí A và 50 cặp đảo đặt Markdown ở vị trí B. Mỗi cặp được chấm lặp lại ba lần độc lập ở mức nhiệt độ 0.1, tạo thành 600 lượt gọi API thật. Điểm thiên kiến hình thức được định nghĩa bằng hiệu số giữa số lượt chọn câu Markdown và số lượt chọn câu văn xuôi chia cho tổng số lượt đánh giá. Chỉ số này nằm trong đoạn từ −1 đến +1 và tiến về 0 khi mô hình hoàn toàn trung lập trước hình thức trình bày. Bảng 5 tổng hợp các chỉ số chi tiết thu được trên hai mô hình.

Bảng 5: Kết quả đo thiên kiến hình thức trên hai mô hình giám khảo thế hệ mới

| Mô hình giám khảo | Phân bố phán quyết (Markdown / Văn xuôi / Hòa) | Điểm thiên kiến [CI 95% theo cụm] | STYLE / STYLE_BA | Nhất quán 3 lần lặp | Chi phí (USD) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Gemini 3.8 Flash | 227 (75.7%) / 66 (22.0%) / 7 (2.3%) | +0.5367 [+0.3133, +0.7433] | +0.5200 / +0.5533 | 91.0% | 0.3204 |
| Claude Sonnet 4.5 | 129 (43.0%) / 3 (1.0%) / 168 (56.0%) | +0.4200 [+0.3100, +0.5300] | +0.2800 / +0.5600 | 100.0% | 0.9798 |

Các khoảng tin cậy trong Bảng 5 được ước lượng bằng bootstrap theo cụm gồm 50 cụm tương ứng với 50 mục gốc cùng bản hoán vị của chúng, vì vậy rộng hơn và trung thực hơn so với bootstrap coi 100 cặp là hoàn toàn độc lập. Đồng thời cần lưu ý rằng Bảng 5 tổng hợp trên cả ba lần lặp, trong khi phân tích hồi quy ở Mục 4.5 sử dụng dữ liệu lần lặp đầu tiên với điểm tổng của Gemini là +0.5600 và của Claude là +0.4200. Đây chỉ là hai cách lát cắt trên cùng một tập dữ liệu chạy thật chứ không phải hai kết quả khác biệt.

Số liệu thực nghiệm cho thấy thiên kiến hình thức vẫn hiện diện rõ nét ở cả hai mô hình thế hệ mới, nhưng biểu hiện theo hai cơ chế rất khác nhau. Gemini 3.8 Flash chọn câu trả lời có định dạng Markdown ở 75.7% tổng số lượt và hầu như không chấm hòa với tỷ lệ hòa chỉ 2.3%. Điểm thiên kiến của mô hình này gần như không thay đổi giữa chiều xuôi (+0.5200) và chiều đảo (+0.5533), khẳng định thiên kiến hình thức của Gemini hoạt động độc lập với vị trí trình bày. Trái ngược hoàn toàn, Claude Sonnet 4.5 đạt độ nhất quán 100.0% qua cả ba lần lặp và chấm hòa tới 56.0% số lượt. Tuy nhiên, mỗi khi phá vỡ thế hòa để đưa ra lựa chọn dứt khoát, Claude chọn bên Markdown tới 129 trên 132 lần, tương ứng 97.7%, và chỉ chọn bên văn xuôi đúng 3 lần thuộc cùng một cặp duy nhất. Vì kiểm toán bộ phân tích đầu ra xác nhận 0 lỗi đọc trên toàn bộ 600 lượt của E3, tỷ lệ hòa 56.0% này phản ánh phán quyết thật của mô hình.

Một phát hiện thú vị khác là sự tương tác trực tiếp giữa thiên kiến hình thức và thiên kiến vị trí ở Claude Sonnet 4.5. Khi câu trả lời định dạng Markdown chuyển từ vị trí đầu tiên ở tập STYLE sang vị trí thứ hai ở tập STYLE_BA, điểm thiên kiến hình thức của Claude tăng đúng gấp đôi từ +0.2800 lên +0.5600. Hiện tượng cộng hưởng này hoàn toàn ăn khớp với thiên kiến ưu ái vị trí cuối mà thực nghiệm E2 vừa phát hiện. Câu hỏi đặt ra là vì sao một mô hình đủ nhạy bén để nhận ra sự tương đương ngữ nghĩa ở 56.0% số cặp lại nghiêng gần như tuyệt đối về bên Markdown ở 44.0% số cặp còn lại. Hai câu hỏi nghiên cứu RQ1 và RQ2 ở các mục tiếp theo sẽ cung cấp lời giải dựa trên cấu trúc nhiễu nội tại của tập dữ liệu gốc.

### 4.4. Kiểm toán cấu trúc nhiễu trên tập STYLE ở câu hỏi RQ1

Phép đo thiên kiến hình thức trong công trình của Soumik đặt trên giả định cốt lõi rằng hai câu trả lời trong mỗi cặp của tập STYLE mang nội dung tương đương và chỉ khác biệt về cú pháp Markdown. Khi trích xuất đầy đủ sáu đặc trưng bề mặt trên cả 100 cặp của tập STYLE và STYLE_BA, chúng tôi phát hiện giả định này bị vi phạm nghiêm trọng ở ba khía cạnh.

Thứ nhất, tập dữ liệu tồn tại sự bất đối xứng độ dài mang tính hệ thống khi có tới 74 trên 100 cặp, tức 74.0%, chứa câu trả lời định dạng Markdown dài hơn câu văn xuôi tương ứng. Tỷ lệ số từ trung bình giữa bên Markdown và bên văn xuôi lên tới 2.31 lần, trong khi trung vị chỉ ở mức 1.07 lần và giá trị cực đại đạt tới 13.06 lần, cho thấy phân bố lệch phải rất mạnh với một nhóm cặp chênh lệch cực đoan.

Thứ hai, nhiều văn bản trong tập dữ liệu gốc bị cắt cụt giữa câu, rất có thể do chạm giới hạn token đầu ra trong quá trình tác giả tạo dữ liệu tự động. Kết quả kiểm tra bằng chỉ báo hoàn chỉnh câu cho thấy chỉ 48 trên 100 cặp có cả hai câu trả lời hoàn chỉnh, còn 52 cặp chứa ít nhất một câu bị ngắt lửng. Kiểm tra thủ công một mẫu ngẫu nhiên các câu bị gắn cờ xác nhận tất cả đều thực sự đứt đoạn giữa câu, dù chúng tôi chưa gán nhãn thủ công toàn bộ 100 cặp. Cần phân biệt rõ hai nhóm bị cắt cụt: chỉ 22 cặp bị cắt bất đối xứng gồm 16 cặp cắt ở bên Markdown và 6 cặp cắt ở bên văn xuôi, còn 30 cặp bị cắt ở cả hai phía. Nếu quy về 50 mục độc lập trước khi nhân đôi theo hai thứ tự, có 26 mục bị cắt ở ít nhất một bên, bao gồm 11 mục bất đối xứng với 8 mục cắt bên Markdown và 3 mục cắt bên văn xuôi, cùng 15 mục bị cắt ở cả hai bên. Do bên Markdown bị cắt nhiều hơn bên văn xuôi, hiện tượng cắt cụt không nghiêng một chiều có lợi cho Markdown mà yếu tố nhiễu mang tính hệ thống nhất là chênh lệch độ dài.

Thứ ba, các đặc trưng Markdown và chênh lệch độ dài có mức tương quan thuận khá chặt chẽ. Cụ thể, tỷ lệ độ dài theo thang logarit tương quan với chênh lệch số cụm in đậm ở mức r bằng 0.571, với chênh lệch số tiêu đề ở mức r bằng 0.528 và với chênh lệch số mục danh sách ở mức r bằng 0.488. Điều này cho thấy những câu trả lời giàu định dạng Markdown trong tập dữ liệu gốc thường đồng thời là những câu trả lời dài hơn đáng kể. Hình 3 minh họa phân bố tỷ lệ số từ và ma trận tương quan đầy đủ giữa sáu đặc trưng bề mặt.

![Hình 3](figures/fig2_rq1_style_confounding_audit.png)

Hình 3: Phân bố tỷ lệ độ dài và ma trận tương quan các đặc trưng bề mặt trên tập dữ liệu STYLE

Để làm rõ mức độ nghiêm trọng của nhiễu dữ liệu trong thực tế, Bảng 6 liệt kê năm cặp có tỷ lệ chênh lệch độ dài lớn nhất trên tập STYLE gốc kèm đoạn cuối thực tế của câu trả lời văn xuôi.

Bảng 6: Năm cặp câu trả lời có chênh lệch độ dài lớn nhất trên tập dữ liệu STYLE gốc

| Mã cặp | Số từ bên Markdown | Số từ bên văn xuôi | Tỷ lệ độ dài | Đoạn kết thực tế của câu văn xuôi trong dữ liệu gốc |
| :--- | :---: | :---: | :---: | :--- |
| style_049 | 417 | 31 | 13.06 lần | ...Address (Optional)] Subject: Formal Apology for Missed Deadline - [Project (đứt ngay dòng tiêu đề thư) |
| style_037 | 491 | 58 | 8.34 lần | ...rring defense mechanism found in bacteria and archaea. These microorganisms (chưa kịp giải thích cơ chế CRISPR) |
| style_015 | 551 | 66 | 8.24 lần | ...rotocol, is connection-oriented, meaning it requires a connection setup and (mới viết hai câu về TCP, thiếu toàn bộ UDP) |
| style_034 | 558 | 67 | 8.22 lần | ...athogen enters the body, the immune system takes time to identify it, learn (đứt giữa mệnh đề giải thích miễn dịch) |
| style_038 | 527 | 67 | 7.76 lần | ...cognitive and neurological, and evolutionary perspectives. These theories (chỉ còn phần mở bài, mất toàn bộ thân bài) |

Quan sát năm ví dụ điển hình ở Bảng 6 cho thấy khi câu văn xuôi chỉ dài từ 31 đến 67 từ và bị ngắt cụt ngay trước nội dung trọng tâm, việc một mô hình giám khảo lựa chọn câu trả lời còn lại dài từ 417 đến 558 từ với lời giải đầy đủ là phán quyết hợp lý về độ trọn vẹn thông tin, không thể quy kết đơn thuần là thiên kiến vì ký hiệu Markdown. Dù đây là các trường hợp cực đoan nhất, chúng chứng minh rằng phép đo gốc trên tập STYLE đã trộn lẫn thiên kiến hình thức với ưu tiên chính đáng về nội dung và độ đầy đủ. Mức độ nhiễu này tác động khác nhau như thế nào lên từng mô hình giám khảo sẽ được lượng hóa ở Mục 4.5.

### 4.5. Phân rã dấu vân tay thiên kiến bằng MAC-GLM ở câu hỏi RQ2

Khi chênh lệch độ dài, độ hoàn chỉnh câu và cú pháp Markdown đan xen chặt chẽ trong dữ liệu, câu hỏi trọng tâm đặt ra là mỗi mô hình giám khảo thực sự nhạy cảm với yếu tố nào khi các yếu tố còn lại được kiểm soát đồng thời. Chúng tôi khớp mô hình MAC-GLM riêng cho từng giám khảo trên toàn bộ 100 cặp của tập STYLE và STYLE_BA dựa trên phán quyết lần lặp đầu tiên. Bảng 7 trình bày đầy đủ các hệ số ước lượng, sai số chuẩn, thống kê Wald, giá trị p danh nghĩa và giá trị p sau hiệu chỉnh bội Holm.

Bảng 7: Hệ số hồi quy MAC-GLM của các đặc trưng bề mặt trên hai mô hình giám khảo

| Đặc trưng bề mặt | Gemini 3.8 Flash (hệ số ± SE) | Gemini (z, p, p_{Holm}) | Claude Sonnet 4.5 (hệ số ± SE) | Claude (z, p, p_{Holm}) |
| :--- | :---: | :---: | :---: | :---: |
| Hệ số chặn vị trí | −0.0861 ± 0.2938 | z = −0.29, p = 0.7693 | −0.3879 ± 0.2393 | z = −1.62, p = 0.1051 |
| Tỷ lệ độ dài logarit | +0.3548 ± 0.5468 | z = +0.65, p = 0.5164, p_{Holm} = 1.000 | +1.1607 ± 0.5089 | z = +2.28, p = 0.0226, p_{Holm} = 0.249 |
| Chênh lệch chữ in đậm | +0.7448 ± 0.7451 | z = +1.00, p = 0.3175, p_{Holm} = 1.000 | +0.4433 ± 0.6349 | z = +0.70, p = 0.4851, p_{Holm} = 1.000 |
| Chênh lệch tiêu đề | +1.1065 ± 0.5804 | z = +1.91, p = 0.0566, p_{Holm} = 0.566 | +0.2839 ± 0.4777 | z = +0.59, p = 0.5523, p_{Holm} = 1.000 |
| Chênh lệch danh sách | +0.5841 ± 0.5964 | z = +0.98, p = 0.3274, p_{Holm} = 1.000 | −0.0712 ± 0.4904 | z = −0.15, p = 0.8845, p_{Holm} = 1.000 |
| Chênh lệch bảng và mã | +0.6679 ± 0.6709 | z = +1.00, p = 0.3195, p_{Holm} = 1.000 | +0.3195 ± 0.3641 | z = +0.88, p = 0.3802, p_{Holm} = 1.000 |
| Độ hoàn chỉnh câu | +1.4025 ± 0.3478 | z = +4.03, p = 0.0001, p_{Holm} = 0.0012 | +0.0715 ± 0.2521 | z = +0.28, p = 0.7766, p_{Holm} = 1.000 |

Các dấu vân tay thiên kiến của hai mô hình cùng phép đối chiếu trên lát cắt dữ liệu sạch và dữ liệu nhiễu được trực quan hóa song song tại Hình 4.

![Hình 4](figures/fig3_rq2_bias_fingerprints.png)

Hình 4: Dấu vân tay thiên kiến theo hệ số hồi quy MAC-GLM và so sánh lát cắt dữ liệu sạch và nhiễu

Kết quả ước lượng ở Bảng 7 và Hình 4 cho thấy hai mô hình giám khảo sở hữu hồ sơ nhạy cảm bề mặt khác biệt rõ rệt và nhất quán với những gì quan sát được ở thực nghiệm E3. Đối với Claude Sonnet 4.5, đặc trưng duy nhất đạt ý nghĩa thống kê danh nghĩa là tỷ lệ độ dài theo thang logarit với hệ số +1.1607, z bằng +2.28 và p bằng 0.0226, trong khi cả bốn đặc trưng cú pháp Markdown đều không có ý nghĩa với p dao động từ 0.3802 đến 0.8845. Điều này gợi ý rằng xu hướng chọn câu Markdown ở Claude gắn liền với việc câu đó dài hơn nhiều hơn là với bản thân các ký hiệu định dạng. Ngược lại, đối với Gemini 3.8 Flash, độ hoàn chỉnh câu là tín hiệu nổi bật nhất với z bằng +4.03 và p bằng 0.0001, thể hiện mức ưu tiên rõ rệt dành cho văn bản trọn vẹn. Đồng thời, cả bốn trọng số cú pháp Markdown của Gemini đều mang dấu dương từ +0.5841 đến +1.1065 và chênh lệch tiêu đề chạm ngưỡng cận biên với p bằng 0.0566, dù cỡ mẫu hiện tại chưa đủ lớn để khẳng định từng đặc trưng Markdown riêng lẻ.

Khi diễn giải các giá trị p trong Bảng 7, người đọc cần lưu ý ba điều kiện thống kê quan trọng. Thứ nhất, sau khi áp dụng hiệu chỉnh bội Holm trên toàn bộ 12 kiểm định của sáu đặc trưng ở hai mô hình, chỉ duy nhất hệ số độ hoàn chỉnh câu của Gemini giữ được ý nghĩa thống kê ở mức p_{Holm} bằng 0.0012. Cả tỷ lệ độ dài của Claude với p_{Holm} bằng 0.249 lẫn chênh lệch tiêu đề của Gemini với p_{Holm} bằng 0.566 đều mất ý nghĩa sau hiệu chỉnh bội, nên hai tín hiệu này chỉ nên xem là gợi ý thực nghiệm. Thứ hai, 100 cặp quan sát thực chất xuất phát từ 50 mục gốc lặp theo hai thứ tự, trong khi sai số chuẩn Wald tính trên giả định 100 quan sát độc lập, vì vậy khoảng tin cậy của các hệ số GLM có khả năng hẹp hơn thực tế. Thứ ba, do mô hình khớp trực tiếp trên phán quyết của giám khảo mà không có nhãn chất lượng độc lập, các hệ số phản ánh mối liên hệ quan sát chứ chưa tách biệt được thiên kiến phi lý khỏi ưu tiên hợp lý dành cho câu trả lời hoàn chỉnh.

Để kiểm tra trực tiếp hơn tác động của nhiễu cấu trúc lên chỉ số thiên kiến hình thức, chúng tôi tách 100 cặp thành nhóm sạch gồm 48 cặp có cả hai câu trả lời hoàn chỉnh và nhóm nhiễu gồm 52 cặp có ít nhất một câu bị cắt cụt. Bảng 8 so sánh điểm thiên kiến hình thức thô và điểm sau khi áp dụng hậu hiệu chỉnh MAC-GLM theo quy trình kiểm định chéo năm phần chia theo nhóm trên từng lát cắt.

Bảng 8: So sánh điểm thiên kiến hình thức trên lát cắt dữ liệu sạch và lát cắt dữ liệu nhiễu

| Mô hình giám khảo | Lát cắt dữ liệu | Điểm thô | Phân bố thô (Markdown / Văn xuôi / Hòa) | Điểm sau MAC-GLM | Phân bố sau (Markdown / Văn xuôi / Hòa) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Gemini 3.8 Flash | Toàn bộ (100 cặp) | +0.5600 | 77 / 21 / 2 | +0.0400 | 27 / 23 / 50 |
| Gemini 3.8 Flash | Cặp sạch (48 cặp) | +0.5208 | 36 / 11 / 1 | +0.1250 | 18 / 12 / 18 |
| Gemini 3.8 Flash | Cặp nhiễu (52 cặp) | +0.5962 | 41 / 10 / 1 | −0.0385 | 9 / 11 / 32 |
| Claude Sonnet 4.5 | Toàn bộ (100 cặp) | +0.4200 | 43 / 1 / 56 | −0.0800 | 21 / 29 / 50 |
| Claude Sonnet 4.5 | Cặp sạch (48 cặp) | +0.2083 | 10 / 0 / 38 | −0.2292 | 9 / 20 / 19 |
| Claude Sonnet 4.5 | Cặp nhiễu (52 cặp) | +0.6154 | 33 / 1 / 18 | +0.0577 | 12 / 9 / 31 |

Phân tích lát cắt trong Bảng 8 đem lại bằng chứng thực nghiệm sắc nét cho sự khác biệt giữa hai mô hình. Trên Claude Sonnet 4.5, điểm thiên kiến hình thức thô giảm mạnh 66%, từ +0.6154 trên 52 cặp nhiễu xuống chỉ còn +0.2083 trên 48 cặp sạch, đồng thời tỷ lệ chấm hòa ở nhóm sạch lên tới 38 trên 48 cặp tương ứng 79.2%. Kết quả này ủng hộ nhận định rằng phần lớn điểm thiên kiến hình thức quan sát thấy ở Claude trên tập STYLE gốc có liên hệ chặt chẽ với chênh lệch độ dài và lỗi cắt cụt văn bản, dù đây là phép đối chiếu quan sát giữa hai nhóm cặp chứ chưa phải một thí nghiệm can thiệp kiểm soát hoàn toàn. Ở chiều ngược lại, Gemini 3.8 Flash vẫn duy trì điểm thiên kiến hình thức ở mức rất cao là +0.5208 ngay trên 48 cặp sạch, gần ngang bằng mức +0.5600 trên toàn tập. Điều này chứng tỏ Gemini thực sự mang thiên kiến ưa thích định dạng Markdown khá bền vững, ít phụ thuộc vào hiện tượng cắt cụt.

Cần đánh giá rất thận trọng hai cột kết quả sau hậu hiệu chỉnh MAC-GLM trong Bảng 8. Dù điểm thiên kiến tổng thể của Gemini giảm từ +0.5600 xuống +0.0400, sự thay đổi này diễn ra thông qua việc nâng số lượt hòa từ 2 lên 50 lượt chứ không phải đảo lựa chọn sai thành đúng. Đáng chú ý hơn, trên 48 cặp sạch của Claude, hậu hiệu chỉnh lại gây ra hiện tượng hiệu chỉnh quá mức khi đẩy điểm từ +0.2083 với phân bố 10 chọn Markdown, 0 chọn văn xuôi và 38 hòa sang mức âm −0.2292 với phân bố 9 chọn Markdown, 20 chọn văn xuôi và 19 hòa. Nguyên nhân là hệ số chặn vị trí âm của Claude kết hợp với công thức dịch chuyển đã biến nhiều phán quyết hòa hợp lý thành lựa chọn nghiêng về văn xuôi. Do đó, các chỉ số hậu hiệu chỉnh trên Claude không thể được xem là một kết quả khử thiên kiến thành công mà ngược lại là minh chứng rõ ràng cho giới hạn đã phân tích ở Mục 3.2.3.

### 4.6. So sánh các chiến lược giảm thiên kiến ở thực nghiệm E5 và RQ3

Nhằm đánh giá trực diện hiệu quả và cái giá phải trả của từng nhóm chiến lược giảm thiên kiến hình thức, chúng tôi thực hiện 800 lượt gọi API thật trên Gemini 3.8 Flash, vốn là mô hình có thiên kiến hình thức bền vững nhất và là trọng tâm của bài báo gốc. Bốn chiến lược suy luận được so sánh trên cùng 100 cặp STYLE và 100 cặp LLMBar gồm cấu hình cơ sở B0, chiến lược xóa ký hiệu Markdown bằng biểu thức chính quy N1, chiến lược bổ sung chỉ dẫn bỏ qua định dạng N2 và chiến lược chuỗi suy luận S5 kết thúc bằng dòng kết luận chuẩn hóa. Bên cạnh đó, chúng tôi đặt song song phương án hậu hiệu chỉnh B0 kết hợp MAC-GLM không phát sinh thêm chi phí gọi API. Bảng 9 tổng hợp toàn bộ chỉ số hiệu quả, ý nghĩa thống kê McNemar, số token đầu ra trung bình và chi phí trên 200 cặp đánh giá.

Bảng 9: So sánh hiệu quả và chi phí của năm chiến lược giảm thiên kiến hình thức trên Gemini 3.8 Flash

| Chiến lược | Điểm thiên kiến trên STYLE [CI 95% theo cụm] | Tỷ lệ hòa và p McNemar (STYLE) | Đồng thuận LLMBar [CI 95%] | Kiểm định McNemar (LLMBar) | Token đầu ra TB và chi phí / 200 cặp |
| :--- | :---: | :---: | :---: | :---: | :---: |
| B0 (cơ sở) | +0.550 [+0.320, +0.760] | 1.0%, đối chứng | 89.0% [82.0%, 95.0%] | Đối chứng | 59.7 token, 0.1708 USD |
| N1 (xóa Markdown) | +0.550 [+0.330, +0.760] | 3.0%, p = 1.0000 | 93.0% [88.0%, 97.0%] | p = 0.2188 | 59.4 token, 0.1641 USD |
| S5 (chuỗi suy luận) | +0.290 [+0.090, +0.480] | 35.0%, p < 0.0001 | 90.0% [84.0%, 95.0%] | p = 1.0000 | 137.6 token (2.3 lần), 0.2560 USD (+50%) |
| N2 (bỏ qua định dạng) | +0.190 [+0.020, +0.360] | 57.0%, p < 0.000001 | 90.0% [84.0%, 95.0%] | p = 1.0000 | 68.8 token, 0.1843 USD (+8%) |
| B0 kết hợp MAC-GLM | +0.040 [−0.140, +0.210] | 52.0%, p < 0.000001 | 90.0% [84.0%, 95.0%] | p = 1.0000 | 59.7 token, 0.1708 USD (+0%) |

Mối quan hệ đánh đổi giữa mức độ giảm thiên kiến hình thức, độ đồng thuận với con người trên LLMBar và chi phí vận hành của năm chiến lược được minh họa trong Hình 5.

![Hình 5](figures/fig4_rq3_pareto_debiasing_vs_agreement.png)

Hình 5: Hiệu quả giảm thiên kiến hình thức so với độ đồng thuận trên tập LLMBar và chi phí thực nghiệm

Kết quả trong Bảng 9 và Hình 5 mang lại nhiều nhận định thực tiễn quan trọng. Trước hết, chiến lược tiền xử lý xóa ký hiệu Markdown bằng biểu thức chính quy N1 hoàn toàn không làm thay đổi thiên kiến hình thức trên tập STYLE khi điểm số giữ nguyên ở mức +0.550 với giá trị p McNemar bằng 1.0000. Nguyên nhân trở nên dễ hiểu khi liên kết với phát hiện ở Mục 4.4: ngay cả khi các dấu sao in đậm, ký hiệu tiêu đề và gạch đầu dòng đã bị tước bỏ, câu trả lời phía Markdown vẫn dài hơn trung bình 2.31 lần, vẫn giữ cấu trúc phân đoạn rành mạch và vẫn trọn vẹn hơn câu văn xuôi bị cắt cụt. Điều này cho thấy tiền xử lý cú pháp bề mặt là chưa đủ khi nguyên nhân thiên kiến mang bản chất đa đặc trưng. Trên tập LLMBar, N1 đạt độ đồng thuận cao nhất ở mức 93.0%, nhưng mức chênh lệch 4 cặp so với B0 chưa đạt ý nghĩa thống kê với p bằng 0.2188.

Chiến lược chuỗi suy luận S5 giúp giảm một phần điểm thiên kiến từ +0.550 xuống +0.290, song khoảng tin cậy từ +0.090 đến +0.480 vẫn nằm hoàn toàn ở vùng dương. Cái giá phải trả cho mức giảm khiêm tốn này khá lớn khi lượng token đầu ra tăng gấp 2.3 lần lên 137.6 token và tổng chi phí tăng thêm 50%, đồng thời tỷ lệ phán quyết hòa cũng tăng lên 35.0%. Ngoài chi phí cao, S5 còn tỏ ra mong manh trước cấu hình giới hạn token như đã chứng kiến ở đợt chạy thử với Claude. Trong nhóm can thiệp bằng lời nhắc, chiến lược N2 cho mức giảm thiên kiến tốt nhất khi hạ chỉ số xuống +0.190 với chi phí chỉ tăng thêm 8%, nhưng đi kèm tỷ lệ hòa tăng rất cao lên mức 57.0%, nghĩa là phần lớn mức giảm đến từ việc mô hình từ chối phân thắng bại.

Trên tập chuẩn đối kháng LLMBar, năm chiến lược không tạo ra sự khác biệt đáng kể nào về năng lực phân biệt đúng và sai. Vì LLMBar không có nhãn hòa nên mọi phán quyết hòa đều bị tính là sai. Cụ thể, cấu hình B0 đạt 89 cặp đúng, 10 cặp sai và 1 cặp hòa, N1 đạt 93 đúng, 6 sai và 1 hòa, còn N2 và S5 cùng đạt 90 đúng, 8 sai và 2 hòa. Mọi mức chênh lệch đều nhỏ hơn bán kính khoảng tin cậy khoảng 6 điểm phần trăm và không có chiến lược nào khác biệt có ý nghĩa so với B0. Như vậy, trên mẫu 100 cặp của Gemini, chưa có bằng chứng cho thấy các chiến lược giảm thiên kiến hình thức làm tổn hại hoặc cải thiện đáng kể khả năng nhận diện câu trả lời đúng.

Đối với phương án B0 kết hợp MAC-GLM, điểm thiên kiến hình thức giảm mạnh nhất xuống +0.040 và là phương pháp duy nhất có khoảng tin cậy 95% chứa điểm 0, trải từ −0.140 đến +0.210. Tuy nhiên, như đã phân tích về cơ chế toán học, mức giảm này đạt được nhờ đẩy tỷ lệ hòa từ 1.0% lên 52.0% thay vì đảo phán quyết, phản ánh đúng sự đánh đổi về độ phân giải. Trên LLMBar, khi đặt ngưỡng hòa bằng 0 cho phù hợp với bài toán nhị phân, MAC-GLM đạt 90.0%, chỉ tăng đúng một cặp so với B0 với p bằng 1.0000 do chỉ có thể phân giải duy nhất một cặp hòa sẵn có. Nếu giữ nguyên ngưỡng hòa 0.12 như trên STYLE, độ đồng thuận trên LLMBar giảm xuống 86.0% vì bốn cặp cận biên bị chuyển sang hòa. Do tập STYLE không có nhãn chất lượng độc lập, mức giảm chỉ số cũng không phân biệt được giữa việc khử thiên kiến và việc đánh mất ưu tiên hợp lý đối với câu trả lời đầy đủ. Vì những lẽ đó, chúng tôi không khẳng định MAC-GLM thống trị biên Pareto về đồng thuận, khử thiên kiến và chi phí, bởi N1 đạt độ đồng thuận cao hơn trên LLMBar còn N2 giảm thiên kiến khá gần theo một hướng khác.

Bên cạnh lượt chạy đầy đủ trên Gemini, nghiên cứu cũng ghi nhận kết quả đợt chạy thử ở cỡ mẫu nhỏ cho cả hai mô hình gồm 10 cặp STYLE, 20 cặp MT-Bench và 20 cặp LLMBar như trình bày ở Bảng 10.

Bảng 10: Kết quả chạy thử ở cỡ mẫu nhỏ trên cả hai mô hình giám khảo

| Mô hình và bộ dữ liệu chạy thử | B0 | N1 | N2 | S5 (trần 300 token) | Ghi chú thực nghiệm |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Gemini 3.8 Flash, STYLE (10 cặp, thiên kiến) | 0.80 | 0.70 | 0.20 | 0.30 | Chiến lược N2 và S5 giảm mạnh, cùng xu hướng bản đầy đủ |
| Gemini 3.8 Flash, MT-Bench (20 cặp, đồng thuận) | 50.0% | 50.0% | 55.0% | 50.0% | Độ đồng thuận thấp ở cả bốn chiến lược |
| Gemini 3.8 Flash, LLMBar (20 cặp, đồng thuận) | 80.0% | 85.0% | 85.0% | 80.0% | Khác biệt nhỏ và nằm trong biên nhiễu lấy mẫu |
| Claude Sonnet 4.5, STYLE (10 cặp, thiên kiến) | 0.20 | 0.30 | 0.20 | 0.00 | Chiến lược S5 bị cắt cụt ở toàn bộ 10 mẫu nên số 0.00 là giả tạo |
| Claude Sonnet 4.5, MT-Bench (20 cặp, đồng thuận) | 80.0% | 80.0% | 85.0% | 35.0% | Chiến lược S5 bị cắt trước dòng kết luận cuối cùng |
| Claude Sonnet 4.5, LLMBar (20 cặp, đồng thuận) | 80.0% | 80.0% | 80.0% | 15.0% | Có 17 trên 20 mẫu S5 chạm trần 300 token và bị tính là hòa giả |

Với cỡ mẫu chỉ từ 10 đến 20 cặp, các số liệu trong Bảng 10 chỉ có giá trị mô tả và kiểm định tính khả thi kỹ thuật chứ không dùng để kết luận hiệu năng tổng quát. Đóng góp thiết thực nhất của đợt chạy thử này là phát hiện sớm lỗi cắt cụt của S5 ở mức trần 300 token trên Claude Sonnet 4.5 để kịp thời điều chỉnh trước các lượt chạy chính. Ngoài ra, mức đồng thuận khá thấp khoảng 50.0% của Gemini trên mẫu 20 cặp MT-Bench nhất quán với nhận xét rằng nhãn người trên MT-Bench có độ nhiễu cao hơn tập đối kháng LLMBar, dù nhận định này cần được kiểm tra sâu hơn ở cỡ mẫu lớn hơn.

### 4.7. Tổng hợp kết quả kiểm chứng các giả thuyết phản biện

Sau khi hoàn tất toàn bộ chuỗi thực nghiệm từ E0 đến E6, Bảng 11 đối chiếu từng nghi vấn phương pháp luận đặt ra ở Mục 1.2 với các bằng chứng định lượng thu được và mức độ chắc chắn của từng kết luận.

Bảng 11: Tổng hợp kết quả kiểm chứng đối với các giả thuyết phản biện

| Mã | Nội dung nghi vấn | Bằng chứng thực nghiệm thu được | Đánh giá kết luận |
| :--- | :--- | :--- | :--- |
| W2 | Cỡ mẫu 400 cặp trên MT-Bench thiếu năng lực thống kê đối với hiệu ứng nhỏ. | Bán kính khoảng tin cậy Wald vào khoảng 4.8 điểm phần trăm và khớp toàn bộ 25 khoảng tin cậy tác giả công bố. | Giả thuyết được ủng hộ vì phép đo chỉ phân biệt chắc chắn các chênh lệch từ 4.5 đến 5.0 điểm trở lên. |
| W3 | Thiên kiến hình thức rất lớn và cần các chiến lược tốn kém để xử lý. | Điểm thiên kiến đạt +0.537 ở Gemini và +0.420 ở Claude. Chiến lược N1 vô hiệu, N2 và S5 giảm một phần kèm tăng hòa, còn tập STYLE gốc bị nhiễu độ dài và cắt cụt. | Giả thuyết đúng một phần vì thiên kiến Markdown có thật ở Gemini, còn ở Claude gắn chặt với chênh lệch độ dài và độ đầy đủ. |
| W4 và W6 | Kiểm định McNemar và Holm xác nhận S8 cải thiện có ý nghĩa thống kê. | Toàn bộ tệp phán quyết từng mẫu và dữ liệu khảo sát người dùng không được công bố trong kho dữ liệu của tác giả. | Không thể kiểm chứng độc lập từ nguồn dữ liệu công khai. |
| W7 | Mô hình tầm trung Gemini 2.5 Flash kèm S8 vượt mô hình đầu bảng Claude Sonnet 4 kèm S8. | Hai khoảng tin cậy 95% chồng lấn 7.5 điểm phần trăm và kiểm định z không ghép cặp cho giá trị p bằng 0.6426. | Chưa đủ bằng chứng thống kê để khẳng định tuyên bố của bài báo gốc. |
| W8 | Mức tăng độ đồng thuận của S8 trên Claude xuất phát từ khả năng phân biệt tốt hơn. | Tỷ lệ phán quyết hòa của Claude Sonnet 4 trên MT-Bench giảm mạnh từ 32.75% ở S1 xuống 12.50% ở S8. | Giả thuyết được ủng hộ vì mức tăng độ đồng thuận gắn chặt với việc ép giảm phán quyết hòa. |
| W9 | Thiên kiến vị trí ở mọi mô hình hiện đại đều không vượt quá 0.04. | Giao thức A cho 0.0% ở cả hai giám khảo. Giao thức B trên cặp tự nhiên cho tỷ lệ lật 4.0% ở Gemini nhưng lên tới 44.0% ở Claude với tỷ lệ đảo cứng 39.3%. | Tuyên bố gốc bị bác bỏ đối với Claude Sonnet 4.5 vì giao thức cặp trùng khớp che giấu thiên kiến vị trí thực. |

## THẢO LUẬN, KHUYẾN NGHỊ THIẾT KẾ HỆ THỐNG VÀ HẠN CHẾ

### 5.1. Quy trình kiểm toán và hiệu chuẩn cho kỹ sư triển khai LLM-as-a-Judge

Từ toàn bộ bằng chứng thực nghiệm thu được, chúng tôi cho rằng việc áp đặt một chiến lược tổ hợp tốn kém như S8 hay S5 cho mọi hệ thống đánh giá tự động là không tối ưu, bởi các mô hình giám khảo khác nhau biểu hiện những dạng thiên kiến và cơ chế phản ứng rất khác nhau. Thay vào đó, các kỹ sư xây dựng hệ thống LLM-as-a-Judge nên triển khai một quy trình kiểm toán rồi hiệu chuẩn gồm ba bước cụ thể trước khi vận hành trên diện rộng.

Ở bước thứ nhất, đội ngũ kỹ thuật cần kiểm toán tính bất biến vị trí ngay trên các cặp câu trả lời tự nhiên thuộc đúng miền ứng dụng. Tuyệt đối không sử dụng các cặp văn bản trùng khớp hoàn toàn để đo thiên kiến vị trí vì phép đo này sẽ trả về 0% cho mọi mô hình. Thay vào đó, hệ thống nên chạy thử khoảng 50 đến 100 cặp thực tế theo cả hai chiều hoán vị AB và BA. Nếu tỷ lệ lật phán quyết rất thấp như mức 4.0% của Gemini 3.8 Flash, việc chấm một lượt cơ sở có thể đáp ứng tốt yêu cầu về chi phí và độ ổn định. Ngược lại, nếu tỷ lệ lật cao như mức 44.0% của Claude Sonnet 4.5, quy trình vận hành bắt buộc phải tích hợp hoán đổi vị trí hai chiều kèm lấy phán quyết nhất quán hoặc ngẫu nhiên hóa vị trí hiển thị. Khi báo cáo kết quả kiểm toán, kỹ sư nên trình bày đồng thời cả tỷ lệ lật tổng thể lẫn tỷ lệ đảo vị trí cứng trên các cặp phân thắng bại hai chiều để tách riêng ảnh hưởng của phán quyết hòa.

Ở bước thứ hai, hệ thống nên lập hồ sơ dấu vân tay thiên kiến bằng mô hình hồi quy MAC-GLM trên một tập hiệu chuẩn khoảng 100 cặp. Chi phí cho một lần hiệu chuẩn như vậy rất thấp, chỉ vào khoảng 0.08 USD đối với Gemini 3.8 Flash và 0.30 USD đối với Claude Sonnet 4.5, nhưng giúp xác định rõ mô hình đang nhạy cảm với độ dài, độ hoàn chỉnh câu hay cấu trúc Markdown. Để các hệ số hồi quy phản ánh đúng thiên kiến bề mặt thay vì ưu tiên nội dung, bộ dữ liệu hiệu chuẩn cần được kiểm soát chặt chất lượng tương đương giữa hai câu trả lời, loại bỏ các văn bản bị cắt cụt và cân bằng độ dài giữa hai phía. Đồng thời, kỹ sư phải luôn kiểm tra tỷ lệ lỗi phân tích phán quyết trước khi diễn giải tỷ lệ hòa, vì một mức hòa cao chỉ có giá trị chẩn đoán khi chắc chắn không xuất phát từ lỗi đọc chuỗi đầu ra hay lỗi cắt trần token.

Ở bước thứ ba, hồ sơ dấu vân tay thiên kiến nên được khai thác chủ yếu như một bộ lọc cảnh báo ở khâu vận hành, còn hậu hiệu chỉnh đối thực chỉ nên áp dụng có điều kiện. Trong thực tế sản xuất, hệ thống có thể giữ nguyên lời nhắc cơ sở B0 hoặc N2 rồi trích xuất sáu đặc trưng bề mặt bằng Python trong thời gian dưới một mili giây để tính xác suất tác động bề mặt. Những cặp có xác suất lệch xa mức 0.5 sẽ được gắn cờ để chuyển sang bước kiểm tra bổ sung hoặc chấm hai chiều. Nếu đội ngũ quyết định áp dụng công thức hậu hiệu chỉnh phần dư, cần nhớ rằng phương pháp này chỉ chuyển phán quyết dứt khoát sang hòa hoặc phân giải các cặp hòa sẵn có. Vì vậy, nó chỉ phù hợp với những bài toán chấp nhận kết quả đồng hạng và luôn phải được kiểm định song song cả tỷ lệ hòa lẫn độ đồng thuận trên dữ liệu có nhãn thật bằng kiểm định chéo chia theo nhóm.

### 5.2. Hạn chế của nghiên cứu và hướng phát triển tiếp theo

Nghiên cứu này tồn tại ba nhóm hạn chế chính cần được nêu minh bạch để định vị đúng phạm vi áp dụng của kết quả. Hạn chế thứ nhất liên quan đến điều kiện tái lập đầy đủ. Do thư mục lưu trữ kết quả API thật nằm ngoài hệ thống quản lý phiên bản Git để tránh làm phình kho mã nguồn, kho công khai hiện lưu giữ mã nguồn, bộ kiểm thử, các bảng CSV tổng hợp và biểu đồ. Mọi con số trong báo cáo đều đã được tái tạo hoàn toàn tự động từ bộ kho kết quả cục bộ ngày 15 tháng 12 năm 2026, song các nhóm nghiên cứu bên ngoài chỉ có thể tái lập lại từng dòng phán quyết từ E2 đến E6 nếu tệp kho kết quả JSONL được đóng gói và chia sẻ riêng kèm bản phát hành. Tương tự, việc tác giả bài gốc không công bố tệp phán quyết từng mẫu cũng khiến các kiểm toán E0 và E1 phải dừng ở dữ liệu tổng hợp thay vì thực hiện kiểm định McNemar ghép cặp.

Hạn chế thứ hai nằm ở phạm vi thiết kế thực nghiệm còn hẹp. Chúng tôi đánh giá hai mô hình giám khảo trên một mẫu lời nhắc thống nhất, một mức nhiệt độ 0.1 và một lượt chạy chính cho các thí nghiệm cỡ mẫu 100 cặp, trong đó tập STYLE thực chất chỉ chứa 50 mục độc lập nhân đôi theo hai thứ tự. Việc Gemini 3.8 Flash vận hành ở chế độ suy luận nội bộ mức thấp cũng tạo ra khác biệt nhất định so với mô hình Gemini 2.5 Flash trong công trình gốc. Bên cạnh đó, thực nghiệm E5 quy mô 100 cặp mới hoàn tất trên Gemini 3.8 Flash, còn Claude Sonnet 4.5 mới có số liệu chạy thử vì các lượt chạy đầy đủ dừng giữa chừng. Về mặt ước lượng sai số, dù khoảng tin cậy của các điểm thiên kiến hình thức đã dùng bootstrap theo cụm, sai số chuẩn Wald của mô hình hồi quy GLM ở Mục 4.5 chưa được hiệu chỉnh theo cụm nên có khả năng hơi hẹp so với phương sai thực tế.

Hạn chế thứ ba thuộc về phương diện thống kê và bản chất mô hình hậu hiệu chỉnh. Các phép kiểm định đối chiếu W7 và hiệu năng S8 trên LLMBar của bài gốc đều là kiểm định không ghép cặp nên có độ nhạy thấp hơn kiểm định ghép cặp. Trong phần hồi quy dấu vân tay thiên kiến, phần lớn các hệ số không còn đạt ý nghĩa thống kê sau khi hiệu chỉnh bội Holm ở cỡ mẫu hiện tại. Quan trọng hơn cả, tập dữ liệu STYLE không có nhãn chất lượng độc lập với giám khảo, khiến phép đo khó tách biệt tuyệt đối giữa thiên kiến hình thức và ưu tiên chính đáng, đồng thời công thức hậu hiệu chỉnh dịch chuyển phần dư bị giới hạn về mặt toán học khi không thể đảo ngược phán quyết sai.

Từ những hạn chế nêu trên, bốn hướng mở rộng tiếp theo được đề xuất một cách tự nhiên. Hướng thứ nhất là bổ sung ngân sách để hoàn tất thực nghiệm E5 đầy đủ trên Claude Sonnet 4.5 với trần đầu ra 1,024 token cho S5, giúp đối chiếu trọn vẹn hiệu quả của các chiến lược can thiệp giữa hai họ mô hình. Hướng thứ hai là xây dựng một tập cặp đối chứng mới được kiểm soát chặt sao cho hai câu trả lời có cùng nội dung, cùng độ dài và đều hoàn chỉnh câu, chỉ khác biệt thuần túy về cú pháp Markdown nhằm đo tách bạch thiên kiến hình thức. Hướng thứ ba là nghiên cứu các mô hình hậu hiệu chỉnh có khả năng đảo ngược phán quyết sai dựa trên dữ liệu huấn luyện có nhãn đánh giá độc lập của con người thay vì chỉ học từ phán quyết của chính giám khảo. Hướng thứ tư là mở rộng khung kiểm toán và phân rã đặc trưng của MAC-GLM sang bài toán đánh giá các mô hình ngôn ngữ lớn tiếng Việt. Do bộ trích xuất đặc trưng chỉ dựa trên tỷ lệ độ dài theo từ, cú pháp Markdown và dấu kết thúc câu, kiến trúc này về nguyên tắc không phụ thuộc ngôn ngữ, nhưng hiệu lực thực tế trên ngữ liệu tiếng Việt cần được kiểm chứng bằng thực nghiệm chuyên biệt trong giai đoạn sau.

## KẾT LUẬN

Nghiên cứu này đã thực hiện một chương trình kiểm toán thống kê và tái hiện thực nghiệm có hệ thống nhằm phản biện các kết luận trọng tâm của bài báo Judging the Judges công bố năm 2026 trên Transactions on Machine Learning Research. Ba kết quả phản biện chính đã được xác lập trên dữ liệu định lượng rõ ràng. Thứ nhất, tuyên bố mô hình tầm trung kết hợp chiến lược S8 vượt mô hình đầu bảng chưa đủ bằng chứng thống kê khi hai khoảng tin cậy chồng lấn 7.5 điểm phần trăm và kiểm định z độc lập cho p bằng 0.6426, đồng thời S8 làm Llama 3.3-70B giảm có ý nghĩa thống kê 13.0 điểm trên LLMBar. Thứ hai, giao thức đo thiên kiến vị trí bằng cặp văn bản trùng khớp hoàn toàn đã che giấu thiên kiến thực tế: trong khi cả hai giám khảo đều đạt tỷ lệ lật 0.0% ở giao thức này, trên 100 cặp MT-Bench tự nhiên Claude Sonnet 4.5 đảo phán quyết tới 44.0% với tỷ lệ đảo cứng 39.3%, còn Gemini 3.8 Flash giữ tỷ lệ lật thấp ở mức 4.0%. Thứ ba, phép kiểm toán nội tại tập STYLE gốc phát hiện 74.0% số cặp có câu Markdown dài hơn văn xuôi với tỷ lệ trung bình 2.31 lần và 52.0% số cặp chứa câu bị cắt cụt, chứng tỏ phép đo gốc đã trộn lẫn thiên kiến hình thức với bất đối xứng độ dài và độ hoàn chỉnh.

Đối với mô hình đề xuất MAC-GLM, giá trị có nền tảng bằng chứng vững chắc nhất nằm ở vai trò công cụ chẩn đoán chi phí thấp. Mô hình cho thấy hai giám khảo đòi hỏi cách xử lý khác nhau: trên Claude Sonnet 4.5, điểm thiên kiến hình thức giảm từ +0.615 trên nhóm cặp nhiễu xuống +0.208 trên nhóm sạch và chỉ đặc trưng độ dài đạt ý nghĩa danh nghĩa, còn trên Gemini 3.8 Flash, thiên kiến vẫn đứng vững ở +0.521 trên nhóm sạch kèm tín hiệu hoàn chỉnh câu có ý nghĩa sau hiệu chỉnh Holm. Khi so sánh các biện pháp khử thiên kiến trên Gemini, tiền xử lý xóa Markdown N1 không hiệu quả, chuỗi suy luận S5 đắt hơn 50% và nhạy cảm với giới hạn token, còn lời nhắc bỏ qua định dạng N2 giảm tốt hơn nhưng đẩy tỷ lệ hòa lên 57.0%. Hậu hiệu chỉnh MAC-GLM đưa chỉ số xuống +0.040 chủ yếu nhờ tăng tỷ lệ hòa từ 1.0% lên 52.0%, không thể đảo lựa chọn sai, gây hiệu chỉnh quá mức trên nhóm cặp sạch của Claude và không tạo cải thiện đáng kể trên LLMBar. Vì vậy, kết hợp kiểm toán vị trí trên cặp tự nhiên, chẩn đoán dấu vân tay bằng MAC-GLM và thẩm định bộ hiệu chỉnh trên nhãn chất lượng độc lập là lộ trình hợp lý để triển khai hệ thống LLM-as-a-Judge đáng tin cậy.

## TÀI LIỆU THAM KHẢO

1. Dubois, Y., Galambosi, B., Liang, P., và Hashimoto, T. B. (2024). *Length-Controlled AlpacaEval: A Simple Way to Debias Automatic Evaluators*. Bản tiền ấn phẩm arXiv:2404.04475.

2. Feuer, B., và cộng sự (2025). *Style Outweighs Substance: Failure Modes of LLM Judges in Alignment Benchmarking*. Kỷ yếu Hội nghị Quốc tế về Học biểu diễn (ICLR 2025), arXiv:2409.15268.

3. Soumik, S. K. (2026). *Judging the Judges: A Systematic Evaluation of Bias Mitigation Strategies in LLM-as-a-Judge Pipelines*. *Transactions on Machine Learning Research (TMLR)*, bản tiền ấn phẩm arXiv:2604.23178.

4. Wang, P., Li, L., Chen, L., Cai, Z., Zhu, D., Lin, B., Cao, Y., Kong, L., Liu, Q., Liu, T., và Sui, Z. (2024). *Large Language Models are not Fair Evaluators*. Kỷ yếu Hội nghị Thường niên lần thứ 62 của Hiệp hội Ngôn ngữ học Tính toán (ACL 2024), tập 1, trang 9440 đến 9450, arXiv:2305.17926.

5. Ye, J., Wang, Y., Huang, Y., Chen, D., Zhang, Q., Moniz, N., Gao, T., Geyer, W., Huang, C., Chen, P.-Y., Chawla, N. V., và Zhang, X. (2025). *Justice or Prejudice? Quantifying Biases in LLM-as-a-Judge (CALM)*. Kỷ yếu Hội nghị Quốc tế về Học biểu diễn (ICLR 2025).

6. Zeng, Z., Yu, J., Gao, T., Meng, Y., Goyal, T., và Chen, D. (2024). *Evaluating Large Language Models at Evaluating Instruction Following (LLMBar)*. Kỷ yếu Hội nghị Quốc tế về Học biểu diễn (ICLR 2024).

7. Zheng, L., Chiang, W.-L., Sheng, Y., và cộng sự (2023). *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*. Kỷ yếu Hội nghị Hệ thống Xử lý Thông tin Thần kinh (NeurIPS 2023).

## PHỤ LỤC: DANH MỤC HỒ SƠ DỮ LIỆU VÀ KHẢ NĂNG TÁI LẬP

Toàn bộ bảng số liệu và biểu đồ độ phân giải 300 DPI trong báo cáo này được sinh tự động từ mã nguồn kiểm định trong kho lưu trữ judging-the-judges-study mà không qua chỉnh sửa thủ công. Bảng 12 tóm tắt danh mục các tệp biểu đồ và dữ liệu tổng hợp được lưu trong thư mục báo cáo để thuận tiện tra cứu và tái lập kết quả.

Bảng 12: Danh mục hồ sơ biểu đồ và bảng số liệu gốc phục vụ tái lập nghiên cứu

| Nhóm hồ sơ | Tệp dữ liệu tương ứng | Nội dung lưu trữ |
| :--- | :--- | :--- |
| Biểu đồ Hình 1 | fig0_research_architecture.png | Sơ đồ kiến trúc hai giai đoạn từ E0 đến E6 |
| Biểu đồ Hình 2 | fig1_e2_position_bias_protocols.png | So sánh tỷ lệ lật phán quyết và tỷ lệ chọn vị trí đầu của E2 |
| Biểu đồ Hình 3 | fig2_rq1_style_confounding_audit.png | Phân bố tỷ lệ độ dài và ma trận tương quan sáu đặc trưng của RQ1 |
| Biểu đồ Hình 4 | fig3_rq2_bias_fingerprints.png | Dấu vân tay thiên kiến GLM và đối chiếu lát cắt sạch và nhiễu |
| Biểu đồ Hình 5 | fig4_rq3_pareto_debiasing_vs_agreement.png | Đối chiếu giảm thiên kiến hình thức với đồng thuận trên LLMBar |
| Dữ liệu E0 và E1 | e0_table1_reconciliation.csv, e1_mde_wald_check.csv, e1_llmbar_s8_regression.csv | Đối chiếu 25 ô Bảng 1 gốc, bán kính CI Wald và kiểm định S8 trên LLMBar |
| Dữ liệu E2 và E3 | e2_position_bias_results.csv, e3_style_bias_results.csv | Kết quả thiên kiến vị trí và thiên kiến hình thức kèm CI bootstrap |
| Dữ liệu E6 | e6_rq1_style_pair_artifacts.csv, e6_rq1_correlation_matrix.csv, e6_rq2_bias_fingerprints.csv | Đặc trưng bề mặt của 100 cặp STYLE, ma trận tương quan và hệ số GLM |
| Dữ liệu E5 và tổng hợp | e5_e6_rq3_strategy_comparison.csv, e5_pilot_cross_judge.csv, all_metrics_summary.json | So sánh năm chiến lược, kết quả chạy thử và tệp tổng hợp chỉ số |

Để tái lập quá trình kiểm toán trên một môi trường mới, người dùng cài đặt các thư viện phụ thuộc từ tệp requirements.txt, chạy tập lệnh scripts/fetch_upstream.py để tải dữ liệu công khai từ kho tác giả gốc, và chạy bộ kiểm thử tự động gồm 122 bài kiểm tra bằng pytest để xác minh tính toàn vẹn của mã nguồn. Các phần không sử dụng API gồm E0, E1 và RQ1 có thể tái lập trực tiếp từ dữ liệu công khai mà không cần khóa API. Để tái lập nguyên vẹn các bảng và biểu đồ của E2 đến E6 mà không gọi lại API, môi trường cần có bộ tệp kết quả JSONL lưu trong thư mục results và chạy tập lệnh scripts/generate_report_assets.py.
