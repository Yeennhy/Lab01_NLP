# Ghi chú chọn mô hình

Bảng ID và cách chạy nằm trong [README](../README.md#model). Các phương án dưới đây được xem xét trong giai đoạn chọn mô hình.

**Sáu model mặc định** là sáu dòng đầu. Hai model cuối phục vụ phân tích bổ sung. Bộ chạy giữ PP-OCRv5 để đối chiếu với v6 và dành lượt chạy VLM mới cho GLM-OCR thay vị trí EasyOCR. EasyOCR vẫn có giá trị nếu báo cáo cần một pipeline độc lập với Paddle; tài liệu EasyOCR mô tả CRAFT kết hợp CRNN. [EasyOCR](https://github.com/JaidedAI/EasyOCR)

**Năm ứng viên mới** gồm PP-OCRv6 Small, PP-OCRv6 Medium, GLM-OCR, PaddleOCR-VL-1.6 và Qwen3.5-2B. Qwen3.5-2B là ứng viên VLM tổng quát nếu muốn so sánh thêm hai thế hệ Qwen. Model card của Qwen báo cáo OCRBench và OmniDocBench 1.5 cao hơn Qwen3-VL-2B. Tôi ưu tiên cặp PP-OCRv6 Small/Medium và giữ một Qwen trong lượt chạy này để dành ngân sách cho khác biệt giữa pipeline OCR và VLM. Các số do nhà phát hành báo cáo trên OmniDocBench, OlmOCR-Bench hoặc benchmark PP-OCR giúp chọn ứng viên. Kết quả OPRB quyết định thứ hạng cuối cùng. [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) · [PaddleOCR-VL-1.6](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6) · [LightOnOCR-2](https://huggingface.co/blog/lightonai/lightonocr-2)

PaddleOCR-VL dùng bản 1.6 trong project. PP-OCRv5 Server có thể bổ sung nếu cần phân tích nội bộ riêng cho v5. Tesseract LSTM phù hợp nếu muốn thêm baseline OCR CPU cổ điển. SmolDocling hữu ích khi nghiên cứu cách trích văn bản từ DocTags, vốn cần thêm bước chuyển định dạng khi so với token GT. [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) · [Tesseract](https://github.com/tesseract-ocr/tesseract) · [SmolDocling](https://huggingface.co/docling-project/SmolDocling-256M-preview)
