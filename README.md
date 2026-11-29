# OCR trên tài liệu bị che khuất với OPRB

Project triển khai benchmark zero-shot theo [LabOCR.pdf](LabOCR.pdf) và [notebook Qwen mẫu](OPRB_Qwen2_5_VL_3B_Test_Evaluation.ipynb). Tập test gồm 9.000 trang tiếng Anh. Model nhận ảnh RGB bị che. Benchmark so bản chép với token ground truth của trang gốc theo thứ tự annotation. Các checkpoint đều pretrained. [OPRB dataset card](https://huggingface.co/datasets/kpurkayastha/OPRB)

## Model

| ID | Model | Vai trò |
| --- | --- | --- |
| `qwen25` | Qwen2.5-VL-3B-Instruct | Baseline VLM tổng quát, giữ prompt của notebook. `--qwen-nf4` bật NF4 trên CUDA. [Model card](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) |
| `lighton` | LightOnOCR-2-1B | VLM chuyên tài liệu, chạy chế độ mặc định chỉ nhận ảnh. [Model card](https://huggingface.co/lightonai/LightOnOCR-2-1B) |
| `got` | GOT-OCR 2.0, 580M | Mốc VLM OCR nhỏ, dùng chế độ plain text của Transformers. [Model card](https://huggingface.co/stepfun-ai/GOT-OCR-2.0-hf) |
| `pp5-mobile` | PP-OCRv5 Mobile | Mốc OCR hai giai đoạn để đo lợi ích khi đổi thế hệ. [Bài báo PP-OCRv5](https://openaccess.thecvf.com/content/CVPR2026/papers/Cui_PP-OCRv5_A_Specialized_5M-Parameter_Model_Rivaling_Billion-Parameter_Vision-Language_Models_on_CVPR_2026_paper.pdf) |
| `pp6-small` | PP-OCRv6 Small, 7,7M | Ứng viên CPU nhẹ, baseline OCR chính. [PaddlePaddle PP-OCRv6](https://huggingface.co/blog/PaddlePaddle/pp-ocrv6) |
| `glm` | GLM-OCR, 0,9B | VLM OCR dùng prompt `Text Recognition:` trên cả trang. [Model card](https://huggingface.co/zai-org/GLM-OCR) |
| `pp6-medium` | PP-OCRv6 Medium, 34,5M | Mở rộng để đo chi phí và độ chính xác giữa hai kích cỡ cùng thế hệ. [PaddlePaddle PP-OCRv6](https://huggingface.co/blog/PaddlePaddle/pp-ocrv6) |
| `paddle-vl` | PaddleOCR-VL-1.6, 0,9B + PP-DocLayoutV3 | Mở rộng để thử layout detector và nhận dạng từng khối theo thứ tự đọc của pipeline. [Hướng dẫn chính thức](https://www.paddleocr.ai/main/en/version3.x/pipeline_usage/PaddleOCR-VL.html) |

**Sáu model mặc định** là sáu dòng đầu. Hai model cuối phục vụ phân tích bổ sung. Bộ chạy giữ PP-OCRv5 để đối chiếu với v6 và dành lượt chạy VLM mới cho GLM-OCR thay vị trí EasyOCR. EasyOCR vẫn có giá trị nếu báo cáo cần một pipeline độc lập với Paddle; tài liệu EasyOCR mô tả CRAFT kết hợp CRNN. [EasyOCR](https://github.com/JaidedAI/EasyOCR)

**Năm ứng viên mới** gồm PP-OCRv6 Small, PP-OCRv6 Medium, GLM-OCR, PaddleOCR-VL-1.6 và Qwen3.5-2B. Qwen3.5-2B là ứng viên VLM tổng quát nếu muốn so sánh thêm hai thế hệ Qwen. Model card của Qwen báo cáo OCRBench và OmniDocBench 1.5 cao hơn Qwen3-VL-2B. Tôi ưu tiên cặp PP-OCRv6 Small/Medium và giữ một Qwen trong lượt chạy này để dành ngân sách cho khác biệt giữa pipeline OCR và VLM. Các số do nhà phát hành báo cáo trên OmniDocBench, OlmOCR-Bench hoặc benchmark PP-OCR giúp chọn ứng viên. Kết quả OPRB quyết định thứ hạng cuối cùng. [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) · [PaddleOCR-VL-1.6](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6) · [LightOnOCR-2](https://huggingface.co/blog/lightonai/lightonocr-2)

PaddleOCR-VL dùng bản 1.6 trong project. PP-OCRv5 Server có thể bổ sung nếu cần phân tích nội bộ riêng cho v5. Tesseract LSTM phù hợp nếu muốn thêm baseline OCR CPU cổ điển. SmolDocling hữu ích khi nghiên cứu cách trích văn bản từ DocTags, vốn cần thêm bước chuyển định dạng khi so với token GT. [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) · [Tesseract](https://github.com/tesseract-ocr/tesseract) · [SmolDocling](https://huggingface.co/docling-project/SmolDocling-256M-preview)

## Cấu trúc

```text
oprb/                     Tải, ghép dữ liệu, inference, metric và báo cáo
requirements/             Cấu hình Python cho Windows CPU và runtime chung
data/archives/test/       Bốn archive công khai từ Hugging Face
data/test/{text,nontext}/  Ảnh bị che và ground truth đã giải nén
checkpoints/              Trọng số/tokenizer và asset.json có revision, kích cỡ
runs/<run>/               SQLite theo model, CSV/PNG/PDF và results.zip
```

## Chạy trên Windows

Các lệnh sau chạy từ thư mục chứa README. Môi trường `.venv` đã được chuẩn bị trên máy hiện tại. Khi chuyển project sang máy mới, tạo môi trường bằng Python 3.13 rồi cài dependency.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements/windows-cpu.txt
.\.venv\Scripts\python.exe -m oprb.download all
```

`download all` tải đúng bốn archive `img`/`gt` của test và tất cả checkpoint của tám model đã chọn. Thư mục `checkpoints` lưu metadata theo revision; lượt tải lại tái sử dụng file đã kiểm tra kích cỡ. Có thể chỉ chạy `download extract` nếu đã sao chép các archive. Tổng dữ liệu đã nén + dữ liệu giải nén + checkpoint khoảng 19–20 GB, chưa tính môi trường Python.

Repo chứa các `asset.json` có revision của checkpoint và cấu hình tải OPRB. Sau khi clone, lệnh `python -m oprb.download all` khôi phục dữ liệu và trọng số vào các thư mục tương ứng theo những revision này.

```powershell
.\.venv\Scripts\python.exe -m oprb.benchmark --mode smoke --models pp5-mobile pp6-small pp6-medium --device cpu --output runs/smoke-ocr
.\.venv\Scripts\python.exe -m oprb.report runs/smoke-ocr
```

`smoke` chọn một trang mỗi vùng. `pilot` chọn tối đa ba trang cho mỗi tổ hợp vùng × loại × mật độ bằng seed cố định, tổng 84 trang. `full` dùng cả 9.000 trang. Các model dùng cùng manifest. SQLite lưu xong từng trang và tự tiếp tục khi giữ nguyên config. Dùng `--retry-errors` để thử lại lỗi cũ hoặc đổi `--output` khi thay cấu hình.

## Chạy pilot và full trên máy CUDA

Trên Linux hoặc Colab, cài PyTorch và torchvision CUDA phù hợp driver theo hướng dẫn PyTorch trước, rồi `python -m pip install -r requirements/runtime.txt`. Nếu runtime chưa có dữ liệu và checkpoint, chạy `python -m oprb.download all` từ thư mục project. PP-OCR dùng checkpoint ONNX chính thức qua PaddleOCR. Cài `onnxruntime` để chạy CPU hoặc dùng `onnxruntime-gpu` có `CUDAExecutionProvider` để đo trên cùng GPU. Nếu dùng cờ `--qwen-nf4`, cài `bitsandbytes` hỗ trợ CUDA trên máy đó. [PyTorch](https://pytorch.org/get-started/locally/) · [PP-OCRv6](https://huggingface.co/blog/PaddlePaddle/pp-ocrv6) · [Hướng dẫn bitsandbytes](https://huggingface.co/docs/transformers/quantization/bitsandbytes)

```bash
python -m pip install 'onnxruntime>=1.23,<2'
python -m oprb.benchmark --mode pilot --models qwen25 lighton got glm --device cuda --output runs/pilot
python -m oprb.benchmark --mode pilot --models pp5-mobile pp6-small pp6-medium --device cpu --output runs/pilot
python -m oprb.benchmark --mode pilot --models paddle-vl --device cuda --output runs/pilot
python -m oprb.report runs/pilot
```

Đổi `pilot` thành `full` trong các lệnh và đường dẫn đầu ra để chạy chính thức. Có thể bỏ hai model mở rộng trong lệnh trên nếu cần giảm thời gian. Khi gộp các kết quả chạy trên CPU và GPU, so sánh WER/CER theo cùng cohort và diễn giải latency theo thiết bị được ghi trong cấu hình. Canh thời gian chạy full với `thời gian trung bình mỗi trang × 9.000 × số model` nếu thời gian mỗi model xấp xỉ bằng nhau. Độ dừng theo token có thể thay đổi giữa model. Cấu hình mặc định giới hạn cơ sở ở 1.003.520 pixel/trang và 2.048 token cho một lượt sinh. PaddleOCR-VL áp dụng hạn token theo khối. Báo cáo đánh dấu lượt chạm giới hạn khi backend trả số token sinh.

## Thiết kế đánh giá

- **Region.** 6.000 `text`, 3.000 `nontext`. Giữ nhãn vùng chính thức của dataset.
- **Type.** Archive test thực tế có sáu loại. Dùng tên chính xác trong filename và xuất cả kết quả theo từng cặp `region × type`.
- **Density.** 6.148 trang có nhãn, gồm 1.961 trang ở mức 0,5%, 2.117 ở mức 1% và 2.070 ở mức 2%. 2.852 trang `Sim` và `Through_Stamp` thiếu density trong filename. Để trống `density_pct` cho nhóm này, vẫn xuất dòng tương ứng trong bảng tổng hợp. Biểu đồ xu hướng dùng các nhóm có giá trị số. So sánh `region × type × density` giúp đọc ảnh hưởng của mật độ trong từng loại. Mật độ là phần diện tích trang bị che, còn mức mất chữ có thể khác nhau ở cùng mật độ.
- **Accuracy.** NFKC, chuẩn hóa khoảng trắng, casefold theo notebook. CER/WER chính là macro theo trang. CSV cũng có corpus CER/WER, tính bằng cách chia tổng edit cho tổng độ dài reference. Precision/recall/F1 dựa trên multiset từ. Báo cáo cả phạm vi thành công từng model và giao các trang thành công của mọi model.
- **Ground truth.** Dòng TSV trong archive test có 10 trường, trong khi notebook và dataset card mô tả 11. Parser hỗ trợ cả hai và lấy trường token đầu tiên. Điều này cần thiết để chấm được dữ liệu phát hành.
- **Efficiency.** Đo thời gian thực xử lý từng trang sau khi nạp model, gồm đọc ảnh, chuẩn hóa đầu vào, infer và decode. Lưu kích cỡ checkpoint và cấu hình thiết bị. Các processor vẫn có tiền xử lý riêng dù dùng chung giới hạn resize đầu vào.
- **Diễn giải.** Ground truth có cả từ bị che, nên điểm đo khả năng khôi phục bản chép trang gốc. Thứ tự token DocBank và Markdown hoặc ký hiệu do model sinh có thể ảnh hưởng CER/WER. Kiểm tra `qualitative_examples.csv` với ảnh gốc để giải thích lỗi trước khi nộp.

Chạy `python -m oprb.report runs/full` để xuất báo cáo A4 ba trang theo năm mục của đề, thống kê nhóm đầy đủ, ví dụ có trích đoạn reference và prediction, biểu đồ vùng–loại, mật độ, accuracy–latency và `results.zip`. Báo cáo tạo từ smoke/pilot sẽ ghi rõ phạm vi thực nghiệm.

## Kết quả kiểm tra tại máy

Tất cả tám model đã chạy ngoại tuyến trên hai trang OPRB, mỗi vùng một trang. [Lượt chạy chung cho bảy model](runs/smoke/results.zip) đặt giới hạn 260.000 pixel đầu vào và 12 token cho mỗi lượt sinh. [Lượt Qwen2.5-VL](runs/smoke-qwen/results.zip) dùng cùng hai trang với 12.544 pixel đầu vào, một token và BF16 để kiểm tra tương thích CPU. Những giới hạn này phục vụ smoke test. Báo cáo thực nghiệm cần chạy profile `full` với ngân sách chính thức và cùng thiết bị khi muốn đối chiếu latency.

## Pilot đã gộp trong `runs/pilot`

Lượt pilot dùng 84 trang, gồm 42 `text` và 42 `nontext`, với seed 42, giới hạn 1.003.520 pixel/trang và 2.048 token cho mỗi lượt sinh. Bản pilot lưu trong Git ghi lại hai pipeline PP-OCR trên Windows CPU, cùng Qwen2.5-VL và GLM-OCR trên Tesla T4. LightOnOCR-2-1B cũng đã hoàn thành pilot trên RTX PRO 6000 Blackwell. [PDF pilot trong Git](runs/pilot/export/report.pdf) · [CSV tổng hợp](runs/pilot/export/summary_overall.csv) · [ZIP kết quả](runs/pilot/results.zip)

## Tái lập cấu hình trong báo cáo cuối

PP-OCRv6 Small, PP-OCRv5 Mobile và LightOnOCR-2-1B đã thử đủ 9.000 trang. Qwen2.5-VL và GLM-OCR dùng danh sách 1.000 trang cố định trong [manifest](subsets/oprb-1000.json). LightOnOCR xử lý được 8.995 trang, với 5 ảnh 1×1 pixel báo lỗi. Một ảnh lỗi nằm trong manifest, nên bảng so sánh năm mô hình dùng 999 trang thành công chung.

Sau khi cài môi trường và tải dữ liệu theo hướng dẫn trên, chạy hai pipeline PP-OCR trên Windows.

```powershell
.\.venv\Scripts\python.exe -m oprb.benchmark --mode full --models pp6-small pp5-mobile --device cpu --cpu-threads 4 --seed 42 --output runs/full
```

Trên GPU hỗ trợ BF16, dùng cấu hình sau để chạy ba VLM.

```bash
python -m oprb.benchmark --mode full --models lighton --device cuda --seed 42 --output runs/full-lighton-molab
python -m oprb.subset --models qwen25 --output runs/subset1000
python -m oprb.subset --models glm --output runs/subset1000
```

Nếu LightOnOCR dừng ở nhóm ảnh 1×1, chạy lại cùng lệnh và thư mục để tiếp tục với các trang chưa thử. Khi thấy `9000/9000 attempted`, SQLite đã ghi đủ cả các trang lỗi và các trang thành công.

Các gói molab đã dùng gồm [LightOnOCR full](runs/oprb-molab-lighton-drive.zip) và [Qwen/GLM trên 1.000 trang](runs/oprb-molab-gpu1000-drive.zip). [Launcher molab](runs/OPRB_LightOnOCR_Molab_Full.py) có hỗ trợ sao lưu checkpoint sang Google Drive.
