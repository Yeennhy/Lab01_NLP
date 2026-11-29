# Chạy trên cloud

| Nền tảng | Tệp sử dụng |
| --- | --- |
| Colab | Mở [notebook LightOnOCR](colab/OPRB_LightOnOCR_Colab_Resume.ipynb) và làm theo các cell. Dùng [gói mã nguồn](colab/oprb-colab-source.zip) khi notebook yêu cầu upload. |
| Kaggle | Dùng [cell Python cho pilot LightOnOCR](kaggle/OPRB_LightOnOCR_Kaggle.py) sau khi gắn project làm Input. |
| molab | Dùng [gói LightOnOCR cho 9.000 trang](molab/oprb-molab-lighton-drive.zip) hoặc [gói Qwen2.5-VL và GLM-OCR cho 1.000 trang](molab/oprb-molab-gpu1000-drive.zip). |

Trên molab, giữ nguyên tên ZIP khi upload. Kết nối Drive trước rồi truyền đối tượng kết nối cho `run_round(..., drive=oprb_drive, drive_folder="OPRB-checkpoints")` trong [launcher](molab/OPRB_LightOnOCR_Molab_Full.py). Qwen2.5-VL dùng `model_id="qwen25"` và GLM-OCR dùng `model_id="glm"` với `selection="subset1000"`. Mỗi model có checkpoint riêng.

[Các gói molab cũ](molab/legacy/) dùng để tái lập các lượt trước. [Cấu hình báo cáo cuối](../README.md#tái-lập-cấu-hình-trong-báo-cáo-cuối) mô tả phạm vi đánh giá và cách chạy bằng dòng lệnh.
