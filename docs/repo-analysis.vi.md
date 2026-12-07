# Phân tích Neural Channel Estimator cho 5G NR

Phạm vi là mã nguồn, notebook, artifact và cấu hình hiện có trong thư mục dự án. Repo thử nghiệm một bước hiệu chỉnh ước lượng kênh cho uplink PUSCH, đo ảnh hưởng của nó lên BLER, rồi đóng gói riêng mạng hiệu chỉnh thành dịch vụ ONNX. README ghi lại kết quả BLER từ các lần chạy trước. Hai model ONNX và ba bộ dữ liệu demo có sẵn để kiểm tra trực tiếp.

## Luồng xử lý và kiến trúc

```text
Transport block → PUSCHTransmitter → OFDMChannel → lưới nhận y
                                                     │
                                    DM-RS → LS + nội suy → h_LS
                                                     │
                                      tách thực/ảo → CNN hoặc Transformer
                                                     │
                                        h_hat = h_LS + Δh, giữ err_var của LS
                                                     │
                                    dò LMMSE → giải mã transport block → BLER
```

- **Mô phỏng.** Baseline mặc định tạo một link CDL-C chuẩn hóa ở 3,5 GHz, delay spread 100 ns. Train và eval dùng cấu hình tương ứng. Với nhiều layer, builder tăng số antenna port và cả số anten phát/thu theo `num_layers`. CDL nhận tốc độ theo m/s và lấy mẫu đều khi min khác max. Mã hiện tại đặt dải 0–3 m/s, tức tối đa 10,8 km/h, trong khi README mô tả 3 km/h. [Baseline](../src/baseline.py#L10-L40), [train](../src/train.py#L18-L42), [eval](../src/evaluate.py#L21-L46), [CDL của Sionna 2.0.1](https://github.com/NVlabs/sionna/blob/v2.0.1/src/sionna/phy/channel/tr38901/cdl.py#L23-L61).
- **Baseline và đầu vào neural khác nhau ở nội suy.** `PUSCHReceiver` trong Sionna 2.0.1 tạo LS với nội suy tuyến tính (`lin`) và dùng LMMSE cho bước dò tín hiệu. Wrapper neural và bộ sinh fixture gọi trực tiếp `PUSCHLSChannelEstimator` với mặc định `nn` (láng giềng gần nhất). Do đó chênh lệch BLER hiện gộp ảnh hưởng của nội suy và mạng hiệu chỉnh. Ba đối chứng so sánh được trên cùng dữ liệu là LS-linear, LS-nearest và LS-nearest + refiner. [Wrapper](../src/models.py#L6-L32), [fixture](../service/fixtures/gen_fixtures.py#L23-L44), [PUSCHReceiver](https://github.com/NVlabs/sionna/blob/v2.0.1/src/sionna/phy/nr/pusch_receiver.py#L133-L173), [mặc định nội suy](https://github.com/NVlabs/sionna/blob/v2.0.1/src/sionna/phy/nr/pusch_channel_estimation.py#L80-L99).
- **Biểu diễn.** Tensor kênh phức `[B, RX, RX_ant, TX, streams, T, F]` được làm phẳng thành `[N, 2, T, F]`, với hai kênh thực/ảo. Mạng dự đoán delta, wrapper cộng vào lưới rồi phục hồi shape phức. Mỗi cặp anten thu và stream được xử lý độc lập trong cùng batch. Bộ dò tiếp tục nhận `err_var` của LS, kể cả khi sai số thực của `h_hat` đã thay đổi. [Chuyển đổi tensor và forward](../src/models.py#L16-L32).
- **CNN.** Năm convolution 3×3 có padding, bề rộng 32, ReLU giữa các lớp và hai kênh ra. Mỗi dự đoán có thể tổng hợp thông tin lân cận theo cả symbol và subcarrier. **Transformer.** Hai encoder layer, bốn attention head, embedding rộng 32 và feed-forward rộng 128. Mỗi OFDM symbol là một chuỗi subcarrier riêng, nên attention chạy theo tần số. Mã hiện tại không thêm positional encoding. [Hai kiến trúc](../src/models.py#L35-L62).
- **Huấn luyện.** Mỗi bước sinh transport block và kênh mới, lấy một mức nhiễu chung cho minibatch, dùng CSI thật từ simulator để tính MSE trên phần thực/ảo và cập nhật bằng Adam. Mặc định CLI là 500 bước, batch 32, learning rate 0,001, dải −4 đến 14 dB. Lệnh README và manifests dùng 1.500 bước. `final_loss` là loss minibatch cuối. CLI lưu state dict và metadata riêng. [Vòng lặp và metadata](../src/train.py#L45-L115), [manifest CNN](../service/artifacts/cnn_manifest.json), [manifest Transformer](../service/artifacts/transformer_manifest.json).

## Kết quả và khả năng tái lập

| Kết quả | Số liệu trong README | Cách diễn giải |
|---|---:|---|
| BLER tại 8 dB | LS 0,338 · CNN 0,094 · Transformer 0,229 | So sánh transport block sau toàn bộ chuỗi thu mô phỏng. |
| Ngưỡng 10% BLER | CNN sớm hơn khoảng 0,6 dB | Nội suy tuyến tính trên các điểm README cho khoảng 8,64 và 7,99 dB, chênh khoảng 0,65 dB. |
| Chi phí truyền tại 8 dB | Khoảng 27% | Giảm tổng số lần truyền kỳ vọng từ 1,51 xuống 1,10 trên mỗi block giao thành công theo `1/(1−BLER)`, giả định các lần thử độc lập. Cụm “27% fewer retransmissions” trong README diễn đạt khác đại lượng này. |
| MIMO 2×2 tại 14 dB | LS 0,172 · CNN 0,109 | Khoảng 37% giảm BLER tương đối trong cấu hình được báo cáo. |
| CPU batch 1 p99 | CNN 11,58 ms · Transformer 8,52 ms | Benchmark chỉ chạy forward của refiner trên lưới ngẫu nhiên. Các p99 được báo cáo đều vượt mốc slot 1/0,5/0,25 ms trong script. |

Nguồn số liệu và đường chạy. [README](../README.md#results), [đánh giá](../src/evaluate.py#L48-L111), [benchmark batch 1](../src/realtime_benchmark.py#L17-L65).

- **Thiết kế phép đo.** `evaluate.py` quét riêng từng receiver, mỗi lượt lại sinh bits, fading và nhiễu mới. So sánh vì vậy chưa được ghép cặp trên cùng mẫu, chưa có khoảng tin cậy và chưa có seed đánh giá được xuất ra. Với Sionna 2.0.1, simulator có RNG riêng qua `sionna.phy.config.seed`. Chỉ gọi `torch.manual_seed` trong train và baseline chưa đủ để cố định các RNG đó. [Đánh giá](../src/evaluate.py#L48-L94), [seed train](../src/train.py#L45-L48), [RNG Sionna](https://github.com/NVlabs/sionna/blob/v2.0.1/src/sionna/phy/config.py#L103-L150), [RNG CDL](https://github.com/NVlabs/sionna/blob/v2.0.1/src/sionna/phy/channel/tr38901/cdl.py).
- **Nhãn trục.** CLI và CSV dùng `snr_db`, trong khi hàm tạo phương sai tên `ebno_to_no` và lấy mặc định 2 bit/symbol, coding rate 0,5. Tích hai hệ số hiện bằng 1 nên giá trị dB trùng về số học với `−10 log10(no)`. Nếu đổi MCS hoặc định nghĩa SNR của phép đo, cần gắn phép quy đổi với cấu hình PUSCH thực tế. [Công thức](../src/baseline.py#L43-L45), [điểm gọi](../src/evaluate.py#L49-L60).
- **Artifact nghiên cứu.** Các checkpoint PyTorch và CSV/PNG được README dẫn chiếu vắng trong thư mục dự án. `evaluate`, `benchmark` và `export_model` bỏ qua model khi checkpoint vắng. Vì vậy cần huấn luyện lại để tạo kết quả mới, và chỉ có thể đối chiếu số liệu lịch sử trong tài liệu. [Đánh giá](../src/evaluate.py#L74-L95), [benchmark](../src/benchmark.py#L64-L93), [export](../service/export_model.py#L77-L93).
- **CPU và GPU.** CPU benchmark đối chiếu CNN FP32 với trace/freeze và chỉ lượng tử hóa hai projection của Transformer. Bảng README cho thấy Transformer chậm hơn sau INT8 ở cả batch 8 lẫn 256. Cột kích thước CNN sau tối ưu được gán lại từ FP32. Notebook đo trung bình GPU trên refiner khởi tạo ngẫu nhiên, có đồng bộ CUDA quanh vòng đo, chưa có output đã lưu hay phân vị p99. [CPU benchmark](../src/benchmark.py#L39-L107), [GPU notebook](../colab_gpu_benchmark.ipynb).

## Artifact, API và triển khai

| Thành phần | Hành vi |
|---|---|
| `POST /v1/estimate` | Nhận `model` và lưới LS JSON, ép float32, kiểm tra `[batch, 2, 14, 48]`, chạy ONNX CPU và trả lưới đã cộng delta. Caller chịu trách nhiệm tạo ước lượng LS và xếp đúng phần thực/ảo. |
| `GET /v1/demo/{bucket}` | Dùng fixture cố định, tính MSE trung bình với CSI thật của simulator và trả thời gian theo từng phương pháp. |
| `GET /models` | Trả tên model, kích thước ONNX cộng sidecar và provenance từ manifest. |
| `GET /health`, `/metrics`, `/` | Báo danh sách model đã nạp, xuất Prometheus và phục vụ trang demo tĩnh tiếng Việt. |

[API](../service/app.py#L35-L123), [runtime ONNX](../service/inference.py#L13-L50), [trang demo](../service/static/index.html).

Hai artifact đều có batch động và trục `2 × 14 × 48` cố định. Tổng dung lượng graph và sidecar là 115,23 KiB cho CNN và 117,07 KiB cho Transformer. Manifest ghi sai lệch PyTorch–ONNX lần lượt khoảng `3,58e−7` và `5,96e−7`. Exporter kiểm tra sai lệch tuyệt đối trên một input ngẫu nhiên batch 4 và đặt ngưỡng `1e−4`. Nếu export/parity lỗi, nó xóa file ONNX đích và ghi TorchScript, trong khi runtime chỉ nạp ONNX. Môi trường export cũng cần các dependency ONNX mà file requirements nghiên cứu chưa liệt kê. [Exporter](../service/export_model.py#L18-L42), [xử lý lỗi](../service/export_model.py#L87-L106), [loader](../service/inference.py#L13-L18), [dependencies](../requirements.txt).

Chạy trực tiếp hai ONNX đã commit trên CPU cho kết quả sau với các fixture batch 8. Cả hai cũng nhận và trả đúng shape với batch 2.

| Mức fixture | LS-nearest | CNN | Transformer |
|---:|---:|---:|---:|
| −2 dB | 0,182447 | 0,042976 | **0,036470** |
| 8 dB | 0,019048 | **0,006202** | 0,012271 |
| 14 dB | 0,004767 | **0,003718** | 0,012956 |

Các số trên là MSE trên lưới thực/ảo. Ở demo, thời gian LS chỉ đo phép tính MSE trên dữ liệu tính sẵn, còn thời gian neural chỉ đo `session.run`. Do đó bảng latency của giao diện có hai phạm vi đo khác nhau. [Sinh fixture](../service/fixtures/gen_fixtures.py#L12-L45), [demo](../service/app.py#L98-L120), [đồng hồ ONNX](../service/inference.py#L42-L50).

Docker dùng Python 3.11-slim và Uvicorn cổng 8000, build context là `service/`. Có thể build trực tiếp từ artifact và fixture hiện có. Render dùng `/health` làm health check, nhưng endpoint vẫn trả `ok` nếu không nạp được model nào do các file vắng mặt. API kiểm tra shape, chưa giới hạn batch hoặc kiểm tra giá trị hữu hạn. Histogram ghi mili giây với bucket mặc định, nên cần chọn bucket theo đơn vị và miền latency thực khi dùng để đọc phân vị. [Dockerfile](../service/Dockerfile), [Render](../render.yaml), [health, validation và metrics](../service/app.py#L21-L95).

## O-RAN và quy trình repo

`oran-stub/` là minh họa hai tiến trình TCP trên loopback. Client đọc cột CNN trong `results/bler_results.csv`, gửi JSON REPORT rồi in CONTROL. Server trả yêu cầu chuyển sang `classical_ls` khi CNN có BLER trên 0,15. Client vẫn gửi `cnn` cho lần tiếp theo, nên chính sách mới dừng ở phản hồi điều khiển. Điều kiện BLER tuyệt đối cũng có thể yêu cầu đổi sang baseline ngay ở điểm mà baseline có BLER cao hơn CNN. Chuỗi đo kênh PUSCH nằm trong mô phỏng PHY. Dịch vụ REST và stub điều khiển là hai demo độc lập. [Client](../oran-stub/e2_node_client.py#L8-L42), [server](../oran-stub/ric_server.py#L5-L33).

Các tài liệu business/O-RAN và cấu hình CI được README nhắc đến hiện vắng trong thư mục dự án. Makefile trỏ tới `.venv/Scripts/python.exe`. Trên Linux có thể chạy module trực tiếp bằng Python trong venv. [Makefile](../Makefile).

## Thứ tự ưu tiên nếu tiếp tục nghiên cứu

1. **Củng cố so sánh BLER.** Ghép cặp từng mẫu giữa các receiver. Thêm LS-nearest, LS-linear và perfect CSI, ghi seed Sionna, MCS, tốc độ và số block lỗi, rồi xuất CSV cùng khoảng tin cậy. Mở rộng thử sang các profile CDL và vận tốc khác để đo độ nhạy.
2. **Lưu bằng chứng theo từng run.** Gắn bảng BLER và record benchmark với commit, cấu hình đầy đủ, môi trường, SHA checkpoint và artifact ONNX. Thêm đường dẫn export có dependency mô tả được và tạo artifact mới trước khi thay bản dùng để phục vụ.
3. **Đo latency đúng mục tiêu.** Với API, đo request đầu cuối và phân vị dưới tải xác định. Với PHY, đo batch 1 trên hardware đích, gồm tạo LS, chuyển đổi lưới, forward và khôi phục CSI, sau đó đối chiếu deadline xử lý riêng của pipeline.

## Kiểm chứng trong phiên nghiên cứu

- Python 3.11 với PyTorch CPU 2.13.0 và Sionna 2.0.1 chạy qua `python -m tests.test_pipeline`. Kiểm tra thử CNN một bước huấn luyện rồi nạp checkpoint để chạy eval ở 8 dB đã tạo được CSV và PNG cho cả cấu hình một layer và 2×2. Các output thử được tạo trong thư mục tạm. Quy mô này chỉ kiểm tra đường chạy, chưa tái lập đường BLER lịch sử.
- ONNX Runtime 1.27.0 chạy được cả hai artifact và tái tạo bảng MSE ở trên. Kiểm tra trực tiếp handler startup, health, danh sách model, demo, estimate và metrics hoàn tất với ONNX giới hạn một luồng trong phép thử. TestClient chuẩn và lần thử qua ASGI đều chạm timeout trong môi trường này. Các kiểm tra trực tiếp xác nhận handler, còn đường HTTP đầu cuối chưa được xác nhận.
- Ruff chạy sạch với `service/ src/ oran-stub/`, mypy chạy sạch với `service/`, và trình phân tích cú pháp đọc đủ 20 tệp Python được Git theo dõi. Docker daemon trả lỗi quyền truy cập ở lần kiểm tra cục bộ. GPU và các con số latency lịch sử chưa được chạy lại.
