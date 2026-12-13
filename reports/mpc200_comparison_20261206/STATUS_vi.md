# Trạng thái MPC200

Ngày 06/12/2026, Asia/Bangkok. Protocol khóa trước chạy tại commit `df508bb`.

Notebook: https://molab.marimo.io/notebooks/nb_i3ncXds1evRTzCCSjVY77d

## Trạng thái mới nhất: khôi phục sandbox, bỏ Exp15

Người dùng yêu cầu bỏ Exp15 rồi tiếp tục. Phạm vi còn **MPC, Local OT, Exp1, Exp16 và H-CG1 A**; tổng mục tiêu 3.000 điểm judge, không xếp thêm công việc Exp15. Giữ artifact cũ riêng.

Kiểm tra Chrome cho thấy sandbox cũ đã bị MoLab thu hồi, nên các worker cũ đã dừng. Relaunch được chấp nhận cho sandbox `sb-074886d48c2dd679`; đang chờ kernel và kiểm tra các archive được khôi phục. Chưa xác nhận hàng đợi mới đã chạy. Source scheduler mới đặt ngoài cây code đã khóa để giữ fingerprint và cache của các nhánh còn lại; không tự reset ledger H-CG1. Review chuyển tiếp và kiểm tra số artifact thực khôi phục là điều kiện trước resume.

Kernel mới đã kết nối, GPU rảnh. Kiểm tra thực tế chưa thấy runtime root MPC200 hoặc thư mục `mpc200_durable_archive_v1`; chỉ các cache ablation/CG1 cũ được khôi phục. Kiểm tra download history liên quan cũng chưa tìm thấy bản ZIP kết quả MPC200 đã tải xuống local. **Chưa xác minh khôi phục được raw 600 điểm MPC, bank400 hoặc các endpoint mới.** Summary và receipt đã lưu trong repo vẫn là bằng chứng lịch sử, không thay thế raw artifact.

Đính chính về độ bền: readback ZIP từ pickle trên đĩa của sandbox cũ chỉ chứng minh tính toàn vẹn tại thời điểm kiểm tra. Nó chưa chứng minh cloud đã đồng bộ và có thể khôi phục sau khi thu hồi sandbox. Không mở lại production dài dựa trên bằng chứng đó. Đang kiểm tra storage đã đăng ký/kết nối Drive của dự án và những bản sao có thể khôi phục.

Tham chiếu vận hành: [MoLab compute](https://docs.marimo.io/guides/molab/) giới hạn phiên tối đa12giờ; [storage policy](https://marimo.io/pages/molab/storage) nêu giới hạn tùy thời điểm cho cache. Cần kiểm backup độc lập với sandbox trước khi tiếp tục chuỗi nhiều phiên.

Các đoạn production đang chạy bên dưới là lịch sử của sandbox cũ.

## Lịch sử: production đã bắt đầu ở sandbox cũ

Gate độc lập đã được ghi atomic sau khi đủ bảy smoke GPU, parity B/Z và checkpoint/storage readback. Đã quan sát job `timing_sequential_exp1`, pair0, yêu cầu300bước, thực chạy đến bước70 với49,013giây tối ưu. Endpoint này được tính vào production và dùng đo throughput; không phải chạy lại pilot.

Hàng đợi `production_attacks` chạy các mốc common-prefix20→50→100→200. Khởi động với giới hạn tối đa hai worker; dùng bốn endpoint300bước thật để so throughput một/hai worker, chỉ chọn hai khi lợi hơn ít nhất10%. H-CG1 A chạy riêng với cap hiện hành. MPC đã đủ600điểm; năm phương pháp mới chưa hoàn tất.

UI cuối notebook: **MPC200 · PRODUCTION ·300steps·common20→50→100→200**. Xem `PRODUCTION_ADMISSION.json` cho SHA, receipt và bằng chứng worker thật. Các phần bên dưới là lịch sử kiểm tra, không phải trạng thái hiện tại.

## Đã xác minh

- Cohort200 đúng archive SHA, tất cả400 SHA ảnh sạch và200 adversarial MPC. Budget PNG tối đa16pixel. Xem `offline_input_audit.json` và `COHORT_AUDIT.json`.
- ID gốc được lấy theo manifest, có ID lớn hơn199. Resize cạnh ngắn224 bicubic rồi CenterCrop224; 21cặp chung với dev100 khớp RGB ở cả source/target. Không stretch ảnh target.
- MPC attack có thể tái dùng sau xác minh; điểm Qwen2.5 cũ không được dùng trong bảng mới.
- Subagent MoLab khôi phục kết nối cùng sandbox, xác nhận NVIDIA RTX PRO6000 Blackwell Server Edition97887MiB, used0/util0 tại lúc kiểm tra. Không có compute job khi kiểm.
- Python runtime `/tmp/uv-venv/bin/python`; file `/marimo/.env` hiện diện. Không in giá trị secret.
- Snapshot notebook có CG1 BAM20 và MPC50 scores lịch sử đã hoàn tất. Đây không phải tiến độ mới của benchmark200. Live filesystem chỉ khôi phục một số thư mục persistent, chưa có MPC50 evaluation và cache HF; không được suy cache tồn tại từ snapshot UI. Chỉ tái dùng cache sau kiểm tra image/model/prompt identity.

## Đang chuẩn bị

Gói đầu tiên gồm adapter cohort200, MPC caption/judge và tạo bank LLaVA độc lập đã qua review CPU: evaluator nhận đủ200pair và từ chối IDtrùng; kiểm tra provenance bank và cache reference chung. Đây là admission cho stage đầu, chưa phải review hoàn tất attack runner.

Đã đưa đủ13chunk lên MoLab, ghép98.193.035byte và kiểm SHA256 thực tế `fe52968549ff06ad2099eaa66e466e2600eeae99207810042e6d3363228162f8`. Upload monolithic từng thất bại ở frontend; chunk đã ghi thật vào kernel. Runtime root `/marimo/__marimo__/cache/n200_compare_20261206`; receipt `deployment.json` đạt `source_verified`.

Subagent xác minh runtime import thực: torch2.11.0+cu130, torchvision0.26+cu130, transformers5.20.1, accelerate,bitsandbytes,PIL,numpy,huggingface_hub,openai,tqdm,tenacity. Đây là import smoke, chưa bảo đảm model forward tương thích.

Hai worker ban đầu đã chạy: LLaVA PID18708 và MPC caption/judge PID18709. Đã xác minh forward/generate thực trên GPU: LLaVA269/400 caption bank và Qwen308/400caption (clean target+adversarial), judge0 tại lần kiểm này. GPU12184MiB/util100%. Đây là snapshot tiến độ, không phải kết quả đủ200. Attack supervisor đang chờ điều kiện bank/caption/smoke. Receipts runtime `initial_launch.json`, `attack_supervisor_launch.json`; logs `logs/`.

Persistent storage: source98MB roundtrip SHA đã khớp; archive code/bank/caption/log416799byte readback true, SHA256 `e9677120e7b7c89992997c5aada025edb8dda5f35d1aca488f217ebd5fa6e644`. Subagent đang tách GPT5 API khỏi evaluator local để chạy song song, cache và prompt giữ nguyên; process replacement phải ghi receipt riêng.

UI cuối notebook: **MPC200 ·06/12/2026·LIVE LOGS**, refresh10giây. Dashboard hiển thị dữ liệu trên đĩa của lượt mới, tách khỏi snapshot CG1/MPC50 cũ.

## Tiến độ cập nhật sau tách API

### Kiểm tra trực tiếp lúc08:52:37(+07), 06/12/2026

Dashboard runtime ghi cảQwen/InternVL/GPT5 có200score và399captioncacheentries mỗi model; hai evaluator local/API returncode0. Bank LLaVA400. GPU0MiB/util0. Đây là count từ dashboard, publication/coverage củaGPT5 còn cần validator dưới đây.

**Attack production chưa chạy.** Supervisor dừng ở phaseprepare lỗiđónggóiBOM; sau sửaBOM, diagnostic smokeExp1 lỗi `ModuleNotFoundError: No module named 'core'` sau1,68giây, chưa đến encode/backward. GPUsmoke không đạt nên gateproduction cònkhóa. Phải sửa bootstrap/dependency path và chạy lại shortsmoke.

**GPT5 canonical publication chưa xong.** `split_schedule.py` dừng tại `assert len(captions)==400 and len(scores)==200`; captioncache399 có thểđúng do dedupảnh. Cần frozen build_jobs/validate_captions và semanticpaircoverage200 thay countdictcứng, rồi atomicpublish từ `evaluation/mpc_api/gpt5` vào canonicalcache.

Subagent prepare/deploy đã tiếp tục xửlý sau user yêu cầu `check`. Lịch progressive20/50/100/200 chưa triểnkhai; source/CPUreview trướcđó không cónghĩa GPUproductionđãđạt.

Đã xác định nguyên nhân import: MoLab đặt `PYTHONSAFEPATH=1`, `sys.flags.safe_path=True`, nên thư mục script không tự có trong `sys.path`. Source `core.py` và `models.py` đầy đủ. Sửa launcher để truyền `PYTHONPATH` rõ ràng theo thư mục worker; không sửa loss/model. [Kết quả MPC đã kiểm tra](MPC_RESULTS_vi.md): AvgSim 0,672; ASR >=0,5 bằng 536/600.

### Sau sửa bootstrap

- GPT-5 canonical publication đã thành công: frozen validator kiểm 399 job caption duy nhất, 200 comparison và đầy đủ score identity, rồi atomic rename vào `evaluation/mpc/gpt5`. Cả ba model có 200 dòng điểm canonical.
- Smoke GPU 3 bước của Exp1, Exp15 và Exp16 đã đạt. Exp1 tối ưu 2,499 giây, L-infinity PNG 3 pixel; không ngoại suy tốc độ cả lượt từ ba bước gồm warmup.
- Local OT dừng tại guard SHA source FOA lịch sử; đang kiểm tra line ending CRLF/LF, chưa bypass guard. Các diagnostic H-CG1 A/B/Z chạy riêng tiếp theo.
- Progressive scheduler đã qua 14 kiểm tra CPU độc lập, gồm prefix đúng cohort, monotone cache, resume milestone và bootstrap safe-path. Patch cuối vẫn cần source packing đúng pin, freeze/reprepare, đủ bằng chứng GPU + persistent readback và receipt review. Production chưa được mở.

### Snapshot trước đó

Bank LLaVA400/400 đã hoàn tất. Qwen399cacheentries và90/200judge tại lần quan sát; GPT5 mới13caption. Evaluator local thay bằng PID19886, GPT5 API PID19888; worker MPC cũ18709 đã dừng trước khi writer canonical mới chạy. Judge mỗi process30RPM/45kTPM. Không cộng số cacheentry thành sốpairhoàn tất.

Supervisor ở `prepare_pinned_surrogates_and_cohort_adapter`, tải CLIP trên MoLab. Gate production vẫn khóa. Dashboard mới **MPC200 · CURRENT WORKERS · live every10s** hiển thị PIDthaythế, counts, log và thời gian+07. Đang xem xét chạy theo mốc20/50/100/200cặp chung để đo so sánh sớm hơn; chưa coi lịch mới là đã triển khai.

Runner attack cho năm nhánh ngoài MPC đã qua source/CPU review độc lập. Patch111.401byte SHA256 `94ef206ddb8ff02111a12c59c75667c9a136f2e34bdce0c1f7c4575e7cd07f94`. LocalOT CPU flow smoke dùng hàm lịch sử AST-extracted đã đạt finite/budget và gọi loss đúng controller; không phải smoke pretrained. Phase preparation/downloads và short GPU smoke được phép chạy sau khi có bank400 đúng provenance. Production còn cần parity B/Z trên GPU, code identity đầy đủ và gate review. Không nhận endpoint budget-exhausted là complete300.

Không kết luận phương pháp nào thắng trước khi có đủ điểm trên cùng tập pair.
