# Review độc lập MDIAG01 trước cached GPU smoke

Ngày 05-12-2026. Source/CPU/bundle review **PASS để chuyển sang MoLab smoke**. Không có model execution local và chưa có kết quả diagnostic GPU tại thời điểm review này.

Panel đúng protocol: Exp16 saved PNG bước300 ở pairs 0000/0006/0010. Không thay ảnh endpoint, không xây attack mới, không caption/judge, không lưu candidate PNG. E1 raw đã được phục hồi riêng; không cần chạy lại attack để vẽ convergence.

## Công thức và state

Với i,t unit và rho=i·t, `q=(.6i+.4t)/sqrt(.52+.48rho)`. Vì vậy:

`i·q=(.6+.4rho)/sqrt(.52+.48rho)`.

`D(clean target)=mean_models[1−i·q]` thường khác zero do q chứa text. Đây là **reference level của ảnh target sạch**, không phải ceiling của cosine cho mọi adv hoặc lower bound của D. Adv có D thấp hơn clean target không tự có semantics tốt hơn. Hàm source mang tên `target_ceiling` chỉ được diễn giải theo reference formula này.

Review xác nhận worker tách G_image/G_text với đúng hệ số `.6/z`, `.4/z`, weights detach và reduction sum_models/mean5views; hai scalar và gradient cộng lại đúng G. O là mean trên 3 models và 5 views, source fusion/full target crop đúng row300 panel. Fixed D dùng full target-image/text reference, không phải crop loss.

Gradient D và G/O được đo tại saved post-update PNG. Logged row300 G/O là pre-update; worker ghi rõ khác thời điểm. E16 projection dùng giao epsilon16 và miền valid-image; random signs được seed độc lập judge. Finite candidate probes giữ nguyên panel/reference/weights; không sửa controller history. Candidate không đủ để kết luận local minimum hay caption effect.

## Kiểm tra thực hiện

- **3/3 CPU arithmetic tests PASS**: scalar/gradient split và reference detach; clean-target formula; projected step/bounds với input không bị mutate.
- Receipt pair/config/steps300 và row pair/config/fingerprint khớp; PNG SHA khớp receipt; input archive member hashes và original input/bank pins được kiểm tra.
- Model inventory và recursive vendor/source hashes được ghi; cache-first frozen loader giữ surrogate identities. Không dùng encoder held-out để chọn candidate.
- Deadline được kiểm tra trước pair và trong candidate loop. Main fail-closed nếu D logged parity hoặc formula error vượt 1e−5; finite và G split cũng có guard.
- Code ZIP CRC, cả 8 member SHA và live source equality PASS. Input ZIP CRC, member SHA và row/receipt identity của cả ba pair PASS.

Code ZIP SHA cuối sau bổ sung shared deadline và atomic output reuse: `82e5d10da50e37e954e3959c8f1242e971624c090a96c966ef752247bb5dd8a1`.

Input ZIP SHA cuối: `98056100c60d0630b76ed01041eec78733c4131ca872497b68de934f57c56337`.

Đã review lại wrapper cuối và xác minh lại cả hai ZIP: CRC/member SHA/live source/AST PASS. `--deadline-unix` cho smoke và phần còn lại dùng chung một deadline, tối đa 1.200 giây; pair0 có output committed đúng source/input/pair/parity được reuse, không đo lại. Các bản ZIP trước chỉ là pre-freeze và không dùng để launch.

Artifact local ở `C:/Users/Mario/Documents/ResearchReports/mdiag01_endpoint_20261205/`. Approved scope: cached-surrogate MoLab smoke pair0, nếu parity/finite đạt thì panel0/6/10, tối đa20 GPU-phút. Runtime orchestration chịu trách nhiệm dừng hard cap; source review không thay actual GPU parity. Không thêm test/hypothesis sau khi xem outcome để cứu kết quả.

## Notebook entry

Đã review độc lập `notebooks/evaluation/mdiag01_notebook_entry.py`, SHA `37ba92ac46980892f9c6d0e58d917c860e56b5bdf8aed062d4f3604313bff749`. Outer AST và embedded supervisor AST PASS mà không execute notebook. Entry xác minh đúng ZIP pins/member hashes, chỉ khởi chạy pair0, không truyền allow-downloads; 6/10 không tự chạy. Shared deadline1.200 giây được truyền vào worker; supervisor tạo worker process session riêng và khi timeout chỉ dừng process group của chính worker đó. Review này không chứng minh actual GPU parity; phải đọc kết quả smoke trước phần còn lại.
