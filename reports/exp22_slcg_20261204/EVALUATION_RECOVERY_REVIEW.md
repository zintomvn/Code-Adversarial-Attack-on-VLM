# Review phục hồi caption/evaluation Exp22

Ngày 04-12-2026. Source/CPU review **PASS**; không chạy encoder hoặc gọi API local.

Lỗi vận hành được báo: attack đã hoàn tất 20/20 cặp × 300 bước, nhưng evaluator cũ không nhận `--fixed-baseline-cache-root` do launcher truyền vào. Phục hồi dùng script riêng ngoài frozen attack bundle; không đổi ảnh attack hoặc chạy lại attack.

Đã kiểm tra `notebooks/evaluation/exp22_fixed_cache_recovery.py` khác source evaluator Exp15 **chỉ dòng CONFIG_IDS**, không đổi prompt/model/generation/judge/cache identity. Source SHA `d7bf1c8f7a391b0285bc067a4df50997125a1063c70ea3879015f28881f5f3df`; recovery SHA `f2456068767264646d7debb4deedb0c5e62f71800414d86750d2f796fc8cb33f`. AST và CLI `--help` PASS, có tham số cache cần thiết; phép kiểm tra này không load model.

Source được review giữ các ràng buộc:

- Attack index/receipt đúng 20 IDs, endpoint 300, fingerprint, PNG SHA và pixel budget.
- Caption identity gồm model revision, prompt, generation settings, protocol SHA và image SHA; GPT-5 cache kiểm tra đúng returned model.
- Clean-target reference cache theo chính VLM là bắt buộc; không sinh lại reference khi thiếu identity.
- Historical baseline phải dùng caption và judge scores cache đúng key/identity; thiếu hoặc khác identity thì dừng, không tự sinh lại baseline.
- Frozen benchmark adapter SHA phải là `bef7693aa3a84a10b5e12196996134a03d620cb3fbacfbace1fffaf73a7b8e72`.

Cho phép recovery evaluation **chỉ A2** theo release đã duyệt; CONFIG_IDS trong thư viện có C không có nghĩa C được phép chạy production. Deployment agent kiểm tra toàn bộ fixed cache ở MoLab trước model load, giữ script phục hồi riêng và provenance. Review này xác nhận source contract, không tự xác nhận cache runtime chưa được xuất hoặc kết quả caption chưa có.

[Provenance phục hồi](evaluation_recovery_provenance.json), [review actual pilot](ACTUAL_PILOT_REVIEW.md).
