# Local alignment: thiết kế thực nghiệm tiếp theo

**Hướng này đã bị người dùng loại khỏi kế hoạch tiếp theo.** Không triển khai CCEM hoặc concept/confuser grounding. Giữ tài liệu để lưu provenance; phương án thay thế chỉ dùng ảnh nằm ở [image-only redesign](../image_alignment_redesign_20261204/README.md).

- [Thiết kế Exp21 — CCEM](DESIGN_vi.md): heuristic từ log, công thức feature/loss, augmentation, gradient, gates và ablations.
- [Ghi chú trước triển khai](IMPLEMENTATION_NOTES.md): eligibility rule, chi phí, giới hạn của signature và dynamic gradient budget.
- [Prior art A](PRIOR_ART_A.md): PRAF, SPARK, IAU-FOA.
- [Prior art B](PRIOR_ART_B.md): O-Attack, MPCAttack, M-Attack-V2, SGHA, FLAIR và histogram/distribution matching.

Đây là thiết kế nghiên cứu, chưa chạy. Giữ Exp1 và Exp16 làm control. Không hứa bảo đảm transferability hoặc novelty toàn cục; phải vượt grounding/calibration gate và các ablation trước khi đưa ra claim.
