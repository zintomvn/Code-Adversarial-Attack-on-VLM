# Chẩn đoán proxy–caption mismatch, 05/12/2026

- [Giải thích tổng hợp và ma trận bằng chứng](REPORT_vi.md).
- [Diagnostic mới đo trên MoLab: MDIAG01](MDIAG01_RESULTS.md), [protocol](DIAGNOSTIC_PROTOCOL.md), [source review](MDIAG01_SOURCE_REVIEW.md).
- [Audit loss/convergence](OPTIMIZATION_AUDIT.md), [review embedding/loss/literature](EMBEDDING_LOSS_REVIEW.md).
- [Exp1 đầy đủ G/O/D curves](E1_recovered_mean_curves.svg), [G20mẫu](E1_recovered_G_all20.svg), [O20mẫu](E1_recovered_O_all20.svg), [D20mẫu](E1_recovered_D_all20.svg).
- [Provenance khôi phục Exp1](e1_recovery_local_verification.json), [curve source hashes](E1_recovered_curve_summary.json).

Mục tiêu dài hạn là tăng AvgSim/ASR; diagnostic này chỉ xác định cơ chế, không đo method mới. Phép đo mới xác nhận D implementation khớp log, đồng thời D full-image và loss crop/photo/OSRT có thể ưu tiên các bước khác nhau. Không gán toàn bộ failure cho anisotropy, conflict, local minimum hoặc noise khi chưa có counterfactual phù hợp. Không chạy lại benchmark; đã dùng cached surrogate weights trong MoLab trên ba ảnh Exp16 có sẵn.
