# Review độc lập actual smoke MDIAG01

Pair0000, saved Exp16 endpoint; nguồn [MDIAG01_SMOKE_EVIDENCE.json](MDIAG01_SMOKE_EVIDENCE.json). Kết luận **numeric/source/scope PASS**, cho phép đo 0006/0010 bằng cùng worker/input và shared deadline ban đầu. Không chạy lại pair0000, không attack/caption/judge hoặc lưu candidate image.

Đã đọc kết quả đầy đủ và kiểm tra finite, scalar identities, source pins và phạm vi:

| Check | Sai số thực tế | Tolerance source |
|---|---:|---:|
| D endpoint so logged | 9,9341e−9 | 1e−5 |
| G so G_image+G_text | 1,7881e−7 | 1e−5 |
| Gradient split G | 1,0239e−8 | 1e−6 |
| Clean-target formula | 5,9605e−8 | 1e−5 |
| D repeat range, ba encodes | 0 | diagnostic |

16 finite candidates có change đúng bằng after−before, movement không vượt alpha. Source hashes khớp live source đã review; input SHA và deadline khớp protocol/runtime evidence. Caption/judge calls và candidate PNG saved đều zero. Runtime báo 13,14 giây.

D-gradient step0,25 làm D giảm 0,02157484 nhưng frozen GO tăng 0,000970602. Đây là một counterexample finite về hai đại lượng không cùng hướng tối ưu tại state này. Nó không chứng minh local minimum, semantic repair hoặc tăng caption similarity.

**Giới hạn byte provenance:** evidence chứa parsed result và advertised original-result SHA. Re-serialize parsed object không tái tạo SHA gốc; đã yêu cầu deployment agent xuất raw0000.json bytes/base64, không chạy lại model. Numeric/source review không được mô tả thành đã độc lập xác minh original-result byte hash trước khi raw bytes được kiểm tra. Phần này không thay đổi source/input pins hoặc tính đúng của các phép kiểm tra số học nêu trên.

**Cập nhật sau export đầy đủ:** caveat này đã được giải quyết. Raw0000.json local khớp chính xác member bytes trong ZIP đầy đủ, và SHA đúng `8a0265221956a4e8543d7c4550328aef52eb3cef63ed583c4bb98dfd28a2f19d`. Xem [review đầy đủ](MDIAG01_INDEPENDENT_REVIEW.md); không chạy lại pair0000 để lấy bằng chứng này.
