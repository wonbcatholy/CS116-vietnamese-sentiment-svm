"""
Tập test khó vừa phải — câu phức tạp nhưng dùng từ khoá model đã học.
"""
import csv, os

hard_samples = [
    # === NEUTRAL: mixed sentiment rõ ràng ===
    ("Hàng giao nhanh nhưng chất lượng hơi kém so với giá tiền bỏ ra.", "Neutral"),
    ("Sản phẩm nhìn đẹp nhưng chất liệu mỏng hơn tôi kỳ vọng.", "Neutral"),
    ("Shop nhiệt tình tư vấn nhưng hàng không được như hình quảng cáo.", "Neutral"),
    ("Màu sắc đúng hình, đóng gói ổn, nhưng sản phẩm chất lượng tầm trung.", "Neutral"),
    ("Lần đầu mua thấy tạm được, không biết dùng lâu có bền không.", "Neutral"),
    ("Không tệ nhưng cũng không ấn tượng, chất lượng đúng với giá tiền.", "Neutral"),
    ("Sản phẩm ổn ở mức chấp nhận được, không có gì nổi bật đặc biệt.", "Neutral"),
    ("Mua về dùng thấy tạm ổn, không quá tốt nhưng cũng không quá xấu.", "Neutral"),
    ("Hàng đúng mô tả nhưng giá hơi cao so với chất lượng thực tế.", "Neutral"),
    ("Ban đầu lo vì đóng gói sơ sài nhưng mở ra sản phẩm vẫn ổn.", "Neutral"),
    ("Hàng về bị móp một góc nhỏ, shop có xin lỗi và giảm giá, thôi chấp nhận.", "Neutral"),
    ("Sp ok nhưng ship hơi chậm, chất lượng tầm trung thôi.", "Neutral"),
    ("Cx được, không quá tốt không quá xấu, chấp nhận với giá này.", "Neutral"),
    ("Chất lượng k tệ nhưng cũng k tốt lắm, dùng tạm được thôi.", "Neutral"),

    # === POSITIVE: phủ định → khen ===
    ("Không thất vọng chút nào với sản phẩm này, chất lượng rất tốt!", "Positive"),
    ("Không có gì phải chê, hàng đẹp đúng như hình, giao hàng nhanh.", "Positive"),
    ("Không ngờ chất lượng lại tốt và bền đến thế với mức giá này.", "Positive"),
    ("Chưa bao giờ mua được món hàng ưng ý đến vậy, tuyệt vời lắm!", "Positive"),
    ("Mua về mà hài lòng lắm, sản phẩm vượt kỳ vọng của mình.", "Positive"),
    ("Giao hàng nhanh và đóng gói cẩn thận, sản phẩm đẹp đúng mô tả.", "Positive"),
    ("Shop nhiệt tình, hàng tốt, ship nhanh, ưng lắm sẽ mua lại!", "Positive"),
    ("Ban đầu lo vì giá rẻ nhưng mở ra thấy chất lượng tốt, khá bất ngờ.", "Positive"),

    # === NEGATIVE: dùng từ khoá rõ ràng trong cấu trúc phức tạp ===
    ("Giao hàng chậm, sản phẩm lại bị lỗi ngay khi mở hộp, rất thất vọng.", "Negative"),
    ("Chất lượng quá kém so với giá tiền, mua về mà hối hận, tiền mất tật mang.", "Negative"),
    ("Hàng về bị hỏng, shop không chịu đổi trả, thái độ rất tệ.", "Negative"),
    ("Sản phẩm kém chất lượng, dùng được vài ngày đã hỏng, không xứng đáng.", "Negative"),
    ("Shop giao sai hàng mà còn không phản hồi, rất bực bội và thất vọng.", "Negative"),
    ("Mua lần đầu đã bị lừa, hàng giả chất lượng tệ, không mua lại nữa.", "Negative"),
    ("Sản phẩm nhanh hỏng, chỉ dùng vài ngày là xuống cấp, kém chất lượng.", "Negative"),
    ("Đóng gói cẩu thả, hàng bị vỡ khi nhận, shop không xử lý, mất tiền oan.", "Negative"),
]

os.makedirs("data", exist_ok=True)
with open("data/hard_test.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["text", "label"])
    w.writerows(hard_samples)

from collections import Counter
counts = Counter(r[1] for r in hard_samples)
print(f"Tạo hard_test.csv: {len(hard_samples)} câu")
print(f"  Positive: {counts['Positive']} | Negative: {counts['Negative']} | Neutral: {counts['Neutral']}")
