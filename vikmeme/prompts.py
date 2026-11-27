"""Prompts for the knowledge VLM. All of them are LABEL-BLIND.

The VLM only describes background knowledge. It must never say whether a meme is harmful.
Judging harmfulness is the job of the trained classifier. If the VLM made that judgement, we would
be measuring a VLM classifier rather than knowledge injection, and the comparison with the
Qwen3-VL prompting baseline would be unfair.
"""
from __future__ import annotations

ENTITY_PROMPT = """\
Bạn là chuyên gia về văn hoá mạng xã hội Việt Nam. Hãy quan sát meme (hình ảnh) và dòng chữ trong meme:
\"\"\"
{ocr}
\"\"\"

Liệt kê những thứ cần tra cứu thêm để hiểu meme này:
- Nhân vật (người nổi tiếng, chính trị gia, KOL...), địa danh, tổ chức, sự kiện được nhắc đến hoặc xuất hiện trong ảnh.
- Mẫu meme (meme template) nếu nhận ra.
- Tiếng lóng, teencode, từ viết tắt khó hiểu.

Sau đó viết tối đa 3 câu truy vấn tìm kiếm Google (tiếng Việt) giúp làm rõ bối cảnh meme.
Không đánh giá meme. Chỉ trả về JSON đúng định dạng sau, không thêm chữ nào khác:
{{"entities": [{{"name": "...", "kind": "person|place|organization|event|meme_template|slang|other"}}], "search_queries": ["..."]}}
"""

NOTE_PROMPT_WITH_EVIDENCE = """\
Bạn là chuyên gia về văn hoá mạng xã hội Việt Nam. Hãy quan sát meme (hình ảnh) và dòng chữ trong meme:
\"\"\"
{ocr}
\"\"\"

Thông tin tra cứu được (có thể không liên quan hoặc không chính xác, chỉ dùng phần hữu ích):
\"\"\"
{evidence}
\"\"\"

Viết một GHI CHÚ BỐI CẢNH ngắn (tối đa 120 từ, tiếng Việt) giúp người ngoài hiểu meme, gồm (nếu có):
1. Nghĩa của tiếng lóng, teencode, chơi chữ, từ viết tắt.
2. Nhân vật, sự kiện, địa danh được nhắc tới và vì sao họ nổi tiếng trên mạng Việt Nam.
3. Mẫu meme và cách nó thường được dùng.
4. Bối cảnh văn hoá, vùng miền, chính trị, xã hội liên quan.

QUY TẮC: Chỉ mô tả kiến thức nền. KHÔNG nhận xét meme có độc hại, xúc phạm, phù hợp hay không. \
Nếu không biết gì thêm, viết "Không có bối cảnh đặc biệt." Chỉ trả về ghi chú, không thêm tiêu đề.
"""

NOTE_PROMPT_NO_EVIDENCE = """\
Bạn là chuyên gia về văn hoá mạng xã hội Việt Nam. Hãy quan sát meme (hình ảnh) và dòng chữ trong meme:
\"\"\"
{ocr}
\"\"\"

Viết một GHI CHÚ BỐI CẢNH ngắn (tối đa 120 từ, tiếng Việt) giúp người ngoài hiểu meme, gồm (nếu có):
1. Nghĩa của tiếng lóng, teencode, chơi chữ, từ viết tắt.
2. Nhân vật, sự kiện, địa danh được nhắc tới và vì sao họ nổi tiếng trên mạng Việt Nam.
3. Mẫu meme và cách nó thường được dùng.
4. Bối cảnh văn hoá, vùng miền, chính trị, xã hội liên quan.

QUY TẮC: Chỉ mô tả kiến thức nền. KHÔNG nhận xét meme có độc hại, xúc phạm, phù hợp hay không. \
Nếu không biết gì thêm, viết "Không có bối cảnh đặc biệt." Chỉ trả về ghi chú, không thêm tiêu đề.
"""


MAX_OCR_CHARS = 1500
MAX_EVIDENCE_CHARS = 4000


def _quoted(text: str, limit: int) -> str:
    """Make untrusted text (OCR, web snippets) safe to place inside a triple-quoted block.

    It must not be able to close the block and add its own instructions, and it is capped in length.
    """
    text = (text or "").replace('"""', '"').replace("“““", '"')
    return text[:limit]


def entity_prompt(ocr: str) -> str:
    return ENTITY_PROMPT.format(ocr=_quoted(ocr, MAX_OCR_CHARS) or "(không có chữ)")


def note_prompt(ocr: str, evidence: str | None) -> str:
    ocr = _quoted(ocr, MAX_OCR_CHARS) or "(không có chữ)"
    if evidence is None:
        return NOTE_PROMPT_NO_EVIDENCE.format(ocr=ocr)
    return NOTE_PROMPT_WITH_EVIDENCE.format(ocr=ocr, evidence=_quoted(evidence.strip(), MAX_EVIDENCE_CHARS) or "(không có)")
