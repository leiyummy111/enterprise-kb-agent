"""生成示例语料里的 Word / PDF / 网页文件（Markdown 文件直接写在 data/docs 里）。
全部内容为虚构公司“星河智造”，仅用于演示。"""
from pathlib import Path
from docx import Document

DOCS = Path(__file__).resolve().parents[1] / "data" / "docs"


def reimburse(path, year, limit, hotel_t1, hotel_other):
    d = Document()
    d.add_heading(f"星河智造费用报销制度（{year} 版）", 0)
    d.add_heading("一、审批权限", 1)
    d.add_paragraph(f"单笔费用 {limit} 元以下由直属上级审批；{limit} 元及以上需部门负责人审批。")
    d.add_paragraph("所有报销须在费用发生后 30 天内通过 OA 系统提交，并上传电子发票。")
    d.add_heading("二、差旅标准", 1)
    t = d.add_table(rows=1, cols=3)
    for c, h in zip(t.rows[0].cells, ["城市类别", "住宿标准（元/晚）", "伙食补贴（元/天）"]):
        c.text = h
    for row in [("一线城市", hotel_t1, "100"), ("其他城市", hotel_other, "80")]:
        cells = t.add_row().cells
        for c, v in zip(cells, row):
            c.text = v
    d.add_heading("三、交通", 1)
    d.add_paragraph("高铁二等座、飞机经济舱可直接报销；乘坐公务舱需提前审批。")
    d.save(path)


def faq(path):
    path.write_text("""<html><head><meta charset="utf-8"><title>Nova 产品常见问题</title></head><body>
<h1>Nova 智能音箱常见问题</h1>
<h2>连接问题</h2>
<p>音箱无法连接 Wi-Fi 时，请长按顶部按键 5 秒进入配网模式，并确认路由器开启 2.4GHz 频段。</p>
<h2>退换货</h2>
<p>签收后 7 天内可无理由退货，15 天内出现性能故障可换货。退换货（RMA）需在官网提交申请并保留包装。</p>
<h2>固件升级</h2>
<ul><li>音箱会在凌晨 2 点至 5 点自动检查并安装固件更新。</li><li>升级过程中请勿断电。</li></ul>
</body></html>""", encoding="utf-8")


def rebate_pdf(path):
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont
    from reportlab.pdfgen import canvas
    pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
    c = canvas.Canvas(str(path), pagesize=A4)
    c.setFont("STSong-Light", 12)
    lines = ["销售返点政策（销售部内部，2026 年）", "",
             "第一条 返点比例",
             "经销商季度采购额 100 万元以下返点 3%，100 万至 500 万元返点 5%，500 万元以上返点 8%。",
             "第二条 结算方式",
             "返点按季度结算，于下季度首月 15 日前以货款抵扣方式发放，不支付现金。",
             "第三条 保密要求",
             "本政策仅限销售部与管理层查阅，不得向经销商或其他部门透露。"]
    y = 800
    for line in lines:
        c.drawString(50, y, line)
        y -= 24
    c.save()


if __name__ == "__main__":
    reimburse(DOCS / "报销制度_2025.docx", 2025, "500", "450", "300")
    reimburse(DOCS / "报销制度_2026.docx", 2026, "800", "600", "350")
    faq(DOCS / "产品FAQ.html")
    rebate_pdf(DOCS / "销售返点政策.pdf")
    print("sample docs written to", DOCS)
