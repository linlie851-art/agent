from paper_evidence_qa.schemas.domain import OAStatus
from paper_evidence_qa.download.compliance import ComplianceDecision, decide

def test_open_with_allowed_license_is_allowed():
    d = decide(
        oa_status=OAStatus.OPEN,
        license_value="cc-by",
        oa_url="https://arxiv.org/pdf/2401.00001",
    )
    assert d.allowed is True


def test_closed_is_rejected():
    d = decide(oa_status=OAStatus.CLOSED, license_value="cc-by", oa_url="https://x/1.pdf")
    assert d.allowed is False
    assert d.reason  # 必须有可读理由


def test_unknown_without_license_is_rejected():
    d = decide(oa_status=OAStatus.UNKNOWN, license_value=None, oa_url="https://x/1.pdf")
    assert d.allowed is False


def test_missing_url_is_rejected():
    d = decide(oa_status=OAStatus.OPEN, license_value="cc-by", oa_url=None)
    assert d.allowed is False


def test_disallowed_license_is_rejected():
    # 不在允许清单里的许可证（如收费版权）应拒绝
    d = decide(oa_status=OAStatus.OPEN, license_value="all-rights-reserved", oa_url="https://x/1.pdf")
    assert d.allowed is False


def test_paywall_domain_always_rejected():
    # 即使其它条件都满足，付费墙/绕过站点永远拒绝
    d = decide(oa_status=OAStatus.OPEN, license_value="cc-by", oa_url="https://sci-hub.se/xxx")
    assert d.allowed is False

def test_missing_license_is_explained_as_missing_metadata():
    """「上游没填许可证」不能和「许可证明确不允许」说成同一句。

    前者是元数据缺失（论文常常完全开放，只是 OpenAlex 没填这个字段），后者是
    明确知道不能再分发。混成一句"未知 不在允许清单内"，用户无法判断该去补元数据
    还是该换一篇——而实测"搜不到论文"里一半以上都是前者。
    """
    d = decide(oa_status=OAStatus.OPEN, license_value=None, oa_url="https://x/1.pdf")

    assert d.allowed is False
    assert "元数据缺失" in d.reason
    assert "不在允许清单" not in d.reason


def test_known_disallowed_license_still_names_the_license():
    d = decide(
        oa_status=OAStatus.OPEN,
        license_value="cc-by-nd-4.0",
        oa_url="https://x/1.pdf",
    )

    assert d.allowed is False
    assert "cc-by-nd-4.0" in d.reason
    assert "不在允许清单" in d.reason
