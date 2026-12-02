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