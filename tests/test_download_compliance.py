from paper_evidence_qa.schemas.domain import OAStatus
from paper_evidence_qa.download.compliance import (
    ComplianceCode,
    ComplianceDecision,
    decide,
    normalize_license,
)


def test_normalize_license_handles_upstream_variants():
    """OpenAlex/Crossref 给的许可证写法五花八门，必须归一到同一代号。"""
    assert normalize_license("cc-by") == "cc-by"
    assert normalize_license("CC-BY-4.0") == "cc-by"
    assert normalize_license("http://creativecommons.org/licenses/by/4.0/") == "cc-by"
    assert normalize_license("https://creativecommons.org/licenses/by-sa/4.0/legalcode") == "cc-by-sa"
    assert normalize_license("  cc-by-nc-sa ") == "cc-by-nc-sa"
    assert normalize_license(None) is None
    assert normalize_license("  ") is None


def test_cc_url_license_is_allowed():
    """完整 CC URL 属于开放授权，归一化后应放行（诊断发现的高频误杀）。"""
    d = decide(
        oa_status=OAStatus.OPEN,
        license_value="https://creativecommons.org/licenses/by/4.0/",
        oa_url="https://arxiv.org/pdf/2401.00001",
    )
    assert d.allowed is True
    assert d.code is ComplianceCode.ALLOWED


def test_versioned_license_is_allowed():
    d = decide(
        oa_status=OAStatus.OPEN,
        license_value="CC-BY-4.0",
        oa_url="https://arxiv.org/pdf/2401.00001",
    )
    assert d.allowed is True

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

def test_missing_license_is_allowed_with_audit_reason():
    """OPEN + 缺许可证 = 元数据缺失，不是授权被拒，应放行但留审计依据。

    上游已判 open 且有链接，"合法开放全文"已确认；license 字段缺失只是
    OpenAlex/Crossref 没填。实测这一类占"搜不到论文"的一半以上，
    放行可把被误杀的开放论文救回来。审计理由必须写明"依开放获取状态放行"。
    """
    d = decide(oa_status=OAStatus.OPEN, license_value=None, oa_url="https://x/1.pdf")

    assert d.allowed is True
    assert d.code is ComplianceCode.ALLOWED
    assert "元数据缺失" in d.reason
    assert "开放获取状态放行" in d.reason
    assert "不在允许清单" not in d.reason


def test_missing_license_unknown_still_rejected():
    """缺许可证只在 OPEN 时放行；UNKNOWN 仍按未确认开放拒绝。"""
    d = decide(oa_status=OAStatus.UNKNOWN, license_value=None, oa_url="https://x/1.pdf")
    assert d.allowed is False


def test_known_disallowed_license_still_names_the_license():
    """明确不支持的授权（含 ND 禁演绎）仍拒绝，且理由点名原值。"""
    d = decide(
        oa_status=OAStatus.OPEN,
        license_value="cc-by-nd-4.0",
        oa_url="https://x/1.pdf",
    )

    assert d.allowed is False
    assert "cc-by-nd-4.0" in d.reason
    assert "不在允许清单" in d.reason


def test_nd_license_url_is_still_rejected():
    """ND 即使写成完整 URL，归一化后仍落在拒绝清单。"""
    d = decide(
        oa_status=OAStatus.OPEN,
        license_value="https://creativecommons.org/licenses/by-nc-nd/4.0/",
        oa_url="https://x/1.pdf",
    )
    assert d.allowed is False
