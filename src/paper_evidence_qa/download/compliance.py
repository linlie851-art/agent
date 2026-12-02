"""下载合规判断（M3-1）。纯函数、确定性，不含 LLM。"""
from dataclasses import dataclass

from paper_evidence_qa.schemas.domain import OAStatus

# 允许的许可证代号清单（v1，冻结）。只下明确开放授权的论文。
ALLOWED_LICENSES = frozenset({
    "cc-by",
    "cc-by-sa",
    "cc-by-nc",
    "cc-by-nc-sa",
    "cc0",
    "public-domain",
})

# 付费墙/绕过站点黑名单：命中即拒绝，绝不进入下载
BLOCKED_HOSTS = frozenset({
    "sci-hub.se", "sci-hub.st", "sci-hub.ru",
    "libgen.is", "libgen.rs",
})


@dataclass(frozen=True)
class ComplianceDecision:
    allowed: bool
    reason: str


def decide(*, oa_status: OAStatus, license_value: str | None, oa_url: str | None) -> ComplianceDecision:
    # 1. URL 必须是开放获取地址
    if not oa_url:
        return ComplianceDecision(False, "缺少开放获取下载链接")

    # 2. 付费墙/绕过站点永远拒绝（先于其它判断，最严格）
    host = _extract_host(oa_url)
    if host in BLOCKED_HOSTS:
        return ComplianceDecision(False, f"拒绝访问绕过付费墙的站点：{host}")

    # 3. 必须是明确开放的 OA 状态
    if oa_status is not OAStatus.OPEN:
        return ComplianceDecision(False, f"OA 状态为 {oa_status.value}，未确认开放，不下载")

    # 4. 许可证必须在允许清单内
    normalized = (license_value or "").strip().lower()
    if normalized not in ALLOWED_LICENSES:
        return ComplianceDecision(False, f"许可证 {license_value or '未知'} 不在允许清单内")

    return ComplianceDecision(True, "允许下载")


def _extract_host(url: str) -> str:
    """从 URL 提取小写主机名，用于黑名单匹配。"""
    from urllib.parse import urlparse
    return (urlparse(url).hostname or "").lower()