"""下载合规判断（M3-1）。纯函数、确定性，不含 LLM。"""
from dataclasses import dataclass
from enum import Enum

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


class ComplianceCode(str, Enum):
    """拒绝原因的机器可读代号。

    为什么不能只给 ``reason`` 字符串：主干 B 要按原因汇总"为什么这批论文下不了"，
    拿中文句子做键，改一个字汇总就散了；而且下游（M10 检索记录、M11 评估）
    需要的是稳定的枚举值，不是给人看的措辞。
    """

    ALLOWED = "allowed"
    MISSING_OA_URL = "missing_oa_url"
    BLOCKED_HOST = "blocked_host"
    OA_NOT_CONFIRMED = "oa_not_confirmed"
    LICENSE_NOT_ALLOWED = "license_not_allowed"


@dataclass(frozen=True)
class ComplianceDecision:
    allowed: bool
    reason: str
    code: ComplianceCode = ComplianceCode.ALLOWED


def decide(*, oa_status: OAStatus, license_value: str | None, oa_url: str | None) -> ComplianceDecision:
    # 1. URL 必须是开放获取地址
    if not oa_url:
        return ComplianceDecision(False, "缺少开放获取下载链接", ComplianceCode.MISSING_OA_URL)

    # 2. 付费墙/绕过站点永远拒绝（先于其它判断，最严格）
    host = _extract_host(oa_url)
    if host in BLOCKED_HOSTS:
        return ComplianceDecision(
            False, f"拒绝访问绕过付费墙的站点：{host}", ComplianceCode.BLOCKED_HOST
        )

    # 3. 必须是明确开放的 OA 状态
    if oa_status is not OAStatus.OPEN:
        return ComplianceDecision(
            False,
            f"OA 状态为 {oa_status.value}，未确认开放，不下载",
            ComplianceCode.OA_NOT_CONFIRMED,
        )

    # 4. 许可证必须在允许清单内
    normalized = (license_value or "").strip().lower()
    if normalized not in ALLOWED_LICENSES:
        if not normalized:
            # 「上游没给许可证」和「许可证明确不在清单」是两件事：前者是元数据缺失，
            # 论文本身可能完全开放，只是 OpenAlex/Crossref 没填这个字段；后者是明确
            # 知道授权不允许再分发。混成一句"未知 不在允许清单内"，用户没法判断
            # 该去补元数据、还是该换一篇。实测这就占了"搜不到论文"的一半以上。
            return ComplianceDecision(
                False,
                "上游未提供许可证，无法确认可否再分发（元数据缺失，非授权被拒）",
                ComplianceCode.LICENSE_NOT_ALLOWED,
            )
        return ComplianceDecision(
            False,
            f"许可证 {license_value} 不在允许清单内",
            ComplianceCode.LICENSE_NOT_ALLOWED,
        )

    return ComplianceDecision(True, "允许下载", ComplianceCode.ALLOWED)


def _extract_host(url: str) -> str:
    """从 URL 提取小写主机名，用于黑名单匹配。"""
    from urllib.parse import urlparse
    return (urlparse(url).hostname or "").lower()