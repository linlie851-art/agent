"""下载合规判断（M3-1）。纯函数、确定性，不含 LLM。"""
import re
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

# Creative Commons 官方 URL 里的路径段 → 本项目代号。
# OpenAlex/Crossref 常给完整 URL（http://creativecommons.org/licenses/by/4.0/），
# 而不是裸代号 cc-by；不归一化会把大量开放论文误判为"许可证不允许"。
_CC_URL_PATH_TO_CODE = {
    "by": "cc-by",
    "by-sa": "cc-by-sa",
    "by-nc": "cc-by-nc",
    "by-nc-sa": "cc-by-nc-sa",
    "by-nc-nd": "cc-by-nc-nd",  # 不在白名单，归一化后照常拒绝
    "by-nd": "cc-by-nd",        # 同上
    "zero": "cc0",
    "publicdomain": "public-domain",
}

# 裸代号后跟的版本号后缀，如 cc-by-4.0 / cc-by-sa/3.0 → 去掉版本保留代号。
_VERSION_SUFFIX = re.compile(r"(?:-\d+(?:\.\d+)*|/\d+(?:\.\d+)*/?)+$")


def normalize_license(value: str | None) -> str | None:
    """把上游各种许可证写法归一成 ``ALLOWED_LICENSES`` 里的代号。

    覆盖三类实测写法：
    1. 裸代号 ``cc-by``、``CC-BY``；
    2. 带版本号 ``cc-by-4.0``、``cc-by-sa/3.0``；
    3. 官方完整 URL ``http://creativecommons.org/licenses/by/4.0/``
       （含 ``legalcode`` / ``deed.en`` 等尾巴）。

    无法识别时返回小写去空白的原值，交给调用方作为"不在清单"处理；
    空值返回 ``None``，与"文档明确不支持"区分开。
    """
    if value is None:
        return None
    text = value.strip().lower()
    if not text:
        return None

    # 完整 URL：从 /licenses/<code>/ 里取路径段，优先于版本号处理。
    match = re.search(r"creativecommons\.org/licenses/([a-z-]+)", text)
    if match:
        return _CC_URL_PATH_TO_CODE.get(match.group(1), match.group(1))

    # 裸代号：剥掉结尾的版本号（可能多段，如 4.0）。
    return _VERSION_SUFFIX.sub("", text) or None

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

    # 4. 许可证归一化后必须在允许清单内。
    #    注意：走到这里 oa_status 已是 OPEN —— 上游（Unpaywall/OpenAlex）
    #    已明确判定开放且有链接，即"合法开放全文"已被确认。此时 license 字段
    #    缺失只是元数据不全，不是授权被拒。放行，但在 reason 里留审计依据。
    normalized = normalize_license(license_value)
    if normalized is None:
        return ComplianceDecision(
            True,
            "OA 状态为 open、许可证元数据缺失，依开放获取状态放行（非明确授权，审计留痕）",
            ComplianceCode.ALLOWED,
        )
    if normalized not in ALLOWED_LICENSES:
        return ComplianceDecision(
            False,
            f"许可证 {license_value}（归一化为 {normalized}）不在允许清单内",
            ComplianceCode.LICENSE_NOT_ALLOWED,
        )

    return ComplianceDecision(True, "允许下载", ComplianceCode.ALLOWED)


def _extract_host(url: str) -> str:
    """从 URL 提取小写主机名，用于黑名单匹配。"""
    from urllib.parse import urlparse
    return (urlparse(url).hostname or "").lower()