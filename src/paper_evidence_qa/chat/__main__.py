"""让 ``python -m paper_evidence_qa.chat`` 直接可用。

``-m paper_evidence_qa.chat.cli`` 也能跑，两者等价；入口放这里是为了让
文档里的短命令真的能敲出来。
"""

from paper_evidence_qa.chat.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
