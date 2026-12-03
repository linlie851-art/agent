"""让 ``python -m paper_evidence_qa.discover`` 直接可用。

包内 ``cli.py`` 仍然可以单独跑（``-m paper_evidence_qa.discover.cli``），
两种写法等价；入口放这里是为了让文档里的短命令真的能跑。
"""

from paper_evidence_qa.discover.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
