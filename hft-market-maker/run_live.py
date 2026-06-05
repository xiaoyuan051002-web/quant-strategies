import os
import sys

os.environ["OKX_API_KEY"] = "1fd58c7f-1347-409d-a2e2-53ac427c353c"
os.environ["OKX_API_SECRET"] = "2715111C4A887F381909D0F6E93D25FC"
os.environ["OKX_PASSPHRASE"] = "050829.Xjy"

# 添加项目根目录到 path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import asyncio
from main import main

# 强制 live 模式
from config import cfg
object.__setattr__(cfg, "dry_run", False)

asyncio.run(main())
