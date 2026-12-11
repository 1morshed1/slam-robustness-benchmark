"""Let GSICP_SKIP_EVAL=1 skip GS-ICP's built-in render/LPIPS eval so energy windows hold SLAM only."""
from pathlib import Path

p = Path("/opt/GS_ICP_SLAM/mp_Mapper.py")
src = p.read_text()
call = "        self.calc_2d_metric()\n"
assert src.count(call) == 1, "mapper eval call not found"
p.write_text(src.replace(
    call,
    "        if os.environ.get('GSICP_SKIP_EVAL') != '1':\n"
    "            self.calc_2d_metric()\n",
))
print("patched", p)
