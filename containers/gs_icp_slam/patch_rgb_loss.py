"""Let GSICP_RGB_LOSS_WEIGHT scale the mapper's photometric loss (default 1 = upstream)."""
from pathlib import Path

p = Path("/opt/GS_ICP_SLAM/mp_Mapper.py")
src = p.read_text()
line = "                loss = loss_rgb + 0.1*loss_d\n"
assert src.count(line) == 1, "mapper loss line not found"
p.write_text(src.replace(
    line,
    "                loss = float(os.environ.get('GSICP_RGB_LOSS_WEIGHT', '1')) * loss_rgb + 0.1*loss_d\n",
))
print("patched", p)
