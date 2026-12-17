"""Load the pair before creating a FlashRT policy on SM120."""
from kernels import get_kernel

provider = get_kernel("flashrt/vla-pipeline-runtime", version=1, trust_remote_code=True)
provider.install()
