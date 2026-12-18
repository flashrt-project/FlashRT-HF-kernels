# The release workflow injects the resolved builder, variant, sha and packages.
set -euo pipefail
[[ "$variant" == torch211-cxx11-cu130-x86_64-linux ]]
grep -v -E 'sandbox|filter-syscalls' /etc/nix/nix.conf > /tmp/nix.conf
printf 'sandbox = true\nfilter-syscalls = true\naccept-flake-config = true\n' >> /tmp/nix.conf
mv /tmp/nix.conf /etc/nix/nix.conf
git config --global user.email 'ci@huggingface.co'
git config --global user.name CI
cd /tmp
unset HF_HUB_DISABLE_IMPLICIT_TOKEN
export GIT_LFS_SKIP_SMUDGE=1 DEBUG=0
git clone https://github.com/flashrt-project/FlashRT-HF-kernels FlashRT-HF-kernels
cd FlashRT-HF-kernels
git checkout "$sha"
for pkg in $packages; do
  (
    cd "$pkg"
    nix run "$builder" -- list-variants | grep -Fx "$variant"
    nix run "$builder" -- check-config .
  )
done
for pkg in $packages; do
  (
    cd "$pkg"
    echo "Building flashrt/$pkg $variant at $sha"
    nix run "$builder" -- build-and-upload --private --variant "$variant" \
      --max-jobs 1 --cores 8 --repo-id "flashrt/$pkg"
  )
done
