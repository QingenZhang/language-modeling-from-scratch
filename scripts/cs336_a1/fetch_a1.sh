#!/bin/sh
# Check out the CS336 Assignment 1 submodule at its pinned commit.
#
# The submodule points at QingenZhang/cs336-assignment1-basics, a private copy of
# stanford-cs336/assignment1-basics. Without access to it, this script falls back to
# Stanford's public repository: at the pinned commit when Stanford has it, otherwise at
# Stanford's main. A1's tests are the same in both unless the private copy changed them.
#
# Usage, from the repository root:   sh scripts/cs336_a1/fetch_a1.sh
# In CI, set CS336_A1_TOKEN to a token that can read the private repository.
set -eu

path=third_party/cs336-assignment1-basics
private=https://github.com/QingenZhang/cs336-assignment1-basics
public=https://github.com/stanford-cs336/assignment1-basics
pinned=$(git ls-tree HEAD "$path" | awk '{print $3}')

if [ -n "${CS336_A1_TOKEN:-}" ]; then
    git -c "url.https://x-access-token:${CS336_A1_TOKEN}@github.com/QingenZhang/cs336-assignment1-basics.insteadOf=$private" \
        submodule update --init "$path"
    echo "A1: private copy at $pinned"
    exit 0
fi

if GIT_TERMINAL_PROMPT=0 git submodule update --init "$path" 2>/dev/null; then
    echo "A1: private copy at $pinned"
    exit 0
fi

msg="A1: no access to $private; using Stanford's public $public instead."
if [ -n "${GITHUB_ACTIONS:-}" ]; then echo "::warning::$msg"; else echo "$msg" >&2; fi
rm -rf "$path"
git clone --quiet "$public" "$path"
if git -C "$path" checkout --quiet "$pinned" 2>/dev/null; then
    echo "A1: Stanford's repository at the pinned commit $pinned"
else
    echo "A1: pinned commit $pinned is not in Stanford's repository; using its main." >&2
fi
