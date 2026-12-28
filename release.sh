#!/usr/bin/env bash
# Builds atfpm from the last commit and uploads it to TestPyPI and PyPI.
#
#   ./release.sh                 test, build, upload to TestPyPI, ask, upload to PyPI
#   ./release.sh testpypi        test, build, upload to TestPyPI only
#   ./release.sh build           only build into dist/
#   ./release.sh upload testpypi|pypi     upload what is in dist/ (used by GitHub Actions)
#   ./release.sh version         print the version of the last commit
#
# Options: --skip-tests, --yes (do not ask before the upload to PyPI).
# The version is MAJOR.MINOR of pyproject.toml, then the number of commits: 0.1.0.dev0 with 12 commits gives 0.1.12.
# Tokens come from ~/.pypirc, or from TWINE_USERNAME=__token__ and TWINE_PASSWORD (one token, so one site at a time).
# PYTHON selects the interpreter; the tests need Python 3.12 or later.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PYTHON=${PYTHON:-python3}

fail() { echo "error: $*" >&2; exit 1; }

version() {
    [ "$(git rev-parse --is-shallow-repository)" = false ] || fail "the clone is shallow; run: git fetch --unshallow"
    local base
    base=$(git show HEAD:pyproject.toml | sed -nE 's/^version = "([0-9]+\.[0-9]+).*/\1/p')
    [ -n "$base" ] || fail "no version in pyproject.toml"
    echo "$base.$(git rev-list --count HEAD)"
}

tools() {   # a private environment, so that nothing is installed into yours
    [ -x "$work/tools/bin/twine" ] && return
    "$PYTHON" -m venv "$work/tools"
    "$work/tools/bin/pip" install --quiet build twine
}

build() {
    [ -z "$(git status --porcelain --untracked-files=no)" ] || fail "commit your changes first; only commits are released"
    local number
    number=$(version)
    tools
    rm -rf "$work/source"
    mkdir "$work/source"
    git archive HEAD | tar -xf - -C "$work/source"
    sed -E "s/^version = .*/version = \"$number\"/" "$work/source/pyproject.toml" > "$work/pyproject.toml"
    mv "$work/pyproject.toml" "$work/source/pyproject.toml"
    mkdir -p dist
    rm -f dist/atfpm-*.whl dist/atfpm-*.tar.gz
    "$work/tools/bin/python" -m build --outdir dist "$work/source" > "$work/build.log" 2>&1 || { cat "$work/build.log" >&2; fail "the build failed"; }
    "$work/tools/bin/twine" check --strict dist/atfpm-*
    echo "built atfpm $number in dist/"
}

runTests() {
    "$PYTHON" -c 'import sys; sys.exit(sys.version_info < (3, 12))' || fail "the tests need Python 3.12 or later: set PYTHON, or use --skip-tests"
    "$PYTHON" -m venv "$work/tests"
    "$work/tests/bin/pip" install --quiet ".[test]"
    "$work/tests/bin/python" -m pytest -q
}

upload() {
    case "$1" in testpypi|pypi) ;; *) fail "upload to testpypi or pypi" ;; esac
    ls dist/atfpm-*.whl > /dev/null 2>&1 || fail "dist/ is empty; run ./release.sh build"
    tools
    "$work/tools/bin/twine" upload --verbose --non-interactive --disable-progress-bar --skip-existing --repository "$1" dist/atfpm-*
}

skipTests=false yes=false words=()
for argument in "$@"; do
    case "$argument" in
        --skip-tests) skipTests=true ;;
        --yes) yes=true ;;
        -h|--help) sed -n '2,/^set /{/^set /d;s/^# \{0,1\}//;p;}' "$(basename "$0")"; exit ;;
        -*) fail "unknown option $argument" ;;
        *) words+=("$argument") ;;
    esac
done
command=${words[0]:-all}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

case "$command" in
    version) version ;;
    build) build ;;
    upload) upload "${words[1]:-}" ;;
    all|testpypi)
        build
        $skipTests || runTests
        upload testpypi
        [ "$command" = all ] || exit 0
        if ! $yes; then
            read -r -p "Upload atfpm $(version) to PyPI? This is public and cannot be repeated. [y/N] " answer
            [[ "$answer" =~ ^[Yy]$ ]] || { echo "not uploaded to PyPI"; exit 0; }
        fi
        upload pypi ;;
    *) fail "unknown command $command; see ./release.sh --help" ;;
esac
