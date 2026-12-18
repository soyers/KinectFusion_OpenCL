#!/bin/sh
# Checks that the C++ sources and the OpenCL C kernels follow .clang-format and that no line is
# longer than its 120 columns. Used by CI and for local runs:
#   ci/check-format.sh
#   CLANG_FORMAT    the clang-format executable (default: clang-format)
#
# clang-format formats differently from one major version to the next, so the check requires the
# version that .clang-format is written for, which ci/install-deps.sh installs. The files are found
# in src, tests and tools rather than listed by git, which does not work in every container and
# not in an exported source tree.
set -eu

CLANG_FORMAT="${CLANG_FORMAT:-clang-format}"
REQUIRED_VERSION=21
MAX_COLUMNS=120

cd "$(dirname "$0")/.."

version=$("$CLANG_FORMAT" --version)
case "$version" in
    *"clang-format version $REQUIRED_VERSION."*) ;;
    *)
        echo "clang-format $REQUIRED_VERSION is required, $CLANG_FORMAT is: $version" >&2
        exit 2 ;;
esac

# Runs find with the given actions on the sources. The kernels are formatted like C++.
sources() {
    find src tests tools -type f \( -name '*.cpp' -o -name '*.hpp' -o -name '*.h' -o -name '*.cl' \) "$@"
}

status=0
sources -exec "$CLANG_FORMAT" --dry-run --Werror {} + || status=1
# With ColumnLimit 0, clang-format does not limit the length of the lines (see .clang-format). awk
# counts bytes or characters depending on the implementation and the locale; in the C locale both
# count bytes, which are the columns of ASCII text, so the sources must not contain other characters.
sources -exec env LC_ALL=C awk -v limit="$MAX_COLUMNS" '
    /[^\t -~]/ { print FILENAME ":" FNR ": a character that is not printable ASCII"; found = 1 }
    length > limit { print FILENAME ":" FNR ": " length " columns, more than " limit; found = 1 }
    END { exit found }' {} + || status=1
exit $status
