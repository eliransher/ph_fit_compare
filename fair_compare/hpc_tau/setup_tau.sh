#!/bin/bash
# Kept for compatibility: the installer is now ../../install.sh
exec bash "$(cd "$(dirname "$0")/../.." && pwd)/install.sh" "$@"
