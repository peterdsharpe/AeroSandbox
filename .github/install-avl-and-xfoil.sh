#!/bin/bash
# Install AVL and XFoil in a folder, for the tests that need them: install-avl-and-xfoil.sh <folder>
# Needs gfortran and libx11-dev. (The XFoil that Ubuntu offers crashes in every analysis.)
set -euo pipefail

mkdir -p "$1"
cd "$1"
mit=https://web.mit.edu/drela/Public/web
curl -fsSL --retry 3 -o avl "$mit/avl/avl3.40_execs/LINUX64/avl"
curl -fsSL --retry 3 -o xfoil.tgz "$mit/xfoil/xfoil6.99.tgz"
sha256sum --check <<EOF
758a9c634d7bfc266f74f0bc964d66e906563742031ef57d4f3108ebdb9e8cde  avl
5c0250643f52ce0e75d7338ae2504ce7907f2d49a30f921826717b8ac12ebe40  xfoil.tgz
EOF
chmod +x avl

tar xzf xfoil.tgz
cp Xfoil/plotlib/config.make.gfortranDP Xfoil/plotlib/config.make
make -C Xfoil/plotlib DP="-fdefault-real-8 -std=legacy"
make -C Xfoil/bin -f Makefile_gfortran xfoil CHK=-std=legacy PLTLIB=-lX11 BINDIR="$PWD"
rm -r Xfoil xfoil.tgz
