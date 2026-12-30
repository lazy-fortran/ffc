#!/bin/sh
# One file with these sources and those of the dependencies, texts only. bootstrap.sh then needs no network. Needs GNU tar
set -eu
cd "$(dirname "$0")"
sh bootstrap.sh
. build/compiler/places
name=ffc-$(sed -n 's/^version = "\(.*\)"/\1/p' fpm.toml)
new=build/archive
rm -rf $new
mkdir -p $new/$name
git archive HEAD | tar -xf - -C $new/$name
for part in fortseed fortfront fortrt fortback; do
  mkdir $new/$name/$part
  git -C "$(eval echo "\$$part")" archive HEAD | tar -xf - -C $new/$name/$part
  rm -rf $new/$name/$part/.github $new/$name/$part/test
done
tar --format=ustar --mode='u=rwX,go=rX' --exclude=.github --exclude=.gitignore --sort=name --owner=0 --group=0 --numeric-owner \
  --mtime="$(git log -1 --format=%cI)" -C $new -cf - "$name" | gzip -n9 > "build/$name.tar.gz"
cd build
sha256sum "$name.tar.gz" | tee "$name.tar.gz.sha256"
